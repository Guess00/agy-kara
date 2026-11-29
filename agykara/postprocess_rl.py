#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RhythmicaLyrics Post-Processor, Formatter & QA Auditor (agykara)

Implements all 4 user rules:
1. Mid-line >=200ms pause -> [10|mm:ss:xx]▨ (or [10|mm:ss:xx] before existing space, NO ▨ near space).
2. Line-first spoken character -> -50ms earlier than normal (Q1=A: stacks with leading symbol -50ms).
3. Tail [10|mm:ss:xx] -> adaptive local release-knee detector:
   locate sustained -12dB drop below final-syllable peak, then backtrack up the decay slope to -5dB
   (max 90ms backtrack), matching the empirical ppwow distribution (med -4.6dB, ~140ms before -25dB silence).
4. Boundary symbols (line-edge AND mid-line (), "", etc.):
   - Left symbol: -50ms before following spoken char.
   - Right symbol(s) (consecutive symbols like !), ！), …) merged into one group):
     [1|t_tail]<syms>[10|t_tail+50ms].
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from align_engine import AlignmentReport, ENV_HOP_SEC, VocalFeatures, get_env_hop_sec
from ruby_engine import ParsedLine, RubyItem


@dataclass
class PostProcessConfig:
    line_first_early_ms: float = 50.0
    punct_offset_ms: float = 50.0
    pause_threshold_ms: float = 200.0
    # Tail release-knee parameters (calibrated against 3-song 79-tail ground truth)
    tail_drop_detect_db: float = 9.5        # sustained drop below P85 lead body to lock release
    tail_knee_target_db: float = 3.0        # backtrack target dB below local pre-drop plateau (crisp plateau exit)
    tail_max_backtrack_ms: float = 280.0    # max backtrack from drop crossing so gentle fade-outs reach true knee
    tail_sustain_ms: float = 50.0           # minimum consecutive drop duration (lead anti-vibrato guard)
    tail_release_trim_ms: float = 15.0      # RMS half-window lag compensation for lead vocal release
    tail_hnr_thr: float = 0.45              # unvoiced breath/gasp cutoff when P85(HNR) drops below this
    tail_hnr_sustain_ms: float = 60.0       # minimum sustained unvoiced breath duration
    tail_hnr_db_drop: float = 1.5           # require mean energy at least 1.5dB below vowel body for HNR cut
    tail_hnr_min_body: float = 0.50         # enable HNR cut only when syllable body itself is voiced
    tail_hnr_recover_min: float = 0.48      # recovery vocal must be voiced (rejects loud inhale spikes)
    tail_quiet_voiced_hnr: float = 0.58     # preserve quiet head-voice/falsetto sustain while HNR stays high
    tail_quiet_voiced_min_db: float = -32.0 # hard floor below which quiet-voiced guard never holds
    tail_deep_drop_db: float = 18.0         # deep silence drop below p_body that tightens recovery against inhales
    tail_deep_recover_hnr: float = 0.72     # minimum HNR required to recover past a deep silence valley
    paren_tail_drop_detect_db: float = 11.5 # reverb-resistant drop for softer (...) backing vocals
    paren_tail_knee_target_db: float = 6.5  # crisp release knee for (...) matching lead feel
    paren_tail_max_backtrack_ms: float = 65.0
    paren_tail_sustain_ms: float = 65.0     # >=65ms avoids chopping plosive /k/,/t/,/p/ closures inside (...)
    tail_min_syl_dur_ms: float = 40.0
    pause_valley_drop_db: float = 12.0      # minimum sustained gap attenuation (P75) for mid-line ▨
    pause_min_quiet_ms: float = 150.0       # minimum quiet time inside >=200ms gap for mid-line ▨
    pause_breath_min_quiet_ms: float = 130.0  # minimum unvoiced breath/silence inside >=200ms lead gap
    merge_fused_syllables: bool = True      # auto-merge single-syllable diphthongs/long-vowels/hatsuon (さい, どん, ない...)
    fuse_max_pitch_delta_st: float = 2.5    # block fusion if octave-folded |ΔF0| >= this (2 distinct melody notes!)
    fuse_surge_block_db: float = 3.5        # block fusion if m2 P80 surges >= this dB above m1 (accented re-attack)
    append_jukujikun_plus: bool = True      # append ＋ to multi-kanji group ruby (e.g. {明日|[2|...]あ[...]す＋})


@dataclass
class QARecord:
    inserted_pauses: List[Dict] = field(default_factory=list)
    candidate_pauses: List[Dict] = field(default_factory=list)
    merged_syllables: List[Dict] = field(default_factory=list)
    pitch_blocked_merges: List[Dict] = field(default_factory=list)
    near_miss_fusions: List[Dict] = field(default_factory=list)
    cross_line_overlaps: List[Dict] = field(default_factory=list)
    inline_overlaps: List[Dict] = field(default_factory=list)
    pre_end_dips: List[Dict] = field(default_factory=list)
    anomalies: List[Dict] = field(default_factory=list)
    validation_errors: List[str] = field(default_factory=list)


def ms_to_cs(ms: float) -> int:
    return max(0, int(round(ms / 10.0)))


def q10(ms: float) -> float:
    """Quantize milliseconds to exact 10ms (1 centisecond) grid to prevent +/-10ms rounding drift."""
    return float(ms_to_cs(ms) * 10)


def format_cs(cs: int) -> str:
    cs = max(0, cs)
    m, rem = divmod(cs, 6000)
    s, c = divmod(rem, 100)
    return f"{m:02d}:{s:02d}:{c:02d}"


def format_ms(ms: float) -> str:
    return format_cs(ms_to_cs(ms))


def _compute_stereo_env_db(vf: VocalFeatures) -> np.ndarray:
    """Stereo total RMS in dB via Parseval identity: mono^2 + side^2 = (L^2 + R^2)/2."""
    p_m = np.power(10.0, vf.env_mono_db / 10.0)
    p_s = np.power(10.0, vf.env_side_db / 10.0)
    return 10.0 * np.log10(p_m + p_s + 1e-18)


def _ms_to_env_idx(ms: float, n_frames: int, env_hop_sec: float = ENV_HOP_SEC) -> int:
    idx = int(round((ms / 1000.0) / env_hop_sec))
    return max(0, min(n_frames - 1, idx))


def detect_tail_knee_ms(
    syl_start_ms: float,
    mms_end_ms: float,
    search_limit_ms: float,
    env_db: np.ndarray,
    cfg: PostProcessConfig,
    in_parens: bool = False,
    song_p90_db: float = -12.0,
    env_hnr: Optional[np.ndarray] = None,
    env_hop_sec: float = ENV_HOP_SEC,
) -> float:
    """
    Robust per-syllable vocal release detector (lead & parenthetical backing-vocal aware):
    1. Establish sustained syllable body level P85 (resistant to single-frame attack spikes).
    2. Use tailored thresholds for lead vs (...) backing vocals: backing vocals sit 5-9dB softer
       and carry heavier stereo reverb tails, so flooring against song_p90_db prevents reverb/bleed
       from dragging (...) tails all the way to the next line.
    3. HNR breath-rejection (lead only): detects sustained transition from voiced vowel to unvoiced
       inhale/exhale aspiration (e.g. -15dB breath gasps in clean vocal stems).
    4. Recovery guard protects lead vibrato/plosive dips (180ms) while keeping (...) crisp (110ms)
       and rejecting unvoiced inhale spikes as false recoveries.
    5. Backtrack along decay slope to target knee dB so highlight ends right on audible vocal release.
    """
    n = len(env_db)
    min_end_ms = syl_start_ms + cfg.tail_min_syl_dur_ms
    if search_limit_ms <= min_end_ms:
        return max(syl_start_ms + 20.0, search_limit_ms)

    i0 = _ms_to_env_idx(syl_start_ms, n, env_hop_sec)
    i_lim = _ms_to_env_idx(search_limit_ms, n, env_hop_sec)
    if i_lim <= i0 + 2:
        return max(min_end_ms, search_limit_ms)

    drop_db = cfg.paren_tail_drop_detect_db if in_parens else cfg.tail_drop_detect_db
    knee_db = cfg.paren_tail_knee_target_db if in_parens else cfg.tail_knee_target_db
    sustain_ms = cfg.paren_tail_sustain_ms if in_parens else cfg.tail_sustain_ms
    max_bt_ms = cfg.paren_tail_max_backtrack_ms if in_parens else cfg.tail_max_backtrack_ms
    recover_sec = 0.110 if in_parens else 0.180

    # Initial syllable body window to establish robust sustained level (P85, not raw max!)
    init_end_ms = min(search_limit_ms, max(mms_end_ms + 120.0, syl_start_ms + 180.0))
    i_init = max(i0 + 1, _ms_to_env_idx(init_end_ms, n, env_hop_sec))
    init_slice = env_db[i0 : i_init + 1]
    p_body = float(np.percentile(init_slice, 85)) if len(init_slice) >= 4 else float(np.max(init_slice))
    body_hnr = float(np.percentile(env_hnr[i0 : i_init + 1], 80)) if (env_hnr is not None and len(env_hnr) == n) else 0.0
    use_hnr = (env_hnr is not None) and (len(env_hnr) == n) and (not in_parens) and (body_hnr >= cfg.tail_hnr_min_body)

    # Floor against song active level, but NEVER force floor above p_body - 9dB (protects quiet outro vocals!)
    if in_parens:
        floor_drop_db = min(p_body - 8.5, max(song_p90_db - 16.5, -46.0))
        floor_knee_db = min(p_body - 5.5, max(song_p90_db - 14.0, -44.0))
    else:
        floor_drop_db = min(p_body - 9.0, max(song_p90_db - 17.5, -48.0))
        floor_knee_db = min(p_body - 4.5, max(song_p90_db - 14.0, -45.0))
    # Skip initial plosive/consonant ramp or -50ms pre-onset silence (up to local peak inside first 120..180ms)
    ramp_end_ms = min(search_limit_ms, max(syl_start_ms + 120.0, min(mms_end_ms, syl_start_ms + 180.0)))
    i_ramp = min(i_lim, _ms_to_env_idx(ramp_end_ms, n, env_hop_sec))
    i_pk = i0 + int(np.argmax(env_db[i0 : max(i0 + 1, i_ramp + 1)]))
    i_scan = max(i0 + 8, i_pk)
    # Guard multi-phoneme words (e.g. English "Rose") from cutting during an early consonant dip before mms_end
    if mms_end_ms > syl_start_ms + 220.0:
        i_m0 = _ms_to_env_idx(max(syl_start_ms + 80.0, mms_end_ms - 140.0), n, env_hop_sec)
        i_m1 = min(i_lim, _ms_to_env_idx(mms_end_ms, n, env_hop_sec))
        if i_m1 > i_m0 and float(np.percentile(env_db[i_m0 : i_m1 + 1], 80)) >= p_body - 6.0:
            i_scan = max(i_scan, i_m0)
    i_scan = min(i_scan, i_lim)

    sustain_frames = max(4, int(round((sustain_ms / 1000.0) / env_hop_sec)))
    hnr_sus_frames = max(4, int(round((cfg.tail_hnr_sustain_ms / 1000.0) / env_hop_sec)))
    recover_lookahead = int(round(recover_sec / env_hop_sec))
    recover_min_frames = int(round(0.030 / env_hop_sec))  # 30ms continuous strong singing = vibrato/plosive recovery

    i_drop = None
    drop_by_hnr = False
    k = i_scan
    while k <= i_lim - sustain_frames:
        # Update p_body gently on sustained crescendo (4 consecutive frames > p_body)
        if k + 4 <= i_lim and float(np.min(env_db[k : k + 4])) > p_body:
            p_body = float(np.percentile(env_db[k : k + 4], 50))
        thr = max(p_body - drop_db, floor_drop_db)
        seg = env_db[k : k + sustain_frames]
        rms_dropped = bool(np.all(seg < thr) or np.all(seg < -48.0))
        # Quiet head-voice / falsetto preservation (lead only): if energy stays above hard floor
        # with strong sustained harmonicity (HNR >= 0.58), treat as soft sung sustain rather than release
        if rms_dropped and use_hnr and not bool(np.all(seg < -48.0)):
            quiet_floor = max(cfg.tail_quiet_voiced_min_db, song_p90_db - 21.0)
            if (
                float(np.min(seg)) >= quiet_floor
                and float(np.percentile(env_hnr[k : k + sustain_frames], 50)) >= cfg.tail_quiet_voiced_hnr
            ):
                rms_dropped = False
        hnr_dropped = False
        if use_hnr and k <= i_lim - hnr_sus_frames:
            hseg = env_hnr[k : k + hnr_sus_frames]
            eseg = env_db[k : k + hnr_sus_frames]
            if (
                float(np.percentile(hseg, 85)) < cfg.tail_hnr_thr
                and float(np.mean(eseg)) < p_body - cfg.tail_hnr_db_drop
            ):
                hnr_dropped = True
        if rms_dropped or hnr_dropped:
            rec_thr = max(p_body - (7.5 if in_parens else 8.5), song_p90_db - 12.5 if in_parens else -36.0)
            rec_hnr_min = cfg.tail_hnr_recover_min
            # Anti-inhale guard: once energy plunges into a deep silence valley (<-30dB & p_body-18dB,
            # or unvoiced drop < p_body-14dB), require strong voiced singing to recover so pre-line
            # inhales (e.g. -16dB, HNR ~0.55) cannot drag the tail across a silence gap.
            seg_min_db = float(np.min(seg))
            deep_silence_drop = (not in_parens) and (
                seg_min_db < min(-30.0, p_body - cfg.tail_deep_drop_db)
                or (
                    use_hnr
                    and float(np.percentile(env_hnr[k : k + sustain_frames], 50)) < 0.35
                    and seg_min_db < p_body - 14.0
                )
            )
            if deep_silence_drop:
                rec_thr = max(rec_thr, p_body - 5.0)
                rec_hnr_min = max(rec_hnr_min, cfg.tail_deep_recover_hnr)
            elif hnr_dropped:
                rec_hnr_min = max(rec_hnr_min, cfg.tail_deep_recover_hnr)
            la_end = min(i_lim, k + sustain_frames + recover_lookahead)
            recovered_at = None
            for r in range(k + sustain_frames, max(k + sustain_frames, la_end - recover_min_frames + 1)):
                if np.all(env_db[r : r + recover_min_frames] >= rec_thr):
                    if (not use_hnr) or float(np.mean(env_hnr[r : r + recover_min_frames])) >= rec_hnr_min:
                        recovered_at = r
                        break
            if recovered_at is not None:
                k = recovered_at + recover_min_frames
                continue
            i_drop = k
            drop_by_hnr = hnr_dropped and not rms_dropped
            break
        k += 1

    if i_drop is None:
        thr_end = max(p_body - drop_db, floor_drop_db)
        if env_db[i_lim] < thr_end:
            i_drop = i_lim
        else:
            return search_limit_ms

    i_floor = _ms_to_env_idx(min_end_ms, n, env_hop_sec)
    trim_ms = 0.0 if in_parens else cfg.tail_release_trim_ms

    if drop_by_hnr:
        # Backtrack up to 80ms to the last clearly voiced frame (HNR >= 0.50) before unvoiced breath
        bt_hnr = int(round(0.080 / env_hop_sec))
        i_k = i_drop
        for step in range(1, bt_hnr + 1):
            cand = i_drop - step
            if cand < i_floor:
                i_k = i_floor
                break
            if env_hnr[cand] >= 0.50:
                i_k = cand
                break
        t_knee_ms = i_k * env_hop_sec * 1000.0 - trim_ms
        return float(max(min_end_ms, min(search_limit_ms, t_knee_ms)))

    # Local pre-drop plateau (last 600ms before i_drop) so gentle decrescendo tails still hit true plateau exit
    if not in_parens:
        w0 = max(i0, i_drop - int(round(0.60 / env_hop_sec)))
        pre_sl = env_db[w0 : max(w0 + 1, i_drop)]
        p_ref = min(p_body, float(np.percentile(pre_sl, 80))) if len(pre_sl) >= 4 else p_body
        p_ref = max(p_ref, p_body - 4.0)
        floor_knee_db = min(p_ref - 4.5, max(song_p90_db - 14.0, -45.0))
    else:
        p_ref = p_body

    # Backtrack along decay slope (<= max_bt_ms) up to p_ref - knee_db
    max_bt = int(round((max_bt_ms / 1000.0) / env_hop_sec))
    knee_thr = max(p_ref - knee_db, floor_knee_db)

    i_knee = i_drop
    for step in range(1, max_bt + 1):
        cand = i_drop - step
        if cand < i_floor:
            i_knee = i_floor
            break
        if env_db[cand] >= knee_thr:
            i_knee = cand
            break
    else:
        i_knee = max(i_floor, i_drop - max_bt)

    t_knee_ms = i_knee * env_hop_sec * 1000.0 - trim_ms
    return float(max(min_end_ms, min(search_limit_ms, t_knee_ms)))


_VOWEL_ROW: Dict[str, str] = {}
for _v_row, _v_chars in [
    ("a", "あかがさざただなはばぱまやらわぁゃアカガサザタダナハバパマヤラワァャ"),
    ("i", "いきぎしじちぢにひびぴみりぃイキギシジチヂニヒビピミリィ"),
    ("u", "うくぐすずつづぬふぶぷむゆるぅゅウクグスズツヅヌフブプムユルゥュ"),
    ("e", "えけげせぜてでねへべぺめれぇエケゲセゼテデネヘベペメレェ"),
    ("o", "おこごそぞとどのほぼぽもよろをぉょオコゴソゾトドノホボポモヨロヲォョ"),
]:
    for _ch in _v_chars:
        _VOWEL_ROW[_ch] = _v_row


def _fuse_category(m1: str, m2: str) -> Optional[str]:
    """
    Check if coda mora `m2` can fuse into preceding mora `m1` when sung as one syllable.
    Returns:
      'long_vowel' : orthographic long vowel (e+い, o/u+う, or same-vowel あ+あ/え+え/お+お)
      'diphthong'  : diphthong glide (a/i/o+い)
      'hatsuon'    : moraic nasal (any + ん/ン)
      None         : cannot fuse
    """
    if not m1 or not m2 or len(m2) != 1 or len(m1) > 2:
        return None
    last1 = m1[-1]
    if last1 in ("ー", "っ", "ッ", "ん", "ン"):
        return None
    v1 = _VOWEL_ROW.get(last1)
    if not v1:
        return None
    if m2 in ("ん", "ン"):
        return "hatsuon"
    if m2 in ("い", "イ"):
        if v1 in ("e", "i"):
            return "long_vowel"
        if v1 in ("a", "o"):
            return "diphthong"
    if m2 in ("う", "ウ") and v1 in ("o", "u"):
        return "long_vowel"
    if (m2 in ("あ", "ア") and v1 == "a") or (m2 in ("え", "エ") and v1 == "e") or (m2 in ("お", "オ") and v1 == "o"):
        return "long_vowel"
    return None


def _has_vocal_reattack(t2_ms: float, env_db: np.ndarray, env_hop_sec: float = ENV_HOP_SEC) -> bool:
    """Detect a clear consonant/glottal dip (>=10dB) right before t2 followed by a strong new attack."""
    n = len(env_db)
    i2 = _ms_to_env_idx(t2_ms, n, env_hop_sec)
    lo = max(0, i2 - 8)   # -40ms
    hi = min(n - 1, i2 + 8)  # +40ms
    if hi <= lo + 3:
        return False
    pre_min = float(np.min(env_db[lo : i2 + 1]))
    post_pk = float(np.max(env_db[i2 : hi + 1]))
    pre_pk = float(np.max(env_db[max(0, lo - 6) : lo + 1]))
    return (pre_pk - pre_min >= 10.0) and (post_pk - pre_min >= 10.0)


def _has_loudness_surge(
    t1_ms: float,
    t2_ms: float,
    t_end2_ms: float,
    env_db: np.ndarray,
    surge_db: float = 3.5,
    env_hop_sec: float = ENV_HOP_SEC,
) -> bool:
    """Detect a clear crescendo / accented re-attack where m2 P80 surges >= surge_db above m1 P80."""
    n = len(env_db)
    i1 = _ms_to_env_idx(t1_ms + 15.0, n, env_hop_sec)
    i2 = _ms_to_env_idx(t2_ms, n, env_hop_sec)
    i3 = _ms_to_env_idx(t_end2_ms - 10.0, n, env_hop_sec)
    if i2 <= i1 + 2 or i3 <= i2 + 2:
        return False
    p1 = float(np.percentile(env_db[i1:i2], 80))
    p2 = float(np.percentile(env_db[i2 : i3 + 1], 80))
    return (p2 - p1) >= surge_db


def _circular_pitch_class_st(f0_arr: np.ndarray) -> float:
    """
    Robust circular median of pitch class in semitones mod 12 [0, 12).
    Folding BEFORE taking the median prevents YIN octave/subharmonic flips (e.g. 554Hz <-> 277Hz)
    from producing phantom intermediate medians (418Hz).
    """
    pc = (12.0 * np.log2(f0_arr / 440.0)) % 12.0
    ang = pc * (2.0 * np.pi / 12.0)
    mean_ang = float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))))
    mean_pc = (mean_ang * (12.0 / (2.0 * np.pi))) % 12.0
    offsets = ((pc - mean_pc + 6.0) % 12.0) - 6.0
    return (mean_pc + float(np.median(offsets))) % 12.0


def _compute_folded_f0_delta_st(
    mono: Optional[np.ndarray],
    sr: int,
    t1_ms: float,
    t2_ms: float,
    t_end2_ms: float,
) -> Optional[float]:
    """
    Compute octave-folded circular-median F0 change (in semitones, [-6, +6]) between interiors of m1 and m2.
    Uses local YIN only on the ~0.35s candidate slice so total CPU cost is <0.3s per song.
    """
    if mono is None or sr <= 0:
        return None
    import librosa

    a = max(0, int(((t1_ms - 40.0) / 1000.0) * sr))
    b = min(len(mono), int(((t_end2_ms + 40.0) / 1000.0) * sr))
    seg = mono[a:b]
    if len(seg) < 1024:
        return None
    hop = 256
    f0 = librosa.yin(seg, fmin=110.0, fmax=1050.0, sr=sr, frame_length=1024, hop_length=hop)
    ft_ms = (a / float(sr) + np.arange(len(f0)) * hop / float(sr)) * 1000.0
    d1 = t2_ms - t1_ms
    d2 = t_end2_ms - t2_ms
    m1 = (ft_ms >= t1_ms + 0.15 * d1) & (ft_ms <= t2_ms - 0.15 * d1) & (f0 > 120.0) & (f0 < 980.0)
    m2 = (ft_ms >= t2_ms + 0.10 * d2) & (ft_ms <= t_end2_ms - 0.20 * d2) & (f0 > 120.0) & (f0 < 980.0)
    if not np.any(m1) or not np.any(m2):
        return None
    pc1 = _circular_pitch_class_st(f0[m1])
    pc2 = _circular_pitch_class_st(f0[m2])
    return ((pc2 - pc1 + 6.0) % 12.0) - 6.0


def _should_fuse_pair(
    cat: str,
    d1_ms: float,
    d2_ms: float,
    t1_ms: float,
    t2_ms: float,
    t_end2_ms: float,
    env_db: np.ndarray,
    inside_kanji: bool,
    f0_delta_st: Optional[float],
    cfg: PostProcessConfig,
    line_med_mora_ms: float = 180.0,
    env_hop_sec: float = ENV_HOP_SEC,
    conf2: Optional[float] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Decide if an eligible (m1, m2) pair is sung as a single fused syllable.
    Returns (should_fuse, reject_reason).
    NEVER blindly merges: rejects zero-conf collapsed tails, clear 2-note melodies (|ΔF0| >= 2.5st),
    re-attacked / accented-surge syllables, and kanji hatsuon pairs spanning ~2 rhythmic beats.
    """
    if d1_ms < 20.0 or d2_ms < 10.0:
        return False, None
    # Guard 0: Never auto-merge a coda trapped inside deep silence (e.g. break-snapped tail)
    i2_s = _ms_to_env_idx(t2_ms, len(env_db), env_hop_sec)
    i2_e = _ms_to_env_idx(t_end2_ms, len(env_db), env_hop_sec)
    m2_max_db = float(np.max(env_db[i2_s : i2_e + 1])) if i2_e >= i2_s else -90.0
    if m2_max_db < -34.0:
        return False, "silent_coda"
    tot = d1_ms + d2_ms
    ratio = d2_ms / max(1.0, d1_ms)

    # First check whether duration/ratio qualifies as a 1-syllable candidate
    dur_ok = False
    if d2_ms <= 75.0 and ratio <= 0.65:
        dur_ok = True
    elif d2_ms <= 120.0 and ratio <= 0.45:
        dur_ok = True
    elif tot <= 180.0 and d2_ms <= 100.0:
        dur_ok = True
    elif inside_kanji and cat == "long_vowel" and d2_ms <= 140.0 and ratio <= 0.60:
        dur_ok = True
    elif cat == "long_vowel" and tot <= min(295.0, 1.65 * line_med_mora_ms) and d2_ms <= 120.0 and ratio <= 0.70:
        dur_ok = True
    if not dur_ok:
        return False, "dur_ratio"

    # Guard 1: Clear vocal re-attack (glottal stop / breath dip) or accented loudness surge on m2
    if d2_ms > 80.0 and _has_vocal_reattack(t2_ms, env_db, env_hop_sec=env_hop_sec):
        return False, "reattack"
    if d2_ms >= 75.0 and _has_loudness_surge(t1_ms, t2_ms, t_end2_ms, env_db, surge_db=cfg.fuse_surge_block_db, env_hop_sec=env_hop_sec):
        return False, "loudness_surge"

    # Guard 2: Rhythmic 2-beat guard for kanji hatsuon (e.g. 天=て+ん, 絢=け+ん sung on 2 equal beats)
    if inside_kanji and cat == "hatsuon" and line_med_mora_ms >= 90.0:
        if tot >= 1.80 * line_med_mora_ms and d2_ms >= 55.0:
            return False, "two_beats"

    # Guard 3: Melodic pitch-change guard (lowered to 75ms for voiced non-hatsuon to catch 90ms scoops)
    m2_voiced = m2_max_db > -28.0
    if inside_kanji and cat == "hatsuon" and tot >= 1.50 * line_med_mora_ms:
        pitch_min_d2 = 55.0
    elif cat == "hatsuon":
        pitch_min_d2 = 110.0
    else:
        pitch_min_d2 = 75.0 if m2_voiced else 95.0
    if d2_ms >= pitch_min_d2 and f0_delta_st is not None and abs(f0_delta_st) >= cfg.fuse_max_pitch_delta_st:
        return False, "pitch_jump"

    return True, None


def _lookup_fuse_override(
    fuse_overrides: Optional[List[Dict]],
    line_num: int,
    token_label: str,
    merged_text: str,
    in_parens: bool,
) -> Optional[str]:
    if not fuse_overrides:
        return None
    for ov in fuse_overrides:
        if int(ov.get("line", -1)) != line_num:
            continue
        if "in_parens" in ov and bool(ov["in_parens"]) != bool(in_parens):
            continue
        tok = str(ov.get("token", ""))
        if tok and tok not in (token_label, merged_text):
            continue
        act = str(ov.get("action", "")).lower()
        if act in ("merge", "split"):
            return act
    return None


def _merge_fused_syllables(
    lines: List[ParsedLine],
    env_db: np.ndarray,
    qa: QARecord,
    cfg: PostProcessConfig,
    vocals_path: Optional[Path] = None,
    fuse_overrides: Optional[List[Dict]] = None,
    env_hop_sec: float = ENV_HOP_SEC,
) -> None:
    """
    Post-alignment pass: fuse adjacent (m1, m2) pairs that are sung as one syllable:
    1. Inside a single kanji block: {最|[2|...]さ[...]い} -> {最|[1|...]さい}
    2. Across adjacent plain kana items (no space/punct/▨ between them): [1|...]ど[1|...]ん -> [1|...]どん
    Context-sensitive: checks duration, ratio, re-attack dip, AND octave-folded YIN F0 pitch delta.
    """
    mono: Optional[np.ndarray] = None
    sr: int = 0

    def _ensure_mono() -> Tuple[Optional[np.ndarray], int]:
        nonlocal mono, sr
        if mono is None and vocals_path is not None and vocals_path.exists():
            import soundfile as sf
            data, sr_read = sf.read(str(vocals_path), dtype="float32", always_2d=True)
            mono = 0.5 * (data[:, 0] + data[:, 1]) if data.shape[1] >= 2 else data[:, 0]
            sr = int(sr_read)
        return mono, sr

    for pl in lines:
        if pl.is_blank:
            continue
        s_idxs = _spoken_indices(pl)
        if not s_idxs:
            continue

        # Estimate this line's median single-mora duration (ignoring final held syllable)
        line_mora_durs: List[float] = []
        for k_m, ii_m in enumerate(s_idxs):
            it_m = pl.items[ii_m]
            if it_m.kind == "eng":
                continue
            for mi_m in range(len(it_m.starts_ms)):
                if mi_m + 1 < len(it_m.starts_ms):
                    dm = it_m.starts_ms[mi_m + 1] - it_m.starts_ms[mi_m]
                elif k_m + 1 < len(s_idxs):
                    nxt_m = pl.items[s_idxs[k_m + 1]]
                    if nxt_m.in_parens == it_m.in_parens:
                        dm = nxt_m.starts_ms[0] - it_m.starts_ms[mi_m]
                    else:
                        continue
                else:
                    continue
                if 40.0 <= dm <= 500.0:
                    line_mora_durs.append(dm)
        line_med_mora = float(np.median(line_mora_durs)) if len(line_mora_durs) >= 3 else 180.0

        # 1. Fuse within each kanji RubyItem
        for k, ii in enumerate(s_idxs):
            it = pl.items[ii]
            if it.kind != "kanji" or len(it.morae) < 2:
                continue
            if k + 1 < len(s_idxs):
                between = pl.items[ii + 1 : s_idxs[k + 1]]
                if it.insert_placeholder_after or any(b.kind in ("space", "right_punct") for b in between):
                    last_end = it.ends_ms[-1]
                else:
                    last_end = pl.items[s_idxs[k + 1]].starts_ms[0]
            else:
                last_end = it.ends_ms[-1]

            mi = 0
            while mi < len(it.morae) - 1:
                m1, m2 = it.morae[mi], it.morae[mi + 1]
                cat = _fuse_category(m1, m2)
                if cat is not None:
                    t1 = it.starts_ms[mi]
                    t2 = it.starts_ms[mi + 1]
                    t_end2 = it.starts_ms[mi + 2] if mi + 2 < len(it.morae) else last_end
                    d1, d2 = t2 - t1, t_end2 - t2
                    cand_txt = m1 + m2
                    ov_act = _lookup_fuse_override(fuse_overrides, pl.line_idx + 1, it.surface, cand_txt, it.in_parens)
                    f0_d: Optional[float] = None
                    if ov_act == "merge":
                        do_fuse, reason = True, "override"
                    elif ov_act == "split":
                        do_fuse, reason = False, "override_split"
                    else:
                        if d2 <= 145.0:
                            m_arr, m_sr = _ensure_mono()
                            f0_d = _compute_folded_f0_delta_st(m_arr, m_sr, t1, t2, t_end2)
                        c2 = it.confs[mi + 1] if mi + 1 < len(it.confs) else None
                        do_fuse, reason = _should_fuse_pair(
                            cat, d1, d2, t1, t2, t_end2, env_db, True, f0_d, cfg, line_med_mora, env_hop_sec=env_hop_sec, conf2=c2
                        )
                    if do_fuse:
                        it.morae[mi] = cand_txt
                        it.ends_ms[mi] = it.ends_ms[mi + 1]
                        it.confs[mi] = min(it.confs[mi], it.confs[mi + 1])
                        it.morae.pop(mi + 1)
                        it.starts_ms.pop(mi + 1)
                        it.ends_ms.pop(mi + 1)
                        it.confs.pop(mi + 1)
                        qa.merged_syllables.append({
                            "line": pl.line_idx + 1,
                            "scope": f"kanji:{it.surface}",
                            "merged": cand_txt,
                            "d1_ms": round(d1),
                            "d2_ms": round(d2),
                            "f0_st": round(f0_d, 2) if f0_d is not None else None,
                            "ts": format_ms(t1),
                            "note": "override" if ov_act == "merge" else "",
                        })
                        mi += 1
                        continue
                    elif reason in ("pitch_jump", "two_beats", "loudness_surge", "silent_coda"):
                        qa.pitch_blocked_merges.append({
                            "line": pl.line_idx + 1,
                            "scope": f"kanji:{it.surface}",
                            "pair": f"{m1}+{m2}",
                            "d1_ms": round(d1),
                            "d2_ms": round(d2),
                            "f0_st": round(f0_d, 2) if f0_d is not None else None,
                            "ts": format_ms(t1),
                            "reason": reason,
                        })
                    elif reason == "dur_ratio" and cat in ("long_vowel", "diphthong") and (d1 + d2) <= 350.0 and d2 <= 145.0:
                        qa.near_miss_fusions.append({
                            "line": pl.line_idx + 1,
                            "scope": f"kanji:{it.surface}",
                            "pair": f"{m1}+{m2}",
                            "d1_ms": round(d1),
                            "d2_ms": round(d2),
                            "ratio": round(d2 / max(1.0, d1), 2),
                            "f0_st": round(f0_d, 2) if f0_d is not None else None,
                            "ts": format_ms(t1),
                        })
                mi += 1

        # 2. Fuse adjacent plain kana RubyItems (must be contiguous in pl.items, same in_parens, no ▨ after it1)
        idx = 0
        while idx < len(pl.items) - 1:
            it1 = pl.items[idx]
            it2 = pl.items[idx + 1]
            if (
                it1.kind == "kana"
                and it2.kind == "kana"
                and it1.in_parens == it2.in_parens
                and not it1.insert_placeholder_after
                and it1.starts_ms
                and it2.starts_ms
            ):
                cat = _fuse_category(it1.surface, it2.surface)
                if cat is not None:
                    t1 = it1.starts_ms[0]
                    t2 = it2.starts_ms[0]
                    nxt_sp = next(
                        (pl.items[j] for j in range(idx + 2, len(pl.items)) if pl.items[j].kind in ("kanji", "kana", "eng") and pl.items[j].starts_ms),
                        None,
                    )
                    between_after = pl.items[idx + 2 : pl.items.index(nxt_sp)] if nxt_sp is not None else pl.items[idx + 2 :]
                    if nxt_sp is not None and not it2.insert_placeholder_after and not any(b.kind in ("space", "right_punct") for b in between_after):
                        t_end2 = nxt_sp.starts_ms[0]
                    else:
                        t_end2 = it2.ends_ms[-1]
                    d1, d2 = t2 - t1, t_end2 - t2
                    merged_surf = it1.surface + it2.surface
                    ov_act = _lookup_fuse_override(fuse_overrides, pl.line_idx + 1, merged_surf, merged_surf, it1.in_parens)
                    f0_d = None
                    if ov_act == "merge":
                        do_fuse, reason = True, "override"
                    elif ov_act == "split":
                        do_fuse, reason = False, "override_split"
                    else:
                        if d2 <= 145.0:
                            m_arr, m_sr = _ensure_mono()
                            f0_d = _compute_folded_f0_delta_st(m_arr, m_sr, t1, t2, t_end2)
                        c2 = it2.confs[0] if it2.confs else None
                        do_fuse, reason = _should_fuse_pair(
                            cat, d1, d2, t1, t2, t_end2, env_db, False, f0_d, cfg, line_med_mora, env_hop_sec=env_hop_sec, conf2=c2
                        )
                    if do_fuse:
                        it1.surface = merged_surf
                        it1.morae = [merged_surf]
                        it1.ends_ms = [it2.ends_ms[-1]]
                        it1.confs = [min(it1.confs[0], it2.confs[0])]
                        it1.pause_after_ms = it2.pause_after_ms
                        it1.insert_placeholder_after = it2.insert_placeholder_after
                        it1.explicit_end_ms = it2.explicit_end_ms
                        it1.max_tail_ms = it2.max_tail_ms
                        pl.items.pop(idx + 1)
                        qa.merged_syllables.append({
                            "line": pl.line_idx + 1,
                            "scope": "kana",
                            "merged": merged_surf,
                            "d1_ms": round(d1),
                            "d2_ms": round(d2),
                            "f0_st": round(f0_d, 2) if f0_d is not None else None,
                            "ts": format_ms(t1),
                            "note": "override" if ov_act == "merge" else "",
                        })
                        idx += 1
                        continue
                    elif reason in ("pitch_jump", "two_beats", "loudness_surge", "silent_coda"):
                        qa.pitch_blocked_merges.append({
                            "line": pl.line_idx + 1,
                            "scope": "kana",
                            "pair": f"{it1.surface}+{it2.surface}",
                            "d1_ms": round(d1),
                            "d2_ms": round(d2),
                            "f0_st": round(f0_d, 2) if f0_d is not None else None,
                            "ts": format_ms(t1),
                            "reason": reason,
                        })
                    elif reason == "dur_ratio" and cat in ("long_vowel", "diphthong") and (d1 + d2) <= 350.0 and d2 <= 145.0:
                        qa.near_miss_fusions.append({
                            "line": pl.line_idx + 1,
                            "scope": "kana",
                            "pair": f"{it1.surface}+{it2.surface}",
                            "d1_ms": round(d1),
                            "d2_ms": round(d2),
                            "ratio": round(d2 / max(1.0, d1), 2),
                            "f0_st": round(f0_d, 2) if f0_d is not None else None,
                            "ts": format_ms(t1),
                        })
            idx += 1


def _spoken_indices(pl: ParsedLine) -> List[int]:
    return [i for i, it in enumerate(pl.items) if it.kind in ("kanji", "kana", "eng") and it.starts_ms]


def postprocess_song(
    lines: List[ParsedLine],
    vf: VocalFeatures,
    cfg: Optional[PostProcessConfig] = None,
    vocals_path: Optional[Path] = None,
    fuse_overrides: Optional[List[Dict]] = None,
) -> QARecord:
    """Apply all 4 timing rules in-place across all ParsedLines and return QARecord."""
    cfg = cfg or PostProcessConfig()
    qa = QARecord()
    env_lead_db = vf.env_mono_db
    env_paren_db = np.maximum(vf.env_mono_db, vf.env_side_db)
    env_db = env_paren_db
    env_hnr = vf.env_hnr
    env_hop_sec = get_env_hop_sec(vf)
    song_p90 = float(vf.p90_active_db)
    n_env = len(env_db)
    dur_ms = vf.duration_sec * 1000.0

    non_blank = [pl for pl in lines if not pl.is_blank and _spoken_indices(pl)]

    # ---------------------------------------------------------
    # Step 1: Rule 2 — Shift every line's first spoken char -50ms (Q1=A)
    # ---------------------------------------------------------
    for pl in non_blank:
        s_idxs = _spoken_indices(pl)
        # Quantize all spoken starts/ends to 10ms grid first for clean arithmetic
        for ii in s_idxs:
            it = pl.items[ii]
            it.starts_ms = [q10(x) for x in it.starts_ms]
            it.ends_ms = [q10(x) for x in it.ends_ms]
        first_it = pl.items[s_idxs[0]]
        first_it.starts_ms[0] = max(0.0, q10(first_it.starts_ms[0] - cfg.line_first_early_ms))
        # Ensure first mora end stays >= start + 20ms
        if first_it.ends_ms[0] < first_it.starts_ms[0] + 20.0:
            first_it.ends_ms[0] = first_it.starts_ms[0] + 20.0

    # Helper to peek next line's first spoken start (unshifted by left punct yet) & voice type
    def next_line_effective_info(nb_pos: int) -> Tuple[float, Optional[bool]]:
        if nb_pos + 1 >= len(non_blank):
            return min(dur_ms, _last_spoken_end_hint(non_blank[nb_pos]) + 3000.0), None
        nxt = non_blank[nb_pos + 1]
        s_idxs = _spoken_indices(nxt)
        first_sp = nxt.items[s_idxs[0]]
        t0 = first_sp.starts_ms[0]
        # If next line begins with left_punct, its display starts 50ms earlier
        if s_idxs[0] > 0 and nxt.items[s_idxs[0] - 1].kind == "left_punct":
            t0 = max(0.0, t0 - cfg.punct_offset_ms)
        return t0, first_sp.in_parens

    def next_lead_effective_start(nb_pos: int) -> float:
        """Peek the start of the next lead (non-paren) spoken item after nb_pos."""
        for p in range(nb_pos + 1, len(non_blank)):
            nxt = non_blank[p]
            for ii in _spoken_indices(nxt):
                if not nxt.items[ii].in_parens:
                    t0 = nxt.items[ii].starts_ms[0]
                    if ii > 0 and nxt.items[ii - 1].kind == "left_punct":
                        t0 = max(0.0, t0 - cfg.punct_offset_ms)
                    return t0
        return dur_ms

    def _last_spoken_end_hint(pl: ParsedLine) -> float:
        s_idxs = _spoken_indices(pl)
        return pl.items[s_idxs[-1]].ends_ms[-1]

    # ---------------------------------------------------------
    # Step 2: Process each line's internal pauses, tails, and punctuation
    # ---------------------------------------------------------
    prev_line_final_ms = -1.0
    prev_line_text = ""

    for nb_pos, pl in enumerate(non_blank):
        s_idxs = _spoken_indices(pl)
        if not s_idxs:
            continue

        # Line acoustic reference P75
        line_s_ms = pl.items[s_idxs[0]].starts_ms[0]
        line_e_hint_ms = max(pl.items[s_idxs[-1]].ends_ms[-1], line_s_ms + 200.0)
        e0 = _ms_to_env_idx(line_s_ms, n_env, env_hop_sec)
        e1 = _ms_to_env_idx(min(dur_ms, line_e_hint_ms + 200.0), n_env, env_hop_sec)
        line_p75_db = float(np.percentile(env_db[e0 : max(e0 + 1, e1 + 1)], 75))

        # 2a. Internal transitions between consecutive spoken items
        for k in range(len(s_idxs) - 1):
            i_prev = s_idxs[k]
            i_next = s_idxs[k + 1]
            prev_it = pl.items[i_prev]
            next_it = pl.items[i_next]
            between = pl.items[i_prev + 1 : i_next]

            has_space = any(b.kind == "space" for b in between)
            rp_items = [b for b in between if b.kind == "right_punct"]
            lp_items = [b for b in between if b.kind == "left_punct"]

            prev_start = prev_it.starts_ms[-1]
            prev_mms_end = prev_it.ends_ms[-1]
            next_start = next_it.starts_ms[0]
            # Effective start of next block (including any left_punct -50ms before next_it)
            next_eff_start = max(0.0, next_start - (cfg.punct_offset_ms if lp_items else 0.0))

            paren_switch = (prev_it.in_parens != next_it.in_parens)

            if has_space or rp_items:
                # Determine upper search bound for prev_it's tail WITHOUT invading same-voice vocal body!
                reserve = cfg.punct_offset_ms if rp_items else 10.0
                lead_to_backing = (not prev_it.in_parens) and next_it.in_parens
                if prev_it.explicit_end_ms is not None:
                    t_tail = q10(max(prev_start + 20.0, prev_it.explicit_end_ms))
                elif lead_to_backing:
                    # Lead -> inline (backing echo): respect explicit tail_end_sec when audited; else cap overlap at +250ms
                    if prev_it.max_tail_ms is not None:
                        search_lim = min(dur_ms, prev_it.max_tail_ms)
                    else:
                        search_lim = min(dur_ms, next_eff_start + 250.0, prev_start + 1200.0)
                    t_tail = q10(detect_tail_knee_ms(
                        prev_start, prev_mms_end, search_lim, env_lead_db, cfg,
                        in_parens=False, song_p90_db=song_p90, env_hnr=env_hnr, env_hop_sec=env_hop_sec,
                    ))
                elif paren_switch and next_eff_start <= prev_mms_end:
                    # Backing -> lead overlap detected by aligner/override: keep backing tail bounded
                    hi_cap = prev_it.max_tail_ms if prev_it.max_tail_ms is not None else (next_eff_start + 250.0)
                    t_tail = q10(max(prev_start + 30.0, min(prev_mms_end + 60.0, hi_cap)))
                else:
                    if next_eff_start > prev_start + cfg.tail_min_syl_dur_ms + reserve:
                        search_lim = next_eff_start - reserve
                    else:
                        search_lim = max(prev_start + 20.0, next_eff_start - 10.0)
                    if prev_it.max_tail_ms is not None:
                        search_lim = min(search_lim, prev_it.max_tail_ms)
                    tail_env = env_paren_db if prev_it.in_parens else env_lead_db
                    t_tail = q10(detect_tail_knee_ms(
                        prev_start, prev_mms_end, search_lim, tail_env, cfg,
                        in_parens=prev_it.in_parens, song_p90_db=song_p90, env_hnr=env_hnr, env_hop_sec=env_hop_sec,
                    ))

                # If continuous singing across space with NO right_punct and NO dip, end smoothly at next_eff_start
                if has_space and not rp_items and not paren_switch and prev_it.explicit_end_ms is None:
                    if next_eff_start > t_tail + 40.0:
                        v0 = _ms_to_env_idx(t_tail + 15.0, n_env, env_hop_sec)
                        v1 = _ms_to_env_idx(next_eff_start - 15.0, n_env, env_hop_sec)
                        if v1 > v0:
                            min_v = float(np.min(env_db[v0 : v1 + 1]))
                            ps0 = _ms_to_env_idx(prev_start, n_env, env_hop_sec)
                            ps1 = max(ps0 + 1, _ms_to_env_idx(t_tail, n_env, env_hop_sec))
                            syl_pk = float(np.max(env_db[ps0 : ps1 + 1]))
                            if min_v > min(syl_pk, line_p75_db) - 8.0 and (next_eff_start - t_tail) < 180.0:
                                t_tail = q10(max(prev_start + 20.0, next_eff_start - 10.0))

                prev_it.ends_ms[-1] = t_tail

                if rp_items:
                    rp = rp_items[0]
                    rp.starts_ms = [t_tail]
                    rp.ends_ms = [q10(t_tail + cfg.punct_offset_ms)]
                    end_after_rp = rp.ends_ms[0]
                    # If NO space after right_punct, insert ▨ ONLY for genuine >=200ms forward pauses
                    if not has_space:
                        gap_after = next_eff_start - end_after_rp
                        if gap_after >= cfg.pause_threshold_ms:
                            rp.pause_after_ms = end_after_rp
                            rp.insert_placeholder_after = True
                            qa.inserted_pauses.append({
                                "line": pl.line_idx + 1,
                                "after": prev_it.surface + rp.surface,
                                "before": next_it.surface,
                                "tail_ts": format_ms(end_after_rp),
                                "next_ts": format_ms(next_eff_start),
                                "gap_ms": round(gap_after),
                                "reason": "right_punct_no_space",
                            })
                    else:
                        sp = next(b for b in between if b.kind == "space")
                        sp.starts_ms = [end_after_rp]
                        sp.ends_ms = [end_after_rp]
                else:
                    # Pure space between prev_it and next_it (NO ▨ per Q3!)
                    sp = next(b for b in between if b.kind == "space")
                    sp.starts_ms = [t_tail]
                    sp.ends_ms = [t_tail]

                close_t = rp_items[0].ends_ms[0] if rp_items else t_tail
                if close_t > next_eff_start + 20.0:
                    qa.inline_overlaps.append({
                        "line": pl.line_idx + 1,
                        "text": pl.raw_text,
                        "overlap_ms": round(close_t - next_eff_start),
                    })
            else:
                # NO space and NO right_punct between prev_it and next_it:
                # Never insert ▨ across an attached sokuon (e.g. {持|も}っ[1|...]て)
                has_sokuon = any(b.kind == "sokuon_attach" for b in between)
                # Explicit token end with >=200ms gap (e.g. tokens override on L23 ぐ[53:73]▨[53:94]に)
                if prev_it.explicit_end_ms is not None and not has_sokuon:
                    t_tail = q10(max(prev_start + 20.0, prev_it.explicit_end_ms))
                    gap_ms = next_eff_start - t_tail
                    if gap_ms >= cfg.pause_threshold_ms:
                        prev_it.ends_ms[-1] = t_tail
                        prev_it.pause_after_ms = t_tail
                        prev_it.insert_placeholder_after = True
                        qa.inserted_pauses.append({
                            "line": pl.line_idx + 1,
                            "after": prev_it.surface,
                            "before": next_it.surface,
                            "tail_ts": format_ms(t_tail),
                            "next_ts": format_ms(next_eff_start),
                            "gap_ms": round(gap_ms),
                            "reason": "explicit_end",
                        })
                    else:
                        prev_it.ends_ms[-1] = next_eff_start
                # Check Rule 1: >=200ms TRUE acoustic silence or unvoiced breath pause -> insert [10|t_tail]▨ !
                elif (not has_sokuon) and next_eff_start - prev_start >= cfg.pause_threshold_ms + cfg.tail_min_syl_dur_ms:
                    tail_env = env_paren_db if prev_it.in_parens else env_lead_db
                    t_tail = q10(detect_tail_knee_ms(
                        prev_start, prev_mms_end, next_eff_start - 20.0, tail_env, cfg,
                        in_parens=prev_it.in_parens, song_p90_db=song_p90, env_hnr=env_hnr, env_hop_sec=env_hop_sec,
                    ))
                    gap_ms = next_eff_start - t_tail
                    if gap_ms >= cfg.pause_threshold_ms:
                        v0 = _ms_to_env_idx(t_tail + 20.0, n_env, env_hop_sec)
                        v1 = _ms_to_env_idx(next_eff_start - 20.0, n_env, env_hop_sec)
                        s0 = _ms_to_env_idx(prev_start, n_env, env_hop_sec)
                        s1 = max(s0 + 1, _ms_to_env_idx(t_tail, n_env, env_hop_sec))
                        syl_body = float(np.percentile(tail_env[s0 : s1 + 1], 85))
                        gap_slice = tail_env[v0 : max(v0 + 1, v1 + 1)]
                        ref_db = min(syl_body, line_p75_db)
                        gap_p75 = float(np.percentile(gap_slice, 75))
                        quiet_thr = min(ref_db - cfg.pause_valley_drop_db, -25.0)
                        quiet_ms = float(np.sum(gap_slice < quiet_thr)) * env_hop_sec * 1000.0
                        valley_drop = ref_db - gap_p75
                        is_rms_pause = (valley_drop >= cfg.pause_valley_drop_db) and (quiet_ms >= cfg.pause_min_quiet_ms)
                        is_breath_pause = False
                        if (not is_rms_pause) and (not prev_it.in_parens) and (env_hnr is not None) and len(env_hnr) == n_env:
                            gap_hnr = env_hnr[v0 : max(v0 + 1, v1 + 1)]
                            breath_mask = (gap_slice < quiet_thr) | ((gap_hnr < cfg.tail_hnr_thr) & (gap_slice < ref_db - 4.0))
                            breath_quiet_ms = float(np.sum(breath_mask)) * env_hop_sec * 1000.0
                            if (
                                breath_quiet_ms >= cfg.pause_breath_min_quiet_ms
                                and float(np.percentile(gap_hnr, 85)) < 0.45
                                and valley_drop >= 4.0
                            ):
                                is_breath_pause = True
                                quiet_ms = breath_quiet_ms
                        if is_rms_pause or is_breath_pause:
                            prev_it.ends_ms[-1] = t_tail
                            prev_it.pause_after_ms = t_tail
                            prev_it.insert_placeholder_after = True
                            qa.inserted_pauses.append({
                                "line": pl.line_idx + 1,
                                "after": prev_it.surface,
                                "before": next_it.surface,
                                "tail_ts": format_ms(t_tail),
                                "next_ts": format_ms(next_eff_start),
                                "gap_ms": round(gap_ms),
                                "valley_drop_db": round(valley_drop, 1),
                                "quiet_ms": round(quiet_ms),
                                "reason": "breath_hnr" if is_breath_pause else "rms_silence",
                            })
                        else:
                            prev_it.ends_ms[-1] = next_eff_start
                            if (next_eff_start - prev_start) >= 520.0 and (next_eff_start - prev_mms_end) >= 220.0:
                                qa.candidate_pauses.append({
                                    "line": pl.line_idx + 1,
                                    "after": prev_it.surface,
                                    "before": next_it.surface,
                                    "prev_ts": format_ms(prev_start),
                                    "next_ts": format_ms(next_eff_start),
                                    "span_ms": round(next_eff_start - prev_start),
                                })
                    else:
                        prev_it.ends_ms[-1] = next_eff_start
                        if (next_eff_start - prev_start) >= 520.0 and (next_eff_start - prev_mms_end) >= 220.0:
                            qa.candidate_pauses.append({
                                "line": pl.line_idx + 1,
                                "after": prev_it.surface,
                                "before": next_it.surface,
                                "prev_ts": format_ms(prev_start),
                                "next_ts": format_ms(next_eff_start),
                                "span_ms": round(next_eff_start - prev_start),
                            })
                else:
                    prev_it.ends_ms[-1] = next_eff_start

        # 2b. Assign all left_punct timestamps (-50ms before the following spoken item!)
        for idx, it in enumerate(pl.items):
            if it.kind == "left_punct":
                nxt_sp = next((pl.items[j] for j in range(idx + 1, len(pl.items)) if pl.items[j].kind in ("kanji", "kana", "eng") and pl.items[j].starts_ms), None)
                if nxt_sp is not None:
                    t_lp = max(0.0, q10(nxt_sp.starts_ms[0] - cfg.punct_offset_ms))
                    it.starts_ms = [t_lp]
                    it.ends_ms = [nxt_sp.starts_ms[0]]

        # 2c. Line ending tail [10|mm:ss:xx] (+ trailing right_punct +50ms!)
        last_sp_idx = s_idxs[-1]
        last_it = pl.items[last_sp_idx]
        trailing_rps = [pl.items[j] for j in range(last_sp_idx + 1, len(pl.items)) if pl.items[j].kind == "right_punct"]

        nxt_line_start, nxt_in_parens = next_line_effective_info(nb_pos)
        cross_voice_switch = (nxt_in_parens is not None) and (last_it.in_parens != nxt_in_parens)
        reserve_end = cfg.punct_offset_ms if trailing_rps else 20.0
        if last_it.explicit_end_ms is not None:
            t_line_tail = q10(max(last_it.starts_ms[-1] + 20.0, last_it.explicit_end_ms))
        elif cross_voice_switch and nxt_line_start <= last_it.ends_ms[-1]:
            # True cross-voice overlap (lead <-> backing) -> keep tail cleanly bounded
            hi_cap = last_it.max_tail_ms if last_it.max_tail_ms is not None else (nxt_line_start + 300.0)
            t_line_tail = q10(max(last_it.starts_ms[-1] + 40.0, min(last_it.ends_ms[-1] + 80.0, hi_cap)))
        else:
            tail_env = env_paren_db if last_it.in_parens else env_lead_db
            if nxt_line_start > last_it.starts_ms[-1] + cfg.tail_min_syl_dur_ms + reserve_end:
                end_search_lim = min(dur_ms, nxt_line_start - reserve_end, last_it.starts_ms[-1] + 4500.0)
            elif not cross_voice_switch and nxt_line_start > last_it.starts_ms[-1] + 20.0:
                end_search_lim = min(dur_ms, max(last_it.starts_ms[-1] + 20.0, nxt_line_start - (cfg.punct_offset_ms if trailing_rps else 10.0)))
            elif not cross_voice_switch:
                # Same-voice compressed tail: NEVER let fallback scan past nxt_line_start into next line's vocal!
                end_search_lim = min(dur_ms, max(last_it.starts_ms[-1] + 20.0, nxt_line_start - 10.0))
            else:
                end_search_lim = min(dur_ms, max(last_it.starts_ms[-1] + 60.0, last_it.ends_ms[-1] + 150.0))
            if last_it.max_tail_ms is not None:
                end_search_lim = min(end_search_lim, last_it.max_tail_ms)
            t_line_tail = q10(detect_tail_knee_ms(
                last_it.starts_ms[-1],
                last_it.ends_ms[-1],
                end_search_lim,
                tail_env,
                cfg,
                in_parens=last_it.in_parens,
                song_p90_db=song_p90,
                env_hnr=env_hnr,
                env_hop_sec=env_hop_sec,
            ))
        last_it.ends_ms[-1] = t_line_tail

        # QA audit: detect deep silence valley AFTER initial vowel peak and BEFORE t_line_tail-40ms (inhale drag check)
        if not last_it.in_parens and (t_line_tail - last_it.starts_ms[-1]) >= 220.0:
            i_b0 = _ms_to_env_idx(last_it.starts_ms[-1], n_env, env_hop_sec)
            i_b1 = _ms_to_env_idx(min(t_line_tail, last_it.starts_ms[-1] + 220.0), n_env, env_hop_sec)
            if i_b1 > i_b0 + 4:
                i_pk_loc = i_b0 + int(np.argmax(env_lead_db[i_b0 : i_b1 + 1]))
                i_d0 = max(_ms_to_env_idx(last_it.starts_ms[-1] + 120.0, n_env, env_hop_sec), i_pk_loc + max(4, int(round(0.030 / env_hop_sec))))
                i_d1 = _ms_to_env_idx(t_line_tail - 40.0, n_env, env_hop_sec)
                dip_win = max(3, int(round(0.025 / env_hop_sec)))
                if i_d1 > i_d0 + dip_win:
                    b_p85 = float(np.percentile(env_lead_db[i_b0 : i_b1 + 1], 85))
                    dip_thr = min(-30.0, b_p85 - cfg.tail_deep_drop_db)
                    for dk in range(i_d0, i_d1 - dip_win + 1):
                        if float(np.max(env_lead_db[dk : dk + dip_win])) < dip_thr:
                            dip_ms = dk * env_hop_sec * 1000.0
                            qa.pre_end_dips.append({
                                "line": pl.line_idx + 1,
                                "token": last_it.surface,
                                "dip_ts": format_ms(dip_ms),
                                "end_ts": format_ms(t_line_tail),
                                "dip_db": round(float(np.min(env_lead_db[dk : dk + dip_win])), 1),
                                "lead_ms": round(t_line_tail - dip_ms),
                            })
                            break

        if trailing_rps:
            rp = trailing_rps[0]
            rp.starts_ms = [t_line_tail]
            rp.ends_ms = [q10(t_line_tail + cfg.punct_offset_ms)]
            line_final_ms = rp.ends_ms[0]
        else:
            line_final_ms = t_line_tail

        # 2d. Enforce strict monotonicity within every kanji block & non-negative durations
        for ii in s_idxs:
            it = pl.items[ii]
            for mi in range(len(it.starts_ms)):
                if mi > 0 and it.starts_ms[mi] < it.starts_ms[mi - 1] + 10.0:
                    it.starts_ms[mi] = it.starts_ms[mi - 1] + 10.0
                if it.ends_ms[mi] < it.starts_ms[mi] + 10.0:
                    it.ends_ms[mi] = it.starts_ms[mi] + 10.0

        # Check line-start overlap with previous line
        cur_first_ms = pl.items[0].starts_ms[0] if pl.items[0].starts_ms else pl.items[s_idxs[0]].starts_ms[0]
        if prev_line_final_ms > cur_first_ms + 20.0:
            qa.cross_line_overlaps.append({
                "line": pl.line_idx + 1,
                "overlap_ms": round(prev_line_final_ms - cur_first_ms),
                "prev": prev_line_text,
                "curr": pl.raw_text,
            })
        prev_line_final_ms = line_final_ms
        prev_line_text = pl.raw_text

        # Check duration anomalies inside this line
        for k, ii in enumerate(s_idxs):
            it = pl.items[ii]
            for mi, st in enumerate(it.starts_ms):
                if mi + 1 < len(it.starts_ms):
                    dur = it.starts_ms[mi + 1] - st
                elif k + 1 < len(s_idxs) and not it.insert_placeholder_after:
                    # Check if followed by space/right_punct
                    between = pl.items[ii + 1 : s_idxs[k + 1]]
                    if any(b.kind in ("space", "right_punct") for b in between):
                        dur = it.ends_ms[mi] - st
                    else:
                        dur = pl.items[s_idxs[k + 1]].starts_ms[0] - st
                else:
                    dur = it.ends_ms[mi] - st
                if dur < 30.0 or dur > 2500.0:
                    qa.anomalies.append({
                        "line": pl.line_idx + 1,
                        "token": it.surface if mi == 0 else f"{it.surface}[{mi}]",
                        "dur_ms": round(dur),
                        "ts": format_ms(st),
                    })

    # Step 3: Context-sensitive merge of single-syllable diphthongs / long vowels / hatsuon (F0-guarded!)
    if cfg.merge_fused_syllables:
        _merge_fused_syllables(lines, env_db, qa, cfg, vocals_path=vocals_path, fuse_overrides=fuse_overrides, env_hop_sec=env_hop_sec)

    return qa


def format_rl_lrc(lines: List[ParsedLine], append_jukujikun_plus: bool = True) -> str:
    """
    Render ParsedLines into exact RhythmicaLyrics clipboard .lrc format
    (multi-kanji group ruby ＋, kanji+っ passthrough, elongation passthrough).
    """
    out_lines: List[str] = []

    for pl in lines:
        if pl.is_blank:
            out_lines.append("")
            continue

        parts: List[str] = []
        last_close_ms: Optional[float] = None

        for idx, it in enumerate(pl.items):
            if it.kind == "left_punct":
                t_str = format_ms(it.starts_ms[0]) if it.starts_ms else "00:00:00"
                parts.append(f"[1|{t_str}]{it.surface}")
                last_close_ms = it.ends_ms[0] if it.ends_ms else None

            elif it.kind in ("elong_sym", "sokuon_attach"):
                # Elongation symbols (…, ―, —, ～, 〜) & kanji-attached っ emit directly without tag or +50ms
                parts.append(it.surface)

            elif it.kind == "right_punct":
                t_st = format_ms(it.starts_ms[0]) if it.starts_ms else "00:00:00"
                parts.append(f"[1|{t_st}]{it.surface}")
                last_close_ms = it.ends_ms[0] if it.ends_ms else (it.starts_ms[0] + 50.0 if it.starts_ms else 0.0)
                if it.insert_placeholder_after and it.pause_after_ms is not None:
                    parts.append(f"[10|{format_ms(it.pause_after_ms)}]▨")
                    last_close_ms = None

            elif it.kind == "space":
                # Emit [10|t_tail] directly before space (NO ▨ near spaces per Q3!)
                t_sp = it.starts_ms[0] if it.starts_ms else last_close_ms
                if t_sp is not None:
                    parts.append(f"[10|{format_ms(t_sp)}]{it.surface}")
                else:
                    parts.append(it.surface)
                last_close_ms = None

            elif it.kind == "kanji":
                cnt = min(9, max(1, len(it.morae)))
                # First mora gets [cnt|MM:SS:CC]m0, remaining get [MM:SS:CC]mi
                t0 = format_ms(it.starts_ms[0])
                ruby_body = f"[{cnt}|{t0}]{it.morae[0]}"
                for mi in range(1, len(it.morae)):
                    ti = format_ms(it.starts_ms[mi])
                    ruby_body += f"[{ti}]{it.morae[mi]}"
                # Multi-kanji group ruby (熟字训 like 何時/明日/台詞/一片/薔薇) appends full-width ＋ for RL
                if append_jukujikun_plus and len(it.surface) >= 2 and not ruby_body.endswith("＋"):
                    ruby_body += "＋"
                parts.append(f"{{{it.surface}|{ruby_body}}}")
                last_close_ms = it.ends_ms[-1]
                if it.insert_placeholder_after and it.pause_after_ms is not None:
                    parts.append(f"[10|{format_ms(it.pause_after_ms)}]▨")
                    last_close_ms = None

            elif it.kind in ("kana", "eng"):
                t0 = format_ms(it.starts_ms[0])
                parts.append(f"[1|{t0}]{it.surface}")
                last_close_ms = it.ends_ms[-1]
                if it.insert_placeholder_after and it.pause_after_ms is not None:
                    parts.append(f"[10|{format_ms(it.pause_after_ms)}]▨")
                    last_close_ms = None

            else:
                parts.append(it.surface)

        # Append line-ending [10|MM:SS:CC]
        if last_close_ms is not None:
            parts.append(f"[10|{format_ms(last_close_ms)}]")

        out_lines.append("".join(parts))

    return "\n".join(out_lines) + "\n"


def validate_rl_lrc(lrc_text: str, raw_lines: List[str], qa: QARecord) -> List[str]:
    """Validate generated RL clipboard .lrc for syntax integrity, brace balance, and text fidelity."""
    errors: List[str] = []
    lrc_lines = lrc_text.splitlines()
    if len(lrc_lines) != len(raw_lines):
        errors.append(f"Line count mismatch: lrc={len(lrc_lines)} vs raw={len(raw_lines)}")

    tag_re = re.compile(r"\[(?:(\d+)\|)?(\d{2}:\d{2}:\d{2})\]")
    ruby_re = re.compile(r"\{([^{}|]+)\|([^{}]+)\}")

    for idx, (ll, rl) in enumerate(zip(lrc_lines, raw_lines), 1):
        if not rl.strip():
            if ll.strip():
                errors.append(f"L{idx}: expected blank line")
            continue
        # 1. Must end with [10|MM:SS:CC]
        if not re.search(r"\[10\|\d{2}:\d{2}:\d{2}\]$", ll):
            errors.append(f"L{idx}: missing trailing [10|MM:SS:CC]")
        # 2. Balanced braces
        if ll.count("{") != ll.count("}"):
            errors.append(f"L{idx}: unbalanced braces")
        # 3. Check every ruby block's count N matches number of timestamps inside
        for m in ruby_re.finditer(ll):
            body = m.group(2)
            tags = list(tag_re.finditer(body))
            if not tags or tags[0].group(1) is None:
                errors.append(f"L{idx}: malformed ruby header in {m.group(0)}")
            else:
                n_decl = int(tags[0].group(1))
                n_act = min(9, len(tags))
                if n_decl != n_act:
                    errors.append(f"L{idx}: ruby count mismatch decl={n_decl} act={n_act} in {m.group(0)}")
        # 4. Strip tags, rubies, and ▨ -> must reconstruct raw_line character-for-character!
        stripped = ruby_re.sub(r"\1", ll)
        stripped = tag_re.sub("", stripped)
        stripped = stripped.replace("▨", "")
        if stripped != rl:
            errors.append(f"L{idx}: surface mismatch! got={stripped!r} vs raw={rl!r}")
        # 5. Ensure no ▨ immediately adjacent to space
        if "▨ " in ll or " ▨" in ll or "▨　" in ll or "　▨" in ll:
            errors.append(f"L{idx}: placeholder ▨ found adjacent to space!")

    qa.validation_errors = errors
    return errors


def format_furigana_txt(lines: List[ParsedLine]) -> str:
    """Export clean `{漢字|かな}` text (reflecting any acoustic disambiguation updates)."""
    out = []
    for pl in lines:
        if pl.is_blank:
            out.append("")
            continue
        s = []
        for it in pl.items:
            if it.kind == "kanji":
                s.append(f"{{{it.surface}|{''.join(it.morae)}}}")
            else:
                s.append(it.surface)
        out.append("".join(s))
    return "\n".join(out) + "\n"


def render_qa_report(
    song_name: str,
    align_rep: AlignmentReport,
    qa: QARecord,
    total_lines: int,
    lrc_path: Path,
) -> str:
    md = [
        f"# QA Report — {song_name}",
        "",
        f"- Output LRC: `{lrc_path}`",
        f"- Non-blank lines: `{total_lines}`",
        f"- Syntax & surface fidelity validation: **{'PASS (0 errors)' if not qa.validation_errors else f'FAIL ({len(qa.validation_errors)} errors)'}**",
        f"- Drift-repaired lyric blocks: `{len(align_rep.repaired_blocks)}`",
        f"- Gemini-audited timing overrides: `{len(align_rep.overrides_applied)}`",
        f"- Acoustic reading disambiguations: `{len(align_rep.disambiguation_log)}`",
        f"- Overlap-aware sub-phrase adjustments: `{len(align_rep.overlap_adjustments)}`",
        f"- Inserted mid-line `▨` pauses (>=200ms): `{len(qa.inserted_pauses)}`",
        f"- Auto-merged single-syllable pairs (長音/撥音): `{len(qa.merged_syllables)}`",
        f"- Low-confidence lines to review in RL: `{len(align_rep.low_conf_lines)}`",
        "",
    ]

    if qa.validation_errors:
        md.append("## Validation Errors")
        for e in qa.validation_errors:
            md.append(f"- {e}")
        md.append("")

    if align_rep.disambiguation_log:
        md.append("## 1. Acoustic Reading Disambiguation (声学多读音甄别)")
        md.append("| Word | Count | Chosen | CTC Candidate Scores |")
        md.append("| :--- | :---: | :--- | :--- |")
        for d in align_rep.disambiguation_log:
            sc_s = ", ".join(f"`{k}`: {v}" for k, v in d["scores"].items())
            md.append(f"| `{d['key']}` | {d['occurrences']} | `{d['chosen']}` | {sc_s} |")
        md.append("")

    if align_rep.repaired_blocks:
        md.append("## 1b. Drift-Repaired Blocks (自动漂移修复区间)")
        md.append("| Lines | Window | Max Gap | Min ms/mora | Mean Conf |")
        md.append("| :---: | :---: | :---: | :---: | :---: |")
        for r in align_rep.repaired_blocks:
            md.append(
                f"| {r['lines']} ({r['count']}行) | `{r['window']}` | "
                f"{r['max_gap_before']}s → {r['max_gap_after']}s | "
                f"{r['min_mpm_before']:.0f} → {r['min_mpm_after']:.0f} | "
                f"{r['score_before']} → {r['score_after']} |"
            )
        md.append("")

    if align_rep.overrides_applied:
        md.append("## 1c. Gemini-Audited Timing Overrides (多模态重叠精修)")
        md.append("| Line | Sub-phrase | Mode | Channel | Window | Score | Text |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for o in align_rep.overrides_applied:
            md.append(
                f"| L{o['line']} | {'括号和声' if o['in_parens'] else '主唱'}#{o['subphrase']} | "
                f"`{o['mode']}` | `{o['channel']}` | `{o['window']}` | {o['score']} | {o['text']} |"
            )
        md.append("")

    if align_rep.low_conf_lines:
        md.append("## 2. Low-Confidence Lines (建议在 RL 中优先复听)")
        md.append("| Line | Mean Conf | Min Conf | Lyrics |")
        md.append("| :---: | :---: | :---: | :--- |")
        for r in align_rep.low_conf_lines:
            md.append(f"| L{r['line']} | {r['mean_conf']} | {r['min_conf']} | {r['text']} |")
        md.append("")

    if align_rep.overlap_adjustments:
        md.append("## 3. Overlap-Aware Local Refinements (重叠呼应句局部修正)")
        md.append("| Line | Sub-phrase | Shift | Score (Before → After) | Text |")
        md.append("| :---: | :---: | :---: | :---: | :--- |")
        for o in align_rep.overlap_adjustments:
            md.append(
                f"| L{o['line']} | {'括号和声' if o['in_parens'] else '主唱'}#{o['subphrase']} | "
                f"{o['shift_ms']:+.0f}ms | {o['score_before']} → {o['score_after']} | {o['text']} |"
            )
        md.append("")

    if qa.inserted_pauses:
        md.append("## 4. Inserted Mid-Line `▨` Pauses (>=200ms)")
        md.append("| Line | Position | Tail → Next | Gap |")
        md.append("| :---: | :--- | :---: | :---: |")
        for p in qa.inserted_pauses:
            md.append(f"| L{p['line']} | `{p['after']}` → `{p['before']}` | `{p['tail_ts']}` → `{p['next_ts']}` | {p['gap_ms']}ms |")
        md.append("")

    if qa.candidate_pauses:
        md.append("## 4a. Candidate Mid-Line Pauses to Audit (疑似句中停顿/被伴奏底噪掩盖)")
        md.append("| Line | Position | Prev → Next | Span |")
        md.append("| :---: | :--- | :---: | :---: |")
        for c in qa.candidate_pauses:
            md.append(f"| L{c['line']} | `{c['after']}` → `{c['before']}` | `{c['prev_ts']}` → `{c['next_ts']}` | {c['span_ms']}ms |")
        md.append("")

    if qa.merged_syllables:
        md.append("## 4b. Auto-Merged Single-Syllable Pairs (長音/二合元音/撥音合并)")
        md.append("| Line | Scope | Merged | d1 + d2 | ΔF0 (st) | Time |")
        md.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
        for m in qa.merged_syllables:
            f0_s = f"{m['f0_st']:+.2f}" if m.get("f0_st") is not None else (m.get("note") or "-")
            md.append(f"| L{m['line']} | `{m['scope']}` | `{m['merged']}` | {m['d1_ms']}ms + {m['d2_ms']}ms | {f0_s} | `{m['ts']}` |")
        md.append("")

    if qa.pitch_blocked_merges:
        md.append("## 4c. Kept Split by Pitch/Energy Guard (音高/重音变化保持双音节)")
        md.append("| Line | Scope | Pair | d1 + d2 | ΔF0 (st) | Reason | Time |")
        md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
        for b in qa.pitch_blocked_merges:
            f0_s = f"{b['f0_st']:+.2f}" if b.get("f0_st") is not None else "-"
            md.append(
                f"| L{b['line']} | `{b['scope']}` | `{b['pair']}` | {b['d1_ms']}ms + {b['d2_ms']}ms | "
                f"{f0_s} | `{b.get('reason', '-')}` | `{b['ts']}` |"
            )
        md.append("")

    if qa.near_miss_fusions:
        md.append("## 4d. Near-Miss Unmerged Pairs to Audit (临界未合并長音/二合元音)")
        md.append("| Line | Scope | Pair | d1 + d2 | Ratio | ΔF0 (st) | Time |")
        md.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
        for n_m in qa.near_miss_fusions:
            f0_s = f"{n_m['f0_st']:+.2f}" if n_m.get("f0_st") is not None else "-"
            md.append(
                f"| L{n_m['line']} | `{n_m['scope']}` | `{n_m['pair']}` | {n_m['d1_ms']}ms + {n_m['d2_ms']}ms | "
                f"{n_m['ratio']:.2f} | {f0_s} | `{n_m['ts']}` |"
            )
        md.append("")

    if qa.cross_line_overlaps or qa.inline_overlaps:
        md.append("## 5. Detected Vocal Overlaps (主/和声时间重叠)")
        for ov in qa.cross_line_overlaps:
            md.append(f"- **L{ov['line']}** 跨行重叠 `{ov['overlap_ms']}ms`: `{ov['prev']}` ⟷ `{ov['curr']}`")
        for ov in qa.inline_overlaps:
            md.append(f"- **L{ov['line']}** 句内重叠 `{ov['overlap_ms']}ms`: `{ov['text']}`")
        md.append("")

    if qa.anomalies:
        md.append("## 6. Duration Anomalies (<30ms or >2500ms)")
        for a in qa.anomalies[:25]:
            md.append(f"- **L{a['line']}** `{a['token']}` @ `{a['ts']}`: `{a['dur_ms']}ms`")
        md.append("")

    if qa.pre_end_dips:
        md.append("## 6b. Pre-End Deep Silence Dips (疑似行尾拖进句前吸气)")
        md.append("| Line | Token | Dip Time | Dip dB | Line End | Lead |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
        for d_p in qa.pre_end_dips:
            md.append(
                f"| L{d_p['line']} | `{d_p['token']}` | `{d_p['dip_ts']}` | {d_p['dip_db']}dB | "
                f"`{d_p['end_ts']}` | +{d_p['lead_ms']}ms |"
            )
        md.append("")

    return "\n".join(md) + "\n"
