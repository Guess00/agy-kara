#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Drift-Proof, Overlap-Aware Vocal Forced Alignment Engine (agykara)

Key upgrades:
1. Disk caching of extracted MMS_FA emissions & envelopes (`features.pt`) -> 1-2s re-runs.
2. Dual silence + stereo-choir-pad detection:
   Detects BOTH pure silences AND wide-stereo instrumental/choir pads (where M-S < 2.5dB
   and M < p90 - 5.5dB for >= 1.5s, typical of symphonic rock / live interludes),
   applying blank-logit boost inside those breaks so Viterbi never aligns lyrics onto pads!
3. Automatic Drift & Compression Repair (Stage 1B):
   Detects any line with stretched intra-line gaps (>1.8s), crushed mora rate (<65ms/mora),
   or very low CTC score (<0.07), groups contiguous bad lines between clean anchors,
   and re-aligns them with duration-regularized local window search so repeated lyrics
   (e.g. four consecutive `One's Intention` lines) can never jump across bars!
4. Acoustic CTC disambiguation for genuine multi-reading kanji (run AFTER drift repair,
   requiring clear margin >= 0.03 and min score >= 0.10).
5. Sub-phrase bounded overlap refinement + empirical ppwow onset calibration (-50ms/-60ms)
   + hatsuon (ん) posterior rising-edge refinement.
"""

from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio

from ruby_engine import (
    ParsedLine,
    RubyItem,
    kana_to_mms_romaji,
    split_mora,
)

FRAME_HOP_SEC = 320.0 / 16000.0  # 0.020s (50 fps)
ENV_HOP_SEC = 0.005              # 0.005s (200 fps, 5ms resolution)
ENV_WIN_SEC = 0.025              # 25ms RMS window


@dataclass
class VocalFeatures:
    sr: int
    duration_sec: float
    env_times: np.ndarray            # 5ms grid
    env_mono_db: np.ndarray          # dB RMS of mono (L+R)/2
    env_side_db: np.ndarray          # dB RMS of side (L-R)/2
    p90_active_db: float
    em_mono: torch.Tensor            # [T, V] log-probs (50 fps)
    em_side: Optional[torch.Tensor]  # optional
    non_vocal_frames: np.ndarray     # bool [T] (pure silence OR wide-stereo choir/inst pad)
    has_strong_side: bool
    env_hnr: Optional[np.ndarray] = None  # harmonicity [0..1] on env_times grid (rejects breath/gasps)


@dataclass
class AlignmentReport:
    disambiguation_log: List[Dict] = field(default_factory=list)
    repaired_blocks: List[Dict] = field(default_factory=list)
    overlap_adjustments: List[Dict] = field(default_factory=list)
    low_conf_lines: List[Dict] = field(default_factory=list)
    overrides_applied: List[Dict] = field(default_factory=list)


def compute_rms_db(wave: np.ndarray, sr: int, win_sec: float = ENV_WIN_SEC, hop_sec: float = ENV_HOP_SEC) -> Tuple[np.ndarray, np.ndarray]:
    win = max(1, int(round(sr * win_sec)))
    hop = max(1, int(round(sr * hop_sec)))
    rms = librosa.feature.rms(y=wave, frame_length=win, hop_length=hop, center=True)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    db = 20.0 * np.log10(rms + 1e-9)
    return times, db


def get_env_hop_sec(vf: VocalFeatures) -> float:
    """Exact sample-derived envelope frame hop in seconds (avoids +0.23% cumulative drift at 44.1kHz)."""
    if vf.env_times is not None and len(vf.env_times) >= 2:
        dt = float(vf.env_times[1] - vf.env_times[0])
        if dt > 0.0:
            return dt
    return ENV_HOP_SEC


def compute_hnr_envelope(mono_16k: np.ndarray, env_times: np.ndarray) -> np.ndarray:
    """
    Fast vectorized FFT-autocorrelation harmonicity (HNR proxy in [0, 1]) aligned to `env_times`.
    Voiced vowels score ~0.60..0.92; unvoiced breaths/gasps/fricatives score ~0.15..0.38.
    Uses 25ms frames (400 samples @ 16kHz) and pitch lags 13..200 (80..1230 Hz).
    """
    n_f = len(env_times)
    if n_f == 0 or len(mono_16k) < 400:
        return np.zeros(n_f, dtype=np.float32)
    win = 400
    pad = win // 2
    yp = np.pad(mono_16k.astype(np.float32, copy=False), (pad, pad))
    starts = np.clip(np.round(env_times * 16000.0).astype(int), 0, max(0, len(yp) - win))
    idx = starts[:, None] + np.arange(win)[None, :]
    frames = yp[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    hnr = np.zeros(n_f, dtype=np.float32)
    for i in range(0, n_f, 4096):
        fr = frames[i : i + 4096]
        spec = np.fft.rfft(fr, n=1024, axis=1)
        ac = np.fft.irfft(spec * np.conj(spec), n=1024, axis=1)
        e0 = ac[:, 0]
        valid = e0 > 1e-6
        pk = np.max(ac[:, 13:201], axis=1)
        out = np.zeros(len(fr), dtype=np.float32)
        out[valid] = pk[valid] / (e0[valid] + 1e-12)
        hnr[i : i + 4096] = np.clip(out, 0.0, 1.0)
    return hnr


def _extract_chunked_emissions(
    model: torch.nn.Module,
    wave_16k: np.ndarray,
    chunk_sec: float = 30.0,
    overlap_sec: float = 4.0,
) -> torch.Tensor:
    sr = 16000
    total_samples = len(wave_16k)
    chunk_samples = int(chunk_sec * sr)
    overlap_samples = int(overlap_sec * sr)
    step_samples = chunk_samples - 2 * overlap_samples

    if total_samples <= chunk_samples + overlap_samples:
        with torch.inference_mode():
            wf = torch.from_numpy(wave_16k).unsqueeze(0).float()
            em, _ = model(wf)
            return torch.log_softmax(em[0], dim=-1).cpu()

    pieces = []
    pos = 0
    while pos < total_samples:
        win_start = max(0, pos - overlap_samples)
        win_end = min(total_samples, pos + step_samples + overlap_samples)
        seg = wave_16k[win_start:win_end]
        with torch.inference_mode():
            wf = torch.from_numpy(seg).unsqueeze(0).float()
            em, _ = model(wf)
            em = torch.log_softmax(em[0], dim=-1).cpu()

        trim_l = int(round((pos - win_start) / 320.0))
        keep_end_samples = min(total_samples, pos + step_samples)
        keep_frames = int(round((keep_end_samples - pos) / 320.0))
        trim_r = min(em.shape[0], trim_l + keep_frames)
        if pos + step_samples >= total_samples:
            trim_r = em.shape[0]
        pieces.append(em[trim_l:trim_r])
        pos += step_samples

    return torch.cat(pieces, dim=0)


def _detect_non_vocal_frames(
    T: int,
    env_mono_db: np.ndarray,
    env_side_db: np.ndarray,
    p90_active_db: float,
    has_stereo: bool,
    env_hop_sec: float = ENV_HOP_SEC,
) -> np.ndarray:
    """
    Identify contiguous >=1.5s non-lead-vocal breaks (eroded by 0.25s each side):
    1. Pure silence: mono_db < min(p90 - 28dB, -42dB)
    2. Wide-stereo choir/synth pad (no center lead vocal):
       smoothed (250ms) mono_db - side_db < 2.5dB AND mono_db < p90 - 5.0dB
    """
    frame_times = np.arange(T) * FRAME_HOP_SEC
    env_idx = np.clip(np.round(frame_times / env_hop_sec).astype(int), 0, len(env_mono_db) - 1)
    m_db = env_mono_db[env_idx]
    s_db = env_side_db[env_idx]

    # Smooth over 260ms (13 frames at 50fps) for stable pad detection
    k = 13
    kernel = np.ones(k) / k
    m_sm = np.convolve(m_db, kernel, mode="same")
    s_sm = np.convolve(s_db, kernel, mode="same")

    sil_thr = min(p90_active_db - 26.0, -40.0)
    is_sil = m_sm < sil_thr

    if has_stereo:
        # Center lead vocals consistently have M - S >= +6..+14dB,
        # whereas symphonic choir pads / stereo reverb bleed have M - S <= +2.5dB and lower M!
        is_pad = ((m_sm - s_sm) < 2.5) & (m_sm < p90_active_db - 4.5)
    else:
        is_pad = np.zeros(T, dtype=bool)

    raw_non_voc = is_sil | is_pad

    # Bridge tiny <0.35s spikes inside a non-vocal break (e.g. single drum transient)
    bridge = int(round(0.35 / FRAME_HOP_SEC))
    bridged = raw_non_voc.copy()
    i = 0
    while i < T:
        if not bridged[i]:
            j = i
            while j < T and not bridged[j]:
                j += 1
            if i > 0 and j < T and (j - i) < bridge:
                bridged[i:j] = True
            i = j
        else:
            i += 1

    # Keep only stretches >= 1.5s, eroded by 0.25s safety margin on each edge
    non_voc = np.zeros(T, dtype=bool)
    min_run = int(round(1.5 / FRAME_HOP_SEC))
    margin = int(round(0.25 / FRAME_HOP_SEC))
    i = 0
    while i < T:
        if bridged[i]:
            j = i
            while j < T and bridged[j]:
                j += 1
            if (j - i) >= min_run:
                a = i + margin
                b = j - margin
                if b > a:
                    non_voc[a:b] = True
            i = j
        else:
            i += 1
    return non_voc


def extract_vocal_features(
    vocals_path: Path,
    cache_path: Optional[Path] = None,
    compute_side: bool = False,
) -> VocalFeatures:
    """Load/cache extracted vocals MMS_FA emissions and 5ms RMS envelopes."""
    if cache_path and cache_path.exists():
        t0 = time.time()
        ckpt = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        if ckpt.get("vocals_mtime") == vocals_path.stat().st_mtime and ckpt.get("vocals_size") == vocals_path.stat().st_size:
            em_mono = ckpt["em_mono"]
            env_times = ckpt["env_times"]
            env_mono_db = ckpt["env_mono_db"]
            env_side_db = ckpt["env_side_db"]
            env_hnr = ckpt.get("env_hnr")
            p90 = float(ckpt["p90_active_db"])
            has_stereo = bool(ckpt.get("has_stereo", True))
            env_hop = float(env_times[1] - env_times[0]) if len(env_times) >= 2 else ENV_HOP_SEC
            if env_hnr is None or len(env_hnr) != len(env_times):
                data_c, sr_c = sf.read(str(vocals_path), dtype="float32", always_2d=True)
                mono_c = 0.5 * (data_c[:, 0] + data_c[:, 1]) if data_c.shape[1] >= 2 else data_c[:, 0]
                mono_16k_c = librosa.resample(mono_c, orig_sr=sr_c, target_sr=16000).astype(np.float32)
                env_hnr = compute_hnr_envelope(mono_16k_c, env_times)
                ckpt["env_hnr"] = env_hnr
                try:
                    torch.save(ckpt, str(cache_path))
                except Exception:
                    pass
            non_voc = _detect_non_vocal_frames(
                em_mono.shape[0], env_mono_db, env_side_db, p90, has_stereo, env_hop_sec=env_hop
            )
            print(
                f"[align_engine] Loaded cached features in {time.time()-t0:.2f}s | dur={ckpt['duration_sec']:.1f}s | "
                f"frames={em_mono.shape[0]} | non_vocal_sec={non_voc.sum()*FRAME_HOP_SEC:.1f}s",
                flush=True,
            )
            return VocalFeatures(
                sr=int(ckpt["sr"]),
                duration_sec=float(ckpt["duration_sec"]),
                env_times=env_times,
                env_mono_db=env_mono_db,
                env_side_db=env_side_db,
                p90_active_db=p90,
                em_mono=em_mono,
                em_side=ckpt.get("em_side"),
                non_vocal_frames=non_voc,
                has_strong_side=bool(ckpt.get("has_strong_side", False)),
                env_hnr=env_hnr,
            )

    t0 = time.time()
    data, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
    has_stereo = data.shape[1] >= 2
    if not has_stereo:
        mono = data[:, 0]
        side = np.zeros_like(mono)
    else:
        mono = 0.5 * (data[:, 0] + data[:, 1])
        side = 0.5 * (data[:, 0] - data[:, 1])

    duration_sec = len(mono) / float(sr)
    env_times, env_mono_db = compute_rms_db(mono, sr)
    _, env_side_db = compute_rms_db(side, sr)

    active_mask = env_mono_db > -45.0
    p90_active_db = float(np.percentile(env_mono_db[active_mask], 90)) if np.any(active_mask) else -15.0
    side_active = env_side_db[active_mask] if np.any(active_mask) else env_side_db
    side_p90 = float(np.percentile(side_active, 90)) if len(side_active) else -90.0
    has_strong_side = has_stereo and (side_p90 > p90_active_db - 14.0) and (side_p90 > -38.0)

    mono_16k = librosa.resample(mono, orig_sr=sr, target_sr=16000).astype(np.float32)
    env_hnr = compute_hnr_envelope(mono_16k, env_times)

    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model()
    model.eval()
    em_mono = _extract_chunked_emissions(model, mono_16k)

    em_side = None
    if compute_side and has_strong_side:
        side_16k = librosa.resample(side, orig_sr=sr, target_sr=16000).astype(np.float32)
        em_side = _extract_chunked_emissions(model, side_16k)
    del model

    env_hop = float(env_times[1] - env_times[0]) if len(env_times) >= 2 else ENV_HOP_SEC
    non_voc = _detect_non_vocal_frames(
        em_mono.shape[0], env_mono_db, env_side_db, p90_active_db, has_stereo, env_hop_sec=env_hop
    )

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "vocals_mtime": vocals_path.stat().st_mtime,
                "vocals_size": vocals_path.stat().st_size,
                "sr": sr,
                "duration_sec": duration_sec,
                "env_times": env_times,
                "env_mono_db": env_mono_db,
                "env_side_db": env_side_db,
                "env_hnr": env_hnr,
                "p90_active_db": p90_active_db,
                "em_mono": em_mono,
                "em_side": em_side,
                "has_stereo": has_stereo,
                "has_strong_side": has_strong_side,
            },
            str(cache_path),
        )

    # Report detected non-vocal breaks for diagnostics
    breaks = []
    i = 0
    T = len(non_voc)
    while i < T:
        if non_voc[i]:
            j = i
            while j < T and non_voc[j]:
                j += 1
            breaks.append(f"{i*FRAME_HOP_SEC:.1f}-{j*FRAME_HOP_SEC:.1f}s")
            i = j
        else:
            i += 1

    print(
        f"[align_engine] Extracted features in {time.time()-t0:.1f}s | dur={duration_sec:.1f}s | "
        f"frames={T} | p90_active={p90_active_db:.1f}dB | non_vocal_breaks({len(breaks)}): {breaks}",
        flush=True,
    )

    return VocalFeatures(
        sr=sr,
        duration_sec=duration_sec,
        env_times=env_times,
        env_mono_db=env_mono_db,
        env_side_db=env_side_db,
        p90_active_db=p90_active_db,
        em_mono=em_mono,
        em_side=em_side,
        non_vocal_frames=non_voc,
        has_strong_side=has_strong_side,
        env_hnr=env_hnr,
    )


def _clean_mms_token(tok: str) -> str:
    s = re.sub(r"[^a-z]", "", tok.lower())
    return s if s else "a"


def _run_local_align(
    em: torch.Tensor,
    tokenizer,
    aligner,
    romaji_tokens: List[str],
    frame_start: int,
    frame_end: int,
) -> Optional[Tuple[List[Tuple[float, float, float]], float]]:
    T = em.shape[0]
    f0 = max(0, min(T - 2, frame_start))
    f1 = max(f0 + 2, min(T, frame_end))
    clean_toks = [_clean_mms_token(t) for t in romaji_tokens]
    if not clean_toks:
        return [], 0.0
    tok_ids = tokenizer(clean_toks)
    min_frames = sum(len(x) for x in tok_ids) + 2
    if (f1 - f0) < min_frames:
        return None
    try:
        spans = aligner(em[f0:f1], tok_ids)
    except Exception:
        return None

    out = []
    scores = []
    for sp in spans:
        if not sp:
            return None
        st = (f0 + sp[0].start) * FRAME_HOP_SEC
        en = (f0 + sp[-1].end) * FRAME_HOP_SEC
        sc = float(np.mean([s.score for s in sp]))
        out.append((st, en, sc))
        scores.append(sc)
    return out, (float(np.mean(scores)) if scores else 0.0)


def _flatten_line_tokens(pl: ParsedLine, use_alt_eng: bool = False) -> Tuple[List[str], List[Tuple[int, int]]]:
    roms = []
    refs = []
    for ii, it in enumerate(pl.items):
        if it.kind in ("kanji", "kana"):
            for mi, r in enumerate(it.romaji):
                roms.append(_clean_mms_token(r))
                refs.append((ii, mi))
        elif it.kind == "eng":
            r_list = it.alt_romaji if (use_alt_eng and it.alt_romaji) else it.romaji
            for mi, r in enumerate(r_list):
                roms.append(_clean_mms_token(r))
                refs.append((ii, mi))
    return roms, refs


def _build_guided_emission(vf: VocalFeatures) -> torch.Tensor:
    """Strongly boost blank logit inside detected silences & wide-stereo choir pads."""
    em = vf.em_mono.clone()
    if np.any(vf.non_vocal_frames):
        mask = torch.from_numpy(vf.non_vocal_frames)
        em[mask, 0] += 10.0
        em[mask] = torch.log_softmax(em[mask], dim=-1)
    return em


def _line_quality_metrics(line_spans: List[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    """Return (max_internal_gap_sec, ms_per_mora, mean_score) for one aligned line."""
    if not line_spans:
        return 0.0, 200.0, 1.0
    st = line_spans[0][0]
    en = line_spans[-1][1]
    max_gap = 0.0
    for i in range(len(line_spans) - 1):
        g = line_spans[i + 1][0] - line_spans[i][0]
        if g > max_gap:
            max_gap = g
    ms_per_mora = ((en - st) * 1000.0) / max(1, len(line_spans))
    mean_sc = float(np.mean([x[2] for x in line_spans]))
    return max_gap, ms_per_mora, mean_sc


def _find_vocal_islands(non_vocal_frames: np.ndarray, min_island_sec: float = 0.8) -> List[Tuple[float, float]]:
    """Return list of contiguous active vocal islands [(start_sec, end_sec), ...] separated by non_vocal_frames."""
    T = len(non_vocal_frames)
    islands: List[Tuple[float, float]] = []
    i = 0
    while i < T:
        if not non_vocal_frames[i]:
            j = i
            while j < T and not non_vocal_frames[j]:
                j += 1
            s0, s1 = i * FRAME_HOP_SEC, j * FRAME_HOP_SEC
            if (s1 - s0) >= min_island_sec:
                islands.append((s0, s1))
            i = j
        else:
            i += 1
    return islands


def _snap_break_straddling_lines(
    non_blank_lidxs: List[int],
    line_map: Dict[int, ParsedLine],
    per_line_spans: Dict[int, List[Tuple[float, float, float]]],
    em_guided: torch.Tensor,
    vf: VocalFeatures,
    tokenizer,
    aligner,
    report: AlignmentReport,
) -> None:
    """
    Fix two common Stage 1A artifacts at instrumental/choir-pad breaks:
    1. A single line straddling a non-vocal break (e.g. first 2 chars before a 10s interlude,
       remaining chars after it) -> pull the entire line cleanly to the majority side of the break!
    2. A short trailing line (e.g. "WE ARE") shoved across a break onto the start of the next verse
       -> test pulling it back before the break if it frees the overlap and improves fit!
    """
    T = em_guided.shape[0]
    nv = vf.non_vocal_frames
    # List major non-vocal break intervals (>= 2.0s)
    breaks: List[Tuple[float, float]] = []
    i = 0
    while i < T:
        if nv[i]:
            j = i
            while j < T and nv[j]:
                j += 1
            if (j - i) * FRAME_HOP_SEC >= 2.0:
                breaks.append((i * FRAME_HOP_SEC, j * FRAME_HOP_SEC))
            i = j
        else:
            i += 1
    if not breaks:
        return

    for pos, lidx in enumerate(non_blank_lidxs):
        sp = per_line_spans[lidx]
        if not sp:
            continue
        l_start, l_end = sp[0][0], sp[-1][1]
        for b0, b1 in breaks:
            # Case 1: line straddles break [b0, b1]
            if l_start < b0 and l_end > b1:
                n_left = sum(1 for x in sp if x[0] < b0)
                n_right = sum(1 for x in sp if x[0] >= b1)
                roms, _ = _flatten_line_tokens(line_map[lidx])
                if n_right >= n_left:
                    # Pull entire line to right side of break using unmasked em_mono
                    # (em_guided's break mask can clip the first syllable of post-interlude lines)
                    next_lim = per_line_spans[non_blank_lidxs[pos + 1]][0][0] + 0.15 if pos + 1 < len(non_blank_lidxs) else vf.duration_sec
                    ws = max(b1 - 0.90, b0 + 0.5, 0.0)
                    we = min(vf.duration_sec, max(next_lim, ws + max(2.5, len(roms) * 0.25)))
                else:
                    # Pull entire line to left side of break
                    prev_lim = per_line_spans[non_blank_lidxs[pos - 1]][-1][1] - 0.15 if pos > 0 else 0.0
                    we = min(vf.duration_sec, b0 + 0.85)
                    ws = max(0.0, min(prev_lim, we - max(2.5, len(roms) * 0.25)))
                res = _run_local_align(vf.em_mono, tokenizer, aligner, roms, int(ws / FRAME_HOP_SEC), int(we / FRAME_HOP_SEC))
                if res is not None:
                    old_gap = _line_quality_metrics(sp)[0]
                    new_gap = _line_quality_metrics(res[0])[0]
                    per_line_spans[lidx] = res[0]
                    report.repaired_blocks.append({
                        "lines": f"L{lidx+1} (跨间奏拉回)",
                        "count": 1,
                        "window": f"{ws:.1f}s..{we:.1f}s",
                        "max_gap_before": round(old_gap, 2),
                        "max_gap_after": round(new_gap, 2),
                        "min_mpm_before": round(_line_quality_metrics(sp)[1], 0),
                        "min_mpm_after": round(_line_quality_metrics(res[0])[1], 0),
                        "score_before": round(_line_quality_metrics(sp)[2], 3),
                        "score_after": round(res[1], 3),
                    })
                    print(f"  [snap] L{lidx+1} straddled break {b0:.1f}-{b1:.1f}s -> snapped to {res[0][0][0]:.2f}..{res[0][-1][1]:.2f}s (gap {old_gap:.2f}->{new_gap:.2f}s)", flush=True)
                break

    # Case 2: Short line (<=4 tokens) squeezed right after a break colliding with the next line,
    # while previous line ended right before the break with unused vocal energy before the break!
    for pos in range(1, len(non_blank_lidxs) - 1):
        l_prev = non_blank_lidxs[pos - 1]
        l_cur = non_blank_lidxs[pos]
        l_nxt = non_blank_lidxs[pos + 1]
        sp_p = per_line_spans[l_prev]
        sp_c = per_line_spans[l_cur]
        sp_n = per_line_spans[l_nxt]
        if len(sp_c) > 4:
            continue
        # Check if a break sits between l_prev end and l_cur start, AND l_cur collides with l_nxt (gap < 0.25s)
        for b0, b1 in breaks:
            if sp_p[-1][1] <= b0 + 0.5 and sp_c[0][0] >= b1 - 0.5 and (sp_n[0][0] - sp_c[-1][1]) < 0.25:
                # Re-align (l_prev + l_cur) together strictly BEFORE b0 + 0.25s,
                # without invading the line before l_prev (if any)!
                roms_p, _ = _flatten_line_tokens(line_map[l_prev])
                roms_c, _ = _flatten_line_tokens(line_map[l_cur])
                prev2_end = per_line_spans[non_blank_lidxs[pos - 2]][-1][1] if pos >= 2 else 0.0
                ws = max(prev2_end, sp_p[0][0] - 0.15)
                we = min(vf.duration_sec, b0 + 0.25)
                # Ensure l_cur stays near the end of [ws, we] rather than letting l_prev collapse early
                if we - ws > 3.0 and len(roms_c) <= 4:
                    # Align l_cur in the last 3.2s before break, and l_prev in [ws, l_cur_start]
                    res_c = _run_local_align(em_guided, tokenizer, aligner, roms_c, int(max(ws, we - 3.2) / FRAME_HOP_SEC), int(we / FRAME_HOP_SEC))
                    if res_c is not None:
                        res_p = _run_local_align(em_guided, tokenizer, aligner, roms_p, int(ws / FRAME_HOP_SEC), int(min(we, res_c[0][0][0] + 0.15) / FRAME_HOP_SEC))
                        if res_p is not None:
                            per_line_spans[l_prev] = res_p[0]
                            per_line_spans[l_cur] = res_c[0]
                            print(
                                f"  [snap-prebreak] Pulled L{l_cur+1} before break {b0:.1f}s -> "
                                f"L{l_prev+1}({res_p[0][0][0]:.2f}-{res_p[0][-1][1]:.2f}s), L{l_cur+1}({res_c[0][0][0]:.2f}-{res_c[0][-1][1]:.2f}s)",
                                flush=True,
                            )
                            break
                res = _run_local_align(em_guided, tokenizer, aligner, roms_p + roms_c, int(ws / FRAME_HOP_SEC), int(we / FRAME_HOP_SEC))
                if res is not None:
                    new_p = res[0][: len(roms_p)]
                    new_c = res[0][len(roms_p) :]
                    per_line_spans[l_prev] = new_p
                    per_line_spans[l_cur] = new_c
                    print(
                        f"  [snap-prebreak] Pulled L{l_cur+1} before break {b0:.1f}s -> "
                        f"L{l_prev+1}({new_p[0][0]:.2f}-{new_p[-1][1]:.2f}s), L{l_cur+1}({new_c[0][0]:.2f}-{new_c[-1][1]:.2f}s)",
                        flush=True,
                    )
                break


def _repair_drifted_blocks(
    non_blank_lidxs: List[int],
    line_map: Dict[int, ParsedLine],
    per_line_spans: Dict[int, List[Tuple[float, float, float]]],
    em_guided: torch.Tensor,
    vf: VocalFeatures,
    tokenizer,
    aligner,
    report: AlignmentReport,
) -> None:
    """
    Detect any line with stretched intra-line gaps (>1.8s), crushed timing (<65ms/mora),
    or collapsed CTC score (<0.07), group contiguous bad lines WITHIN the same vocal island
    (never merging across >=2s instrumental breaks!), and re-align them with duration-regularized
    proportional active-time windows so repeated phrases (e.g. `One's Intention` x4) stay on beat!
    """
    T = em_guided.shape[0]
    nv = vf.non_vocal_frames
    n = len(non_blank_lidxs)
    bad = [False] * n

    for idx, lidx in enumerate(non_blank_lidxs):
        sp = per_line_spans[lidx]
        max_gap, mpm, msc = _line_quality_metrics(sp)
        is_r_line = line_map[lidx].raw_text.strip() == "(R R R R R)"
        if max_gap > 1.85 and not is_r_line:
            bad[idx] = True
        elif mpm < 75.0 and len(sp) >= 4:
            bad[idx] = True
        elif msc < 0.065 and not is_r_line:
            bad[idx] = True

    def has_major_break_between(idx_a: int, idx_b: int) -> bool:
        ta = per_line_spans[non_blank_lidxs[idx_a]][-1][1]
        tb = per_line_spans[non_blank_lidxs[idx_b]][0][0]
        if tb - ta < 2.0:
            return False
        fa = int(max(0, min(T - 1, round(ta / FRAME_HOP_SEC))))
        fb = int(max(fa + 1, min(T, round(tb / FRAME_HOP_SEC))))
        return float(np.sum(nv[fa:fb]) * FRAME_HOP_SEC) >= 1.8

    # Group contiguous bad indices WITHOUT crossing major instrumental breaks
    i = 0
    blocks: List[Tuple[int, int]] = []
    while i < n:
        if bad[i]:
            j = i
            while j + 1 < n:
                if has_major_break_between(j, j + 1):
                    break
                if bad[j + 1]:
                    j += 1
                elif j + 2 < n and bad[j + 2] and not has_major_break_between(j + 1, j + 2):
                    j += 1
                else:
                    break
            blocks.append((i, j))
            i = j + 1
        else:
            i += 1

    active_f = (~nv).astype(np.float64)
    cum_active = np.cumsum(active_f) * FRAME_HOP_SEC

    for b0, b1 in blocks:
        # Left and right clean anchor timestamps, clipped cleanly at any adjacent major break
        if b0 > 0:
            t_left = per_line_spans[non_blank_lidxs[b0 - 1]][-1][1]
            # If there's a major break between b0-1 and b0, advance t_left to end of that break!
            if has_major_break_between(b0 - 1, b0):
                fb = int(min(T - 1, round(per_line_spans[non_blank_lidxs[b0]][0][0] / FRAME_HOP_SEC)))
                fa = int(max(0, round(t_left / FRAME_HOP_SEC)))
                nv_idxs = np.where(nv[fa : fb + 1])[0]
                if len(nv_idxs) > 0:
                    t_left = (fa + int(nv_idxs[-1])) * FRAME_HOP_SEC
        else:
            t_left = 0.0

        if b1 + 1 < n:
            t_right = per_line_spans[non_blank_lidxs[b1 + 1]][0][0]
            if has_major_break_between(b1, b1 + 1):
                fa = int(max(0, round(per_line_spans[non_blank_lidxs[b1]][-1][1] / FRAME_HOP_SEC)))
                fb = int(min(T - 1, round(t_right / FRAME_HOP_SEC)))
                nv_idxs = np.where(nv[fa : fb + 1])[0]
                if len(nv_idxs) > 0:
                    t_right = (fa + int(nv_idxs[0])) * FRAME_HOP_SEC
        else:
            t_right = vf.duration_sec

        if t_right <= t_left + 0.3:
            continue

        f_left = int(max(0, min(T - 1, round(t_left / FRAME_HOP_SEC))))
        f_right = int(max(f_left + 1, min(T - 1, round(t_right / FRAME_HOP_SEC))))
        block_lidxs = non_blank_lidxs[b0 : b1 + 1]
        mora_weights = []
        for lidx in block_lidxs:
            pl_w = line_map[lidx]
            # Weight English syllables ~2.0x and Japanese morae 1.0x, with balanced floor/cap
            # so short English hooks (e.g. `"Rose" shouts so loud!`) get realistic musical bar share!
            w = 0.0
            for it in pl_w.items:
                if it.kind == "eng":
                    w += 2.0
                elif it.kind in ("kanji", "kana"):
                    w += float(len(it.morae))
            # If line repeats a chorus echo in parens (e.g. `永遠に (永遠に)`), it's sung briskly/overlapping -> damp weight slightly
            if pl_w.has_parens and not pl_w.is_pure_parens and w > 10.0:
                w = 8.0 + (w - 8.0) * 0.55
            mora_weights.append(max(7.0, min(14.0, w)))
        total_w = sum(mora_weights)

        act_start = cum_active[f_left]
        act_span = max(0.2, cum_active[f_right] - act_start)

        def active_frac_to_sec(frac: float) -> float:
            target = act_start + frac * act_span
            f_idx = int(np.searchsorted(cum_active[f_left : f_right + 1], target)) + f_left
            return min(t_right, max(t_left, f_idx * FRAME_HOP_SEC))

        new_block_spans: Dict[int, List[Tuple[float, float, float]]] = {}
        cur_w = 0.0
        prev_end_sec = t_left
        ok_all = True

        for bi, lidx in enumerate(block_lidxs):
            pl = line_map[lidx]
            roms, _ = _flatten_line_tokens(pl)
            frac0 = cur_w / total_w
            cur_w += mora_weights[bi]
            frac1 = cur_w / total_w

            exp_s = active_frac_to_sec(frac0)
            exp_e = active_frac_to_sec(frac1)
            exp_dur = max(0.8, exp_e - exp_s)

            slack_l = min(1.2, max(0.5, exp_dur * 0.35))
            slack_r = min(1.3, max(0.6, exp_dur * 0.40))

            min_s = (prev_end_sec - 0.45) if (bi > 0 and pl.is_pure_parens) else (prev_end_sec - 0.15)
            ws = max(t_left - 0.15, exp_s - slack_l) if bi == 0 else max(t_left, min_s, exp_s - slack_l)
            we = min(t_right + 0.20, max(exp_e + slack_r, ws + max(1.4, len(roms) * 0.15)))

            res = _run_local_align(
                em_guided, tokenizer, aligner, roms,
                int(round(ws / FRAME_HOP_SEC)), int(round(we / FRAME_HOP_SEC)),
            )
            if res is None:
                # Fallback: widen window generously before giving up
                res = _run_local_align(
                    em_guided, tokenizer, aligner, roms,
                    int(round(max(t_left, ws - 1.0) / FRAME_HOP_SEC)),
                    int(round(min(t_right + 0.5, we + 1.5) / FRAME_HOP_SEC)),
                )
            if res is None:
                ok_all = False
                break
            new_block_spans[lidx] = res[0]
            prev_end_sec = res[0][-1][1]

        if ok_all:
            old_max_gap = max(_line_quality_metrics(per_line_spans[l])[0] for l in block_lidxs)
            new_max_gap = max(_line_quality_metrics(new_block_spans[l])[0] for l in block_lidxs)
            old_sc = float(np.mean([_line_quality_metrics(per_line_spans[l])[2] for l in block_lidxs]))
            new_sc = float(np.mean([_line_quality_metrics(new_block_spans[l])[2] for l in block_lidxs]))
            old_min_mpm = min(_line_quality_metrics(per_line_spans[l])[1] for l in block_lidxs)
            new_min_mpm = min(_line_quality_metrics(new_block_spans[l])[1] for l in block_lidxs)

            # Accept ONLY if it genuinely fixes stretch/compression without creating a worse stretch!
            improved = (
                (new_max_gap < old_max_gap - 0.3 and new_min_mpm >= min(old_min_mpm, 85.0))
                or (old_min_mpm < 75.0 and new_min_mpm > old_min_mpm + 20.0 and new_max_gap <= max(old_max_gap, 2.2))
                or (new_sc > old_sc + 0.025 and new_max_gap <= old_max_gap + 0.1)
            )
            if improved:
                for l in block_lidxs:
                    per_line_spans[l] = new_block_spans[l]
                rec = {
                    "lines": f"L{block_lidxs[0]+1}-L{block_lidxs[-1]+1}",
                    "count": len(block_lidxs),
                    "window": f"{t_left:.1f}s..{t_right:.1f}s",
                    "max_gap_before": round(old_max_gap, 2),
                    "max_gap_after": round(new_max_gap, 2),
                    "min_mpm_before": round(old_min_mpm, 0),
                    "min_mpm_after": round(new_min_mpm, 0),
                    "score_before": round(old_sc, 3),
                    "score_after": round(new_sc, 3),
                }
                report.repaired_blocks.append(rec)
                print(
                    f"  [repair] {rec['lines']} ({rec['window']}): max_gap {rec['max_gap_before']}s->{rec['max_gap_after']}s | "
                    f"min_mpm {rec['min_mpm_before']}->{rec['min_mpm_after']}ms | score {rec['score_before']}->{rec['score_after']}",
                    flush=True,
                )


def _apply_candidate_to_line(pl: ParsedLine, kanji_surface: str, cand_spec: List[Tuple[str, str]]) -> ParsedLine:
    new_pl = copy.deepcopy(pl)
    new_items: List[RubyItem] = []
    i = 0
    items = new_pl.items
    while i < len(items):
        matched = False
        if items[i].kind == "kanji":
            acc = ""
            j = i
            while j < len(items) and items[j].kind == "kanji" and len(acc) < len(kanji_surface):
                acc += items[j].surface
                j += 1
            if acc == kanji_surface:
                first_flag = items[i].is_line_first_spoken
                in_p = items[i].in_parens
                for ci, (k_chunk, rd) in enumerate(cand_spec):
                    morae = split_mora(rd, split_sokuon=False, split_hatsuon=True)
                    new_items.append(RubyItem(
                        kind="kanji",
                        surface=k_chunk,
                        morae=morae,
                        romaji=[kana_to_mms_romaji(m) for m in morae],
                        alt_romaji=[kana_to_mms_romaji(m) for m in morae],
                        in_parens=in_p,
                        is_line_first_spoken=(first_flag and ci == 0),
                    ))
                i = j
                matched = True
        if not matched:
            new_items.append(items[i])
            i += 1

    spoken = []
    for ii, it in enumerate(new_items):
        if it.kind in ("kanji", "kana"):
            for mi, m in enumerate(it.morae):
                spoken.append((ii, mi, m))
        elif it.kind == "eng":
            spoken.append((ii, 0, it.romaji[0] if it.romaji else it.surface))
    nxt_map = {(spoken[k][0], spoken[k][1]): spoken[k + 1][2] for k in range(len(spoken) - 1)}
    for ii, it in enumerate(new_items):
        if it.kind == "kanji":
            it.romaji = [kana_to_mms_romaji(m, next_kana=nxt_map.get((ii, mi), "")) for mi, m in enumerate(it.morae)]
            it.alt_romaji = list(it.romaji)
    new_pl.items = new_items
    return new_pl


def _disambiguate_readings(
    lines: List[ParsedLine],
    per_line_spans: Dict[int, List[Tuple[float, float, float]]],
    em_guided: torch.Tensor,
    tokenizer,
    aligner,
    report: AlignmentReport,
) -> Dict[int, bool]:
    """
    Score ambiguous kanji readings on repaired line windows.
    Switches from default (index 0) ONLY if alternative beats default by >= 0.03 and scores >= 0.10.
    Returns dict of line_idx -> changed_bool.
    """
    by_key: Dict[str, List[Tuple[int, str, List[List[Tuple[str, str]]]]]] = {}
    for pl in lines:
        if pl.is_blank or pl.line_idx not in per_line_spans:
            continue
        for amb in pl.ambig_spans:
            by_key.setdefault(amb["key"], []).append((pl.line_idx, amb["kanji_surface"], amb["candidates"]))

    line_map = {pl.line_idx: pl for pl in lines}
    changed_lines: Dict[int, bool] = {}

    for key, occs in by_key.items():
        cands = occs[0][2]
        if len(cands) <= 1:
            continue
        cand_scores = [0.0 for _ in cands]
        cand_counts = [0 for _ in cands]

        for lidx, k_surf, _ in occs:
            pl = line_map[lidx]
            sp = per_line_spans[lidx]
            w0, w1 = sp[0][0], sp[-1][1]
            f0 = int(max(0, (w0 - 0.5) / FRAME_HOP_SEC))
            f1 = int(min(em_guided.shape[0], (w1 + 0.5) / FRAME_HOP_SEC))

            for ci, spec in enumerate(cands):
                trial_pl = _apply_candidate_to_line(pl, k_surf, spec)
                roms, refs = _flatten_line_tokens(trial_pl)
                res = _run_local_align(em_guided, tokenizer, aligner, roms, f0, f1)
                if res is None:
                    continue
                aligned, _ = res
                target_item_indices = {
                    ii for ii, it in enumerate(trial_pl.items)
                    if it.kind == "kanji" and it.surface in [k for k, _ in spec]
                }
                sub_scores = [
                    aligned[ti][2]
                    for ti, (ii, _) in enumerate(refs)
                    if ii in target_item_indices or (ii - 1) in target_item_indices or (ii + 1) in target_item_indices
                ]
                if sub_scores:
                    cand_scores[ci] += float(np.mean(sub_scores))
                    cand_counts[ci] += 1

        avg_scores = [
            (cand_scores[ci] / cand_counts[ci]) if cand_counts[ci] > 0 else -1e9
            for ci in range(len(cands))
        ]
        default_sc = avg_scores[0]
        best_ci = int(np.argmax(avg_scores))
        # Conservative switch policy: keep default unless alternative clearly wins!
        if best_ci != 0 and not (avg_scores[best_ci] >= 0.10 and (avg_scores[best_ci] - default_sc) >= 0.03):
            best_ci = 0

        best_spec = cands[best_ci]
        best_str = "".join(f"{{{k}|{r}}}" for k, r in best_spec)
        score_summary = {
            "".join(f"{k}({r})" for k, r in cands[ci]): round(avg_scores[ci], 4)
            for ci in range(len(cands))
        }
        report.disambiguation_log.append({
            "key": key,
            "occurrences": len(occs),
            "chosen": best_str,
            "scores": score_summary,
        })
        print(f"  [disambig] {key} (x{len(occs)}): chosen {best_str} | scores={score_summary}", flush=True)

        if best_ci != 0:
            seen = set()
            for lidx, k_surf, _ in occs:
                if lidx in seen:
                    continue
                seen.add(lidx)
                updated = _apply_candidate_to_line(line_map[lidx], k_surf, best_spec)
                line_map[lidx].items = updated.items
                changed_lines[lidx] = True

    return changed_lines


def _refine_hatsuon_and_onset(
    em: torch.Tensor,
    tokenizer,
    roms: List[str],
    refs: List[Tuple[int, int]],
    pl: ParsedLine,
    raw_spans: List[Tuple[float, float, float]],
) -> List[Tuple[float, float, float]]:
    n = len(raw_spans)
    refined: List[Tuple[float, float, float]] = []

    for i, (st, en, sc) in enumerate(raw_spans):
        ii, mi = refs[i]
        it = pl.items[ii]
        rom = roms[i]
        mora = it.morae[mi] if mi < len(it.morae) else ""

        if mora in ("ん", "ン") and i > 0:
            prev_st = raw_spans[i - 1][0]
            tok_id_list = tokenizer(["n"])
            if tok_id_list and tok_id_list[0]:
                n_id = tok_id_list[0][0]
                f_lo = int(max(0, round((prev_st + 0.04) / FRAME_HOP_SEC)))
                f_hi = int(min(em.shape[0] - 1, round(en / FRAME_HOP_SEC)))
                if f_hi > f_lo + 2:
                    probs = torch.exp(em[f_lo : f_hi + 1, n_id]).numpy()
                    p_max = float(np.max(probs))
                    if p_max > 0.05:
                        cross = np.where(probs >= 0.25 * p_max)[0]
                        if len(cross) > 0:
                            cand_st = (f_lo + int(cross[0])) * FRAME_HOP_SEC
                            if prev_st + 0.05 <= cand_st < st and (st - cand_st) <= 0.16:
                                st = cand_st

        is_vowel = bool(rom) and rom[0] in "aeiou"
        cal_offset = -0.060 if is_vowel else -0.050
        st_cal = max(0.0, st + cal_offset)
        en_cal = max(st_cal + 0.02, en + cal_offset)
        refined.append((st_cal, en_cal, sc))

    for i in range(1, n):
        if refined[i][0] < refined[i - 1][0] + 0.02:
            st_fix = refined[i - 1][0] + 0.02
            refined[i] = (st_fix, max(st_fix + 0.02, refined[i][1]), refined[i][2])

    return refined


def _split_line_into_subphrases(pl: ParsedLine) -> List[Tuple[bool, List[int]]]:
    groups: List[Tuple[bool, List[int]]] = []
    cur_p: Optional[bool] = None
    cur_idxs: List[int] = []
    for ii, it in enumerate(pl.items):
        if it.kind not in ("kanji", "kana", "eng"):
            continue
        if cur_p is None or it.in_parens != cur_p:
            if cur_idxs:
                groups.append((bool(cur_p), cur_idxs))
            cur_p = it.in_parens
            cur_idxs = [ii]
        else:
            cur_idxs.append(ii)
    if cur_idxs:
        groups.append((bool(cur_p), cur_idxs))
    return groups


def _assign_spans_to_items(
    pl: ParsedLine,
    refs: List[Tuple[int, int]],
    spans_sec: List[Tuple[float, float, float]],
    explicit_end_sec: Optional[float] = None,
    max_tail_sec: Optional[float] = None,
    per_item_explicit_end: bool = False,
) -> None:
    touched = {ii for ii, _ in refs}
    for ii in touched:
        it = pl.items[ii]
        m_len = max(1, len(it.morae))
        it.starts_ms = [0.0] * m_len
        it.ends_ms = [0.0] * m_len
        it.confs = [0.0] * m_len
        it.explicit_end_ms = None
        it.max_tail_ms = None
    for (ii, mi), (st, en, sc) in zip(refs, spans_sec):
        it = pl.items[ii]
        if mi < len(it.starts_ms):
            it.starts_ms[mi] = st * 1000.0
            it.ends_ms[mi] = en * 1000.0
            it.confs[mi] = sc
    if per_item_explicit_end:
        for ii in touched:
            it = pl.items[ii]
            if it.ends_ms:
                it.explicit_end_ms = it.ends_ms[-1]
    if refs:
        last_ii = refs[-1][0]
        if explicit_end_sec is not None:
            pl.items[last_ii].explicit_end_ms = explicit_end_sec * 1000.0
        if max_tail_sec is not None:
            pl.items[last_ii].max_tail_ms = max_tail_sec * 1000.0


class _LocalSideExtractor:
    """Lazy on-demand Side=(L-R)/2 MMS_FA extractor for short overlap windows only."""

    def __init__(self, vocals_path: Optional[Path]):
        self.vocals_path = vocals_path
        self._side: Optional[np.ndarray] = None
        self._sr: int = 0
        self._model = None

    def available(self) -> bool:
        return self.vocals_path is not None and self.vocals_path.exists()

    def _ensure_loaded(self) -> bool:
        if not self.available():
            return False
        if self._side is None:
            data, sr = sf.read(str(self.vocals_path), dtype="float32", always_2d=True)
            if data.shape[1] < 2:
                return False
            self._side = 0.5 * (data[:, 0] - data[:, 1])
            self._sr = sr
        if self._model is None:
            self._model = torchaudio.pipelines.MMS_FA.get_model().eval()
        return True

    def extract(self, win_s: float, win_e: float, pad_sec: float = 0.15) -> Optional[Tuple[torch.Tensor, float]]:
        if not self._ensure_loaded() or self._side is None:
            return None
        s0 = max(0.0, win_s - pad_sec)
        s1 = min(len(self._side) / float(self._sr), win_e + pad_sec)
        if s1 - s0 < 0.08:
            return None
        i0 = int(round(s0 * self._sr))
        i1 = int(round(s1 * self._sr))
        seg_16k = librosa.resample(self._side[i0:i1], orig_sr=self._sr, target_sr=16000).astype(np.float32)
        em_s = _extract_chunked_emissions(self._model, seg_16k)
        return em_s, i0 / float(self._sr)


def _apply_subphrase_override(
    pl: ParsedLine,
    spi: int,
    is_p: bool,
    item_idxs: List[int],
    sub_refs: List[Tuple[int, int]],
    sub_rp: List[str],
    sub_ra: List[str],
    ov: Dict,
    vf: VocalFeatures,
    tokenizer,
    aligner,
    side_ext: _LocalSideExtractor,
    report: AlignmentReport,
) -> bool:
    """
    Apply a Gemini-audited timing override to one sub-phrase.
    Supports:
      1. Direct `tokens`: [[start_sec, end_sec], ...] (or list of start_sec + `end_sec`)
      2. Locked window `win_start` / `win_end` + `channel` ('mono' | 'side' | 'auto')
    """
    txt = "".join(pl.items[ii].surface for ii in item_idxs)
    n_tok = len(sub_refs)

    # Mode 1: Direct token timestamps (already true acoustic onsets, no MMS_FA lag offset)
    if "tokens" in ov and ov["tokens"]:
        raw_toks = ov["tokens"]
        if len(raw_toks) != n_tok:
            print(
                f"[align_engine] WARN override L{pl.line_idx+1} sp#{spi} token count mismatch "
                f"({len(raw_toks)} vs expected {n_tok}) for '{txt}', skipping direct tokens",
                flush=True,
            )
        else:
            spans: List[Tuple[float, float, float]] = []
            for k, entry in enumerate(raw_toks):
                if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    st, en = float(entry[0]), float(entry[1])
                else:
                    st = float(entry)
                    if k + 1 < n_tok:
                        nxt = raw_toks[k + 1]
                        en = float(nxt[0] if isinstance(nxt, (list, tuple)) else nxt)
                    else:
                        en = float(ov.get("end_sec", st + 0.18))
                spans.append((st, max(st + 0.02, en), 0.99))
            explicit_end = float(ov.get("tail_end_sec", spans[-1][1]))
            _assign_spans_to_items(
                pl,
                sub_refs,
                spans,
                explicit_end_sec=explicit_end,
                max_tail_sec=explicit_end,
                per_item_explicit_end=True,
            )
            report.overrides_applied.append({
                "line": pl.line_idx + 1,
                "subphrase": spi,
                "in_parens": is_p,
                "mode": "tokens",
                "channel": "direct",
                "window": f"{spans[0][0]:.2f}s..{explicit_end:.2f}s",
                "score": 0.99,
                "text": txt,
            })
            return True

    # Mode 2: Locked window local alignment on mono / side / auto
    if "win_start" in ov and "win_end" in ov:
        win_s = max(0.0, float(ov["win_start"]))
        win_e = min(vf.duration_sec, float(ov["win_end"]))
        if win_e <= win_s + 0.06:
            return False
        chan = str(ov.get("channel", "auto")).lower()
        # Energy-gate Side channel in 'auto' mode: never pick faint stereo reverb over a strong Mono vocal!
        env_hop = get_env_hop_sec(vf)
        e0 = max(0, min(len(vf.env_mono_db) - 1, int(round(win_s / env_hop))))
        e1 = max(e0 + 1, min(len(vf.env_mono_db), int(round(win_e / env_hop)) + 1))
        mono_p85 = float(np.percentile(vf.env_mono_db[e0:e1], 85))
        side_p85 = float(np.percentile(vf.env_side_db[e0:e1], 85))
        side_has_vocal = (side_p85 >= mono_p85 - 6.0) and (side_p85 > -32.0)

        candidates: List[Tuple[str, torch.Tensor, float]] = []
        if chan in ("mono", "auto"):
            candidates.append(("mono", vf.em_mono, 0.0))
        if chan == "side" or (chan == "auto" and side_has_vocal):
            res_s = side_ext.extract(win_s, win_e)
            if res_s is not None:
                candidates.append(("side", res_s[0], res_s[1]))
            elif not candidates:
                candidates.append(("mono", vf.em_mono, 0.0))

        def _align_eval(em: torch.Tensor, off: float, w_s: float, w_e: float, rom_tries: List[List[str]]):
            f0 = int(max(0, round((w_s - off) / FRAME_HOP_SEC)))
            f1 = int(min(em.shape[0], round((w_e - off) / FRAME_HOP_SEC)))
            if f1 <= f0 + 2:
                return None
            out_best = None
            for r_try in rom_tries:
                res = _run_local_align(em, tokenizer, aligner, r_try, f0, f1)
                if res is not None:
                    spans_abs = [(a + off, b + off, c) for a, b, c in res[0]]
                    if out_best is None or res[1] > out_best[1]:
                        out_best = (spans_abs, res[1], r_try)
            return out_best

        best_spans: Optional[List[Tuple[float, float, float]]] = None
        best_sc = -1.0
        best_r = sub_rp
        best_c = "mono"
        best_em_pack = ("mono", vf.em_mono, 0.0)
        rom_tries = [sub_rp, sub_ra] if sub_ra != sub_rp else [sub_rp]
        for cname, em, off in candidates:
            res = _align_eval(em, off, win_s, win_e, rom_tries)
            if res is None:
                continue
            spans_abs, sc_eff, r_win = res
            # Require Side to beat Mono by clear margin (+0.03) in auto mode
            margin = 0.03 if (chan == "auto" and cname == "side" and best_spans is not None) else 0.0
            if best_spans is None or sc_eff > best_sc + margin:
                best_spans = spans_abs
                best_sc = sc_eff
                best_r = r_win
                best_c = cname
                best_em_pack = (cname, em, off)

        if best_spans is None:
            return False

        # Anti-tail-stretch guard: when a window contains a long sustained final note (>1.3s and >240ms/tok),
        # low-confidence CTC can smear the last 2-3 syllables 300-700ms late into the sustained tail.
        # Test tighter speech-body right bounds and adopt if score & rhythm regularity clearly improve.
        if n_tok >= 4 and (win_e - win_s) > max(1.30, n_tok * 0.24):
            non_final_durs = [best_spans[k + 1][0] - best_spans[k][0] for k in range(n_tok - 1)]
            body_span = best_spans[-1][0] - best_spans[0][0]
            if (non_final_durs and max(non_final_durs) > 0.36) or (best_sc < 0.12 and body_span > n_tok * 0.22):
                _, em_sel, off_sel = best_em_pack
                base_pen = 0.04 * max(0.0, (max(non_final_durs) if non_final_durs else 0.0) - 0.32)
                best_obj = best_sc - base_pen
                for rate in (0.19, 0.23, 0.28):
                    sub_e = min(win_e, win_s + max(0.55, n_tok * rate))
                    if sub_e >= win_e - 0.12:
                        continue
                    res_t = _align_eval(em_sel, off_sel, win_s, sub_e, [best_r])
                    if res_t is None:
                        continue
                    sp_t, sc_t, _ = res_t
                    durs_t = [sp_t[k + 1][0] - sp_t[k][0] for k in range(n_tok - 1)]
                    pen_t = 0.04 * max(0.0, (max(durs_t) if durs_t else 0.0) - 0.32)
                    obj_t = sc_t - pen_t
                    if obj_t > best_obj + 0.005 and sc_t >= best_sc * 0.85:
                        best_spans = sp_t
                        best_sc = sc_t
                        best_obj = obj_t

        if ov.get("apply_onset_cal", True):
            cal = _refine_hatsuon_and_onset(vf.em_mono, tokenizer, best_r, sub_refs, pl, best_spans)
        else:
            cal = best_spans
        # Cap parenthetical (...) window overrides at win_e + 0.05 so heavy stereo reverb/choir bleed
        # cannot drag backing-vocal tails past the audited end into the next line.
        if "tail_end_sec" in ov:
            max_tail = float(ov["tail_end_sec"])
        elif is_p:
            max_tail = win_e + 0.05
        else:
            max_tail = None
        explicit_end = float(ov["explicit_end_sec"]) if "explicit_end_sec" in ov else None
        _assign_spans_to_items(pl, sub_refs, cal, explicit_end_sec=explicit_end, max_tail_sec=max_tail)
        report.overrides_applied.append({
            "line": pl.line_idx + 1,
            "subphrase": spi,
            "in_parens": is_p,
            "mode": "window",
            "channel": best_c,
            "window": f"{win_s:.2f}s..{win_e:.2f}s",
            "score": round(best_sc, 3),
            "text": txt,
        })
        return True

    return False


def align_song(
    lines: List[ParsedLine],
    vf: VocalFeatures,
    timing_overrides: Optional[Dict] = None,
    vocals_path: Optional[Path] = None,
) -> AlignmentReport:
    report = AlignmentReport()
    bundle = torchaudio.pipelines.MMS_FA
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    side_ext = _LocalSideExtractor(vocals_path)

    # Index timing overrides by (1-based line_num, 0-based subphrase_idx)
    ov_map: Dict[Tuple[int, int], Dict] = {}
    if timing_overrides and isinstance(timing_overrides, dict):
        for entry in timing_overrides.get("subphrases", []):
            ln = int(entry["line"])
            spi = int(entry.get("subphrase", 0))
            ov_map[(ln, spi)] = entry

    line_map = {pl.line_idx: pl for pl in lines}
    non_blank_lidxs = []
    all_roms: List[str] = []
    line_token_ranges: Dict[int, Tuple[int, int]] = {}

    for pl in lines:
        if pl.is_blank:
            continue
        roms, _ = _flatten_line_tokens(pl, use_alt_eng=False)
        if not roms:
            continue
        r0 = len(all_roms)
        all_roms.extend(roms)
        line_token_ranges[pl.line_idx] = (r0, len(all_roms))
        non_blank_lidxs.append(pl.line_idx)

    # ---------- STAGE 1A: GLOBAL GUIDED ALIGNMENT (SILENCE + CHOIR-PAD MASKED) ----------
    t0 = time.time()
    em_guided = _build_guided_emission(vf)
    with torch.inference_mode():
        global_spans = aligner(em_guided, tokenizer(all_roms))

    per_line_spans: Dict[int, List[Tuple[float, float, float]]] = {}
    for lidx in non_blank_lidxs:
        r0, r1 = line_token_ranges[lidx]
        per_line_spans[lidx] = [
            (
                global_spans[k][0].start * FRAME_HOP_SEC,
                global_spans[k][-1].end * FRAME_HOP_SEC,
                float(np.mean([s.score for s in global_spans[k]])),
            )
            for k in range(r0, r1)
        ]

    print(f"[align_engine] Stage 1A global guided alignment done in {time.time()-t0:.2f}s ({len(all_roms)} tokens)", flush=True)

    # ---------- STAGE 1A.5: SNAP LINES STRADDLING INSTRUMENTAL BREAKS ----------
    _snap_break_straddling_lines(
        non_blank_lidxs, line_map, per_line_spans, em_guided, vf, tokenizer, aligner, report
    )

    # ---------- STAGE 1B: AUTOMATIC DRIFT & COMPRESSION REPAIR ----------
    _repair_drifted_blocks(
        non_blank_lidxs, line_map, per_line_spans, em_guided, vf, tokenizer, aligner, report
    )

    # ---------- STAGE 2A: ACOUSTIC READING DISAMBIGUATION (ON REPAIRED WINDOWS) ----------
    changed_lines = _disambiguate_readings(lines, per_line_spans, em_guided, tokenizer, aligner, report)

    # Re-align any line whose mora count changed due to disambiguation
    for lidx in changed_lines:
        pl = line_map[lidx]
        old_sp = per_line_spans[lidx]
        w0, w1 = old_sp[0][0], old_sp[-1][1]
        roms, _ = _flatten_line_tokens(pl, use_alt_eng=False)
        res = _run_local_align(
            em_guided, tokenizer, aligner, roms,
            int(max(0, (w0 - 0.5) / FRAME_HOP_SEC)),
            int(min(em_guided.shape[0], (w1 + 0.5) / FRAME_HOP_SEC)),
        )
        if res is not None:
            per_line_spans[lidx] = res[0]

    # ---------- STAGE 2B & 2C: SUB-PHRASE BOUNDED OVERLAP REFINEMENT + ONSET CALIBRATION ----------
    T = em_guided.shape[0]
    for pos_idx, lidx in enumerate(non_blank_lidxs):
        pl = line_map[lidx]
        base_roms, base_refs = _flatten_line_tokens(pl, use_alt_eng=False)
        alt_roms, _ = _flatten_line_tokens(pl, use_alt_eng=True)
        base_spans = per_line_spans[lidx]
        if len(base_spans) != len(base_refs):
            # Safety re-align in line's window
            w0, w1 = base_spans[0][0], base_spans[-1][1]
            res = _run_local_align(
                em_guided, tokenizer, aligner, base_roms,
                int(max(0, (w0 - 0.5) / FRAME_HOP_SEC)),
                int(min(T, (w1 + 0.5) / FRAME_HOP_SEC)),
            )
            if res is not None:
                base_spans = res[0]

        prev_lidx = non_blank_lidxs[pos_idx - 1] if pos_idx > 0 else None
        next_lidx = non_blank_lidxs[pos_idx + 1] if pos_idx + 1 < len(non_blank_lidxs) else None
        sps = _split_line_into_subphrases(pl)
        has_eng = any(it.kind == "eng" for it in pl.items)

        if len(sps) >= 2:
            # Compute sub-phrase anchors from repaired base_spans
            sp_anchors: List[Tuple[float, float]] = []
            for _, item_idxs in sps:
                iset = set(item_idxs)
                ss = [base_spans[k][0] for k, ref in enumerate(base_refs) if ref[0] in iset]
                ee = [base_spans[k][1] for k, ref in enumerate(base_refs) if ref[0] in iset]
                sp_anchors.append((min(ss), max(ee)))

            prev_sp_start = 0.0
            for spi, (is_p, item_idxs) in enumerate(sps):
                iset = set(item_idxs)
                sub_indices = [k for k, ref in enumerate(base_refs) if ref[0] in iset]
                sub_refs = [base_refs[k] for k in sub_indices]
                sub_roms_p = [base_roms[k] for k in sub_indices]
                sub_roms_a = [alt_roms[k] for k in sub_indices]

                # Apply Gemini timing override if provided for this sub-phrase
                ov_key = (lidx + 1, spi)
                if ov_key in ov_map:
                    ok = _apply_subphrase_override(
                        pl, spi, is_p, item_idxs, sub_refs, sub_roms_p, sub_roms_a,
                        ov_map[ov_key], vf, tokenizer, aligner, side_ext, report,
                    )
                    if ok:
                        first_ii = sub_refs[0][0]
                        prev_sp_start = pl.items[first_ii].starts_ms[0] / 1000.0
                        continue

                base_sub = [base_spans[k] for k in sub_indices]
                a0, a1 = sp_anchors[spi]

                # Tight, non-invading search bounds for mixed lines!
                # Case 1: leading call `(Shout out!)` followed by main vocal
                if spi == 0 and is_p and spi + 1 < len(sps):
                    nxt_s = sp_anchors[spi + 1][0]
                    # A short 2-word shout is ~0.5..1.0s; allow starting slightly into prev line tail
                    # but NEVER stretch end deep into main vocal!
                    win_s = max(0.0, a0 - 0.45)
                    if prev_lidx is not None:
                        win_s = max(win_s, per_line_spans[prev_lidx][-1][1] - 0.45)
                    win_e = min(vf.duration_sec, nxt_s + 0.12, max(a1 + 0.15, win_s + 1.15))
                # Case 2: trailing echo `(永遠に)` / `(Showing, Showing up！)` after main vocal
                elif spi > 0 and is_p:
                    win_s = max(prev_sp_start + 0.25, a0 - 0.50)
                    right_lim = per_line_spans[next_lidx][0][0] + 0.20 if next_lidx is not None else vf.duration_sec
                    win_e = min(vf.duration_sec, right_lim, a1 + 0.55)
                # Case 3: main vocal sub-phrase
                else:
                    win_s = max(0.0, a0 - 0.30)
                    if spi > 0:
                        win_s = max(win_s, prev_sp_start + 0.20)
                    if spi + 1 < len(sps):
                        win_e = min(vf.duration_sec, sp_anchors[spi + 1][0] + 0.20, a1 + 0.35)
                    else:
                        right_lim = per_line_spans[next_lidx][0][0] + 0.15 if next_lidx is not None else vf.duration_sec
                        win_e = min(vf.duration_sec, right_lim, a1 + 0.45)

                f0 = int(max(0, round(win_s / FRAME_HOP_SEC)))
                f1 = int(min(T, round(win_e / FRAME_HOP_SEC)))
                base_sc = float(np.mean([x[2] for x in base_sub]))
                best_sc = base_sc
                best_sub = base_sub
                best_r = sub_roms_p

                for r_try in ([sub_roms_p, sub_roms_a] if sub_roms_a != sub_roms_p else [sub_roms_p]):
                    res = _run_local_align(em_guided, tokenizer, aligner, r_try, f0, f1)
                    if res is not None and res[1] > best_sc + 0.015:
                        # Reject if shout stretches unrealistically (>1.2s for 2 words)
                        if is_p and len(sub_refs) <= 3 and (res[0][-1][1] - res[0][0][0]) > 1.2:
                            continue
                        best_sc = res[1]
                        best_sub = res[0]
                        best_r = r_try

                # Extra sanity clamp for leading 2-word shout `(Shout out!)` if Stage 1 itself stretched it!
                if spi == 0 and is_p and len(sub_refs) <= 3 and (best_sub[-1][1] - best_sub[0][0]) > 1.2:
                    nxt_s = sp_anchors[spi + 1][0]
                    tight_f0 = int(max(0, round((nxt_s - 1.1) / FRAME_HOP_SEC)))
                    tight_f1 = int(min(T, round((nxt_s + 0.10) / FRAME_HOP_SEC)))
                    res_t = _run_local_align(em_guided, tokenizer, aligner, sub_roms_p, tight_f0, tight_f1)
                    if res_t is not None:
                        best_sub = res_t[0]
                        best_sc = res_t[1]

                if abs(best_sub[0][0] - a0) > 0.06:
                    report.overlap_adjustments.append({
                        "line": lidx + 1,
                        "subphrase": spi,
                        "in_parens": is_p,
                        "text": "".join(pl.items[ii].surface for ii in item_idxs),
                        "shift_ms": round((best_sub[0][0] - a0) * 1000.0, 1),
                        "score_before": round(base_sc, 3),
                        "score_after": round(best_sc, 3),
                    })

                cal_sub = _refine_hatsuon_and_onset(vf.em_mono, tokenizer, best_r, sub_refs, pl, best_sub)
                _assign_spans_to_items(pl, sub_refs, cal_sub)
                prev_sp_start = best_sub[0][0]
        else:
            # Check Gemini timing override for single-subphrase line
            ov_key = (lidx + 1, 0)
            if ov_key in ov_map and sps:
                is_p0, item_idxs0 = sps[0]
                ok = _apply_subphrase_override(
                    pl, 0, is_p0, item_idxs0, base_refs, base_roms, alt_roms,
                    ov_map[ov_key], vf, tokenizer, aligner, side_ext, report,
                )
                if ok:
                    all_confs = [c for it in pl.items for c in it.confs if it.kind in ("kanji", "kana", "eng")]
                    mean_c = float(np.mean(all_confs)) if all_confs else 0.0
                    min_c = float(np.min(all_confs)) if all_confs else 0.0
                    if mean_c < 0.08 and min_c < 0.005:
                        report.low_conf_lines.append({
                            "line": lidx + 1,
                            "text": pl.raw_text,
                            "mean_conf": round(mean_c, 3),
                            "min_conf": round(min_c, 3),
                        })
                    continue

            a0, a1 = base_spans[0][0], base_spans[-1][1]
            best_spans = base_spans
            best_r = base_roms
            if pl.is_pure_parens or has_eng:
                left_pad = 0.55 if pl.is_pure_parens else 0.25
                right_pad = 0.35
                win_s = max(0.0, a0 - left_pad)
                if prev_lidx is not None and not pl.is_pure_parens:
                    win_s = max(win_s, per_line_spans[prev_lidx][-1][1] - 0.10)
                win_e = min(vf.duration_sec, a1 + right_pad)
                if next_lidx is not None:
                    win_e = min(win_e, per_line_spans[next_lidx][0][0] + (0.25 if pl.is_pure_parens else 0.10))
                f0 = int(max(0, round(win_s / FRAME_HOP_SEC)))
                f1 = int(min(T, round(win_e / FRAME_HOP_SEC)))

                base_sc = float(np.mean([x[2] for x in base_spans]))
                best_sc = base_sc
                for r_try in ([base_roms, alt_roms] if alt_roms != base_roms else [base_roms]):
                    res = _run_local_align(em_guided, tokenizer, aligner, r_try, f0, f1)
                    if res is not None and res[1] > best_sc + 0.025:
                        best_sc = res[1]
                        best_spans = res[0]
                        best_r = r_try
                if pl.is_pure_parens and abs(best_spans[0][0] - a0) > 0.06:
                    report.overlap_adjustments.append({
                        "line": lidx + 1,
                        "subphrase": 0,
                        "in_parens": True,
                        "text": pl.raw_text,
                        "shift_ms": round((best_spans[0][0] - a0) * 1000.0, 1),
                        "score_before": round(base_sc, 3),
                        "score_after": round(best_sc, 3),
                    })

            cal_line = _refine_hatsuon_and_onset(vf.em_mono, tokenizer, best_r, base_refs, pl, best_spans)
            _assign_spans_to_items(pl, base_refs, cal_line)

        all_confs = [c for it in pl.items for c in it.confs if it.kind in ("kanji", "kana", "eng")]
        mean_c = float(np.mean(all_confs)) if all_confs else 0.0
        min_c = float(np.min(all_confs)) if all_confs else 0.0
        # Calibrated alert threshold for MMS_FA probability scores on singing voice
        if mean_c < 0.11 or (mean_c < 0.16 and min_c < 0.01):
            report.low_conf_lines.append({
                "line": lidx + 1,
                "text": pl.raw_text,
                "mean_conf": round(mean_c, 3),
                "min_conf": round(min_c, 3),
            })

    return report
