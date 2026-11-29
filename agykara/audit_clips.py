#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audit_clips.py — Gemini Multimodal Overlap Audit & Verification Helper (agykara)

Subcommands:
  1. export : Run initial alignment (reusing cached features.pt), cluster all lines
              containing parentheses, overlaps, or low confidence into compact audit zones,
              and export short 16kHz mid/side/vocals clips + 50ms Mid/Side dB rulers.
  2. micro  : Export an arbitrary zoomed clip [t0, t1] (e.g. 0.8s..3s) + print a 25ms/50ms
              Mid/Side energy ruler directly to stdout for pinpoint boundary verification.
  3. verify : Run full alignment with --timing-overrides and print a compact per-subphrase
              QA summary (start..end, dur, ms/mora, conf, gap/overlap) for rapid auditing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

from align_engine import (
    _flatten_line_tokens,
    _split_line_into_subphrases,
    align_song,
    extract_vocal_features,
)
from postprocess_rl import PostProcessConfig, format_rl_lrc, postprocess_song, validate_rl_lrc
from ruby_engine import ParsedLine, parse_lyrics_file


def fmt_ts(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def build_ruler_text(
    mid: np.ndarray,
    side: np.ndarray,
    sr: int,
    t0: float,
    t1: float,
    step: float = 0.05,
    anchors: Optional[List[Tuple[float, str]]] = None,
) -> str:
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(mid), int(round(t1 * sr)))
    m = mid[i0:i1]
    s = side[i0:i1]
    hop = max(1, int(round(step * sr)))
    win = max(hop, int(round(0.025 * sr)))
    if len(m) < win:
        return "(clip too short)\n"
    m_rms = librosa.feature.rms(y=m, frame_length=win, hop_length=hop, center=False)[0]
    s_rms = librosa.feature.rms(y=s, frame_length=win, hop_length=hop, center=False)[0]
    m_db = 20.0 * np.log10(m_rms + 1e-6)
    s_db = 20.0 * np.log10(s_rms + 1e-6)

    anchor_by_bin: Dict[int, List[str]] = {}
    if anchors:
        for at, label in anchors:
            if t0 - step <= at <= t1 + step:
                bi = int(round((at - t0) / step))
                anchor_by_bin.setdefault(bi, []).append(label)

    lines = [
        f"Ruler [{fmt_ts(t0)} .. {fmt_ts(t1)}] ({t0:.2f}s..{t1:.2f}s, step={int(round(step*1000))}ms)",
        f"{'Time':>8s} {'Sec':>6s} | {'Mid':>5s} {'Side':>5s} {'S-M':>5s} | {'Mid':<16s} | {'Side':<16s} | Markers",
    ]
    for k in range(len(m_db)):
        t = t0 + k * step
        md, sd = float(m_db[k]), float(s_db[k])
        diff = sd - md
        mb = "#" * max(0, min(16, int((md + 50.0) / 2.6)))
        sb = "=" * max(0, min(16, int((sd + 50.0) / 2.6)))
        tags = []
        if sd > -27.0 and diff > -8.0:
            tags.append("SIDE!")
        elif md < -30.0:
            tags.append("dip")
        if k in anchor_by_bin:
            tags.extend(anchor_by_bin[k])
        lines.append(
            f"{fmt_ts(t):>8s} {t:6.2f} | {md:5.1f} {sd:5.1f} {diff:+5.1f} | {mb:<16s} | {sb:<16s} | {' ; '.join(tags)}"
        )
    return "\n".join(lines) + "\n"


def save_audio_bundle(
    data: np.ndarray,
    sr: int,
    t0: float,
    t1: float,
    out_dir: Path,
    prefix: str,
    save_stereo: bool = False,
    mix_path: Optional[Path] = None,
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(data), int(round(t1 * sr)))
    seg = data[i0:i1]
    if seg.shape[1] >= 2:
        mid = 0.5 * (seg[:, 0] + seg[:, 1])
        side = 0.5 * (seg[:, 0] - seg[:, 1])
    else:
        mid = seg[:, 0]
        side = np.zeros_like(mid)

    m16 = librosa.resample(mid, orig_sr=sr, target_sr=16000).astype(np.float32)
    s16 = librosa.resample(side, orig_sr=sr, target_sr=16000).astype(np.float32)
    pk_s = float(np.max(np.abs(s16))) + 1e-6
    s16_norm = np.clip(s16 * min(4.0, 0.85 / pk_s), -1.0, 1.0)

    paths: Dict[str, str] = {}
    p_mid = out_dir / f"{prefix}_mid.wav"
    p_side = out_dir / f"{prefix}_side.wav"
    sf.write(str(p_mid), m16, 16000, subtype="PCM_16")
    sf.write(str(p_side), s16_norm, 16000, subtype="PCM_16")
    paths["mid"] = str(p_mid)
    paths["side"] = str(p_side)

    if mix_path is not None and mix_path.exists():
        minfo = sf.info(str(mix_path))
        msr = minfo.samplerate
        mi0 = max(0, int(round(t0 * msr)))
        mi1 = min(minfo.frames, int(round(t1 * msr)))
        if mi1 > mi0:
            mseg, _ = sf.read(str(mix_path), start=mi0, stop=mi1, dtype="float32", always_2d=True)
            mm = 0.5 * (mseg[:, 0] + mseg[:, 1]) if mseg.shape[1] >= 2 else mseg[:, 0]
            mm16 = librosa.resample(mm, orig_sr=msr, target_sr=16000).astype(np.float32)
            p_mix = out_dir / f"{prefix}_mix.wav"
            sf.write(str(p_mix), mm16, 16000, subtype="PCM_16")
            paths["mix"] = str(p_mix)

    if save_stereo and seg.shape[1] >= 2:
        l16 = librosa.resample(seg[:, 0], orig_sr=sr, target_sr=16000).astype(np.float32)
        r16 = librosa.resample(seg[:, 1], orig_sr=sr, target_sr=16000).astype(np.float32)
        p_st = out_dir / f"{prefix}_vocals.wav"
        sf.write(str(p_st), np.stack([l16, r16], axis=1), 16000, subtype="PCM_16")
        paths["vocals"] = str(p_st)
    return paths


def _line_time_bounds(pl: ParsedLine) -> Tuple[float, float, float]:
    starts, ends, confs = [], [], []
    for it in pl.items:
        if it.kind in ("kanji", "kana", "eng") and it.starts_ms:
            starts.append(it.starts_ms[0] / 1000.0)
            ends.append(it.ends_ms[-1] / 1000.0)
            confs.extend(it.confs)
    if not starts:
        return 0.0, 0.0, 0.0
    return min(starts), max(ends), float(np.mean(confs)) if confs else 0.0


def cmd_export(args) -> None:
    out_dir = Path(args.out_dir).resolve()
    vocals_path = Path(args.vocals).resolve() if args.vocals else (out_dir / "vocals.wav")
    lyrics_path = Path(args.lyrics).resolve()
    cache_path = out_dir / "features.pt"
    audit_dir = out_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    timing_overrides = None
    ov_path = Path(args.timing_overrides).resolve() if args.timing_overrides else None
    if ov_path and ov_path.exists():
        timing_overrides = json.loads(ov_path.read_text(encoding="utf-8"))

    parsed_lines, _ = parse_lyrics_file(lyrics_path, overrides_path=ov_path)
    vf = extract_vocal_features(vocals_path, cache_path=cache_path, compute_side=False)
    rep = align_song(parsed_lines, vf, timing_overrides=timing_overrides, vocals_path=vocals_path)

    non_blank = [pl for pl in parsed_lines if not pl.is_blank and any(it.starts_ms for it in pl.items)]
    low_set = {r["line"] for r in rep.low_conf_lines}

    # Flag every line with parentheses OR low confidence
    flagged_pos: List[int] = []
    for pos, pl in enumerate(non_blank):
        ln = pl.line_idx + 1
        if pl.has_parens or ln in low_set:
            flagged_pos.append(pos)

    if not flagged_pos:
        print("[audit_clips] No paren or low-conf lines flagged!")
        return

    # Cluster nearby flagged positions into compact zones (gap <= 1 non-blank line AND time span <= max_zone_sec)
    zones_pos: List[List[int]] = []
    cur: List[int] = [flagged_pos[0]]
    for p in flagged_pos[1:]:
        prev_p = cur[-1]
        z_start = _line_time_bounds(non_blank[cur[0]])[0]
        p_end = _line_time_bounds(non_blank[p])[1]
        prev_end = _line_time_bounds(non_blank[prev_p])[1]
        p_start = _line_time_bounds(non_blank[p])[0]
        if (p - prev_p <= 2) and (p_start - prev_end <= 3.5) and (p_end - z_start <= args.max_zone_sec):
            cur.append(p)
        else:
            zones_pos.append(cur)
            cur = [p]
    zones_pos.append(cur)

    data, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
    mid = 0.5 * (data[:, 0] + data[:, 1]) if data.shape[1] >= 2 else data[:, 0]
    side = 0.5 * (data[:, 0] - data[:, 1]) if data.shape[1] >= 2 else np.zeros_like(mid)

    manifest = {"vocals": str(vocals_path), "lyrics": str(lyrics_path), "zones": []}
    for zi, z_list in enumerate(zones_pos, 1):
        p0, p1 = z_list[0], z_list[-1]
        l_start = non_blank[p0].line_idx + 1
        l_end = non_blank[p1].line_idx + 1
        # Include all non-blank lines from p0..p1
        zone_pls = non_blank[p0 : p1 + 1]
        t0 = max(0.0, min(_line_time_bounds(pl)[0] for pl in zone_pls) - args.pad_sec)
        t1 = min(vf.duration_sec, max(_line_time_bounds(pl)[1] for pl in zone_pls) + args.pad_sec)
        # Keep adjacent boundary anchors inside window if close
        if p0 > 0:
            prev_e = _line_time_bounds(non_blank[p0 - 1])[1]
            if prev_e > t0:
                t0 = max(0.0, min(t0, prev_e - 0.35))
        if p1 + 1 < len(non_blank):
            nxt_s = _line_time_bounds(non_blank[p1 + 1])[0]
            if nxt_s < t1:
                t1 = min(vf.duration_sec, max(t1, nxt_s + 0.35))

        prefix = f"zone_{zi:02d}_L{l_start}_L{l_end}"
        mix_p = Path(args.mix).resolve() if getattr(args, "mix", None) else None
        audio_paths = save_audio_bundle(data, sr, t0, t1, audit_dir, prefix, save_stereo=args.save_stereo, mix_path=mix_p)

        anchors: List[Tuple[float, str]] = []
        sub_summary = []
        for pl in zone_pls:
            sps = _split_line_into_subphrases(pl)
            for spi, (is_p, idxs) in enumerate(sps):
                s_ms = pl.items[idxs[0]].starts_ms[0]
                e_ms = pl.items[idxs[-1]].ends_ms[-1]
                confs = [c for ii in idxs for c in pl.items[ii].confs]
                mc = float(np.mean(confs)) if confs else 0.0
                txt = "".join(pl.items[ii].surface for ii in idxs)
                n_mora = sum(max(1, len(pl.items[ii].morae)) for ii in idxs)
                tag = f"L{pl.line_idx+1}#{spi}{'(P)' if is_p else ''} {txt[:8]}"
                anchors.append((s_ms / 1000.0, f"START:{tag}"))
                sub_summary.append({
                    "line": pl.line_idx + 1,
                    "subphrase": spi,
                    "in_parens": is_p,
                    "n_tokens": n_mora,
                    "text": txt,
                    "start_sec": round(s_ms / 1000.0, 2),
                    "end_sec": round(e_ms / 1000.0, 2),
                    "conf": round(mc, 3),
                })

        ruler_txt = build_ruler_text(mid, side, sr, t0, t1, step=args.step_sec, anchors=anchors)
        ruler_path = audit_dir / f"{prefix}_ruler.txt"
        ruler_path.write_text(ruler_txt, encoding="utf-8", newline="\n")

        z_entry = {
            "zone": zi,
            "prefix": prefix,
            "lines": f"L{l_start}-L{l_end}",
            "t0": round(t0, 2),
            "t1": round(t1, 2),
            "dur_sec": round(t1 - t0, 2),
            "audio": audio_paths,
            "ruler": str(ruler_path),
            "subphrases": sub_summary,
        }
        manifest["zones"].append(z_entry)
        print(
            f"[Zone {zi:02d}] {z_entry['lines']:9s} | {fmt_ts(t0)}..{fmt_ts(t1)} ({t1-t0:4.1f}s) | "
            f"{len(sub_summary):2d} subphrases -> {prefix}",
            flush=True,
        )

    man_path = audit_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(f"[audit_clips] Exported {len(zones_pos)} zones -> {man_path}", flush=True)


def cmd_micro(args) -> None:
    vocals_path = Path(args.vocals).resolve()
    out_dir = Path(args.out_dir).resolve()
    data, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
    mid = 0.5 * (data[:, 0] + data[:, 1]) if data.shape[1] >= 2 else data[:, 0]
    side = 0.5 * (data[:, 0] - data[:, 1]) if data.shape[1] >= 2 else np.zeros_like(mid)
    t0, t1 = float(args.t0), float(args.t1)
    mix_p = Path(args.mix).resolve() if getattr(args, "mix", None) else None
    paths = save_audio_bundle(data, sr, t0, t1, out_dir, args.name, save_stereo=args.save_stereo, mix_path=mix_p)
    print("Saved:", json.dumps(paths, ensure_ascii=False))
    if not args.no_ruler:
        print(build_ruler_text(mid, side, sr, t0, t1, step=args.step_sec))


def cmd_verify(args) -> None:
    out_dir = Path(args.out_dir).resolve()
    vocals_path = Path(args.vocals).resolve() if args.vocals else (out_dir / "vocals.wav")
    lyrics_path = Path(args.lyrics).resolve()
    cache_path = out_dir / "features.pt"
    ov_path = Path(args.timing_overrides).resolve() if args.timing_overrides else None
    timing_overrides = json.loads(ov_path.read_text(encoding="utf-8")) if (ov_path and ov_path.exists()) else None

    parsed_lines, _ = parse_lyrics_file(lyrics_path, overrides_path=ov_path)
    raw_lines = [pl.raw_text for pl in parsed_lines]
    vf = extract_vocal_features(vocals_path, cache_path=cache_path, compute_side=False)
    rep = align_song(parsed_lines, vf, timing_overrides=timing_overrides, vocals_path=vocals_path)
    qa = postprocess_song(parsed_lines, vf, cfg=PostProcessConfig())
    lrc = format_rl_lrc(parsed_lines)
    errs = validate_rl_lrc(lrc, raw_lines, qa)

    ov_set = {(o["line"], o["subphrase"]) for o in rep.overrides_applied}
    print(f"Validation: {'PASS (0 errors)' if not errs else f'FAIL ({len(errs)} errors)'}")
    for e in errs[:10]:
        print("  ERR:", e)
    print(f"Overrides applied: {len(rep.overrides_applied)} | Mid-line ▨: {len(qa.inserted_pauses)} | Anomalies: {len(qa.anomalies)}")
    print(f"\n{'Line':>4s} {'SP':>2s} {'Role':>5s} {'Ov':>2s} | {'Start..End':>17s} {'Dur':>5s} {'ms/m':>5s} {'Conf':>5s} | Text")
    for pl in parsed_lines:
        if pl.is_blank:
            continue
        sps = _split_line_into_subphrases(pl)
        for spi, (is_p, idxs) in enumerate(sps):
            ln = pl.line_idx + 1
            if not args.all and not is_p and not pl.has_parens and (ln, spi) not in ov_set:
                continue
            s_ms = pl.items[idxs[0]].starts_ms[0]
            e_ms = pl.items[idxs[-1]].ends_ms[-1]
            dur = e_ms - s_ms
            n_m = sum(max(1, len(pl.items[ii].morae)) for ii in idxs)
            mpm = dur / max(1, n_m)
            confs = [c for ii in idxs for c in pl.items[ii].confs]
            mc = float(np.mean(confs)) if confs else 0.0
            txt = "".join(pl.items[ii].surface for ii in idxs)
            flag = "!!" if (mpm < 65 or mpm > 650 or dur > 4500) else ""
            print(
                f"L{ln:3d} #{spi:<1d} {'PAREN' if is_p else 'LEAD ':5s} {'*' if (ln, spi) in ov_set else ' ':>2s} | "
                f"{fmt_ts(s_ms/1000)}..{fmt_ts(e_ms/1000)} {dur/1000:4.2f}s {mpm:5.0f} {mc:5.3f} | {txt} {flag}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="agykara Gemini Multimodal Audit Helper")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export compact audio clips + Mid/Side rulers for all overlap/low-conf zones")
    p_exp.add_argument("--lyrics", required=True)
    p_exp.add_argument("--out-dir", required=True)
    p_exp.add_argument("--vocals", default=None)
    p_exp.add_argument("--mix", default=None, help="Optional original full-mix audio to also export *_mix.wav reference clips")
    p_exp.add_argument("--timing-overrides", default=None)
    p_exp.add_argument("--max-zone-sec", type=float, default=14.0)
    p_exp.add_argument("--pad-sec", type=float, default=0.5)
    p_exp.add_argument("--step-sec", type=float, default=0.05)
    p_exp.add_argument("--save-stereo", action="store_true")
    p_exp.set_defaults(func=cmd_export)

    p_mic = sub.add_parser("micro", help="Export a short zoomed clip [t0, t1] + print Mid/Side ruler")
    p_mic.add_argument("--vocals", required=True)
    p_mic.add_argument("--mix", default=None, help="Optional original full-mix audio to also export *_mix.wav")
    p_mic.add_argument("--out-dir", required=True)
    p_mic.add_argument("--t0", type=float, required=True)
    p_mic.add_argument("--t1", type=float, required=True)
    p_mic.add_argument("--name", required=True)
    p_mic.add_argument("--step-sec", type=float, default=0.05)
    p_mic.add_argument("--save-stereo", action="store_true")
    p_mic.add_argument("--no-ruler", action="store_true")
    p_mic.set_defaults(func=cmd_micro)

    p_ver = sub.add_parser("verify", help="Verify alignment with timing overrides and print per-subphrase metrics")
    p_ver.add_argument("--lyrics", required=True)
    p_ver.add_argument("--out-dir", required=True)
    p_ver.add_argument("--vocals", default=None)
    p_ver.add_argument("--timing-overrides", default=None)
    p_ver.add_argument("--all", action="store_true")
    p_ver.set_defaults(func=cmd_verify)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
