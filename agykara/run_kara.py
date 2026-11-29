#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agykara — End-to-End Japanese Karaoke Furigana & RhythmicaLyrics Timing CLI

Usage:
  python run_kara.py --audio <song.wav> --lyrics <song.txt> --out-dir <out_dir> [--vocals <vocals.wav>] [--copy]

Outputs inside <out_dir>:
  - vocals.wav           (cached MDX-Net Inst_HQ_5 + DeNoise-Lite isolated vocals)
  - <stem>_furigana.txt  (verified {漢字|かな} lyrics after acoustic disambiguation)
  - <stem>_rl.lrc        (ready to copy & paste into RhythmicaLyrics)
  - <stem>_qa.md         (QA & review report: disambiguations, low-conf lines, overlaps, ▨ pauses)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from align_engine import align_song, extract_vocal_features
from postprocess_rl import (
    PostProcessConfig,
    format_furigana_txt,
    format_rl_lrc,
    postprocess_song,
    render_qa_report,
    validate_rl_lrc,
)
from ruby_engine import parse_lyrics_file


def resolve_vocal_extract_script() -> Path:
    env_p = os.environ.get("VOCAL_EXTRACT_SCRIPT")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    bundled = Path(__file__).resolve().parent / "vocal_extract.py"
    if bundled.exists():
        return bundled
    return Path.home() / ".gemini" / "config" / "skills" / "vocal-extract" / "scripts" / "extract_vocals.py"


def copy_file_to_clipboard(path: Path) -> bool:
    system = platform.system()
    if system == "Windows":
        safe = str(path).replace("'", "''")
        ps = (
            "$ErrorActionPreference='Stop';"
            f"$txt = Get-Content -Raw -Encoding UTF8 -LiteralPath '{safe}';"
            "Set-Clipboard -Value $txt;"
            "$back = Get-Clipboard -Raw;"
            "if (($back -replace \"`r`n\", \"`n\") -eq ($txt -replace \"`r`n\", \"`n\")) { 'OK' } else { 'MISMATCH' }"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            return res.returncode == 0 and "OK" in (res.stdout or "")
        except Exception:
            return False

    txt = path.read_text(encoding="utf-8")
    candidates = [["pbcopy"]] if system == "Darwin" else [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]
    for cmd in candidates:
        if shutil.which(cmd[0]):
            try:
                res = subprocess.run(cmd, input=txt, text=True, encoding="utf-8", timeout=15)
                if res.returncode == 0:
                    return True
            except Exception:
                continue
    return False


def ensure_vocals(
    audio_path: Path,
    vocals_path: Path,
    mdx_model: str | None = None,
    denoise_model: str | None = None,
) -> Path:
    if vocals_path.exists() and vocals_path.stat().st_size > 1000:
        print(f"[run_kara] Reusing cached vocals: {vocals_path}", flush=True)
        return vocals_path
    script_path = resolve_vocal_extract_script()
    if not script_path.exists():
        raise FileNotFoundError(f"vocal_extract script not found: {script_path}")
    vocals_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run_kara] Extracting vocals via MDX-Net + DeNoise-Lite: {audio_path} -> {vocals_path}", flush=True)
    cmd = [
        sys.executable,
        str(script_path),
        str(audio_path),
        "--out-dir",
        str(vocals_path.parent),
        "--out-name",
        vocals_path.name,
    ]
    if mdx_model:
        cmd.extend(["--mdx-model", mdx_model])
    if denoise_model:
        cmd.extend(["--denoise-model", denoise_model])
    subprocess.run(cmd, check=True)
    return vocals_path


def main():
    parser = argparse.ArgumentParser(description="agykara — Japanese Karaoke Furigana & RhythmicaLyrics Aligner")
    parser.add_argument("--audio", required=True, help="Input audio file (.wav/.mp3/.flac)")
    parser.add_argument("--lyrics", required=True, help="Input lyrics text file (plain or {kanji|kana})")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--vocals", default=None, help="Optional path to pre-extracted clean vocals .wav")
    parser.add_argument("--mdx-model", default=None, help="Optional path to UVR-MDX-NET-Inst_HQ_5.onnx")
    parser.add_argument("--denoise-model", default=None, help="Optional path to UVR-DeNoise-Lite.pth")
    parser.add_argument("--overrides", default=None, help="Optional JSON reading overrides")
    parser.add_argument("--timing-overrides", default=None, help="Optional JSON Gemini timing & reading overrides")
    parser.add_argument("--no-auto-paren-space", action="store_true", help="Disable auto full-width space between (...) and lead text")
    parser.add_argument("--stem", default=None, help="Output filename stem (defaults to lyrics filename stem)")
    parser.add_argument("--no-side", action="store_true", help="Disable stereo side-channel chorus alignment")
    parser.add_argument("--copy", action="store_true", help="Copy final _rl.lrc to Windows clipboard")
    # Tunable timing rules
    parser.add_argument("--first-early-ms", type=float, default=50.0, help="Line-first char anticipation (ms)")
    parser.add_argument("--punct-ms", type=float, default=50.0, help="Leading/trailing symbol offset (ms)")
    parser.add_argument("--pause-ms", type=float, default=200.0, help="Mid-line pause threshold for ▨ (ms)")
    parser.add_argument("--tail-drop-db", type=float, default=9.5, help="Sustained dB drop to lock lead tail slope")
    parser.add_argument("--tail-knee-db", type=float, default=3.0, help="Backtrack dB target for lead release knee")
    parser.add_argument("--no-fuse", action="store_true", help="Disable auto-merging single-syllable diphthongs/long-vowels/hatsuon")
    args = parser.parse_args()

    t_all = time.time()
    audio_path = Path(args.audio).resolve()
    lyrics_path = Path(args.lyrics).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.stem or lyrics_path.stem

    vocals_path = Path(args.vocals).resolve() if args.vocals else (out_dir / "vocals.wav")
    timing_ov_path = Path(args.timing_overrides).resolve() if args.timing_overrides else None
    overrides_path = Path(args.overrides).resolve() if args.overrides else timing_ov_path
    timing_overrides = None
    if timing_ov_path and timing_ov_path.exists():
        timing_overrides = json.loads(timing_ov_path.read_text(encoding="utf-8"))

    print(f"=== agykara: {stem} ===", flush=True)
    # 1. Vocals
    vocals_path = ensure_vocals(
        audio_path,
        vocals_path,
        mdx_model=args.mdx_model,
        denoise_model=args.denoise_model,
    )

    # 2. Furigana & Tokenization (with automatic full-width space between (...) and lead text)
    orig_raw_lines = [l.rstrip("\r\n") for l in lyrics_path.read_text(encoding="utf-8-sig").splitlines()]
    parsed_lines, _ = parse_lyrics_file(
        lyrics_path,
        overrides_path=overrides_path,
        auto_space_parens=(not args.no_auto_paren_space),
    )
    raw_lines = [pl.raw_text for pl in parsed_lines]
    spaced_lines = [i + 1 for i, (a, b) in enumerate(zip(orig_raw_lines, raw_lines)) if a != b]
    if spaced_lines:
        print(f"[run_kara] Auto-inserted full-width space between (...) and lead on lines: {spaced_lines}", flush=True)
    non_blank_cnt = sum(not pl.is_blank for pl in parsed_lines)
    print(f"[run_kara] Parsed {len(parsed_lines)} lines ({non_blank_cnt} non-blank)", flush=True)

    # 3. Acoustic features (cached to features.pt) & alignment (+ optional Gemini overrides)
    cache_path = out_dir / "features.pt"
    vf = extract_vocal_features(vocals_path, cache_path=cache_path, compute_side=False)
    align_rep = align_song(
        parsed_lines,
        vf,
        timing_overrides=timing_overrides,
        vocals_path=vocals_path,
    )

    # 4. Post-processing (all 4 rules)
    cfg = PostProcessConfig(
        line_first_early_ms=args.first_early_ms,
        punct_offset_ms=args.punct_ms,
        pause_threshold_ms=args.pause_ms,
        tail_drop_detect_db=args.tail_drop_db,
        tail_knee_target_db=args.tail_knee_db,
        merge_fused_syllables=(not args.no_fuse),
    )
    qa = postprocess_song(
        parsed_lines,
        vf,
        cfg=cfg,
        vocals_path=vocals_path,
        fuse_overrides=(timing_overrides or {}).get("fuse_overrides"),
    )

    # 5. Format, Validate & Write Outputs
    lrc_text = format_rl_lrc(parsed_lines)
    val_errs = validate_rl_lrc(lrc_text, raw_lines, qa)

    lrc_path = out_dir / f"{stem}_rl.lrc"
    furi_path = out_dir / f"{stem}_furigana.txt"
    qa_path = out_dir / f"{stem}_qa.md"

    lrc_path.write_text(lrc_text, encoding="utf-8", newline="\n")
    furi_path.write_text(format_furigana_txt(parsed_lines), encoding="utf-8", newline="\n")
    qa_md = render_qa_report(stem, align_rep, qa, non_blank_cnt, lrc_path)
    qa_path.write_text(qa_md, encoding="utf-8", newline="\n")

    print(f"[run_kara] Wrote LRC      : {lrc_path}", flush=True)
    print(f"[run_kara] Wrote Furigana : {furi_path}", flush=True)
    print(f"[run_kara] Wrote QA Report: {qa_path}", flush=True)
    print(f"[run_kara] Validation     : {'PASS (0 errors)' if not val_errs else f'FAIL ({len(val_errs)} errors)'}", flush=True)
    if val_errs:
        for e in val_errs[:10]:
            print(f"  [VAL ERR] {e}", flush=True)

    if args.copy and not val_errs:
        ok = copy_file_to_clipboard(lrc_path)
        print(f"[run_kara] Clipboard copy : {'OK' if ok else 'FAILED'}", flush=True)

    print(f"=== Done in {time.time()-t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
