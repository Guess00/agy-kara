#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agykara Smart Installer (Zero External Dependencies)

Designed for both Antigravity Gemini automated installation and interactive CLI use:
1. Detects existing UVR5 vocal separation models on the user's machine before downloading
   anything from GitHub (`UVR-MDX-NET-Inst_HQ_5.onnx` and `UVR-DeNoise-Lite.pth`).
2. Downloads ONLY missing model files from the repository when not found locally.
3. Checks/installs Python dependencies (`requirements.txt` + NLTK `cmudict`).
4. Prompts (or accepts CLI flags) for optional Lin-K Lyrics Hi-Res MKV muxing setup.
5. Installs the unified `agykara` skill (karaoke alignment + vocal extraction + optional
   Lin-K muxing) into `~/.gemini/config/skills/agykara/` (or `--skills-dir`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent
CODE_ROOT = REPO_ROOT / "agykara"
SKILL_TEMPLATE_PATH = REPO_ROOT / "skill" / "SKILL.md"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"
DEFAULT_SKILLS_DIR = Path.home() / ".gemini" / "config" / "skills" / "agykara"
DEFAULT_RAW_BASE = "https://raw.githubusercontent.com/Guess00/agy-kara/main/models"

MODEL_SPECS: Dict[str, Dict[str, object]] = {
    "mdx": {
        "filename": "UVR-MDX-NET-Inst_HQ_5.onnx",
        "min_bytes": 40_000_000,
        "label": "MDX-Net Inst_HQ_5 (Vocal/Instrumental Separation)",
    },
    "denoise": {
        "filename": "UVR-DeNoise-Lite.pth",
        "min_bytes": 10_000_000,
        "label": "VR DeNoise-Lite (Vocal Residual Cleanup)",
    },
}

REQUIRED_IMPORTS: List[Tuple[str, str]] = [
    ("torch", "torch"),
    ("torchaudio", "torchaudio"),
    ("onnxruntime", "onnxruntime"),
    ("librosa", "librosa"),
    ("soundfile", "soundfile"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("jaconv", "jaconv"),
    ("janome", "Janome"),
    ("pykakasi", "pykakasi"),
    ("pyphen", "pyphen"),
    ("nltk", "nltk"),
]


def _is_valid_model(path: Path, min_bytes: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= min_bytes
    except OSError:
        return False


def _bounded_find(root: Path, targets_lower: Dict[str, str], max_depth: int = 4) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    if not root.exists() or not root.is_dir():
        return found
    root_depth = len(root.parts)
    for cur_dir, dirs, files in os.walk(root):
        cur_path = Path(cur_dir)
        depth = len(cur_path.parts) - root_depth
        if depth >= max_depth:
            dirs[:] = []
        # Prune noisy system/hidden folders
        dirs[:] = [
            d for d in dirs
            if not d.startswith(".")
            and d.lower() not in {"__pycache__", "node_modules", "windows", "programdata", "$recycle.bin", "system volume information"}
        ]
        for fname in files:
            low = fname.lower()
            if low in targets_lower and targets_lower[low] not in found:
                kind = targets_lower[low]
                cand = cur_path / fname
                if _is_valid_model(cand, int(MODEL_SPECS[kind]["min_bytes"])):
                    found[kind] = cand.resolve()
        if len(found) == len(targets_lower):
            break
    return found


def _candidate_model_dirs(extra_dirs: Iterable[str]) -> List[Tuple[Path, str]]:
    """Return ordered list of (directory, source_tag) to scan for UVR5 models."""
    dirs: List[Tuple[Path, str]] = []
    seen = set()

    def add(p: Path, tag: str):
        try:
            key = str(p.expanduser().resolve()).lower()
        except OSError:
            return
        if key not in seen and p.expanduser().exists():
            seen.add(key)
            dirs.append((p.expanduser().resolve(), tag))

    # 1. Explicit user-supplied search dirs
    for d in extra_dirs:
        if d:
            add(Path(d), "user_dir")

    # 2. Existing agykara_config.json model parent directories
    for cfg_path in [
        REPO_ROOT / "agykara_config.json",
        DEFAULT_SKILLS_DIR / "agykara_config.json",
    ]:
        if cfg_path.exists():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                for key in ("mdx_model", "denoise_model"):
                    val = cfg.get(key)
                    if isinstance(val, str) and val.strip():
                        p = Path(val).expanduser()
                        if p.exists():
                            add(p.parent, "config")
            except Exception:
                pass

    # 3. Existing Antigravity skills & common audio-separator caches
    home = Path.home()
    add(home / ".gemini" / "config" / "skills" / "vocal-extract" / "resources" / "models", "local_skill")
    add(home / ".gemini" / "config" / "skills" / "agykara" / "models", "local_skill")
    add(home / ".cache" / "audio-separator", "local_cache")
    add(home / "audio-separator-models", "local_cache")

    # 4. OS-specific UVR5 installation paths
    system = platform.system()
    if system == "Windows":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))
        roaming_app = Path(os.environ.get("APPDATA", str(home / "AppData" / "Roaming")))
        for base in [
            local_app / "Programs" / "Ultimate Vocal Remover" / "models",
            local_app / "Ultimate Vocal Remover" / "models",
            roaming_app / "Ultimate Vocal Remover" / "models",
            Path(r"C:\Program Files\Ultimate Vocal Remover\models"),
            Path(r"C:\Program Files (x86)\Ultimate Vocal Remover\models"),
            home / "Ultimate Vocal Remover" / "models",
        ]:
            add(base, "local_uvr")

        # Fast top-2-level probe on common drives for UVR5 / audio-separator folders
        uvr_keywords = ("ultimate vocal remover", "uvr5", "uvr", "audio-separator")
        for drive in ("C:", "D:", "E:", "F:", "G:"):
            root = Path(drive + "\\")
            if not root.exists():
                continue
            try:
                entries = list(root.iterdir())
            except OSError:
                continue
            for ent in entries:
                if not ent.is_dir():
                    continue
                name_low = ent.name.lower()
                if any(k in name_low for k in uvr_keywords):
                    add(ent / "models" if (ent / "models").is_dir() else ent, "local_uvr")
                elif name_low in ("program files", "program files (x86)", "programs", "software", "tools", "apps", "ai", "audio", "music"):
                    try:
                        for sub in ent.iterdir():
                            if sub.is_dir() and any(k in sub.name.lower() for k in uvr_keywords):
                                add(sub / "models" if (sub / "models").is_dir() else sub, "local_uvr")
                    except OSError:
                        continue
    elif system == "Darwin":
        add(Path("/Applications/Ultimate Vocal Remover.app/Contents/Resources/models"), "local_uvr")
        add(home / "Library" / "Application Support" / "Ultimate Vocal Remover" / "models", "local_uvr")
    else:
        add(home / ".local" / "share" / "Ultimate Vocal Remover" / "models", "local_uvr")
        add(Path("/opt/Ultimate Vocal Remover/models"), "local_uvr")

    # 5. Repository local models/ directory (present if user did full git clone or already downloaded)
    add(REPO_ROOT / "models", "repo")

    return dirs


def detect_models(
    search_dirs: Iterable[str] = (),
    explicit_mdx: Optional[str] = None,
    explicit_denoise: Optional[str] = None,
) -> Dict[str, Dict[str, object]]:
    result: Dict[str, Dict[str, object]] = {
        kind: {
            "filename": str(spec["filename"]),
            "path": None,
            "size_mb": 0.0,
            "source": "missing",
        }
        for kind, spec in MODEL_SPECS.items()
    }

    # Explicit overrides first
    for kind, override in (("mdx", explicit_mdx), ("denoise", explicit_denoise)):
        if override:
            p = Path(override).expanduser().resolve()
            if _is_valid_model(p, int(MODEL_SPECS[kind]["min_bytes"])):
                result[kind] = {
                    "filename": str(MODEL_SPECS[kind]["filename"]),
                    "path": str(p),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                    "source": "explicit",
                }
            else:
                raise FileNotFoundError(f"Explicit {kind} model path is missing or invalid: {p}")

    remaining = {
        str(MODEL_SPECS[k]["filename"]).lower(): k
        for k, info in result.items()
        if info["source"] == "missing"
    }
    if not remaining:
        return result

    for directory, tag in _candidate_model_dirs(search_dirs):
        hits = _bounded_find(directory, remaining, max_depth=4)
        for kind, found_path in hits.items():
            result[kind] = {
                "filename": str(MODEL_SPECS[kind]["filename"]),
                "path": str(found_path),
                "size_mb": round(found_path.stat().st_size / (1024 * 1024), 2),
                "source": tag,
            }
            remaining.pop(str(MODEL_SPECS[kind]["filename"]).lower(), None)
        if not remaining:
            break

    return result


def download_file(url: str, dest: Path, min_bytes: int) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"[download] Fetching {dest.name} from {url} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "agykara-installer/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as fout:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            last_pct = -10
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                fout.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 10 or pct == 100:
                        last_pct = pct
                        print(
                            f"  {dest.name}: {pct}% ({downloaded / 1048576:.1f} / {total / 1048576:.1f} MB)",
                            flush=True,
                        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if part.exists():
            part.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {url}: {exc}") from exc

    if not _is_valid_model(part, min_bytes):
        size_mb = part.stat().st_size / 1048576 if part.exists() else 0.0
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {dest.name} looks incomplete ({size_mb:.2f} MB).")

    os.replace(part, dest)
    return dest.resolve()


def download_missing_models(
    model_info: Dict[str, Dict[str, object]],
    raw_base: str = DEFAULT_RAW_BASE,
) -> Dict[str, Dict[str, object]]:
    models_dir = REPO_ROOT / "models"
    for kind, info in model_info.items():
        if info["source"] != "missing":
            continue
        filename = str(MODEL_SPECS[kind]["filename"])
        min_bytes = int(MODEL_SPECS[kind]["min_bytes"])
        dest = models_dir / filename
        url = f"{raw_base.rstrip('/')}/{filename}"
        saved = download_file(url, dest, min_bytes)
        model_info[kind] = {
            "filename": filename,
            "path": str(saved),
            "size_mb": round(saved.stat().st_size / (1024 * 1024), 2),
            "source": "downloaded",
        }
    return model_info


def check_dependencies() -> Dict[str, object]:
    missing_pkgs: List[str] = []
    for mod_name, pip_name in REQUIRED_IMPORTS:
        if importlib.util.find_spec(mod_name) is None:
            missing_pkgs.append(pip_name)

    cmudict_ok = False
    if "nltk" not in missing_pkgs:
        try:
            import nltk  # type: ignore

            nltk.data.find("corpora/cmudict")
            cmudict_ok = True
        except Exception:
            cmudict_ok = False

    ffmpeg_path = shutil.which("ffmpeg")
    return {
        "python": sys.executable,
        "python_version": platform.python_version(),
        "missing_packages": missing_pkgs,
        "cmudict_ready": cmudict_ok,
        "ffmpeg": ffmpeg_path,
    }


def install_dependencies() -> None:
    print(f"[deps] Installing Python packages from {REQUIREMENTS_PATH} ...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(REQUIREMENTS_PATH)],
        check=True,
    )
    print("[deps] Ensuring NLTK cmudict corpus is downloaded ...", flush=True)
    subprocess.run(
        [sys.executable, "-c", "import nltk; nltk.download('cmudict', quiet=True)"],
        check=True,
    )


def build_link_lyrics_section(link_lyrics_exe: Optional[str], ffmpeg_dir: Optional[str]) -> str:
    if link_lyrics_exe:
        ff_flag = f' `\n        --ffmpeg-dir "{ffmpeg_dir}"' if ffmpeg_dir else ""
        ffprobe_cmd = f'"{Path(ffmpeg_dir) / "ffprobe.exe"}"' if ffmpeg_dir else "ffprobe"
        tmpl = """## Hi-Res On/Off Vocal 封装 Workflow ("封装")

Whenever the user asks to **「封装」** a song (e.g., `"封装"`, `"封装一下"`, `"<歌名> 封装"`), automatically produce **both** `on_vocal.mkv` and `off_vocal.mkv` in `<song_dir>` from `<stem>_yurika出力.mp4` and `<stem>.wav`:

1. **Locate Inputs in `<song_dir>`**:
   - **Video**: `<song_dir>\\<stem>_yurika出力.mp4` (must exist; if missing, ask the user before proceeding).
   - **On-Vocal Audio**: `<song_dir>\\<stem>.wav` (or lossless `.flac`/`.wav` explicitly provided).
   - **Off-Vocal Audio**:
     - First check `<song_dir>` for an existing instrumental/off-vocal track (`<stem>_Instrumental.wav`, `*off*.wav`, `*inst*.wav`, `*off*.flac`, `*inst*.flac`). If found, reuse it directly and skip Step 2.
     - Also check `{{OUTPUT_ROOT}}\\<stem>\\<stem>_Instrumental.wav`; if already generated there, copy it into `<song_dir>\\<stem>_Instrumental.wav` and reuse it.
2. **Generate Off-Vocal Track via UVR5 `Inst_HQ_5` (when no off-vocal exists)**:
   - Run `vocal_extract.py` in MDX-Net-only mode with `--keep-inst --compensate 1.0` (~5–6 min CPU; run asynchronously in background with `NotificationTimeoutSeconds: 600`), writing temporary vocal output into `{{OUTPUT_ROOT}}\\<stem>` so `<song_dir>` stays clean and cached `vocals.wav` is untouched:
     ```powershell
     $env:PYTHONUTF8 = '1'
     [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
     $py = '{{PYTHON_EXE}}'
     $ve = '{{CODE_ROOT}}\\vocal_extract.py'
     $out = "{{OUTPUT_ROOT}}\\<stem>"
     & $py $ve "<song_dir>\\<stem>.wav" --out-dir $out --out-name "_tmp_mdx_vocals.wav" --no-denoise --keep-inst --compensate 1.0
     if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
     Remove-Item -LiteralPath "$out\\_tmp_mdx_vocals.wav" -ErrorAction SilentlyContinue
     Copy-Item -LiteralPath "$out\\<stem>_Instrumental.wav" -Destination "<song_dir>\\<stem>_Instrumental.wav" -Force
     ```
3. **Mux Both `on_vocal.mkv` and `off_vocal.mkv` via `Lin-K Lyrics.exe` Headless CLI**:
   - **CRITICAL**: Always pipe `| Out-Host` in PowerShell so PowerShell waits synchronously for the Windows GUI-subsystem executable to finish FLAC encoding and MKV muxing before exiting!
   - Omit `--output-name-mode` to respect user's `settings.json` (`fixed` → `on_vocal.mkv` & `off_vocal.mkv`):
     ```powershell
     & "__LINK_LYRICS_EXE__" `
       --video "<song_dir>\\<stem>_yurika出力.mp4" `
       --on-audio "<song_dir>\\<stem>.wav" `
       --off-audio "<song_dir>\\<stem>_Instrumental.wav" `
       --output-dir "<song_dir>"__FF_FLAG__ | Out-Host
     ```
4. **Verify Both Outputs**:
   - Confirm `<song_dir>\\on_vocal.mkv` and `<song_dir>\\off_vocal.mkv` both exist with non-zero sizes and inspect streams via `__FFPROBE_CMD__` (`h264` copied video + `flac` audio, duration matching `<stem>_yurika出力.mp4`).
   - Report clickable `file:///` links for `on_vocal.mkv`, `off_vocal.mkv`, and `<stem>_Instrumental.wav` with sizes and stream summaries."""
        return (
            tmpl.replace("__LINK_LYRICS_EXE__", link_lyrics_exe)
            .replace("__FF_FLAG__", ff_flag)
            .replace("__FFPROBE_CMD__", ffprobe_cmd)
        )

    return """## Optional Extension: Hi-Res On/Off Vocal 封装 (Lin-K Lyrics)

`Lin-K Lyrics` is currently **not configured** (installed as an optional extension).

- If the user asks to **「封装」** (`on_vocal.mkv` / `off_vocal.mkv`), ask whether they have installed **Lin-K Lyrics** and ask for the path to `Lin-K Lyrics.exe` (and optional FFmpeg `bin` directory).
- Once provided, enable it permanently by running:
  ```powershell
  & '{{PYTHON_EXE}}' '{{REPO_ROOT}}\\install.py' --link-lyrics-exe "<path-to-Lin-K Lyrics.exe>" [--ffmpeg-dir "<path-to-ffmpeg-bin>"]
  ```
- Without Lin-K Lyrics, you can still generate the off-vocal instrumental track via `vocal_extract.py "<song.wav>" --no-denoise --keep-inst --compensate 1.0` and mux manually with FFmpeg if needed."""


def render_and_install_skill(
    skills_dir: Path,
    model_info: Dict[str, Dict[str, object]],
    link_lyrics_exe: Optional[str],
    ffmpeg_dir: Optional[str],
) -> Tuple[Path, Path]:
    if not SKILL_TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Skill template not found: {SKILL_TEMPLATE_PATH}")

    skills_dir.mkdir(parents=True, exist_ok=True)
    output_root = REPO_ROOT / "output"

    config_data = {
        "repo_root": str(REPO_ROOT),
        "code_root": str(CODE_ROOT),
        "output_root": str(output_root),
        "python_exe": sys.executable,
        "mdx_model": model_info["mdx"]["path"],
        "denoise_model": model_info["denoise"]["path"],
        "link_lyrics_exe": link_lyrics_exe,
        "ffmpeg_dir": ffmpeg_dir,
    }

    repo_cfg_path = REPO_ROOT / "agykara_config.json"
    skill_cfg_path = skills_dir / "agykara_config.json"
    cfg_text = json.dumps(config_data, ensure_ascii=False, indent=2) + "\n"
    repo_cfg_path.write_text(cfg_text, encoding="utf-8", newline="\n")
    skill_cfg_path.write_text(cfg_text, encoding="utf-8", newline="\n")

    link_section = build_link_lyrics_section(link_lyrics_exe, ffmpeg_dir)
    template = SKILL_TEMPLATE_PATH.read_text(encoding="utf-8")
    # Strip first-time setup banner once installed with real local paths
    start_tag = "<!-- FIRST_TIME_SETUP_START -->"
    end_tag = "<!-- FIRST_TIME_SETUP_END -->"
    if start_tag in template and end_tag in template:
        pre, rest = template.split(start_tag, 1)
        _, post = rest.split(end_tag, 1)
        template = pre.rstrip() + "\n\n" + post.lstrip()
    rendered = template.replace("{{LINK_LYRICS_SECTION}}", link_section)

    replacements = {
        "{{PYTHON_EXE}}": sys.executable,
        "{{REPO_ROOT}}": str(REPO_ROOT),
        "{{CODE_ROOT}}": str(CODE_ROOT),
        "{{OUTPUT_ROOT}}": str(output_root),
        "{{MDX_MODEL_PATH}}": str(model_info["mdx"]["path"] or (REPO_ROOT / "models" / "UVR-MDX-NET-Inst_HQ_5.onnx")),
        "{{DENOISE_MODEL_PATH}}": str(model_info["denoise"]["path"] or (REPO_ROOT / "models" / "UVR-DeNoise-Lite.pth")),
    }
    for k, v in replacements.items():
        rendered = rendered.replace(k, v)

    skill_out = skills_dir / "SKILL.md"
    skill_out.write_text(rendered, encoding="utf-8", newline="\n")
    return skill_out, repo_cfg_path


def prompt_link_lyrics() -> Tuple[Optional[str], Optional[str]]:
    print("\n--- 可选扩展：Lin-K Lyrics Hi-Res MKV 封装 ---")
    ans = input("是否已安装 Lin-K Lyrics（用于封装 on_vocal.mkv / off_vocal.mkv）？[y/N]: ").strip().lower()
    if ans not in ("y", "yes"):
        print("已跳过 Lin-K Lyrics，将作为可选扩展保留。")
        return None, None

    exe_path: Optional[str] = None
    while True:
        raw = input("请输入 Lin-K Lyrics.exe 的完整路径（直接回车可跳过）: ").strip().strip('"').strip("'")
        if not raw:
            print("已跳过 Lin-K Lyrics，将作为可选扩展保留。")
            return None, None
        p = Path(raw).expanduser()
        if p.is_file():
            exe_path = str(p.resolve())
            break
        print(f"未找到文件：{p}，请确认路径后重新输入。")

    ff_dir: Optional[str] = None
    if shutil.which("ffmpeg"):
        ff_dir = str(Path(shutil.which("ffmpeg")).resolve().parent)
        print(f"已自动检测到 FFmpeg 目录：{ff_dir}")
    else:
        raw_ff = input("可选：请输入 FFmpeg 的 bin 目录路径（留空则跳过）: ").strip().strip('"').strip("'")
        if raw_ff:
            ff_dir = str(Path(raw_ff).expanduser().resolve())
    return exe_path, ff_dir


def verify_installation(skills_dir: Path) -> bool:
    ok = True
    print("=== agykara Installation Verification ===")
    deps = check_dependencies()
    if deps["missing_packages"]:
        print(f"[FAIL] Missing Python packages: {', '.join(deps['missing_packages'])}")
        ok = False
    else:
        print(f"[PASS] Python packages ready ({deps['python_version']})")
    if deps["cmudict_ready"]:
        print("[PASS] NLTK cmudict ready")
    else:
        print("[WARN] NLTK cmudict not found (optional; English syllable accuracy improves with `nltk.download('cmudict')`)")

    models = detect_models()
    for kind, info in models.items():
        if info["path"] and _is_valid_model(Path(str(info["path"])), int(MODEL_SPECS[kind]["min_bytes"])):
            print(f"[PASS] {kind} model ({info['source']}): {info['path']} ({info['size_mb']} MB)")
        else:
            print(f"[FAIL] {kind} model missing: {info['filename']}")
            ok = False

    skill_file = skills_dir / "SKILL.md"
    if skill_file.exists():
        txt = skill_file.read_text(encoding="utf-8")
        if "{{" in txt and "}}" in txt:
            print(f"[FAIL] Unresolved template placeholders remain in {skill_file}")
            ok = False
        else:
            print(f"[PASS] Installed skill: {skill_file}")
    else:
        print(f"[FAIL] Installed skill not found: {skill_file}")
        ok = False

    for script_name in ("run_kara.py", "audit_clips.py"):
        script_path = CODE_ROOT / script_name
        res = subprocess.run([sys.executable, str(script_path), "--help"], capture_output=True, text=True)
        if res.returncode == 0:
            print(f"[PASS] {script_name} --help")
        else:
            print(f"[FAIL] {script_name} --help (exit {res.returncode}): {res.stderr.strip()}")
            ok = False

    if not deps["missing_packages"]:
        res = subprocess.run([sys.executable, str(CODE_ROOT / "vocal_extract.py"), "--help"], capture_output=True, text=True)
        if res.returncode == 0:
            print("[PASS] vocal_extract.py --help")
        else:
            print(f"[FAIL] vocal_extract.py --help (exit {res.returncode}): {res.stderr.strip()}")
            ok = False

    print(f"=== Overall: {'PASS' if ok else 'FAIL'} ===")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Install and configure the unified agykara skill (karaoke alignment + UVR5 vocal extraction)."
    )
    parser.add_argument("--detect-models", action="store_true", help="Only scan local system for UVR5 models and exit.")
    parser.add_argument("--json", action="store_true", help="Output JSON when used with --detect-models or --check-deps.")
    parser.add_argument("--search-dir", action="append", default=[], help="Extra directory to search for UVR5 models (repeatable).")
    parser.add_argument("--mdx-model", type=str, default=None, help="Explicit path to UVR-MDX-NET-Inst_HQ_5.onnx.")
    parser.add_argument("--denoise-model", type=str, default=None, help="Explicit path to UVR-DeNoise-Lite.pth.")
    parser.add_argument(
        "--download-missing-models",
        action="store_true",
        help="Download any UVR5 model not found locally from the GitHub repository.",
    )
    parser.add_argument("--repo-raw-base", type=str, default=DEFAULT_RAW_BASE, help="Raw URL base for downloading missing models.")
    parser.add_argument("--check-deps", action="store_true", help="Only check Python dependencies and exit.")
    parser.add_argument("--install-deps", action="store_true", help="Install requirements.txt and NLTK cmudict.")
    parser.add_argument("--link-lyrics-exe", type=str, default=None, help="Path to Lin-K Lyrics.exe (enables 封装 workflow).")
    parser.add_argument("--no-link-lyrics", action="store_true", help="Do not configure Lin-K Lyrics (keep as optional extension).")
    parser.add_argument("--ffmpeg-dir", type=str, default=None, help="Optional FFmpeg bin directory.")
    parser.add_argument("--skills-dir", type=str, default=str(DEFAULT_SKILLS_DIR), help="Target directory for installed agykara skill.")
    parser.add_argument("--verify", action="store_true", help="Verify installed skill, models, and dependencies.")
    args = parser.parse_args()

    skills_dir = Path(args.skills_dir).expanduser().resolve()

    if args.check_deps:
        info = check_dependencies()
        if args.json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            print(f"Python  : {info['python']} ({info['python_version']})")
            print(f"Missing : {', '.join(info['missing_packages']) or 'None'}")
            print(f"cmudict : {'OK' if info['cmudict_ready'] else 'Missing'}")
            print(f"ffmpeg  : {info['ffmpeg'] or 'Not in PATH'}")
        return 0

    if args.detect_models:
        models = detect_models(args.search_dir, args.mdx_model, args.denoise_model)
        if args.json:
            print(json.dumps(models, ensure_ascii=False, indent=2))
        else:
            for kind, info in models.items():
                status = f"FOUND ({info['source']}, {info['size_mb']} MB) -> {info['path']}" if info["path"] else "MISSING"
                print(f"  [{kind}] {info['filename']}: {status}")
        return 0

    if args.verify:
        return 0 if verify_installation(skills_dir) else 1

    # Full install flow
    interactive = sys.stdin.isatty() and not (args.link_lyrics_exe or args.no_link_lyrics)

    print("=== agykara Unified Installer ===", flush=True)
    # 1. Detect existing models locally first
    models = detect_models(args.search_dir, args.mdx_model, args.denoise_model)
    missing_kinds = [k for k, v in models.items() if v["source"] == "missing"]
    for kind, info in models.items():
        status = f"FOUND ({info['source']}, {info['size_mb']} MB) -> {info['path']}" if info["path"] else "MISSING"
        print(f"[models] {info['filename']}: {status}", flush=True)

    if missing_kinds:
        should_download = args.download_missing_models
        if not should_download and interactive:
            ans = input(
                f"未在本机找到 {', '.join(str(MODEL_SPECS[k]['filename']) for k in missing_kinds)}，是否从 GitHub 仓库下载？[Y/n]: "
            ).strip().lower()
            should_download = ans in ("", "y", "yes")
        if should_download:
            models = download_missing_models(models, raw_base=args.repo_raw_base)
        else:
            print(
                "[WARN] Some models are missing. Re-run with `--search-dir <uvr5_dir>` to reuse existing models, "
                "or `--download-missing-models` to fetch them from GitHub.",
                flush=True,
            )

    # 2. Dependencies
    deps = check_dependencies()
    if args.install_deps:
        install_dependencies()
    elif deps["missing_packages"]:
        if interactive:
            ans = input(f"缺少 Python 依赖 ({', '.join(deps['missing_packages'])})，是否现在安装？[Y/n]: ").strip().lower()
            if ans in ("", "y", "yes"):
                install_dependencies()
        else:
            print(f"[WARN] Missing Python packages: {', '.join(deps['missing_packages'])} (pass --install-deps to install).", flush=True)

    # 3. Lin-K Lyrics optional extension
    link_exe: Optional[str] = None
    ffmpeg_dir: Optional[str] = args.ffmpeg_dir
    if args.link_lyrics_exe:
        p = Path(args.link_lyrics_exe).expanduser()
        if not p.exists():
            print(f"[WARN] Provided Lin-K Lyrics path does not exist yet: {p}", flush=True)
        link_exe = str(p.resolve())
        if not ffmpeg_dir and shutil.which("ffmpeg"):
            ffmpeg_dir = str(Path(shutil.which("ffmpeg")).resolve().parent)
    elif args.no_link_lyrics:
        link_exe = None
    elif interactive:
        link_exe, ffmpeg_dir = prompt_link_lyrics()
    else:
        print(
            "[INFO] Lin-K Lyrics not specified (non-interactive mode); keeping as optional extension. "
            "Pass `--link-lyrics-exe <path>` if installed.",
            flush=True,
        )

    # 4. Render skill & config
    skill_out, cfg_out = render_and_install_skill(skills_dir, models, link_exe, ffmpeg_dir)
    print(f"[OK] Wrote config : {cfg_out}", flush=True)
    print(f"[OK] Installed skill: {skill_out}", flush=True)
    print("Done! Run `python install.py --verify` to verify your setup.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
