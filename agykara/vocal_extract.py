#!/usr/bin/env python3
"""
Standalone Vocal Extractor (UVR5-free)
- Stage 1: UVR-MDX-NET-Inst_HQ_5.onnx (MDX-Net vocal extraction via instrumental inversion)
- Stage 2 (optional): UVR-DeNoise-Lite.pth (VR 5.1 CascadedNet residual noise cleanup)

Supports single audio file, flat directory, or nested per-song subdirectories.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MODELS_DIR = REPO_ROOT / "models"

MDX_MODEL_FILENAME = "UVR-MDX-NET-Inst_HQ_5.onnx"
DENOISE_MODEL_FILENAME = "UVR-DeNoise-Lite.pth"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _load_agykara_config() -> Dict[str, object]:
    candidates = [
        REPO_ROOT / "agykara_config.json",
        Path.home() / ".gemini" / "config" / "skills" / "agykara" / "agykara_config.json",
    ]
    for cfg_path in candidates:
        if cfg_path.exists():
            try:
                return json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                continue
    return {}


def resolve_model_path(kind: str, cli_override: Optional[str] = None) -> Path:
    if kind == "mdx":
        filename = MDX_MODEL_FILENAME
        env_key = "AGYKARA_MDX_MODEL"
        cfg_key = "mdx_model"
    elif kind == "denoise":
        filename = DENOISE_MODEL_FILENAME
        env_key = "AGYKARA_DENOISE_MODEL"
        cfg_key = "denoise_model"
    else:
        raise ValueError(f"Unknown model kind: {kind}")

    if cli_override:
        return Path(cli_override).expanduser().resolve()

    env_val = os.environ.get(env_key)
    if env_val:
        p = Path(env_val).expanduser()
        if p.exists():
            return p.resolve()

    cfg = _load_agykara_config()
    cfg_val = cfg.get(cfg_key)
    if isinstance(cfg_val, str) and cfg_val.strip():
        p = Path(cfg_val).expanduser()
        if p.exists():
            return p.resolve()

    for cand in [
        MODELS_DIR / filename,
        Path.home() / ".gemini" / "config" / "skills" / "agykara" / "models" / filename,
        Path.home() / ".gemini" / "config" / "skills" / "vocal-extract" / "resources" / "models" / filename,
    ]:
        if cand.exists():
            return cand.resolve()

    return (MODELS_DIR / filename).resolve()

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

from vr_net import nets_new

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".aiff", ".aif"}
SOUNDFILE_EXTS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}

# MDX-Net Inst_HQ_5 exact constants (from UVR5 model_data.json)
MDX_DIM_F = 2560
MDX_DIM_T = 256  # 2**8
MDX_N_FFT = 5120
MDX_HOP = 1024
MDX_N_BINS = MDX_N_FFT // 2 + 1  # 2561
MDX_DIM_C = 4
MDX_DEFAULT_COMPENSATE = 1.01

# VR-DeNoise-Lite exact constants (1band_sr44100_hl1024)
VR_N_FFT = 2048
VR_HOP = 1024
VR_BINS = 1024
VR_NOUT = 16
VR_NOUT_LSTM = 128
VR_NN_ARCH_SIZE = 56817

TARGET_SR = 44100


def find_ffmpeg() -> Optional[str]:
    env_ff = os.environ.get("FFMPEG_PATH")
    if env_ff and os.path.exists(env_ff):
        return env_ff
    found = shutil.which("ffmpeg")
    if found:
        return found
    cfg = _load_agykara_config()
    ff_dir = cfg.get("ffmpeg_dir")
    if isinstance(ff_dir, str) and ff_dir.strip():
        for name in ("ffmpeg.exe", "ffmpeg"):
            cand = Path(ff_dir) / name
            if cand.exists():
                return str(cand)
    for cand in [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\FFmpeg\bin\ffmpeg.exe",
    ]:
        if os.path.exists(cand):
            return cand
    return None


def load_audio_44k_stereo(path: Path) -> Tuple[np.ndarray, int, str, int]:
    """
    Returns:
        mix_44k: (2, N_44k) float32
        orig_sr: int
        orig_subtype: str (e.g. 'PCM_16')
        orig_frames: int
    """
    ext = path.suffix.lower()
    if ext in SOUNDFILE_EXTS:
        info = sf.info(str(path))
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        subtype = info.subtype if info.subtype in {"PCM_16", "PCM_24", "PCM_32", "FLOAT"} else "PCM_16"
        orig_frames = info.frames
    else:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            raise RuntimeError(f"Cannot decode {path.name}: ffmpeg not found in PATH.")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        try:
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(TARGET_SR), "-c:a", "pcm_f32le", tmp_wav],
                check=True,
            )
            data, sr = sf.read(tmp_wav, dtype="float32", always_2d=True)
            subtype = "PCM_16"
            orig_frames = data.shape[0]
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]

    mix = data.T.astype(np.float32, copy=False)  # (2, N)
    orig_sr = sr
    if sr != TARGET_SR:
        mix = np.asarray(
            [
                librosa.resample(mix[0], orig_sr=sr, target_sr=TARGET_SR),
                librosa.resample(mix[1], orig_sr=sr, target_sr=TARGET_SR),
            ],
            dtype=np.float32,
        )
    return mix, orig_sr, subtype, orig_frames


class ConvTDFNetSTFT:
    def __init__(self):
        self.dim_f = MDX_DIM_F
        self.dim_t = MDX_DIM_T
        self.n_fft = MDX_N_FFT
        self.hop = MDX_HOP
        self.n_bins = MDX_N_BINS
        self.dim_c = MDX_DIM_C
        self.chunk_size = self.hop * (self.dim_t - 1)  # 261120
        self.window = torch.hann_window(window_length=self.n_fft, periodic=True)
        self.freq_pad = torch.zeros([1, self.dim_c, self.n_bins - self.dim_f, self.dim_t], dtype=torch.float32)

    def stft(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape([-1, self.chunk_size])
        x = torch.stft(
            x, n_fft=self.n_fft, hop_length=self.hop, window=self.window, center=True, return_complex=True
        )
        x = torch.view_as_real(x)
        x = x.permute([0, 3, 1, 2])
        x = x.reshape([-1, 2, 2, self.n_bins, self.dim_t]).reshape([-1, self.dim_c, self.n_bins, self.dim_t])
        return x[:, :, : self.dim_f, :]

    def istft(self, x: torch.Tensor) -> torch.Tensor:
        freq_pad = self.freq_pad.repeat(x.shape[0], 1, 1, 1)
        x = torch.cat([x, freq_pad], dim=-2)
        x = x.reshape([-1, 2, 2, self.n_bins, self.dim_t]).reshape([-1, 2, self.n_bins, self.dim_t])
        x = x.permute([0, 2, 3, 1]).contiguous()
        x = torch.view_as_complex(x)
        x = torch.istft(x, n_fft=self.n_fft, hop_length=self.hop, window=self.window, center=True)
        return x.reshape([-1, 2, self.chunk_size])


def create_mdx_session(model_path: Path, threads: int = 0) -> ort.InferenceSession:
    if not model_path.exists():
        raise FileNotFoundError(
            f"MDX model not found: {model_path}\n"
            f"Run `python install.py --download-missing-models` or pass `--mdx-model <path>`."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def run_mdx_separation(
    mix: np.ndarray,
    sess: ort.InferenceSession,
    stft_helper: ConvTDFNetSTFT,
    overlap: float = 0.25,
    compensate: float = MDX_DEFAULT_COMPENSATE,
    progress_prefix: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (vocals, instrumental) each (2, N) float32."""
    n_sample = mix.shape[1]
    trim = MDX_N_FFT // 2  # 2560
    chunk_size = stft_helper.chunk_size  # 261120
    gen_size = chunk_size - 2 * trim  # 256000

    step = max(int(gen_size * (1.0 - overlap)), 1) if overlap > 0 else gen_size

    if n_sample <= gen_size:
        n_chunks = 1
        total_gen = gen_size
    else:
        n_chunks = int(np.ceil((n_sample - gen_size) / step)) + 1
        total_gen = (n_chunks - 1) * step + gen_size

    pad_right = total_gen - n_sample
    mix_p = np.concatenate(
        [
            np.zeros((2, trim), dtype=np.float32),
            mix,
            np.zeros((2, pad_right + trim), dtype=np.float32),
        ],
        axis=1,
    )

    out = np.zeros((2, total_gen), dtype=np.float32)
    weight = np.zeros((1, total_gen), dtype=np.float32)

    if overlap > 0 and n_chunks > 1:
        ov_len = gen_size - step
        win = np.ones((1, gen_size), dtype=np.float32)
        fade = np.linspace(0.0, 1.0, ov_len, endpoint=False, dtype=np.float32)
        win[:, :ov_len] = fade
        win[:, -ov_len:] = 1.0 - fade
    else:
        win = np.ones((1, gen_size), dtype=np.float32)

    input_name = sess.get_inputs()[0].name
    t0 = time.time()

    for idx in range(n_chunks):
        start = idx * step
        chunk = mix_p[:, start : start + chunk_size]
        x = torch.from_numpy(chunk[None, ...])
        spec = stft_helper.stft(x).numpy()
        pred_spec = sess.run(None, {input_name: spec})[0]
        pred_wave = stft_helper.istft(torch.from_numpy(pred_spec)).numpy()[0]
        valid = pred_wave[:, trim:-trim]

        if overlap > 0 and n_chunks > 1:
            w = win.copy()
            if idx == 0:
                w[:, : (gen_size - step)] = 1.0
            if idx == n_chunks - 1:
                w[:, -(gen_size - step) :] = 1.0
        else:
            w = win

        out[:, start : start + gen_size] += valid * w
        weight[:, start : start + gen_size] += w

        if (idx + 1) % 10 == 0 or (idx + 1) == n_chunks:
            elapsed = time.time() - t0
            print(
                f"{progress_prefix}[MDX {idx+1}/{n_chunks}] {elapsed:.1f}s ({elapsed/(idx+1):.2f}s/chunk)",
                flush=True,
            )

    raw_inst = out[:, :n_sample] / np.maximum(weight[:, :n_sample], 1e-8)
    inst = raw_inst * compensate
    vocals = mix - inst
    return vocals, inst


def load_denoise_model(model_path: Path) -> torch.nn.Module:
    if not model_path.exists():
        raise FileNotFoundError(
            f"DeNoise model not found: {model_path}\n"
            f"Run `python install.py --download-missing-models` or pass `--denoise-model <path>`."
        )
    model = nets_new.CascadedNet(
        n_fft=VR_BINS * 2,
        nn_arch_size=VR_NN_ARCH_SIZE,
        nout=VR_NOUT,
        nout_lstm=VR_NOUT_LSTM,
    )
    sd = torch.load(str(model_path), map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def _vr_make_padding(width: int, cropsize: int, offset: int):
    left = offset
    roi_size = cropsize - offset * 2
    if roi_size == 0:
        roi_size = cropsize
    right = roi_size - (width % roi_size) + left
    return left, right, roi_size


def _vr_lp_filter_mask(n_bins: int, bin_start: int, bin_stop: int) -> np.ndarray:
    return np.concatenate(
        [
            np.ones((bin_start - 1, 1)),
            np.linspace(1, 0, bin_stop - bin_start + 1)[:, None],
            np.zeros((n_bins - bin_stop, 1)),
        ],
        axis=0,
    )


def run_vr_denoise(
    wave: np.ndarray,
    model: torch.nn.Module,
    window_size: int = 512,
    batch_size: int = 4,
    aggr_value: float = 0.05,
    progress_prefix: str = "",
) -> Tuple[np.ndarray, float]:
    """Returns (denoised_wave, noise_removed_rms)."""
    orig_len = wave.shape[1]
    spec_l = librosa.stft(np.asfortranarray(wave[0]), n_fft=VR_N_FFT, hop_length=VR_HOP)
    spec_r = librosa.stft(np.asfortranarray(wave[1]), n_fft=VR_N_FFT, hop_length=VR_HOP)
    X_spec = np.asarray([spec_l, spec_r], dtype=np.complex64)

    spec_c = np.zeros((2, VR_BINS + 1, X_spec.shape[2]), dtype=np.complex64)
    spec_c[:, :VR_BINS, :] = X_spec[:, :VR_BINS, :]
    spec_c *= _vr_lp_filter_mask(spec_c.shape[1], 1023, 1024)

    X_mag = np.abs(spec_c).astype(np.float32)
    X_phase = np.angle(spec_c).astype(np.float32)

    n_frame = X_mag.shape[2]
    pad_l, pad_r, roi_size = _vr_make_padding(n_frame, window_size, model.offset)
    X_mag_pad = np.pad(X_mag, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
    max_val = float(X_mag_pad.max())
    if max_val > 0:
        X_mag_pad /= max_val

    patches = (X_mag_pad.shape[2] - 2 * model.offset) // roi_size
    X_dataset = np.asarray(
        [X_mag_pad[:, :, i * roi_size : i * roi_size + window_size] for i in range(patches)],
        dtype=np.float32,
    )

    t0 = time.time()
    masks = []
    with torch.no_grad():
        for i in range(0, patches, batch_size):
            X_batch = torch.from_numpy(X_dataset[i : i + batch_size])
            pred = model.predict_mask(X_batch).detach().cpu().numpy()
            masks.append(np.concatenate(pred, axis=2))
            done_p = min(i + batch_size, patches)
            if done_p == patches or (i // batch_size + 1) % 4 == 0:
                print(f"{progress_prefix}[DeNoise {done_p}/{patches}] {time.time()-t0:.1f}s", flush=True)

    mask = np.clip(np.concatenate(masks, axis=2)[:, :, :n_frame], 0.0, 1.0)
    aggr = aggr_value * 2.0
    if aggr != 0:
        for ch in range(2):
            mask[ch, :VR_BINS] = np.power(mask[ch, :VR_BINS], 1.0 + aggr / 3.0)
            mask[ch, VR_BINS:] = np.power(mask[ch, VR_BINS:], 1.0 + aggr)

    v_spec = (1.0 - mask) * X_mag * np.exp(1.0j * X_phase)
    y_spec = mask * X_mag * np.exp(1.0j * X_phase)

    def _istft(sp):
        wl = librosa.istft(np.asfortranarray(sp[0]), hop_length=VR_HOP, length=orig_len)
        wr = librosa.istft(np.asfortranarray(sp[1]), hop_length=VR_HOP, length=orig_len)
        return np.asarray([wl, wr], dtype=np.float32)

    denoised = _istft(v_spec)
    noise = _istft(y_spec)
    noise_rms = float(np.sqrt(np.mean(noise ** 2)))
    return denoised, noise_rms


def atomic_write_wav(path: Path, audio_2ch: np.ndarray, sr: int, subtype: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(audio_2ch)))
    out = np.clip(audio_2ch, -1.0, 1.0) if peak > 1.0 else audio_2ch
    tmp_path = path.with_name(path.name + ".tmp.wav")
    sf.write(str(tmp_path), out.T, sr, subtype=subtype)
    os.replace(str(tmp_path), str(path))
    return peak


def discover_jobs(
    inputs: List[str],
    out_name: Optional[str],
    out_dir: Optional[str],
    excludes: List[str],
    denoise_only: bool,
) -> List[Tuple[Path, Path]]:
    excl_set = {e.lower() for e in excludes}
    jobs: List[Tuple[Path, Path]] = []

    def resolve_out(src: Path, default_name_tpl: str) -> Path:
        tpl = out_name if out_name else default_name_tpl
        fname = tpl.format(stem=src.stem)
        if not fname.lower().endswith(".wav"):
            fname += ".wav"
        base_dir = Path(out_dir) if out_dir else src.parent
        return base_dir / fname

    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")

        if p.is_file():
            if p.name.lower() in excl_set:
                continue
            default_tpl = "{stem}.wav" if denoise_only else "{stem}_Vocals.wav"
            jobs.append((p, resolve_out(p, default_tpl)))
            continue

        # Directory mode: check direct audio files vs nested subdirectories
        direct_audio = sorted(
            f for f in p.iterdir()
            if f.is_file()
            and f.suffix.lower() in AUDIO_EXTS
            and f.name.lower() not in excl_set
            and not f.name.endswith(".tmp.wav")
            and (denoise_only or (out_name is None or f.name.lower() != out_name.lower()))
        )
        subdirs = sorted(
            d for d in p.iterdir()
            if d.is_dir() and d.name.lower() not in excl_set
        )

        if direct_audio and not subdirs:
            for f in direct_audio:
                default_tpl = "{stem}.wav" if denoise_only else "{stem}_Vocals.wav"
                jobs.append((f, resolve_out(f, default_tpl)))
        elif subdirs:
            # Nested per-song directory mode (also include any direct audio if present)
            for d in subdirs:
                cand = sorted(
                    f for f in d.iterdir()
                    if f.is_file()
                    and f.suffix.lower() in AUDIO_EXTS
                    and f.name.lower() not in excl_set
                    and not f.name.endswith(".tmp.wav")
                )
                if denoise_only and out_name:
                    cand = [f for f in cand if f.name.lower() == out_name.lower()]
                elif not denoise_only and out_name:
                    cand = [f for f in cand if f.name.lower() != out_name.lower()]
                for f in cand:
                    default_tpl = "{stem}.wav" if denoise_only else "{stem}_Vocals.wav"
                    jobs.append((f, resolve_out(f, default_tpl)))
            for f in direct_audio:
                default_tpl = "{stem}.wav" if denoise_only else "{stem}_Vocals.wav"
                jobs.append((f, resolve_out(f, default_tpl)))
        else:
            raise RuntimeError(f"No audio files found in directory: {p}")

    # Guard against accidental output collision (unless denoise_only in-place)
    seen_outs = {}
    for src, dst in jobs:
        key = str(dst.resolve()).lower()
        if key in seen_outs:
            raise RuntimeError(
                f"Output path collision: {dst}\n  from: {seen_outs[key]}\n  and:  {src}\n"
                f"Use a template like --out-name '{{stem}}_Vocals.wav' for flat directories."
            )
        seen_outs[key] = src

    return jobs


def main():
    parser = argparse.ArgumentParser(
        description="Standalone vocal extraction using MDX-Net Inst_HQ_5 + optional VR DeNoise-Lite."
    )
    parser.add_argument("inputs", nargs="+", help="One or more audio files or directories (flat or nested).")
    parser.add_argument(
        "--out-name",
        type=str,
        default=None,
        help="Output filename or template (e.g. 'i.wav' or '{stem}_Vocals.wav'). Default: '{stem}_Vocals.wav'.",
    )
    parser.add_argument("--out-dir", type=str, default=None, help="Optional single output directory.")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Folder or file name to skip (can be specified multiple times).",
    )
    denoise_group = parser.add_mutually_exclusive_group()
    denoise_group.add_argument(
        "--denoise",
        dest="denoise",
        action="store_true",
        default=True,
        help="Run UVR-DeNoise-Lite cleanup after vocal extraction (default: enabled).",
    )
    denoise_group.add_argument(
        "--no-denoise",
        dest="denoise",
        action="store_false",
        help="Skip UVR-DeNoise-Lite cleanup (MDX-Net only).",
    )
    parser.add_argument(
        "--denoise-only",
        action="store_true",
        help="Skip MDX-Net and only run UVR-DeNoise-Lite on existing audio files.",
    )
    parser.add_argument(
        "--keep-inst",
        action="store_true",
        help="Also save the separated instrumental as '{stem}_Instrumental.wav'.",
    )
    parser.add_argument("--mdx-model", type=str, default=None, help="Optional path to UVR-MDX-NET-Inst_HQ_5.onnx.")
    parser.add_argument("--denoise-model", type=str, default=None, help="Optional path to UVR-DeNoise-Lite.pth.")
    parser.add_argument("--overlap", type=float, default=0.25, help="MDX-Net chunk overlap (default: 0.25).")
    parser.add_argument("--compensate", type=float, default=MDX_DEFAULT_COMPENSATE, help="MDX-Net gain compensate (default: 1.01).")
    parser.add_argument("--aggr", type=float, default=0.05, help="DeNoise aggressiveness 0.0..0.5 (default: 0.05 = UVR5 setting 5).")
    parser.add_argument("--window-size", type=int, default=512, help="DeNoise window size (default: 512).")
    parser.add_argument("--batch-size", type=int, default=4, help="DeNoise batch size (default: 4).")
    parser.add_argument("--threads", type=int, default=0, help="ONNX Runtime CPU thread count (0 = auto).")
    parser.add_argument("--dry-run", action="store_true", help="List resolved input/output pairs without running inference.")
    args = parser.parse_args()

    jobs = discover_jobs(args.inputs, args.out_name, args.out_dir, args.exclude, args.denoise_only)
    if not jobs:
        print("No matching audio files to process.")
        return

    mode_str = "DeNoise-Only" if args.denoise_only else ("MDX-Net + DeNoise" if args.denoise else "MDX-Net Only")
    print(f"Mode: {mode_str} | Jobs: {len(jobs)}", flush=True)
    for idx, (src, dst) in enumerate(jobs, 1):
        print(f"  [{idx}] {src}  -->  {dst}", flush=True)

    if args.dry_run:
        return

    mdx_sess = None
    stft_helper = None
    vr_model = None

    if not args.denoise_only:
        mdx_path = resolve_model_path("mdx", args.mdx_model)
        print(f"Loading MDX model: {mdx_path} ...", flush=True)
        stft_helper = ConvTDFNetSTFT()
        mdx_sess = create_mdx_session(mdx_path, threads=args.threads)

    if args.denoise or args.denoise_only:
        denoise_path = resolve_model_path("denoise", args.denoise_model)
        print(f"Loading DeNoise model: {denoise_path} ...", flush=True)
        vr_model = load_denoise_model(denoise_path)

    t_all = time.time()
    for idx, (src, dst) in enumerate(jobs, 1):
        label = f"{idx}/{len(jobs)} {src.stem}"
        t0 = time.time()
        mix, orig_sr, subtype, orig_frames = load_audio_44k_stereo(src)
        rms_in = float(np.sqrt(np.mean(mix ** 2)))

        if args.denoise_only:
            vocals = mix
            inst = None
        else:
            vocals, inst = run_mdx_separation(
                mix,
                mdx_sess,
                stft_helper,
                overlap=args.overlap,
                compensate=args.compensate,
                progress_prefix=f"[{label}] ",
            )

        noise_rms = 0.0
        if args.denoise or args.denoise_only:
            vocals, noise_rms = run_vr_denoise(
                vocals,
                vr_model,
                window_size=args.window_size,
                batch_size=args.batch_size,
                aggr_value=args.aggr,
                progress_prefix=f"[{label}] ",
            )

        # Match exact original sample rate & length when source was 44.1kHz
        out_sr = TARGET_SR
        if orig_sr == TARGET_SR and vocals.shape[1] != orig_frames:
            if vocals.shape[1] > orig_frames:
                vocals = vocals[:, :orig_frames]
            else:
                vocals = np.pad(vocals, ((0, 0), (0, orig_frames - vocals.shape[1])))

        peak = atomic_write_wav(dst, vocals, out_sr, subtype)
        if args.keep_inst and inst is not None:
            inst_dst = dst.with_name(f"{src.stem}_Instrumental.wav")
            atomic_write_wav(inst_dst, inst, out_sr, subtype)

        rms_out = float(np.sqrt(np.mean(vocals ** 2)))
        dur = vocals.shape[1] / out_sr
        extra = f" | noise_rms={noise_rms:.4f}" if (args.denoise or args.denoise_only) else ""
        print(
            f"DONE [{label}] -> {dst} | time={time.time()-t0:.1f}s | dur={dur:.2f}s | "
            f"rms={rms_in:.4f}->{rms_out:.4f}{extra} | peak={peak:.4f}",
            flush=True,
        )

    print(f"ALL DONE ({len(jobs)} files) in {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
