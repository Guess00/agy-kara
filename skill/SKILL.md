---
name: agykara
description: >-
  All-in-one offline Japanese karaoke furigana annotation, acoustic forced
  alignment (MMS_FA), native Gemini multimodal audio audit and refinement,
  RhythmicaLyrics (RL) clipboard .lrc generation (zero external API), standalone
  offline vocal extraction / BGM removal / vocal denoising via UVR5 MDX-Net
  Inst_HQ_5 + VR DeNoise-Lite, and optional Hi-Res On/Off Vocal MKV muxing
  ("封装") via Lin-K Lyrics. Use whenever the user asks to annotate/time
  Japanese karaoke lyrics, build RL clipboard .lrc files, audit vocal/backing-
  vocal overlaps with audio clips, isolate/extract vocals, remove accompaniment,
  denoise vocal tracks, batch-process song folders, or 封装 on_vocal.mkv &
  off_vocal.mkv.
---

# agykara — Japanese Karaoke Furigana, Alignment, Vocal Extraction & Multimodal Audit

Generates RhythmicaLyrics (RL) clipboard-ready `.lrc` files from Japanese song audio and lyrics with zero external API calls, combining standalone offline UVR5 vocal extraction (`MDX-Net Inst_HQ_5` + `VR DeNoise-Lite`), local `MMS_FA` acoustic alignment, calibrated RL post-processing, and native Antigravity Gemini multimodal audio auditing via `read_file`.

<!-- FIRST_TIME_SETUP_START -->
## First-Time Setup Check

This template has not been initialized by `install.py` yet:
1. Run `python install.py --detect-models --json` in the repository root to check whether UVR5 models (`UVR-MDX-NET-Inst_HQ_5.onnx` and `UVR-DeNoise-Lite.pth`) already exist on this machine.
2. If models are missing, ask whether the user has UVR5 installed in a custom folder (`--search-dir`); if not, fetch only missing models with `--download-missing-models`.
3. Ask the user whether they have **Lin-K Lyrics** installed (for Hi-Res MKV 封装): if yes, ask for the `Lin-K Lyrics.exe` path (`--link-lyrics-exe`); if no, install with `--no-link-lyrics` so 封装 stays as an optional extension.
<!-- FIRST_TIME_SETUP_END -->

## Environment & Key Paths

- **Python**: `{{PYTHON_EXE}}`
- **Repository Root**: `{{REPO_ROOT}}`
- **Code Root**: `{{CODE_ROOT}}`
  - `run_kara.py` — End-to-end CLI (vocal reuse/extraction, `features.pt` cache, alignment, post-processing, validation, clipboard copy)
  - `vocal_extract.py` — Standalone offline vocal extractor (`UVR-MDX-NET-Inst_HQ_5.onnx` + optional `UVR-DeNoise-Lite.pth` via `vr_net/`)
  - `ruby_engine.py` — Furigana annotation, auto full-width space around `(...)`, `sokuon_attach` / `elong_sym` grouping
  - `align_engine.py` — Chunked `MMS_FA`, exact sample-derived envelope hop (`get_env_hop_sec`), vectorized `env_hnr` harmonicity (auto-backfilled on cached `features.pt`), drift repair, energy-gated `Mono`/`Side` alignment, anti-tail-stretch guard, `tokens`/`window` overrides
  - `postprocess_rl.py` — HNR breath-rejecting tail knee detection, jukujikun `＋`, silence/breath/explicit-end mid-line `▨` gating, voice-switch-guarded cross-line overlaps, YIN F0-gated single-syllable fusion, LRC validation
  - `audit_clips.py` — `export` / `micro` / `verify` helpers for 16 kHz `mid`/`side`/`mix` clips and 50 ms Mid/Side dB rulers
- **UVR5 Models** (auto-resolved via `agykara_config.json` → repo `models/` → CLI overrides):
  - MDX-Net: `{{MDX_MODEL_PATH}}`
  - DeNoise-Lite: `{{DENOISE_MODEL_PATH}}`
- **Output Isolation**: Always write alignment outputs to `{{OUTPUT_ROOT}}\<stem>\`. **Never overwrite** existing `.rlf`, `.lrc`, `.txt`, `.yurika`, `.mp4`, or source `.wav` files in the source song directory.

---

## Karaoke Alignment: 5-Step Standard Workflow

In Windows PowerShell 5.1, always set UTF-8 encoding and **never use `&&`** (use `;` or newlines):

```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$py = '{{PYTHON_EXE}}'
$root = '{{CODE_ROOT}}'
$outRoot = '{{OUTPUT_ROOT}}'
```

### Step 1: Prepare Inputs & Run Baseline Alignment

1. Check whether the song folder already has clean isolated vocals (e.g., `i.wav` or `*_Vocals.wav` — verify vocal-band energy vs bass before trusting). If yes, pass `--vocals <path>`; otherwise let `run_kara.py` extract once via integrated `vocal_extract.py` to `<out-dir>\vocals.wav`.
2. If only a pre-timed `.lrc` exists (no plain `.txt`), extract clean plain lyrics into `<out-dir>\<stem>_lyrics.txt` without touching the source folder.
3. Run the baseline pass (builds `<out-dir>\features.pt` once; subsequent runs take ~10–15 s; first run downloads Meta `MMS_FA` weights automatically via `torchaudio`):
   ```powershell
   & $py "$root\run_kara.py" `
     --audio "<song.wav>" `
     --lyrics "<song.txt>" `
     --out-dir "$outRoot\<stem>" `
     [--vocals "<clean_vocals.wav>"]
   ```
4. Read `<out-dir>\<stem>_qa.md` and `<out-dir>\<stem>_furigana.txt`:
   - Confirm `Validation: PASS (0 errors)`.
   - Review **Acoustic Reading Disambiguation**, **Drift-Repaired Blocks**, **Low-Confidence Lines**, **Mid-line `▨` Pauses**, and **Auto-merged Single-Syllable Pairs**.
   - Check every potentially ambiguous or poetic reading (especially `私`, `開か`, `永遠`, `明日`, `何時`, `一人`, `今日`, `今`, `銀河`, etc.).

### Step 2: Export Audit Clips & 50 ms Rulers (Always Include `--mix`)

Export compact 16 kHz audio bundles (`*_mid.wav`, `*_side.wav`, `*_mix.wav`) + `*_ruler.txt` for all parenthetical, overlapping, and low-confidence zones:

```powershell
& $py "$root\audit_clips.py" export `
  --lyrics "<song.txt>" `
  --out-dir "$outRoot\<stem>" `
  --vocals "<vocals_or_out_vocals.wav>" `
  --mix "<song.wav>"
```

For any suspicious non-flagged line (e.g., suspected synth-bleed tail, shouted word swallowed by MDX-Net, fast English/rap, or single-syllable merge boundary), export a zoomed clip + 25 ms/50 ms ruler:

```powershell
& $py "$root\audit_clips.py" micro `
  --vocals "<vocals.wav>" `
  --mix "<song.wav>" `
  --out-dir "$outRoot\<stem>\audit" `
  --t0 <start_sec> --t1 <end_sec> --name "<label>" --step-sec 0.025
```

### Step 3: Native Gemini Multimodal Audio Audit (Zero External API)

1. Read `<out-dir>\audit\manifest.json` to get the zone list, timestamps, and exact `n_tokens` per subphrase.
2. Call `read_file` directly on each zone's `*_ruler.txt`, `*_mid.wav`, `*_side.wav`, and `*_mix.wav` (batching independent zones in parallel where practical).
3. For every audited zone, check:
   - **True vocal onset & release** against both the 50 ms Mid/Side ruler and `*_mix.wav`.
   - **Lead vs `(...)` backing overlap**: confirm whether `(...)` is center-panned (`mono`/`auto`) or wide stereo (`auto`), and whether lead tail naturally overlaps inline `(...)`.
   - **Swallowed shouts & bleed tails**: cross-check `*_mix.wav` whenever `mid`/`side` looks abnormally quiet or stays loud after the sung vowel ends.
   - **Readings & single-syllable fusion**: verify actual sung readings and whether repeated verses/choruses/echoes need `fuse_overrides` (`merge` or `split`) for consistency.

### Step 4: Author `<stem>_timing_overrides.json` & Verify

Write `<out-dir>\<stem>_timing_overrides.json` using the unified schema:

```json
{
  "readings": {
    "永遠": [["永", "えい"], ["遠", "えん"]]
  },
  "subphrases": [
    {
      "line": 5,
      "subphrase": 0,
      "tokens": [[18.78, 19.06], [19.10, 19.32]],
      "note": "Exact direct acoustic onsets (len must equal manifest n_tokens)"
    },
    {
      "line": 5,
      "subphrase": 1,
      "win_start": 19.42,
      "win_end": 21.25,
      "channel": "mono",
      "tail_end_sec": 21.20,
      "note": "Locked window alignment; channel: mono | side | auto"
    }
  ],
  "fuse_overrides": [
    {
      "line": 41,
      "token": "遠",
      "in_parens": false,
      "action": "split",
      "note": "Force split or merge for single-syllable consistency"
    }
  ]
}
```

Field notes:
- `tokens` mode: direct true acoustic spans `[[start_sec, end_sec], ...]` (no MMS_FA lag offset); optional `tail_end_sec`. Count **must** match `n_tokens` in `manifest.json`. Prefer `tokens` mode for shouted calls, English chants, MDX-swallowed lines, tight rhythmic grids, or sustained polyphonic counter-melodies. When consecutive non-space tokens have a `>= 0.20s` gap (`tok[i+1][0] - tok[i][1] >= 0.20`), `[10|end]▨` is emitted automatically.
- `window` mode: locks `MMS_FA` local search to `[win_start, win_end]`. Optional `channel` (`"mono"` | `"side"` | `"auto"`, default `"auto"`), `tail_end_sec` (upper search cap on tail release, respected past `+250ms` for audited inline overlaps), `explicit_end_sec` (exact forced release timestamp — use whenever Voice A holds a polyphonic tail underneath Voice B, e.g. held lead/backing overlaps), `apply_onset_cal` (default `true`).
- `fuse_overrides`: `"action"` is `"merge"` or `"split"`; `"token"` matches surface kanji/kana; `"in_parens"` is optional boolean filter.

Verify subphrase metrics and check for `!!` anomalies (`ms/mora < 65` or `> 650`, `dur > 4.5s`):

```powershell
& $py "$root\audit_clips.py" verify `
  --lyrics "<song.txt>" `
  --out-dir "$outRoot\<stem>" `
  --vocals "<vocals.wav>" `
  --timing-overrides "$outRoot\<stem>\<stem>_timing_overrides.json" `
  --all
```

If any line shows `!!`, implausible `ms/mora`, or overlap collisions, inspect with `micro` (with `--mix`), refine `<stem>_timing_overrides.json`, and re-verify.

### Step 5: Final Build, QA Check & Clipboard Delivery

Run `run_kara.py` with `--timing-overrides` and `--copy` (important: `run_kara.py` applies F0-gated fusion with `vocals_path` and `fuse_overrides`, whereas `audit_clips.py verify` omits `fuse_overrides`):

```powershell
& $py "$root\run_kara.py" `
  --audio "<song.wav>" `
  --lyrics "<song.txt>" `
  --out-dir "$outRoot\<stem>" `
  --vocals "<vocals.wav>" `
  --timing-overrides "$outRoot\<stem>\<stem>_timing_overrides.json" `
  --copy
```

Confirm:
- `Validation     : PASS (0 errors)`
- `Clipboard copy : OK`
- Spot-check `<stem>_rl.lrc` and `<stem>_qa.md` against all acceptance rules below.

---

## Standalone Offline Vocal Extraction Workflow (Integrated UVR5 Engine)

Use this workflow whenever the user asks to isolate/extract vocals, remove accompaniment/BGM, save an instrumental track, batch-process song folders, or denoise extracted vocal tracks — zero UVR5 GUI required:

- **Stage 1 (Vocal / Instrumental Separation)**: `UVR-MDX-NET-Inst_HQ_5.onnx` (`overlap=0.25`, `compensate=1.01`)
- **Stage 2 (Optional Cleanup)**: `UVR-DeNoise-Lite.pth` (`CascadedNet`, `window_size=512`, `aggr=0.05`)
- **Script**: `{{CODE_ROOT}}\vocal_extract.py`

1. **Confirm options from the user's request** (do not over-ask if already clear):
   - Single file or batch folder (supports flat folders and nested per-song subfolders)
   - Excluded subfolders/files (`--exclude "<name>"`, repeatable)
   - Output naming (`--out-name "i.wav"` or default `{stem}_Vocals.wav`)
   - Whether to run `DeNoise-Lite` (`--denoise` is default; use `--no-denoise` for MDX-Net only, or `--denoise-only` to clean existing vocal tracks)
   - Whether to also save instrumental (`--keep-inst`, e.g., with `--compensate 1.0`)
2. **Preview targets first (`--dry-run`)** before spending CPU time:
   ```powershell
   [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
   $py = '{{PYTHON_EXE}}'
   $ve = '{{CODE_ROOT}}\vocal_extract.py'
   & $py $ve "<input_path>" --dry-run
   ```
3. **Run separation** (run asynchronously in background for multi-song batches — CPU takes ~5–6 min/song for MDX-Net and ~1 min/song for DeNoise):
   - Single song (MDX + DeNoise → `<song>_Vocals.wav` next to source):
     ```powershell
     & $py $ve "<path\to\song.wav>"
     ```
   - Nested per-song folders → `i.wav` in each folder, skipping one folder:
     ```powershell
     & $py $ve "<path\to\album>" --out-name "i.wav" --exclude "Skip Song"
     ```
   - MDX-Net only + keep instrumental:
     ```powershell
     & $py $ve "<path\to\song.wav>" --no-denoise --keep-inst --compensate 1.0
     ```
   - DeNoise existing vocal files in-place:
     ```powershell
     & $py $ve "<path\to\album>" --denoise-only --out-name "i.wav"
     ```
4. **Verify outputs**: confirm every output `.wav` exists with non-zero size, matches source duration/frame count (for 44.1 kHz sources), and no `.tmp.wav` files remain.

---

{{LINK_LYRICS_SECTION}}

---

## Calibrated Engine Parameters & Acceptance Checklist

Do **not** override these defaults unless a song specifically demands it:

- **Zero defects**: 0 missing characters, 0 LRC syntax errors.
- **Anticipation & punctuation**: Line-first `-50 ms` stacks with left symbol `-50 ms` (`-100 ms` total on leading `(`, `「`, `"`).
- **Mid-line silence**: True silence `>= 200 ms` with no adjacent space inserts `[10|...]▨`; before spaces attaches `[10|...]` directly (never `▨` next to a space).
- **Ruby & special attachments**:
  - Multi-kanji jukujikun group ruby appends full-width `＋` (e.g., `{明日|[2|...]あ[...]す＋}`).
  - Kanji-attached `っ` (`sokuon_attach`) emits directly without its own timestamp.
  - Elongation symbols `…`, `―`, `—`, `～`, `〜` (`elong_sym`) attach directly to the previous syllable without `+50 ms` extension.
  - Full-width space `　` is auto-inserted between `(...)` and adjacent lead text.
- **Tail knee & overlap**:
  - Lead tail uses `env_mono_db` (`9.5 / 3.0 dB` release knee) + exact `env_times` hop + HNR breath-rejection (`P85(HNR) < 0.45` over `60 ms` & `mean < p_body - 1.5 dB`) + anti-inhale deep-silence recovery guard (`HNR >= 0.72` after deep silence/unvoiced release) + quiet head-voice/falsetto sustain guard (`>= -32 dB` & `HNR >= 0.58`).
  - Parenthetical `(...)` tail uses `max(M, S)` (`11.5 / 6.5 dB`, noise-floor cap `<= p_body - 8.5 dB`).
  - Lead → inline `(...)` permits `+250 ms` natural tail overlap by default (or up to audited `tail_end_sec` / exact `explicit_end_sec`).
  - Cross-line overlap is permitted **only** on a true voice switch (`lead <-> (...)`) or explicit `"explicit_end_sec"`; consecutive same-voice lines are hard-clamped before the next line's start.
- **Channel & fusion gating**:
  - `auto` channel selects `Side` only when `Side >= Mono - 6 dB` and `Side` score beats `Mono` by `+0.03`, with anti-tail-stretch window tightening.
  - Single-syllable long-vowel/diphthong/hatsuon fusion uses circular pitch-class median YIN `|ΔF0| < 2.5 st` + re-attack / loudness-surge (`>= +3.5 dB`) / silent-coda (`< -34 dB`) / double-beat gating (never blind-merge). Review QA `4d` (near-miss unmerged pairs) and `6b` (pre-end deep silence dips).

## Known Pitfalls (Do Not Repeat)

1. **Always pass `--mix` to `audit_clips.py export` / `micro`**: MDX-Net can erase loud shouts under heavy drums or leave synth/guitar bleed at phrase tails. Never judge timing from isolated vocals alone when energy looks suspicious.
2. **Never force `channel: "side"` on centered `(...)` vocals**: Forcing `Side` on centered backing vocals aligns to `-30 dB` stereo reverb and smears internal syllables 300–770 ms late. Use `"auto"` or `"mono"`.
3. **Never relax lead tails unconditionally across lines into next-line `(...)`**: Only inline lead → `(...)` allows `+250 ms` overlap.
4. **Never enable full-song `Side` feature extraction on CPU**: Keep `compute_side=False`; `_LocalSideExtractor` computes `Side` on demand only inside audited windows.
5. **Never rely on auto-disambiguation for `私` or `開か`**: Both are intentionally excluded from automatic disambiguation; verify by ear and override in `"readings"` if needed.
6. **PowerShell 5.1 syntax**: Never use `&&`; use `;` or separate lines.
7. **Always check for sustained multi-line `(...)` counter-melody pads**: Never assume a standalone `(...)` line (e.g., `(まぶしい)`, `(明日に)`) is a short breathy pre-phrase squeezed before the next lead line. Listen across the entire next 1–2 lead lines in `mid`/`side`/`mix` — it may be a 4–5 s sustained choral counter-melody singing underneath the lead melody.
8. **Never mistake `っ` (sokuon) / plosive closures for word gaps in `tokens` mode**: A `50–100 ms` dip inside a geminate word (`それって`) is the `っ` closure, not a space before the following English phrase. Always verify where the final English word (`SO COOL!`, `NO CHANCE?`) lands on audio + ruler so it isn't dropped or misidentified as a pre-hum before the next lead line.
9. **Audit polyphonic held tails explicitly & exclude reverb tails**: In call-and-response or alternating `(...)` / lead passages (e.g., `(STOP OR GO?)`, `(誰よりも) どこまでも`), listen to how long Voice A's final vowel genuinely sustains underneath Voice B and set `"explicit_end_sec"` (in `window` mode) or the exact `end` (in `tokens` mode). Conversely, close non-overlapping `tokens` phrases right at audible vowel release rather than trailing stereo reverb.
10. **If using Lin-K Lyrics CLI in PowerShell, always pipe to `| Out-Host`**: Because `Lin-K Lyrics.exe` is built as a Windows GUI subsystem executable, running it bare in PowerShell returns immediately and terminates FFmpeg mid-encode. Piping `| Out-Host` forces synchronous completion.
