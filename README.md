# agykara

一体化日语卡拉 OK 自动注音、声学强对齐、Gemini 多模态听审精修、离线人声分离（整合 UVR5 MDX-Net + DeNoise-Lite）与 RhythmicaLyrics 剪贴板 `.lrc` 生成工具（Antigravity Skill + Python CLI，零外部 API 费用）。

---

## 🤖 给 Antigravity / AI 助手的自动安装指南（推荐）

> **致使用者**：只需把本仓库地址 `https://github.com/Guess00/agy-kara` 直接发给 Antigravity 里的 Gemini，说一句 **「帮我安装这个仓库里的 agykara skill」**，AI 会按下方流程全自动完成检测、按需下载与安装。

**AI Agent Auto-Install Protocol（请严格按顺序执行）：**

### Step 1：轻量克隆代码（先跳过 `models/` 目录，避免白下载 73 MB 模型）
选择一个合适的本地存放目录（如用户工作目录或 `~/agy-kara`），使用 sparse-checkout 仅拉取代码、安装器与 Skill 模板：
```bash
git clone --filter=blob:none --no-checkout https://github.com/Guess00/agy-kara.git
cd agy-kara
git sparse-checkout init --cone
git sparse-checkout set agykara skill
git checkout
```
*(若环境不支持 sparse-checkout，直接 `git clone https://github.com/Guess00/agy-kara.git` 亦可，后续步骤完全兼容。)*

### Step 2：先检测用户电脑里是否已有 UVR5 人声分离模型
在下载任何模型之前，先执行检测脚本扫描常见 UVR5 / `audio-separator` / 已有 Skill 模型目录：
```bash
python install.py --detect-models --json
```
根据返回结果处理 `UVR-MDX-NET-Inst_HQ_5.onnx`（56.34 MB）与 `UVR-DeNoise-Lite.pth`（17.09 MB）：
- **两个都已找到**：直接复用本机已有路径，**无需从仓库下载模型**！
- **有缺失**：先向用户确认（可与 Step 3 合并一次提问）：
  1. 电脑里是否已经装过 Ultimate Vocal Remover（UVR5）或在其他目录存有这两个模型？（若有，用户提供路径后在 Step 4 传入 `--search-dir "<模型目录>"`）
  2. 如果用户电脑里没有，则在 Step 4 加上 `--download-missing-models`，脚本只会从本仓库下载**缺失的那几个模型**到 `<repo>/models/`。

### Step 3：询问用户是否已安装 Lin-K Lyrics（可选扩展）
向用户询问：
> 你电脑上是否安装了 **Lin-K Lyrics**（用于将视频与人声/伴奏一键封装为 Hi-Res `on_vocal.mkv` / `off_vocal.mkv`）？
> - **如果有**：请提供 `Lin-K Lyrics.exe` 的路径（以及可选的 FFmpeg `bin` 目录），安装时传入 `--link-lyrics-exe "<路径>"`。
> - **如果没有**：安装时传入 `--no-link-lyrics`，封装功能会作为可选扩展保留，日后随时可补配。

### Step 4：安装依赖并部署整合版 `agykara` Skill
根据前两步确认的信息执行安装（默认将整合后的单一 Skill 安装到 `~/.gemini/config/skills/agykara/SKILL.md`）：
```bash
# 示例 A：本机无模型（从仓库补齐）+ 未安装 Lin-K Lyrics
python install.py --install-deps --download-missing-models --no-link-lyrics

# 示例 B：复用本机自定义目录的 UVR5 模型 + 已安装 Lin-K Lyrics
python install.py --install-deps --search-dir "D:\UVR5\models" --download-missing-models --link-lyrics-exe "D:\Lin-K\Lin-K Lyrics.exe"
```
> 提示：若用户只需检查依赖而不自动 pip 安装，可先运行 `python install.py --check-deps --json`。

### Step 5：运行自检
```bash
python install.py --verify
```
确认依赖、模型路径、已安装 Skill 及 CLI 入口全部 `PASS` 后，告知用户安装完成（如需让 Antigravity 立即识别新 Skill，可提醒刷新或新开对话）。

---

## 核心特性

- **一体化整合 Skill（`agykara`）**：将独立离线人声分离（原 `vocal-extract`）完整并入 `agykara`，一个 Skill 覆盖全流程：
  - **离线人声分离 / 去伴奏 / 降噪**：内置 UVR5 `UVR-MDX-NET-Inst_HQ_5.onnx` + `UVR-DeNoise-Lite.pth`（`vr_net` CascadedNet），支持单曲、批量目录、纯伴奏输出（`--keep-inst`）与纯降噪（`--denoise-only`），无需打开 UVR5 GUI。
  - **日语振假名自动注音**：逐字注音 + 熟字训分组（带 RhythmicaLyrics `＋`）、促音附着、长音符号直连、括号和声前后自动全角空格、英文音节切分。
  - **本地 `MMS_FA` 强对齐 + Mid/Side 声道和声分析**：通过分离后立体声人声的 Mid `(L+R)/2` 与 Side `(L-R)/2` 声道处理主唱与和声重叠，含 HNR 气声拒判尾音膝点检测与 YIN 基频门控单音节融合。
  - **零外部 API 多模态听审精修**：导出紧凑 16 kHz `mid`/`side`/`mix` 审计片段与 50 ms dB 标尺，配合 Antigravity 内置 Gemini 多模态能力直接听审并生成 `timing_overrides.json`。
  - **RhythmicaLyrics 剪贴板 `.lrc` 一键输出**：自动校验零缺字、零语法错误并复制到剪贴板。
  - **可选扩展 — Lin-K Lyrics 封装**：已安装 Lin-K Lyrics 的用户可在安装时填入路径，直接口头喊「封装」生成 `on_vocal.mkv` 与 `off_vocal.mkv`。

---

## 仓库结构

```text
agykara/
├── README.md                    # 本说明（含 Antigravity 自动安装协议）
├── LICENSE                      # MIT License 及第三方组件致谢
├── requirements.txt             # Python 依赖清单
├── install.py                   # 零依赖智能安装脚本（本机模型检测 / 按需下载 / Lin-K 配置 / 自检）
├── agykara/
│   ├── run_kara.py              # 端到端日卡注音与打轴 CLI
│   ├── vocal_extract.py         # 离线 UVR5 人声/伴奏分离与降噪 CLI
│   ├── ruby_engine.py           # 日语振假名与英文音节切分引擎
│   ├── align_engine.py          # MMS_FA 强对齐与 Mid/Side 声道分析引擎
│   ├── postprocess_rl.py        # RhythmicaLyrics 后处理、融合与校验
│   ├── audit_clips.py           # 16 kHz 多模态审计片段与标尺导出工具
│   └── vr_net/                  # VR DeNoise-Lite CascadedNet 网络实现
├── skill/
│   └── SKILL.md                 # 整合版 agykara Skill 模板
└── models/                      # UVR5 分离与降噪模型（供本机无模型时按需下载）
    ├── UVR-MDX-NET-Inst_HQ_5.onnx   (56.34 MB)
    └── UVR-DeNoise-Lite.pth         (17.09 MB)
```

---

## 手动安装与命令行用法

### 交互式一键安装
```bash
git clone https://github.com/Guess00/agy-kara.git
cd agy-kara
python install.py
python install.py --verify
```

### 直接命令行使用
```bash
# 1. 端到端日卡注音 + 对齐 + 生成 RhythmicaLyrics 剪贴板 .lrc
python agykara/run_kara.py \
  --audio "path/to/song.wav" \
  --lyrics "path/to/song.txt" \
  --out-dir "output/song_name" \
  --copy

# 2. 导出 16 kHz 多模态听审音频与 50 ms 标尺
python agykara/audit_clips.py export \
  --lyrics "path/to/song.txt" \
  --out-dir "output/song_name" \
  --vocals "output/song_name/vocals.wav" \
  --mix "path/to/song.wav"

# 3. 单独离线提取人声（并保留纯伴奏）
python agykara/vocal_extract.py "path/to/song.wav" --keep-inst
```

---

## 环境要求

- **Python**: 3.10+（推荐 Windows / macOS / Linux，CPU 即可运行）
- **FFmpeg**: 处理 `.mp3` / `.m4a` / `.aac` 等非 WAV/FLAC 格式或使用 Lin-K 封装时需要
- **首次对齐自动下载**：首次运行 `run_kara.py` 时，`torchaudio.pipelines.MMS_FA` 会自动下载 Meta `MMS_FA` 声学对齐权重到 PyTorch 缓存目录

---

## 致谢与协议

- 本项目代码采用 **MIT License**，详见 [LICENSE](./LICENSE)。
- 人声分离模型 `UVR-MDX-NET-Inst_HQ_5.onnx`、`UVR-DeNoise-Lite.pth` 与 `agykara/vr_net/` 网络架构来自 [Ultimate Vocal Remover (UVR5)](https://github.com/Anjok07/ultimatevocalremovergui)（MIT License）。
- 声学强制对齐使用 `torchaudio.pipelines.MMS_FA`（Meta Massively Multilingual Speech）。
- 输出 `.lrc` 格式兼容 [RhythmicaLyrics](http://suwa.s57.xrea.com/rl/)。
