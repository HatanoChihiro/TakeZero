# TakeZero · 一遍过

> Local-first AI talking-head rough-cut, interactive transcript editing, mic/AI voice overdubbing, and zero-drift subtitle/timeline export studio.  
> 本地优先的 AI 口播智能粗剪、交互式逐字稿精修、手动/AI 语音补录与零漂移字幕工程导出工具。

[简体中文](#简体中文) | [English](#english) · [License (GNU GPL-3.0)](./LICENSE) · [Third-Party Licenses](./THIRD_PARTY_LICENSES.md)

---

<a id="简体中文"></a>
## 简体中文

![TakeZero · 一遍过（中文深色主题）](./docs/images/ui-zh-dark.png)

### 核心特性

- **多引擎语音听写**：支持 `sherpa-onnx Paraformer-zh`（纯 CPU 轻量极速，适合轻薄本）、`faster-whisper`（多语种）与 `FunASR Paraformer-zh`（GPU + 原生热词 + 句级时间戳），听写缓存与热词预设统一保存在 `./userdata/`。
- **规则 / AI 语义粗剪与校对**：
  - 支持 **本地规则（免 AI / 0 配置）** 极速离线粗剪（自动去口癖、跨句前缀重录检测、热词同音/大小写校对），也支持 OpenAI 兼容接口（DeepSeek / 硅基流动 / 阿里云百炼 / 本地 Ollama / Gemini / OpenAI）以及本地 CLI（`agy`、`Codex CLI`、`Claude Code CLI`），内置「测试连通性」一键验证。
  - 自动识别重录、换措辞重说、口癖与句内局部卡壳（词级删词），同步完成专有名词热词校对与长句逗号断句。
- **交互式逐字稿精修**：
  - HTTP Range 本地流式预览、自动跳过已删片段、左键定位播放、右键整句删/留、拖选文字局部删词、双击行内编辑字幕。
  - 深色 / 浅色双主题与中英双语切换，设置与热词预设自动持久化至 `./userdata/preferences.json`。
- **多方式语音补录与画面对齐**：
  - **手动补录（零显卡门槛）**：选中任意句子即可在网页点击 **「麦克风补录」** 直接录音或 **「传音频替换」**（`.wav/.mp3/.m4a`），实时试听。
  - **本地 AI 声音克隆**：内置底部「服务控制台」，支持对接本地 `IndexTTS-2`（`:8000`，建议 6～8GB+ N 卡与 16GB 内存）、`GPT-SoVITS`（`:9880`，推理最低 4GB N 卡）或 `OpenAI 兼容 TTS`。
  - **导出对齐**：**导出时按配音时长自动变速对齐画面**（不修改说话人口型）。*声音补录仅限用于本人或已获授权的音视频素材修正。*
- **高速精准导出与零 C 盘缓存**：
  - 多路并行 `h264_nvenc`（无独显自动回退 `libx264`，支持勾选 **「低占用导出」** 限制 CPU 并发与线程防轻薄本卡顿）切片 + MPEG-TS 无损拼接；临时切片固定在 `./cache/tmp` 并在导出后自动清理。
  - 模型与依赖缓存（`HF_HOME`、`MODELSCOPE_CACHE`、`TORCH_HOME`、`TIMM_CACHE_DIR`、`UV_CACHE_DIR`、`PIP_CACHE_DIR`、`XDG_CACHE_HOME`）全部锁定项目内部 `./cache/`。
  - 导出前用 `ffprobe` 实测每段物理时长消除累计漂移，同步输出防英文截断、防单字孤立的短行 `.srt` 字幕与 `.edl` 工程文件。

### 安装与运行

#### 1. 前置环境
- **Python 3.10+**（推荐 3.10～3.12）
- **FFmpeg & FFprobe**（加入系统 `PATH`，或放置在 `./runtime/ffmpeg/bin/`）：
  - Windows：`winget install Gyan.FFmpeg` 或从 [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) / [BtbN](https://github.com/BtbN/FFmpeg-Builds/releases) 获取
  - macOS：`brew install ffmpeg`

#### 2. 安装 Python 依赖
```bash
# 建议放在纯英文路径下（如 D:\TakeZero）
python -m venv .venv
# Windows 激活（macOS/Linux 使用 source .venv/bin/activate）
.venv\Scripts\activate

pip install -r requirements.txt
```

> 如需启用 GPU 版 `FunASR` 或本地 `IndexTTS-2`，请先按本机 NVIDIA 显卡安装对应 CUDA 版本的 PyTorch，再安装 `funasr`、`modelscope`。

#### 3. 准备模型（按需）
- **`sherpa-onnx` 中文轻量模式（推荐轻薄本）**：将 `paraformer-zh`（`model.int8.onnx`、`tokens.txt`）放入 `./models/paraformer-zh/`，将 `ct-punc`（`model.onnx`、`tokens.json`）放入 `./models/ct-punc/`。
- **`faster-whisper`**：首次运行时自动拉取模型至 `./cache/`（或预先放入 `./models/<model_size>/`）。

#### 4. 配置与启动
1. 复制 `.env.example` 为 `.env`，按需填入 `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`（若使用「本地规则（免 AI）」或本地 Ollama 可留空）。
2. 如需修改端口，在 `.env` 中设置 `APP_PORT=7861`（默认 `7860`）。
3. 启动控制台：
   ```bash
   python app.py
   # Windows 也可直接运行 start_console.bat 或 start.bat
   ```

### 使用与排错提示

- **首启验证**：在左侧「AI 接口 / 本地 CLI」选择「本地规则（免 AI）」、填写 API Key（点击「保存到 .env」）或切换本地 CLI，点击 **「测试连通性」** 验证。
- **一键脱敏诊断**：点击底部 **「环境自检」** 或 **「复制诊断信息」**，将自动采集版本、GPU/PyTorch/FFmpeg 状态、端口占用与最近 50 行错误日志，并**自动脱敏隐藏所有 Key/Token 与系统用户名**。
- **路径与显存**：建议放在纯英文路径（避免部分底层推理引擎/滤镜对中文路径兼容异常）；6GB 显存设备使用 `IndexTTS-2` 补录后、导出成片前，可在底部控制台先停止 `IndexTTS-2` 释放显存。

---

<a id="english"></a>
## English

![TakeZero Web Studio (English Light Theme)](./docs/images/ui-en-light.png)

### Key Features

- **Multi-Engine Speech Transcription**: Supports `sherpa-onnx Paraformer-zh` (lightweight CPU-only), `faster-whisper` (multilingual), and `FunASR Paraformer-zh` (GPU + native hotwords + sentence timestamps), with transcription caches and hotword presets stored in `./userdata/`.
- **Rule-Based & AI Semantic Rough-Cut**:
  - Includes a zero-config **Local Rules** mode (removes filler words, detects prefix retakes, and applies hotword corrections with no API key or extra VRAM).
  - Compatible with OpenAI-style APIs (DeepSeek, SiliconFlow, DashScope, local Ollama, Gemini, OpenAI) and local CLIs (`agy`, `Codex CLI`, `Claude Code CLI`) with a built-in **Test Connection** button.
- **Interactive Transcript Editor**:
  - HTTP Range streaming preview, auto-skip deleted segments, click-to-seek, right-click segment toggle, drag-to-delete words, and double-click inline subtitle editing.
  - Bilingual (`ZH` / `EN`) and dual-theme (`Light` / `Dark`) UI; settings and presets automatically persist in `./userdata/preferences.json`.
- **Flexible Voice Overdubbing (Mic + Upload + Local TTS)**:
  - **Manual Overdub (No GPU Required)**: Record directly via browser microphone (**Mic Overdub**) or upload `.wav / .mp3 / .m4a` clips (**Upload Audio**) for any selected sentence.
  - **Local Voice Cloning**: Built-in service dock supports `IndexTTS-2` (`:8000`, 6–8GB+ NVIDIA VRAM recommended), `GPT-SoVITS` (`:9880`, 4GB+ VRAM), or OpenAI-compatible TTS endpoints.
  - **Timeline Alignment**: Export automatically time-stretches video clips to match dubbed audio duration (no lip/mouth modification). *Voice dubbing is strictly intended for your own or authorized materials.*
- **Fast Zero-Drift Export & Portable Caching**:
  - Multi-worker `h264_nvenc` (falls back to `libx264`, with an optional **Low-Resource Export** toggle to throttle CPU usage on thin-and-light laptops) + lossless MPEG-TS concatenation in `./cache/tmp` (cleaned after export).
  - All cache paths (`HF_HOME`, `MODELSCOPE_CACHE`, `TORCH_HOME`, `TIMM_CACHE_DIR`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`, `XDG_CACHE_HOME`) are pinned inside `./cache/`.
  - Measures actual physical clip durations via `ffprobe` before stitching to eliminate cumulative drift, exporting crisp short-line `.srt` subtitles and `.edl` timelines.

### Installation & Quick Start

#### 1. Prerequisites
- **Python 3.10+** (3.10–3.12 recommended)
- **FFmpeg & FFprobe** (available in `PATH`, or placed under `./runtime/ffmpeg/bin/`):
  - Windows: `winget install Gyan.FFmpeg` or download from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) / [BtbN](https://github.com/BtbN/FFmpeg-Builds/releases)
  - macOS: `brew install ffmpeg`

#### 2. Install Dependencies
```bash
# Use an ASCII-only folder path (e.g. D:\TakeZero)
python -m venv .venv
# Windows (on macOS/Linux: source .venv/bin/activate)
.venv\Scripts\activate

pip install -r requirements.txt
```

> To use GPU `FunASR` or local `IndexTTS-2`, install the matching CUDA PyTorch wheels for your NVIDIA GPU first, then install `funasr` and `modelscope`.

#### 3. Models (Optional / On Demand)
- **`sherpa-onnx` lightweight Chinese mode**: Place `paraformer-zh` (`model.int8.onnx`, `tokens.txt`) in `./models/paraformer-zh/` and `ct-punc` (`model.onnx`, `tokens.json`) in `./models/ct-punc/`.
- **`faster-whisper`**: Downloads automatically into `./cache/` on first run (or place weights in `./models/<model_size>/`).

#### 4. Configure & Launch
1. Copy `.env.example` to `.env` and set `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL` if using a remote API (optional when using **Local Rules** or local Ollama).
2. Set `APP_PORT=7861` in `.env` if port `7860` is occupied.
3. Start the studio:
   ```bash
   python app.py
   # On Windows you can also run start_console.bat or start.bat
   ```

### Diagnostics & Troubleshooting

- **Sanitized Diagnostics**: Click **Diagnostics** or **Copy Diagnostics** in the bottom bar to collect version, GPU/PyTorch/FFmpeg status, port state, and the last 50 error log lines with all API keys, tokens, and OS usernames automatically masked.
- **ASCII Path Notice**: Keep the folder under an ASCII-only path to avoid path-encoding issues in underlying audio/video engines.

---

## License / 开源协议

- Released under **[GNU GPL-3.0](./LICENSE)**.
- Third-party components and model weight license details are documented in [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md).
