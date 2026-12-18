# TakeZero · 一遍过 第三方组件与商业分发协议审计（THIRD_PARTY_LICENSES）

> **本项目开源协议**：TakeZero · 一遍过 主程序采用 **GNU GPL-3.0** 开源（见根目录 [LICENSE](./LICENSE)）。  
> **审计范围**：覆盖 TakeZero 主程序依赖（`requirements.txt` / `deploy/install.ps1`）、前端（纯原生 HTML/CSS/JS，无外部 npm/CDN 构建依赖）、便携二进制工具、外置语音推理引擎与模型权重。  
> **说明**：Lite 版仅分发主程序源码与安装脚本，组件在用户本机按需拉取；Full 版为离线买断整合包，随包附带 `./runtime/`、`./engines/index-tts/` 与 `./models/`，除遵守 GPL-3.0 外，仍须同步履行第三方模型权重协议的随附声明义务。

---

## 一、第三方组件与模型权重协议总览

| 组件名称 | 版本/来源 | 代码协议 | 模型权重协议 | 付费离线包分发风险 | 建议分发策略 |
| --- | --- | --- | --- | --- | --- |
| **FunASR**（含 `Paraformer-zh` / `fsmn-vad` / `ct-punc`） | `funasr` + `modelscope`（阿里达摩院） | MIT | ModelScope / DAMO 模型协议（允许商用，需保留署名与声明，按“现状”提供） | **中**（权重协议含署名、禁止恶意诋毁及特定场景免责条款，且依赖版本可能变动） | Lite/Full 均可在安装期由用户端拉取；若打入 Full 离线包，须完整附带 ModelScope 原模型 `LICENSE` 与署名声明 |
| **sherpa-onnx** + `Paraformer-zh` ONNX | `sherpa-onnx`（`k2-fsa/sherpa-onnx`） | Apache-2.0 | 继承上游 DAMO `Paraformer-zh` / `ct-punc` 协议（部分社区转换仓库标 MIT） | **低–中**（框架宽松，权重仍受上游达摩院模型条款约束） | 随包保留 Apache-2.0 与上游模型声明；或首次运行时按需下载权重 |
| **faster-whisper** + Whisper 权重 | `faster-whisper`（Systran）+ `CTranslate2` + OpenAI Whisper（`large-v3-turbo` / `large-v3` / `medium` / `small`） | MIT | MIT（OpenAI Whisper） | **低**（代码与权重均允许商用再分发，需附带版权与许可声明） | 可安全打入 Full 离线包，在包内保留 `faster-whisper`、`CTranslate2` 与 Whisper 的 MIT 声明 |
| **IndexTTS-2** | `index-tts/index-tts` + `IndexTeam/IndexTTS-2`（Bilibili） | Apache-2.0 | **bilibili Model Use License Agreement**（商用限月活 < 1 亿且年营收 < 10 亿人民币；禁止用于训练其他外部模型） | **高（强合规要求）** | 若打入 Full 离线包，必须随包附带 `IndexTeam/IndexTTS-2` 原版 `LICENSE.txt` 与版权声明，并在界面保留声音授权合规提示；若希望降低合规负担，改为安装期用户端拉取 |
| **GPT-SoVITS** | `RVC-Boss/GPT-SoVITS` + `lj1995/GPT-SoVITS` | MIT | MIT 仓库 + 混合上游预训练权重（`chinese-hubert-base` 等，部分底座协议需逐一核验） | **高（不建议打入付费包）** | TakeZero 仅通过 HTTP 接口（`:9880`）集成，**`package_release.ps1` 默认不将 GPT-SoVITS 打入 Full 包**；由用户在安装期自行选择拉取并自行承担声音授权合规 |
| **FFmpeg（当前 `gyan.dev` 便携版）** | `gyan.dev` `ffmpeg-release-essentials.zip`（实测含 `--enable-gpl --enable-version3`） | **GPL-3.0**（含 `libx264` / `libx265`） | 不适用 | **低–中（已与主程序 GPL-3.0 兼容，需履行源码提供义务）** | 主程序已采用 GPL-3.0；打入 `Full` 离线包时须随包保留 `LICENSE`（GPL-3.0），并在随包说明中提供所附带版本 FFmpeg 源码获取方式（或三年期书面源码提供承诺） |
| **uv** | `astral-sh/uv`（Windows 单文件二进制） | MIT / Apache-2.0 双许可 | 不适用 | **低** | 可安全随包分发，附带 MIT/Apache-2.0 声明即可 |
| **PyTorch / torchvision / torchaudio** | PyTorch（`cu128` / `cu124` / `cpu`） | BSD-3-Clause（注：CUDA Wheel 内含 NVIDIA CUDA 运行库，受 NVIDIA EULA 约束） | 不适用 | **中**（PyTorch 本身宽松，CUDA 二进制再分发受 NVIDIA EULA 条款约束） | 保留 BSD-3-Clause 声明；打包 `cu124`/`cu128` 离线包前核验 NVIDIA CUDA Redistribution EULA，或仅打包 CPU/引导用户联网装 CUDA Wheel |
| **FastAPI / Uvicorn / Pydantic / Starlette** | Web 后端框架与校验层 | MIT（FastAPI、Uvicorn、Pydantic） / BSD-3-Clause（Starlette） | 不适用 | **低** | 可安全商用分发，保留对应版权声明 |
| **OpenAI Python SDK / httpx / python-dotenv / huggingface_hub** | AI 接口客户端与环境变量/模型拉取工具 | Apache-2.0（`openai`, `huggingface_hub`）/ BSD-3-Clause（`httpx`, `python-dotenv`） | 不适用 | **低** | 可安全商用分发，保留对应版权声明 |
| **numpy / soundfile / scipy / librosa / transformers** | 科学计算、音频读写与推理辅助库 | BSD-3-Clause（`numpy`, `soundfile`, `scipy`）/ ISC（`librosa`）/ Apache-2.0（`transformers`, `tokenizers`, `accelerate`） | 不适用 | **低** | 可安全商用分发；注：`soundfile` 附带 `libsndfile`（LGPL-2.1/3.0）动态库，保持动态链接不修改即可 |
| **前端界面（`static/index.html`, `static/i18n.js`）** | 自研纯原生 HTML / CSS / JS | 本项目自有代码 | 不适用 | 无 | 零第三方前端包与外部 CDN 依赖 |

---

## 二、⚠️ 需人工拍板的合规项

在正式对外分发/售卖 **Full（买断离线整合包）** 前，以下 4 项合规义务仍须确认落实：

### 1. FFmpeg（`gyan.dev` GPL-3.0 构建）— **对应源码提供义务**
- **现状确认**：TakeZero 主程序已确定采用 **GNU GPL-3.0** 开源，因此与 `gyan.dev`（`--enable-gpl --enable-version3`）之间**不存在闭源传染冲突**，GPL-3.0 亦允许针对整合打包与支持服务收费。
- **仍须履行的义务**：若将 `ffmpeg.exe` 二进制文件直接打入 `Full` 付费离线压缩包分发，依据 GPL-3.0 第 6 条，须随包附带：
  1. 根目录 `LICENSE`（GPL-3.0 全文，`package_release.ps1` 已自动打入）；
  2. 所打包 `gyan.dev` FFmpeg 对应构建版本的**完整对应源码（Corresponding Source）**或明确的第三方源码下载镜像/三年期书面源码提供承诺（例如随包保留 `gyan.dev` 发行页与 FFmpeg 官方对应版本源码归档链接，最稳妥做法是同步备份一份对应版本 `ffmpeg` 源码归档可供下载）。
- **省心替代**：若售卖「预装 Python 运行时的一键包」时改用安装期联网拉取 `ffmpeg`，则无需在付费压缩包内附带二进制与对应源码包。

### 2. IndexTTS-2 模型权重（`bilibili Model Use License Agreement`）
- **风险事实**：`IndexTTS-2` 代码为 Apache-2.0，但 `IndexTeam/IndexTTS-2` 权重受 **Bilibili 模型使用许可协议** 约束：
  - 商用免费门槛为 **MAU < 1 亿且年营收 < 10 亿人民币**；
  - 禁止将权重用于训练或改进其他非 IndexTTS 系列的商业模型；
  - 任何再分发必须原样附带该协议文本与版权声明；
  - 声音克隆涉及肖像/声音人格权，协议将全部法律责任归于使用方与分发方。
- **替代与整改建议**：
  - 若打包入 `Full` 版，必须在 `./models/IndexTTS-2/` 内原样保留官方 `LICENSE.txt`（不可裁剪），并在 UI 与用户协议中明确声明「仅限本人或已获书面授权素材」。
  - 如需彻底规避权重再分发义务，可在 `Full` 版仅保留轻量 ASR 模型，将 `IndexTTS-2` 权重改为一键引导下载。

### 3. FunASR / ModelScope 权重与 NVIDIA CUDA Wheel 再分发条款
- **风险事实**：
  - `Paraformer-zh`、`fsmn-vad`、`ct-punc` 受 ModelScope / 达摩院模型协议约束（需署名与保留原始声明）。
  - `cu124` / `cu128` 版本的 PyTorch Wheel 携带 NVIDIA CUDA 动态库，离线打包需确认符合 NVIDIA CUDA Toolkit EULA 的再分发附件要求。
- **替代与整改建议**：
  - 在 `Full` 包根目录保留本文件与各模型原目录中的 `LICENSE` / `README`。
  - 对外分发的 `Lite` 版无任何打包风险（所有依赖与权重均由用户按官方/镜像源在本地自行安装）。

### 4. GPT-SoVITS（混合底座权重 + 声音克隆合规）
- **当前处理**：`package_release.ps1` 已默认 **排除** `engines/GPT-SoVITS` 与其预训练权重；仅在用户在 `install.bat` 中主动选择时才从上游仓库拉取，避免商业离线包直接承担其混合上游预训练权重（HuBERT/RoBERTa 等）的再分发风险。
