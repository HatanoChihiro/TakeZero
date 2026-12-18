# TakeZero · 一遍过 — AI 口播智能粗剪与语音补录控制台

面向 Windows 的本地化 AI 口播视频粗剪、逐字稿精修、零样本 AI 补录/全片重配与精准字幕导出工具。

## 核心特性

- **多引擎语音听写**：支持 `FunASR Paraformer-zh`（GPU + 原生热词 + 句级时间戳）、`sherpa-onnx Paraformer-zh`（轻量极速）与 `faster-whisper`（`large-v3-turbo` / `medium` 等），听写缓存与热词预设统一保存在 `./userdata/`。
- **AI / 本地规则粗剪与字幕校对**：
  - 支持 **本地规则（免 AI / 0 配置）** 极速离线粗剪（自动去口癖、跨句前缀重录检测、热词同音/大小写校对），也支持国内直连 OpenAI 兼容接口（DeepSeek / 硅基流动 / 阿里云百炼 / 本地 Ollama / Gemini / OpenAI）以及本地 CLI（`agy`、`Codex CLI`、`Claude Code CLI`），内置「测试连通性」一键验证。
  - 自动识别重录、换措辞重说、口癖与句内局部卡壳（词级删词），同步完成专有名词热词校对与长句逗号断句。
- **剪映风交互式逐字稿精修**：
  - HTTP Range 本地流式预览、自动跳过已删片段、左键定位播放、右键整句删/留、拖选文字局部删词、双击行内编辑字幕。
  - 深色 / 浅色双主题与中英双语切换，设置与热词预设自动持久化至 `./userdata/preferences.json`。
- **多方式语音补录 / 全片重配（能力边界与硬件要求）**：
  - **手动补录（零显卡门槛，全机型可用）**：选中任意句子后可直接在网页点击 **「麦克风补录」** 或 **「传音频替换」**（`.wav/.mp3/.m4a`），实时试听并按新音频时长自动变速对齐画面。
  - **本地 AI 声音克隆**：内置底部横向「服务控制台」，自动探测本地 `IndexTTS-2`（`:8000`，建议 **6～8GB+ N 卡与 16GB 内存**）与 `GPT-SoVITS`（`:9880`，推理最低 **4GB N 卡**）安装状态；未安装引擎将禁用启动按钮并提示来源，不会报错崩溃。
  - **导出画面对齐**：**导出时按配音时长自动变速对齐画面**（不修改说话人口型）。
  - *合规提示：声音补录仅限用于本人或已获授权的音视频素材修正。*
- **高速精准导出与轻薄本友好**：
  - 多路并行 `h264_nvenc`（无独显自动回退 `libx264`，支持勾选 **「低占用导出」** 限制 CPU 并发与线程防轻薄本卡顿）切片 + MPEG-TS 无损拼接；临时切片固定在 `./cache/tmp` 并在导出后自动清理。
  - 所有模型与依赖缓存（`HF_HOME`、`MODELSCOPE_CACHE`、`TORCH_HOME`、`TIMM_CACHE_DIR`、`UV_CACHE_DIR`、`PIP_CACHE_DIR`、`XDG_CACHE_HOME`）全部锁定项目内部 `./cache/`，不污染 C 盘。
  - 导出前用 `ffprobe` 实测每段物理时长消除累计漂移，同步输出防英文截断、防单字孤立的短行 `.srt` 字幕与剪辑软件通用 `.edl` 工程文件。

---

## 一、快速上手（Lite 版 vs Full 整合包）

### 方式 A：Full 买断离线整合包（解压即用）
1. 将压缩包解压到**纯英文路径**（例如 `D:\TakeZero`，**切勿包含中文或特殊字符**，目录支持含空格或整体复制到其他盘符）。
2. 双击 **`start_console.bat`** 即可自检并启动（会自动检测 `./runtime/python`、`./runtime/ffmpeg` 与端口占用，异常时停驻提示不闪退）。

### 方式 B：Lite 轻量版（零环境一键安装）
无需提前安装 Python、Git 或 FFmpeg，解压到纯英文路径后双击根目录 **`install.bat`**：
1. 自动检测显卡并匹配方案：有 N 卡时自动匹配 PyTorch（RTX 50 系 `cu128`，20–40 系 `cu124`）；**无独显轻薄本自动推荐免 PyTorch 的 `sherpa-onnx` + 轻量 ONNX 模型（~250MB）+ 不装本地 AI TTS（改用麦克风手动补录）**，整套环境仅约 ~500MB。
2. 自动拉取便携 `uv` 创建可迁移 Python 3.10 运行时至 `./runtime/python`，并注入 Windows `torchaudio` 音频补丁。
3. 自动下载便携 FFmpeg 至 `./runtime/ffmpeg`。
4. 按交互选项安装 `FunASR` / `sherpa-onnx` / `faster-whisper` 与可选 `IndexTTS-2` / `GPT-SoVITS` 至 `./engines/` 与 `./models/`。
5. 自动初始化 `.env` 并在桌面创建快捷方式 **`TakeZero · 一遍过.lnk`**（如系统受限则回退 `TakeZero.lnk`）。

> 常用安装参数（在 PowerShell 中传给 `deploy/install.ps1`）：
> - `-SkipModels`：仅部署运行环境，跳过大模型权重下载
> - `-UseOfficialHF` / `-UseOfficialPyPI`：切换为官方源
> - `-NoLaunch`：安装完成后不自动启动控制台

---

## 二、日常使用、端口配置与排错

1. **启动与自定义端口**：双击桌面快捷方式 `TakeZero · 一遍过` 或根目录 `start_console.bat` 启动（默认 `http://127.0.0.1:7860`）。如需更换端口，在 `.env` 中设置 `APP_PORT=7861`（同时兼容 `PORT`）。
2. **首启配置与连通性测试**：在左侧「AI 接口 / 本地 CLI」配置 API Key（点击「保存到 .env」）或选择本地 CLI，点击 **「测试连通性」** 验证耗时与配置有效性。
3. **一键脱敏诊断**：遇到环境或运行问题时，点击页面底部的 **「环境自检」** 或 **「复制诊断信息」**，将自动采集版本、GPU/PyTorch/FFmpeg 状态、端口占用与最近 50 行错误日志，并**自动脱敏隐藏所有 Key/Token 与系统用户名**。
4. 详细使用说明与常见报错排查请阅读 [使用与排错指南.md](./使用与排错指南.md)；第三方组件与商用分发授权详见 [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md)。

---

## 三、发布打包与无损升级（维护者用）

- **双轨发布打包**（`deploy/package_release.ps1`，内置 `.env` 与密钥防泄漏扫描门禁）：
  ```powershell
  # 打包 Lite 轻量版（输出到 ./dist/）
  powershell -ExecutionPolicy Bypass -File .\deploy\package_release.ps1 -Edition Lite

  # 打包 Full 离线整合包（打包前自动校验 runtime/engines/models 非空）
  powershell -ExecutionPolicy Bypass -File .\deploy\package_release.ps1 -Edition Full
  ```
- **无损覆盖升级**（`deploy/apply_update.ps1`，严格保留 `.env`、`./userdata/`、`./models/`、`./outputs/`）：
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\deploy\apply_update.ps1 -UpdateSource .\TakeZero-v1.0.1-lite-win64.zip
  ```

---

## 四、开源协议与第三方声明

- 本项目主程序代码基于 **[GNU GPL-3.0](./LICENSE)** 开源发布；允许免费获取源码及针对一键环境整合包、教程与技术支持进行合法商业分发，衍生分发须继续遵循 GPL-3.0 协议。
- 整合包若随附 `gyan.dev` 便携版 FFmpeg（GPL-3.0），对应版本源码可通过 [FFmpeg 官方源码仓库](https://ffmpeg.org/download.html) 与 [gyan.dev 发行页面](https://www.gyan.dev/ffmpeg/builds/) 获取；第三方模型权重（`IndexTTS-2`、`FunASR` / `Paraformer-zh`、`Whisper` 等）仍受各自上游协议约束，详见 [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md)。
