"""One-click GPT-SoVITS v2 voice fine-tuning pipeline using TakeZero's selected ASR engine."""

from __future__ import annotations

import json
import os
import re
import subprocess
import wave
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

from core.runtime_env import (
    TMP_DIR,
    build_cache_env,
    record_error,
    resolve_ffmpeg_bin,
    resolve_python_exe,
)
from core.service_manager import get_gptsovits_dir
from core.transcriber import transcribe_video
from core.tts_client import set_gptsovits_weights


def _sanitize_exp_name(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (raw or "").strip()).strip("_")
    return cleaned or "MyVoice"


def _run_step_cmd(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    step_name: str,
    log_cb: Optional[Callable[[str], None]] = None,
) -> None:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    tail_lines: deque[str] = deque(maxlen=200)
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        clean = raw_line.rstrip("\r\n").strip()
        if not clean:
            continue
        tail_lines.append(clean)
        if log_cb:
            log_cb(clean)
    ret = proc.wait()
    if ret != 0:
        tail = "\n".join(tail_lines)[-1000:]
        record_error(f"GPT-SoVITS one-click step failed ({step_name}): {tail}")
        raise RuntimeError(f"{step_name} 失败 (exit {ret}):\n{tail}")


def _extract_source_32k_wav(media_path: Path, out_wav: Path) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolve_ffmpeg_bin("ffmpeg"),
        "-y",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "32000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg 提取训练音频失败:\n{proc.stderr[-600:]}")


def _build_training_clips(
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge overly short neighboring segments and keep utterances suitable for GPT-SoVITS."""
    valid_raw = [
        {
            "start": max(0.0, float(s["start"])),
            "end": max(0.0, float(s["end"])),
            "text": str(s.get("text", "")).strip(),
        }
        for s in segments
        if str(s.get("text", "")).strip() and float(s["end"]) > float(s["start"]) + 0.1
    ]
    valid_raw.sort(key=lambda x: x["start"])

    merged: list[dict[str, Any]] = []
    for item in valid_raw:
        dur = item["end"] - item["start"]
        if merged:
            prev = merged[-1]
            prev_dur = prev["end"] - prev["start"]
            gap = item["start"] - prev["end"]
            if prev_dur < 2.5 and gap <= 0.8 and (item["end"] - prev["start"]) <= 9.0:
                prev["end"] = item["end"]
                prev["text"] = f"{prev['text']} {item['text']}".strip()
                continue
        if dur >= 0.3:
            merged.append(dict(item))

    return [c for c in merged if 0.8 <= (c["end"] - c["start"]) <= 14.0 and c["text"]]


def _find_newest_weight(folder: Path, exp_name: str, pattern: str) -> str:
    if not folder.is_dir():
        return ""
    matches = [p for p in folder.glob(pattern) if p.is_file() and exp_name.lower() in p.name.lower()]
    if not matches:
        matches = [p for p in folder.glob(pattern) if p.is_file()]
    if not matches:
        return ""
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return str(matches[0])


def run_one_click_finetune(
    media_path: str | Path,
    exp_name: str,
    asr_model: str = "paraformer-zh",
    language: str = "zh",
    hotwords: str = "",
    base_url: str = "http://127.0.0.1:9880",
    sovits_epochs: int = 8,
    gpt_epochs: int = 15,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Run full GPT-SoVITS v2 fine-tuning from a single audio/video file."""
    def _emit_prog(ratio: float, desc: str) -> None:
        if progress_cb:
            progress_cb(ratio, desc)
        if log_cb:
            log_cb(f"[{int(round(ratio * 100)):>3}%] {desc}")
    src_path = Path(str(media_path).strip().strip('"').strip("'"))
    if not src_path.is_file():
        raise FileNotFoundError(f"找不到训练音频/视频文件：{src_path}")

    safe_exp = _sanitize_exp_name(exp_name)
    gptsovits_dir = get_gptsovits_dir()
    s2_script = gptsovits_dir / "GPT_SoVITS" / "s2_train.py"
    s1_script = gptsovits_dir / "GPT_SoVITS" / "s1_train.py"
    if not s2_script.is_file() or not s1_script.is_file():
        raise FileNotFoundError(f"未检测到完整的 GPT-SoVITS 训练源码：{gptsovits_dir}")

    pre_dir = gptsovits_dir / "GPT_SoVITS" / "pretrained_models"
    bert_dir = pre_dir / "chinese-roberta-wwm-ext-large"
    ssl_dir = pre_dir / "chinese-hubert-base"
    s2g = pre_dir / "gsv-v2final-pretrained" / "s2G2333k.pth"
    if not s2g.is_file():
        s2g = pre_dir / "s2G488k.pth"
    s2d = pre_dir / "gsv-v2final-pretrained" / "s2D2333k.pth"
    if not s2d.is_file():
        s2d = pre_dir / "s2D488k.pth"
    s1_pre = pre_dir / "gsv-v2final-pretrained" / "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
    if not s1_pre.is_file():
        s1_pre = pre_dir / "s1bert25hz-2kh-longer-epoch=68e-step=50232.ckpt"

    for req_path, desc in (
        (bert_dir, "chinese-roberta-wwm-ext-large"),
        (ssl_dir, "chinese-hubert-base"),
        (s2g, "SoVITS 底模 (s2G)"),
        (s2d, "SoVITS 底模 (s2D)"),
        (s1_pre, "GPT 底模 (s1)"),
    ):
        if not req_path.exists():
            raise FileNotFoundError(f"缺少 GPT-SoVITS 预训练权重：{desc} ({req_path})")

    tts_python = str(resolve_python_exe(("TTS_PYTHON", "TTS_ENV_PYTHON")))
    base_env = os.environ.copy()
    base_env.update(build_cache_env())
    base_env["PYTHONUNBUFFERED"] = "1"
    base_env["PYTHONIOENCODING"] = "utf-8"
    base_env["PYTHONPATH"] = os.pathsep.join(
        [str(gptsovits_dir), str(gptsovits_dir / "GPT_SoVITS")]
    )

    # Ensure G2PWModel is downloaded once if missing
    if not (gptsovits_dir / "GPT_SoVITS" / "text" / "G2PWModel").exists():
        _emit_prog(0.03, "首次微调：正在准备 GPT-SoVITS 文本前端模型 (G2PW)...")
        _run_step_cmd(
            [tts_python, "-s", "GPT_SoVITS/download.py"],
            gptsovits_dir,
            base_env,
            "准备 G2PW 文本模型",
            log_cb=log_cb,
        )

    # Detect CUDA availability inside TTS runtime
    cuda_probe = subprocess.run(
        [tts_python, "-c", "import torch; print(1 if torch.cuda.is_available() else 0)"],
        capture_output=True,
        text=True,
        env=base_env,
        timeout=30,
    )
    has_cuda = cuda_probe.returncode == 0 and cuda_probe.stdout.strip().endswith("1")
    is_half = has_cuda
    gpu_str = "0" if has_cuda else ""

    # Step 1: Extract 32kHz WAV + transcribe using TakeZero's selected ASR model + slice utterances
    work_dir = gptsovits_dir / "output" / f"tz_train_{safe_exp}"
    wavs_dir = work_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    for old_f in wavs_dir.glob("*.wav"):
        old_f.unlink(missing_ok=True)

    source_32k = work_dir / "source_32k.wav"
    _emit_prog(0.05, f"1/5 正在提取 32kHz 训练干声（{src_path.name}）...")
    _extract_source_32k_wav(src_path, source_32k)

    _emit_prog(0.08, f"1/5 正在使用当前识别模型 ({asr_model}) 自动听写并标注...")

    def _asr_cb(r: float, desc: str) -> None:
        if progress_cb:
            progress_cb(0.08 + 0.14 * max(0.0, min(1.0, r)), f"1/5 {desc}")
        if log_cb:
            log_cb(f"[ASR] {desc}")

    segments, _dur, _from_cache = transcribe_video(
        video_path=src_path,
        model_size=asr_model,
        language=language,
        hotwords=hotwords,
        progress_cb=_asr_cb,
    )
    clips = _build_training_clips(segments)
    if len(clips) < 3:
        raise ValueError(
            f"有效训练片段不足（仅切出 {len(clips)} 段，至少需要 3 段清晰语音）。请提供 1~5 分钟干净人声素材。"
        )

    lang_tag = "EN" if language == "en" else "ZH"
    list_path = work_dir / "train.list"
    list_lines: list[str] = []
    with wave.open(str(source_32k), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        sw = wf.getsampwidth()
        ch = wf.getnchannels()
        for idx, clip in enumerate(clips, start=1):
            s_f = max(0, min(n_frames, int(round(clip["start"] * sr))))
            e_f = max(s_f, min(n_frames, int(round(clip["end"] * sr))))
            if e_f - s_f < int(sr * 0.5):
                continue
            wf.setpos(s_f)
            raw_pcm = wf.readframes(e_f - s_f)
            clip_wav = wavs_dir / f"{safe_exp}_{idx:04d}.wav"
            with wave.open(str(clip_wav), "wb") as out_wf:
                out_wf.setnchannels(ch)
                out_wf.setsampwidth(sw)
                out_wf.setframerate(sr)
                out_wf.writeframes(raw_pcm)
            clean_txt = clip["text"].replace("|", " ").replace("\n", " ").strip()
            list_lines.append(f"{clip_wav}|{safe_exp}|{lang_tag}|{clean_txt}")

    if len(list_lines) < 3:
        raise ValueError("切分后的有效 WAV 片段不足 3 段，无法开始微调训练。")
    list_path.write_text("\n".join(list_lines) + "\n", encoding="utf-8")

    # Step 2: Feature extraction (1A / 1B / 1C)
    opt_dir = gptsovits_dir / "logs" / safe_exp
    opt_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("2-name2text.txt", "2-name2text-0.txt", "6-name2semantic.tsv", "6-name2semantic-0.tsv"):
        (opt_dir / stale).unlink(missing_ok=True)

    fe_env = dict(base_env)
    fe_env.update(
        {
            "inp_text": str(list_path),
            "inp_wav_dir": str(wavs_dir),
            "exp_name": safe_exp,
            "opt_dir": str(opt_dir),
            "bert_pretrained_dir": str(bert_dir),
            "cnhubert_base_dir": str(ssl_dir),
            "pretrained_s2G": str(s2g),
            "s2config_path": "GPT_SoVITS/configs/s2.json",
            "version": "v2",
            "is_half": str(is_half),
            "i_part": "0",
            "all_parts": "1",
            "_CUDA_VISIBLE_DEVICES": gpu_str,
        }
    )

    _emit_prog(0.26, f"2/5 正在提取文本与音素特征（共 {len(list_lines)} 段）...")
    _run_step_cmd([tts_python, "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"], gptsovits_dir, fe_env, "文本特征提取 (1A)", log_cb=log_cb)
    t0 = opt_dir / "2-name2text-0.txt"
    t_final = opt_dir / "2-name2text.txt"
    if not t0.is_file():
        raise RuntimeError("1A 文本特征文件未生成：2-name2text-0.txt")
    t_text = t0.read_text(encoding="utf-8").strip("\n")
    t0.unlink(missing_ok=True)
    if not t_text:
        raise RuntimeError("1A 文本特征内容为空，请检查素材语种与听写文字。")
    t_final.write_text(t_text + "\n", encoding="utf-8")

    _emit_prog(0.35, "2/5 正在提取声学特征 (HuBERT + 32k WAV)...")
    _run_step_cmd([tts_python, "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"], gptsovits_dir, fe_env, "声学特征提取 (1B)", log_cb=log_cb)

    _emit_prog(0.44, "2/5 正在提取语义 Token 特征...")
    _run_step_cmd([tts_python, "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"], gptsovits_dir, fe_env, "语义特征提取 (1C)", log_cb=log_cb)
    sem0 = opt_dir / "6-name2semantic-0.tsv"
    sem_final = opt_dir / "6-name2semantic.tsv"
    if not sem0.is_file():
        raise RuntimeError("1C 语义特征文件未生成：6-name2semantic-0.tsv")
    sem_body = sem0.read_text(encoding="utf-8").strip("\n")
    sem0.unlink(missing_ok=True)
    sem_final.write_text("item_name\tsemantic_audio\n" + sem_body + "\n", encoding="utf-8")

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    batch_sz = 4 if has_cuda else 2

    # Step 3: SoVITS v2 training
    _emit_prog(0.52, f"3/5 正在微调 SoVITS 声学模型（{sovits_epochs} 轮）...")
    s2_cfg_path = gptsovits_dir / "GPT_SoVITS" / "configs" / "s2.json"
    s2_data = json.loads(s2_cfg_path.read_text(encoding="utf-8"))
    (opt_dir / "logs_s2_v2").mkdir(parents=True, exist_ok=True)
    sovits_weights_dir = gptsovits_dir / "SoVITS_weights_v2"
    sovits_weights_dir.mkdir(parents=True, exist_ok=True)
    s2_data["train"]["fp16_run"] = is_half
    s2_data["train"]["batch_size"] = batch_sz
    s2_data["train"]["epochs"] = sovits_epochs
    s2_data["train"]["text_low_lr_rate"] = 0.4
    s2_data["train"]["pretrained_s2G"] = str(s2g)
    s2_data["train"]["pretrained_s2D"] = str(s2d)
    s2_data["train"]["if_save_latest"] = True
    s2_data["train"]["if_save_every_weights"] = True
    s2_data["train"]["save_every_epoch"] = sovits_epochs
    s2_data["train"]["gpu_numbers"] = gpu_str
    s2_data["train"]["grad_ckpt"] = False
    s2_data["train"]["lora_rank"] = 32
    s2_data["model"]["version"] = "v2"
    s2_data["data"]["exp_dir"] = str(opt_dir)
    s2_data["s2_ckpt_dir"] = str(opt_dir)
    s2_data["save_weight_dir"] = "SoVITS_weights_v2"
    s2_data["name"] = safe_exp
    s2_data["version"] = "v2"

    tmp_s2 = TMP_DIR / f"tz_s2_{safe_exp}.json"
    tmp_s2.write_text(json.dumps(s2_data, ensure_ascii=False), encoding="utf-8")
    _run_step_cmd(
        [tts_python, "-s", "GPT_SoVITS/s2_train.py", "--config", str(tmp_s2)],
        gptsovits_dir,
        base_env,
        "SoVITS 模型训练",
        log_cb=log_cb,
    )

    # Step 4: GPT v2 training
    _emit_prog(0.76, f"4/5 正在微调 GPT 语义模型（{gpt_epochs} 轮）...")
    import yaml  # type: ignore

    s1_cfg_path = gptsovits_dir / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml"
    s1_data = yaml.safe_load(s1_cfg_path.read_text(encoding="utf-8"))
    (opt_dir / "logs_s1_v2").mkdir(parents=True, exist_ok=True)
    gpt_weights_dir = gptsovits_dir / "GPT_weights_v2"
    gpt_weights_dir.mkdir(parents=True, exist_ok=True)
    s1_data["train"]["precision"] = "16-mixed" if is_half else "32"
    s1_data["train"]["batch_size"] = batch_sz
    s1_data["train"]["epochs"] = gpt_epochs
    s1_data["pretrained_s1"] = str(s1_pre)
    s1_data["train"]["save_every_n_epoch"] = gpt_epochs
    s1_data["train"]["if_save_every_weights"] = True
    s1_data["train"]["if_save_latest"] = True
    s1_data["train"]["if_dpo"] = False
    s1_data["train"]["half_weights_save_dir"] = "GPT_weights_v2"
    s1_data["train"]["exp_name"] = safe_exp
    s1_data["train_semantic_path"] = str(sem_final)
    s1_data["train_phoneme_path"] = str(t_final)
    s1_data["output_dir"] = str(opt_dir / "logs_s1_v2")
    if os.name == "nt":
        s1_data.setdefault("data", {})["num_workers"] = 0

    tmp_s1 = TMP_DIR / f"tz_s1_{safe_exp}.yaml"
    tmp_s1.write_text(yaml.safe_dump(s1_data, sort_keys=False), encoding="utf-8")
    gpt_env = dict(base_env)
    gpt_env["_CUDA_VISIBLE_DEVICES"] = gpu_str
    gpt_env["hz"] = "25hz"
    _s1_win_bootstrap = (
        "import runpy, sys, torch, torch.distributed as _dist, torch.utils.data as _d, pytorch_lightning as _pl\n"
        "_orig_dl = _d.DataLoader.__init__\n"
        "def _safe_dl(self, *a, **kw):\n"
        "    kw['num_workers'] = 0\n"
        "    kw['persistent_workers'] = False\n"
        "    kw['prefetch_factor'] = None\n"
        "    return _orig_dl(self, *a, **kw)\n"
        "_d.DataLoader.__init__ = _safe_dl\n"
        "if not torch.cuda.is_available() or torch.cuda.device_count() <= 1:\n"
        "    _orig_tr = _pl.Trainer.__init__\n"
        "    def _safe_tr(self, *a, **kw):\n"
        "        kw['strategy'] = 'auto'\n"
        "        kw['devices'] = 1\n"
        "        return _orig_tr(self, *a, **kw)\n"
        "    _pl.Trainer.__init__ = _safe_tr\n"
        "    _orig_ws = _dist.get_world_size\n"
        "    _orig_rk = _dist.get_rank\n"
        "    _dist.get_world_size = lambda group=None: _orig_ws(group) if _dist.is_initialized() else 1\n"
        "    _dist.get_rank = lambda group=None: _orig_rk(group) if _dist.is_initialized() else 0\n"
        "sys.argv = ['GPT_SoVITS/s1_train.py', '--config_file', sys.argv[1]]\n"
        "runpy.run_path('GPT_SoVITS/s1_train.py', run_name='__main__')\n"
    )
    s1_cmd = (
        [tts_python, "-s", "-c", _s1_win_bootstrap, str(tmp_s1)]
        if os.name == "nt"
        else [tts_python, "-s", "GPT_SoVITS/s1_train.py", "--config_file", str(tmp_s1)]
    )
    _run_step_cmd(
        s1_cmd,
        gptsovits_dir,
        gpt_env,
        "GPT 模型训练",
        log_cb=log_cb,
    )

    # Step 5: Locate new weights & auto hot-switch
    _emit_prog(0.96, "5/5 训练完成，正在自动加载新权重...")
    gpt_path = _find_newest_weight(gpt_weights_dir, safe_exp, "*.ckpt")
    sovits_path = _find_newest_weight(sovits_weights_dir, safe_exp, "*.pth")
    applied = False
    if gpt_path or sovits_path:
        try:
            set_gptsovits_weights(base_url=base_url, gpt_path=gpt_path, sovits_path=sovits_path)
            applied = True
        except Exception:
            applied = False

    status_tail = "并已自动热切换生效！" if applied else "（启动 GPT-SoVITS 服务后点「应用微调权重」生效）"
    _emit_prog(1.0, f"一键微调完成：{safe_exp}（{len(list_lines)} 段素材）{status_tail}")

    return {
        "exp_name": safe_exp,
        "clips": len(list_lines),
        "gpt_path": gpt_path,
        "sovits_path": sovits_path,
        "applied": applied,
    }
