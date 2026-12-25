"""Local TTS client for AI overdubbing & re-voicing (IndexTTS / GPT-SoVITS / OpenAI-compatible)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import wave
from pathlib import Path
from typing import Any

import httpx

from core.runtime_env import resolve_ffmpeg_bin

_INDEXTTS_PORT = int(os.getenv("INDEXTTS_PORT", "8000") or "8000")
_GPTSOVITS_PORT = int(os.getenv("GPTSOVITS_PORT", "9880") or "9880")

TTS_BACKENDS: dict[str, dict[str, str]] = {
    "indextts": {
        "label": "IndexTTS（本地 API，免训练零样本推荐）",
        "default_url": f"http://127.0.0.1:{_INDEXTTS_PORT}",
    },
    "gpt_sovits": {
        "label": "GPT-SoVITS（api_v2，微调最像本人）",
        "default_url": f"http://127.0.0.1:{_GPTSOVITS_PORT}",
    },
    "openai_tts": {
        "label": "OpenAI 兼容 TTS (/v1/audio/speech)",
        "default_url": "http://127.0.0.1:8880",
    },
}


def get_wav_duration(wav_path: str | Path) -> float:
    """Return WAV audio duration in seconds."""
    path = Path(wav_path)
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            return frames / float(sr) if sr > 0 else 0.0
    except Exception:
        # Fallback to ffprobe for non-PCM / MP3 / OGG responses
        proc = subprocess.run(
            [
                resolve_ffmpeg_bin("ffprobe"),
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            return float(proc.stdout.strip())
        except ValueError:
            return 0.0


def extract_ref_audio(
    video_path: str | Path,
    start: float,
    end: float,
    output_wav: str | Path,
) -> Path:
    """Extract a clean mono 24kHz WAV reference clip from the source video for voice cloning."""
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, min(12.0, float(end) - float(start)))
    cmd = [
        resolve_ffmpeg_bin("ffmpeg"),
        "-y",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, float(start)):.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur:.3f}",
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "24000",
        "-ac",
        "1",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"提取参考音频失败:\n{proc.stderr}")
    return output_wav


def _ensure_wav_48k(raw_audio_bytes: bytes, target_wav: Path) -> Path:
    """Save returned audio bytes and normalize to 48kHz PCM WAV for seamless FFmpeg muxing."""
    target_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = target_wav.with_suffix(".raw_in")
    tmp_raw.write_bytes(raw_audio_bytes)
    try:
        cmd = [
            resolve_ffmpeg_bin("ffmpeg"),
            "-y",
            "-v",
            "error",
            "-i",
            str(tmp_raw),
            "-acodec",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(target_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"转换 TTS 音频格式失败:\n{proc.stderr}")
    finally:
        tmp_raw.unlink(missing_ok=True)
    return target_wav


def synthesize_segment(
    text: str,
    out_dir: str | Path,
    seg_id: int,
    backend: str = "indextts",
    base_url: str = "http://127.0.0.1:8000",
    ref_audio_path: str = "",
    ref_text: str = "",
    timeout: float = 120.0,
) -> tuple[Path, float]:
    """
    Call a local TTS HTTP service to synthesize one segment and return (wav_path, duration_sec).
    """
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("配音文本不能为空。")

    url_root = (base_url or "").strip().rstrip("/")
    if not url_root:
        raise ValueError("请填写本地 TTS 服务地址（例如 http://127.0.0.1:8000 或 http://127.0.0.1:9880）。")

    ref_clean = (ref_audio_path or "").strip().strip('"').strip("'")
    if backend in ("indextts", "gpt_sovits") and (not ref_clean or not Path(ref_clean).is_file()):
        raise FileNotFoundError(
            f"找不到参考音频文件：{ref_clean or '（未填写）'}。可点击「从当前句提取参考音」自动生成。"
        )

    digest = hashlib.md5(f"{backend}|{cleaned_text}|{ref_clean}|{ref_text}".encode("utf-8")).hexdigest()[:10]
    out_wav = Path(out_dir) / f"dub_{seg_id}_{digest}.wav"

    try:
        with httpx.Client(timeout=timeout) as client:
            if backend == "gpt_sovits":
                payload: dict[str, Any] = {
                    "text": cleaned_text,
                    "text_lang": "zh",
                    "ref_audio_path": ref_clean,
                    "prompt_text": (ref_text or "").strip(),
                    "prompt_lang": "zh",
                    "media_type": "wav",
                    "streaming_mode": False,
                    "use_cuda_graph": False,
                }
                resp = client.post(f"{url_root}/tts", json=payload)
            elif backend == "indextts":
                # Standard IndexTTS local HTTP API (JSON or multipart)
                payload = {
                    "text": cleaned_text,
                    "audio_path": ref_clean,
                    "spk_audio_prompt": ref_clean,
                }
                resp = client.post(f"{url_root}/tts_url", json=payload)
                if resp.status_code == 404:
                    resp = client.post(f"{url_root}/tts", json=payload)
            else:
                # OpenAI-compatible /v1/audio/speech
                payload = {
                    "model": "tts-1",
                    "input": cleaned_text,
                    "voice": ref_clean or "alloy",
                    "response_format": "wav",
                }
                resp = client.post(f"{url_root}/v1/audio/speech", json=payload)
    except httpx.ConnectError as exc:
        raise ConnectionError(
            f"无法连接到本地 TTS 服务（{url_root}）。请确认 {backend} 本地 API 服务已启动。"
        ) from exc

    if resp.status_code != 200 or not resp.content:
        err_preview = resp.text[:400] if resp.text else f"HTTP {resp.status_code}"
        raise RuntimeError(f"本地 TTS 服务返回错误 ({resp.status_code}): {err_preview}")

    _ensure_wav_48k(resp.content, out_wav)
    dur = get_wav_duration(out_wav)
    if dur <= 0.05:
        raise RuntimeError("TTS 返回的音频时长异常（空音频），请检查本地 TTS 服务日志。")
    return out_wav, round(dur, 3)


def save_manual_dub(
    raw_audio_bytes: bytes,
    out_dir: str | Path,
    seg_id: int,
) -> tuple[Path, float]:
    """Convert user-recorded or uploaded audio bytes into 48kHz PCM WAV for dub_map."""
    if not raw_audio_bytes:
        raise ValueError("上传的音频内容为空。")
    digest = hashlib.md5(raw_audio_bytes).hexdigest()[:10]
    out_wav = Path(out_dir) / f"manual_{seg_id}_{digest}.wav"
    _ensure_wav_48k(raw_audio_bytes, out_wav)
    dur = get_wav_duration(out_wav)
    if dur <= 0.05:
        out_wav.unlink(missing_ok=True)
        raise RuntimeError("录音或上传音频有效时长过短（<=0.05s），请重新录制。")
    return out_wav, round(dur, 3)


def list_gptsovits_weights(gptsovits_dir: Path) -> dict[str, list[dict[str, str]]]:
    """Scan GPT_weights* (*.ckpt) and SoVITS_weights* (*.pth) ordered newest-first."""
    base = Path(gptsovits_dir)
    if not base.is_dir():
        return {"gpt_weights": [], "sovits_weights": []}

    def _collect(prefix: str, pattern: str) -> list[dict[str, str]]:
        found: list[tuple[float, Path]] = []
        for sub in base.iterdir():
            if not sub.is_dir() or not sub.name.startswith(prefix):
                continue
            for f in sub.glob(pattern):
                if f.is_file():
                    try:
                        mtime = f.stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    found.append((mtime, f))
        found.sort(key=lambda item: item[0], reverse=True)
        return [
            {"label": f"{p.parent.name}/{p.name}", "path": str(p)}
            for _, p in found
        ]

    return {
        "gpt_weights": _collect("GPT_weights", "*.ckpt"),
        "sovits_weights": _collect("SoVITS_weights", "*.pth"),
    }


def delete_gptsovits_weight(gptsovits_dir: Path, weight_path: str) -> dict[str, Any]:
    """Safely delete a custom fine-tuned weight file under GPT_weights* or SoVITS_weights*."""
    base = Path(gptsovits_dir).resolve()
    raw = (weight_path or "").strip()
    if not raw:
        raise ValueError("请先选择要删除的权重文件")
    target = Path(raw).resolve()
    if not target.is_file():
        raise FileNotFoundError("权重文件不存在")

    parent_name = target.parent.name
    suffix = target.suffix.lower()
    is_valid_gpt = parent_name.startswith("GPT_weights") and suffix == ".ckpt"
    is_valid_sovits = parent_name.startswith("SoVITS_weights") and suffix == ".pth"
    if target.parent.parent != base or not (is_valid_gpt or is_valid_sovits):
        raise ValueError("仅允许删除自定义微调权重目录中的 .ckpt / .pth 文件")

    target.unlink()
    label = f"{parent_name}/{target.name}"
    return {"ok": True, "deleted": label, "message": f"已删除权重：{label}"}


def set_gptsovits_weights(
    base_url: str,
    gpt_path: str = "",
    sovits_path: str = "",
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Hot-switch GPT-SoVITS api_v2 weights via /set_gpt_weights and /set_sovits_weights."""
    url_root = (base_url or "").strip().rstrip("/")
    if not url_root:
        raise ValueError("请先填写 GPT-SoVITS 服务地址（例如 http://127.0.0.1:9880）。")
    gpt_clean = (gpt_path or "").strip()
    sovits_clean = (sovits_path or "").strip()
    if not gpt_clean and not sovits_clean:
        return {"ok": True, "message": "未指定自定义权重，继续使用当前默认底模"}

    try:
        with httpx.Client(timeout=timeout) as client:
            if gpt_clean:
                r = client.get(f"{url_root}/set_gpt_weights", params={"weights_path": gpt_clean})
                if r.status_code != 200:
                    raise RuntimeError(f"切换 GPT 权重失败 ({r.status_code}): {r.text[:300]}")
            if sovits_clean:
                r = client.get(f"{url_root}/set_sovits_weights", params={"weights_path": sovits_clean})
                if r.status_code != 200:
                    raise RuntimeError(f"切换 SoVITS 权重失败 ({r.status_code}): {r.text[:300]}")
    except httpx.ConnectError as exc:
        raise ConnectionError("请先在底部服务控制台启动 GPT-SoVITS 服务") from exc

    return {"ok": True, "message": "已切换 GPT-SoVITS 音色权重"}
