"""Step 1: FFmpeg audio extraction + faster-whisper word-level transcription & caching."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

from core.runtime_env import (
    ASR_CACHE_DIR,
    LEGACY_CACHE_DIR,
    PROJECT_ROOT as _PROJECT_ROOT,
    build_cache_env,
    get_models_dir,
    resolve_ffmpeg_bin,
    resolve_python_exe,
)

# Module-level cache for loaded WhisperModel instances: (model_size, device, compute_type) -> WhisperModel
_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}

DEFAULT_CACHE_DIR = ASR_CACHE_DIR
LOCAL_MODELS_DIR = get_models_dir()

SENTENCE_END_PUNCT = set("。！？；?!;")
CLAUSE_PUNCT = set("，,、：:")
ZH_INITIAL_PROMPT = "以下是普通话口播视频的逐字稿，请使用简体中文，并准确添加逗号、句号、问号等标点符号。"


def check_ffmpeg() -> tuple[bool, str]:
    """Check whether ffmpeg and ffprobe are available (portable runtime first, then PATH)."""
    ff_bin = resolve_ffmpeg_bin("ffmpeg")
    fp_bin = resolve_ffmpeg_bin("ffprobe")
    ffmpeg_ok = Path(ff_bin).is_file() or bool(shutil.which(ff_bin))
    ffprobe_ok = Path(fp_bin).is_file() or bool(shutil.which(fp_bin))
    if ffmpeg_ok and ffprobe_ok:
        return True, f"FFmpeg 已就绪: {ff_bin}"

    missing = []
    if not ffmpeg_ok:
        missing.append("ffmpeg")
    if not ffprobe_ok:
        missing.append("ffprobe")

    hint = (
        f"未检测到 {', '.join(missing)}，请按 README 将 FFmpeg 放入 ./runtime/ffmpeg/bin 或加入系统 PATH：\n"
        "- Windows: 运行 `winget install Gyan.FFmpeg` 或从 https://www.gyan.dev/ffmpeg/builds/ 下载并配置环境变量\n"
        "- macOS: 运行 `brew install ffmpeg`"
    )
    return False, hint


def get_video_duration(video_path: str | Path) -> float:
    """Return video duration in seconds via ffprobe."""
    cmd = [
        resolve_ffmpeg_bin("ffprobe"),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def has_audio_stream(video_path: str | Path) -> bool:
    """Check whether the input media file contains at least one audio stream."""
    cmd = [
        resolve_ffmpeg_bin("ffprobe"),
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        err = (result.stderr or "").strip()
        detail = err if err else "ffprobe 执行异常或缺少依赖（请检查 runtime/ffmpeg/bin/ffprobe.exe 是否完整）"
        raise RuntimeError(f"ffprobe 检测音轨失败 (退出码 {result.returncode}): {detail}")
    return bool(result.stdout.strip())


def compute_file_hash(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute a fast, collision-resistant fingerprint using file size + head/tail chunks."""
    path = Path(file_path)
    size = path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(str(size).encode("utf-8"))

    with path.open("rb") as f:
        head = f.read(chunk_size)
        hasher.update(head)
        if size > chunk_size:
            f.seek(max(0, size - chunk_size))
            tail = f.read(chunk_size)
            hasher.update(tail)

    return hasher.hexdigest()[:16]


def extract_audio(video_path: str | Path, output_wav: str | Path) -> Path:
    """Extract 16kHz mono 16-bit PCM WAV audio from video using FFmpeg."""
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolve_ffmpeg_bin("ffmpeg"),
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg 提取音频失败:\n{proc.stderr}")
    return output_wav


def _register_nvidia_dll_dirs() -> None:
    """Register pip-installed nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLL folders on Windows."""
    if os.name != "nt":
        return
    import sys

    site_roots = [Path(p) for p in sys.path if "site-packages" in p.lower()]
    for root in site_roots:
        for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin"):
            dll_dir = root / sub
            if dll_dir.is_dir():
                dll_str = str(dll_dir)
                try:
                    os.add_dll_directory(dll_str)
                except OSError:
                    pass
                if dll_str not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = dll_str + os.pathsep + os.environ.get("PATH", "")


def _cuda_runtime_available() -> bool:
    """Verify CUDA runtime libraries (e.g., cublas64_12.dll on Windows) can actually be loaded."""
    _register_nvidia_dll_dirs()
    if os.name == "nt":
        import ctypes

        for dll_name in ("cublas64_12.dll", "cublasLt64_12.dll"):
            try:
                ctypes.WinDLL(dll_name)
            except OSError:
                return False
    return True


def detect_device() -> tuple[str, str]:
    """Auto-detect usable CUDA GPU; fall back to CPU int8 if GPU or CUDA DLLs are unavailable."""
    if not _cuda_runtime_available():
        return "cpu", "int8"

    try:
        import ctranslate2  # type: ignore

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda", "float16"
    except Exception:
        pass

    return "cpu", "int8"


def _load_wav_as_float32(wav_path: Path):
    """Read 16kHz mono 16-bit PCM WAV into float32 numpy array (bypasses PyAV compatibility issues)."""
    import wave
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


_PARAFORMER_CACHE: dict[str, Any] = {}
_PUNC_CACHE: dict[str, Any] = {}


def _get_ct_punc():
    model_dir = LOCAL_MODELS_DIR / "ct-punc"
    model_file = model_dir / "model.onnx"
    if not model_file.is_file():
        return None
    key = str(model_file)
    if key not in _PUNC_CACHE:
        import sherpa_onnx  # type: ignore

        config = sherpa_onnx.OfflinePunctuationConfig(
            model=sherpa_onnx.OfflinePunctuationModelConfig(
                ct_transformer=str(model_file),
                num_threads=4,
                provider="cpu",
            )
        )
        _PUNC_CACHE[key] = sherpa_onnx.OfflinePunctuation(config)
    return _PUNC_CACHE[key]


def _apply_ct_punc_to_words(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Restore Chinese/English punctuation onto word tokens without altering timestamps."""
    if not words:
        return words
    punct = _get_ct_punc()
    if punct is None:
        return words

    # Split into ~150..260-token windows ONLY at natural pauses (never mid-word!)
    all_punct_chars = SENTENCE_END_PUNCT | CLAUSE_PUNCT
    windows: list[list[dict[str, Any]]] = []
    cur_win: list[dict[str, Any]] = []
    for i, w in enumerate(words):
        if cur_win:
            gap = float(w["start"]) - float(cur_win[-1]["end"])
            if (len(cur_win) >= 140 and gap >= 0.30) or (len(cur_win) >= 220 and gap >= 0.12) or len(cur_win) >= 320:
                windows.append(cur_win)
                cur_win = []
        cur_win.append(w)
    if cur_win:
        windows.append(cur_win)

    result: list[dict[str, Any]] = []
    for chunk in windows:
        raw_text = "".join(str(w["word"]).strip() for w in chunk)
        if not raw_text:
            result.extend(chunk)
            continue
        try:
            punc_text = punct.add_punctuation(raw_text)
        except Exception:
            result.extend(chunk)
            continue

        # Align punc_text back onto chunk tokens
        pi = 0
        plen = len(punc_text)
        for w in chunk:
            tok = str(w["word"]).strip()
            matched_chars = 0
            while pi < plen and matched_chars < len(tok):
                if punc_text[pi] == tok[matched_chars]:
                    matched_chars += 1
                pi += 1
            # Collect any punctuation immediately following this token
            trailing = ""
            while pi < plen and punc_text[pi] in all_punct_chars:
                trailing += punc_text[pi]
                pi += 1
            new_w = dict(w)
            if trailing and not tok.endswith(trailing):
                new_w["word"] = tok + trailing
            result.append(new_w)
    return result


def _get_paraformer_recognizer(model_dir: Path):
    key = str(model_dir)
    if key not in _PARAFORMER_CACHE:
        import sherpa_onnx  # type: ignore

        model_file = model_dir / "model.int8.onnx"
        if not model_file.is_file():
            model_file = model_dir / "model.onnx"
        tokens_file = model_dir / "tokens.txt"
        if not model_file.is_file() or not tokens_file.is_file():
            raise FileNotFoundError(
                f"未找到 Paraformer 模型文件，请检查目录：{model_dir}（需要 model.int8.onnx 和 tokens.txt）"
            )
        _PARAFORMER_CACHE[key] = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(model_file),
            tokens=str(tokens_file),
            num_threads=max(2, min(8, (os.cpu_count() or 4) // 2)),
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
        )
    return _PARAFORMER_CACHE[key]


def _transcribe_with_paraformer(
    wav_path: Path,
    duration: float,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> list[dict[str, Any]]:
    """Run sherpa-onnx Paraformer-zh on silence-aligned ~25s chunks and return word-level timestamps."""
    import numpy as np

    model_dir = LOCAL_MODELS_DIR / "paraformer-zh"
    if progress_cb:
        progress_cb(0.15, "正在加载阿里 Paraformer-zh 中文模型 (sherpa-onnx)...")
    recognizer = _get_paraformer_recognizer(model_dir)

    audio = _load_wav_as_float32(wav_path)
    sr = 16000
    total_samples = len(audio)
    if total_samples == 0:
        return []

    # Compute 20ms RMS to find natural silence split points every ~20-28s
    hop = 320  # 20ms
    n_frames = total_samples // hop
    rms = np.sqrt(np.mean(audio[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)

    chunk_bounds: list[tuple[int, int]] = []
    pos = 0
    while pos < total_samples:
        target = min(total_samples, pos + 25 * sr)
        if target >= total_samples:
            chunk_bounds.append((pos, total_samples))
            break
        # Search for quietest 20ms frame between +18s and +28s
        lo_f = min(n_frames - 1, (pos + 18 * sr) // hop)
        hi_f = min(n_frames - 1, (pos + 28 * sr) // hop)
        if hi_f > lo_f:
            best_f = lo_f + int(np.argmin(rms[lo_f : hi_f + 1]))
            split_sample = min(total_samples, best_f * hop)
        else:
            split_sample = target
        chunk_bounds.append((pos, split_sample))
        pos = split_sample

    words: list[dict[str, Any]] = []
    total_chunks = len(chunk_bounds)
    for ci, (s_idx, e_idx) in enumerate(chunk_bounds, start=1):
        chunk = audio[s_idx:e_idx]
        offset_sec = s_idx / sr
        chunk_dur = len(chunk) / sr

        stream = recognizer.create_stream()
        stream.accept_waveform(sr, chunk)
        recognizer.decode_stream(stream)
        res = stream.result

        tokens = list(getattr(res, "tokens", []) or [])
        timestamps = list(getattr(res, "timestamps", []) or [])
        valid_ts = len(timestamps) >= len(tokens) and len(timestamps) > 0
        valid_tokens = [str(tok).strip() for tok in tokens if str(tok).strip()]
        num_valid = len(valid_tokens)

        tok_idx = 0
        for ti, tok in enumerate(tokens):
            tok_str = str(tok).strip()
            if not tok_str:
                continue
            if valid_ts:
                ts_start = offset_sec + float(timestamps[ti])
                if ti + 1 < len(timestamps):
                    ts_end = offset_sec + float(timestamps[ti + 1])
                    max_tok_dur = 0.35 if len(tok_str) == 1 else 0.6
                    ts_end = min(ts_end, ts_start + max_tok_dur)
                else:
                    ts_end = min(offset_sec + chunk_dur, ts_start + 0.25)
            else:
                # 安全兜底：若特定 ONNX 模型未导出原生逐字时间戳，按音频分片均匀线性插值，严防全部词堆积在 0 秒导致预览定位错乱
                step = chunk_dur / max(1, num_valid)
                ts_start = offset_sec + tok_idx * step
                ts_end = min(offset_sec + chunk_dur, ts_start + max(0.12, step * 0.9))
                tok_idx += 1

            if ts_end <= ts_start:
                ts_end = ts_start + 0.12
            words.append(
                {
                    "word": tok_str,
                    "start": round(ts_start, 3),
                    "end": round(ts_end, 3),
                }
            )

        if progress_cb and total_chunks > 0:
            ratio = min(0.95, 0.20 + 0.75 * (ci / total_chunks))
            progress_cb(ratio, f"Paraformer-zh 听写中... ({ci}/{total_chunks} 段)")

    if progress_cb:
        progress_cb(0.96, "正在使用 ct-punc 恢复中文标点与自然断句...")
    words = _apply_ct_punc_to_words(words)
    return words


def _transcribe_with_funasr_hotword(
    wav_path: Path,
    hotwords: str = "",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> list[dict[str, Any]]:
    """Run PyTorch CUDA FunASR (SeACo-Paraformer + VAD + ct-punc + native hotwords), cached in-process when available."""
    if importlib.util.find_spec("funasr") is not None and importlib.util.find_spec("torch") is not None:
        if progress_cb:
            progress_cb(0.20, "正在调用 FunASR (SeACo-Paraformer + 原生热词 + ct-punc)...")
        from core.funasr_worker import run_funasr_transcribe

        words = run_funasr_transcribe(wav_path, hotwords or "", progress_cb=progress_cb)
        if progress_cb:
            progress_cb(0.95, f"FunASR 听写完成，共识别 {len(words)} 个词元")
        return words

    tts_python = resolve_python_exe(("TTS_ENV_PYTHON", "TTS_PYTHON"))
    if not tts_python.is_file():
        raise FileNotFoundError(f"未找到 PyTorch 环境：{tts_python}")

    worker_script = Path(__file__).resolve().parent / "funasr_worker.py"
    out_json = wav_path.with_suffix(".funasr.json")
    if progress_cb:
        progress_cb(0.20, "正在调用 FunASR (SeACo-Paraformer + 原生热词 + ct-punc)...")

    sub_env = os.environ.copy()
    sub_env.update(build_cache_env())

    cmd = [
        str(tts_python),
        str(worker_script),
        "--wav",
        str(wav_path),
        "--out",
        str(out_json),
        "--hotwords",
        hotwords or "",
    ]
    proc = subprocess.run(
        cmd,
        env=sub_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0 or not out_json.is_file():
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"FunASR GPU 听写失败:\n{err[-1000:]}")

    data = json.loads(out_json.read_text(encoding="utf-8"))
    out_json.unlink(missing_ok=True)
    if progress_cb:
        progress_cb(0.95, "FunASR GPU 听写完成")
    return data.get("words", [])


def _get_whisper_model(model_size: str, device: str, compute_type: str):
    key = (model_size, device, compute_type)
    if key not in _MODEL_CACHE:
        from faster_whisper import WhisperModel  # type: ignore

        local_dir = LOCAL_MODELS_DIR / model_size
        model_ref = str(local_dir) if (local_dir / "model.bin").is_file() else model_size
        _MODEL_CACHE[key] = WhisperModel(
            model_ref,
            device=device,
            compute_type=compute_type,
        )
    return _MODEL_CACHE[key]


def _split_repeated_phrase(buf: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """If a >=3-char phrase repeats within the same clause (e.g., 改口重说), split before the repeat."""
    if len(buf) < 6:
        return [buf]
    # Build char-to-word-index map (ignoring whitespace/punctuation)
    chars: list[str] = []
    char_to_word: list[int] = []
    for wi, w in enumerate(buf):
        for ch in str(w["word"]):
            if ch.strip() and ch not in SENTENCE_END_PUNCT and ch not in CLAUSE_PUNCT:
                chars.append(ch)
                char_to_word.append(wi)

    n = len(chars)
    # Search for a repeated >=3-char prefix within a 2..16 char window
    for i in range(n - 5):
        for j in range(i + 3, min(n - 2, i + 18)):
            if chars[i] == chars[j] and chars[i + 1] == chars[j + 1] and chars[i + 2] == chars[j + 2]:
                split_wi = char_to_word[j]
                if 0 < split_wi < len(buf):
                    left = buf[:split_wi]
                    right = buf[split_wi:]
                    return [left] + _split_repeated_phrase(right)
    return [buf]


def build_segments_from_words(
    words: list[dict[str, Any]],
    pause_threshold: float = 0.5,
    max_clause_chars: int = 4,
) -> list[dict[str, Any]]:
    """Group word-level timestamps into natural clause segments with unique IDs."""
    if not words:
        return []

    segments: list[dict[str, Any]] = []
    buf: list[dict[str, Any]] = []

    def emit_chunk(chunk: list[dict[str, Any]]) -> None:
        text = "".join(w["word"] for w in chunk).strip()
        if text:
            segments.append(
                {
                    "id": len(segments) + 1,
                    "start": round(float(chunk[0]["start"]), 3),
                    "end": round(float(chunk[-1]["end"]), 3),
                    "text": text,
                    "words": chunk,
                }
            )

    def flush_buf() -> None:
        nonlocal buf
        if not buf:
            return
        for part in _split_repeated_phrase(buf):
            emit_chunk(part)
        buf = []

    for w in words:
        if buf:
            gap = float(w["start"]) - float(buf[-1]["end"])
            if gap > pause_threshold:
                flush_buf()

        buf.append(w)
        token_text = w["word"].strip()
        last_char = token_text[-1] if token_text else ""
        current_len = sum(len(item["word"].strip()) for item in buf)

        if last_char in SENTENCE_END_PUNCT:
            flush_buf()
        elif last_char in CLAUSE_PUNCT and current_len >= max_clause_chars:
            flush_buf()

    flush_buf()
    return segments


def transcribe_video(
    video_path: str | Path,
    model_size: str = "large-v3-turbo",
    language: Optional[str] = "zh",
    pause_threshold: float = 0.5,
    hotwords: str = "",
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> tuple[list[dict[str, Any]], float, bool]:
    """
    Extract audio, run faster-whisper with word_timestamps=True, and cache raw word results.

    Returns:
        (segments, video_duration, from_cache)
    """
    ok, msg = check_ffmpeg()
    if not ok:
        raise RuntimeError(msg)

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"找不到视频文件: {video_path}")

    if not has_audio_stream(video_path):
        raise RuntimeError("输入视频不包含音轨，无法进行语音转写。")

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    duration = get_video_duration(video_path)
    file_hash = compute_file_hash(video_path)
    lang_key = language or "auto"
    cache_ver = "v5" if model_size == "funasr-hotword" else "v2"
    hw_suffix = ""
    if model_size != "paraformer-zh" and (hotwords or "").strip():
        hw_norm = " ".join(tok.strip() for tok in re.split(r"[\r\n,，、;；]+", hotwords.strip()) if tok.strip())
        if hw_norm:
            hw_suffix = "_hw" + hashlib.md5(hw_norm.encode("utf-8")).hexdigest()[:8]
    cache_name = f"{file_hash}_{model_size}_{lang_key}_{cache_ver}{hw_suffix}.json"
    cache_file = cache_path / cache_name
    legacy_cache_file = LEGACY_CACHE_DIR / cache_name
    if not cache_file.exists() and legacy_cache_file.is_file():
        shutil.copy2(legacy_cache_file, cache_file)

    eff_pause = 0.80 if model_size == "funasr-hotword" else (min(pause_threshold, 0.35) if model_size == "paraformer-zh" else pause_threshold)
    if cache_file.exists():
        if progress_cb:
            progress_cb(0.95, "命中本地听写缓存，跳过重复转写...")
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        words = cached.get("words", [])
        # If paraformer cache has no punctuation yet and ct-punc is now installed, apply it on the fly
        if model_size == "paraformer-zh" and words and not any(
            any(ch in (SENTENCE_END_PUNCT | CLAUSE_PUNCT) for ch in str(w.get("word", "")))
            for w in words[:80]
        ):
            if progress_cb:
                progress_cb(0.97, "正在为缓存结果补充 ct-punc 标点...")
            words = _apply_ct_punc_to_words(words)
        segments = build_segments_from_words(words, pause_threshold=eff_pause)
        if progress_cb:
            progress_cb(1.0, f"缓存加载完成，共切分 {len(segments)} 个片段")
        return segments, float(cached.get("duration", duration)), True

    wav_name = f"{file_hash}_16k.wav"
    wav_path = cache_path / wav_name
    legacy_wav_path = LEGACY_CACHE_DIR / wav_name
    if not wav_path.exists() and legacy_wav_path.is_file():
        shutil.copy2(legacy_wav_path, wav_path)
    if not wav_path.exists():
        if progress_cb:
            progress_cb(0.05, "正在使用 FFmpeg 提取 16kHz 单声道音频...")
        extract_audio(video_path, wav_path)
    elif progress_cb:
        progress_cb(0.10, "复用已缓存的 16kHz 音频...")

    if model_size == "funasr-hotword":
        words = _transcribe_with_funasr_hotword(
            wav_path=wav_path,
            hotwords=hotwords,
            progress_cb=progress_cb,
        )
    elif model_size == "paraformer-zh":
        words = _transcribe_with_paraformer(
            wav_path=wav_path,
            duration=duration,
            progress_cb=progress_cb,
        )
    else:
        device, compute_type = detect_device()
        if progress_cb:
            progress_cb(
                0.15,
                f"正在加载 Whisper 模型 ({model_size} / {device} / {compute_type})...",
            )

        model = _get_whisper_model(model_size, device, compute_type)

        if progress_cb:
            progress_cb(0.25, "正在进行词级语音转写（首次运行可能需要下载模型）...")

        audio_data = _load_wav_as_float32(wav_path)
        prompt = ZH_INITIAL_PROMPT if language == "zh" else ""
        cleaned_hotwords = (hotwords or "").strip()
        if cleaned_hotwords:
            prompt = f"{prompt} 常见专有名词：{cleaned_hotwords}".strip()
        raw_segments, _info = model.transcribe(
            audio_data,
            language=language if language and language != "auto" else None,
            initial_prompt=prompt or None,
            beam_size=5,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )

        words = []
        for seg in raw_segments:
            if seg.words:
                for w in seg.words:
                    words.append(
                        {
                            "word": w.word,
                            "start": round(float(w.start), 3),
                            "end": round(float(w.end), 3),
                        }
                    )
            elif seg.text.strip():
                words.append(
                    {
                        "word": seg.text,
                        "start": round(float(seg.start), 3),
                        "end": round(float(seg.end), 3),
                    }
                )
            if progress_cb and duration > 0:
                ratio = min(0.95, 0.25 + 0.70 * (float(seg.end) / duration))
                progress_cb(ratio, f"正在听写... {seg.end:.1f}s / {duration:.1f}s")

    cache_payload = {
        "file_hash": file_hash,
        "model_size": model_size,
        "language": lang_key,
        "duration": duration,
        "words": words,
    }
    cache_file.write_text(
        json.dumps(cache_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    segments = build_segments_from_words(words, pause_threshold=eff_pause)
    if progress_cb:
        progress_cb(1.0, f"听写完成，共切分 {len(segments)} 个片段")
    return segments, duration, False
