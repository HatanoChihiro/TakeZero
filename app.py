"""TakeZero - FastAPI Backend (Interactive AI Talking-Head Rough-Cut & Dubbing Studio)."""

from __future__ import annotations

import json
import mimetypes
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator

from core.runtime_env import (
    DUB_DIR,
    PROJECT_ROOT as _PROJECT_ROOT,
    TMP_DIR,
    check_path_safety,
    configure_runtime_env,
    read_version_info,
    record_error,
    resolve_app_port,
    resolve_python_exe,
    setup_logging,
)

# Pin all caches & portable FFmpeg inside project before importing ML/media modules
configure_runtime_env()
setup_logging()

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn

from core.diagnostics import collect_diagnostics
from core.gptsovits_trainer import run_one_click_finetune
from core.llm_editor import (
    CLI_PRESETS,
    PROVIDER_PRESETS,
    analyze_segments,
    save_env_config,
    test_ai_connectivity,
)
from core.service_manager import (
    auto_start_preferred_tts,
    cleanup_all_services,
    ensure_tts_service_ready,
    get_gptsovits_dir,
    get_gptsovits_webui_status,
    list_services,
    start_gptsovits_webui,
    start_service,
    stop_gptsovits_webui,
    stop_service,
)
from core.transcriber import check_ffmpeg, transcribe_video
from core.tts_client import (
    TTS_BACKENDS,
    delete_gptsovits_weight,
    extract_ref_audio,
    list_gptsovits_weights,
    save_manual_dub,
    set_gptsovits_weights,
    synthesize_segment,
)
from core.userdata import load_userdata, save_userdata
from core.video_cutter import cut_and_export, detect_nvenc

OUTPUT_DIR = _PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = _PROJECT_ROOT / "static"

async def _install_windows_asyncio_noise_filter() -> None:
    """Silence harmless WinError 10054 noise when browsers abort HTTP Range video seeks."""
    if os.name != "nt":
        return
    import asyncio

    loop = asyncio.get_running_loop()
    prev_handler = loop.get_exception_handler()

    def _handler(cur_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exc = context.get("exception")
        if isinstance(exc, ConnectionResetError) and getattr(exc, "winerror", None) == 10054:
            return
        if prev_handler is not None:
            prev_handler(cur_loop, context)
        else:
            cur_loop.default_exception_handler(context)

    loop.set_exception_handler(_handler)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    await _install_windows_asyncio_noise_filter()

    def _boot_tts() -> None:
        try:
            settings = load_userdata().get("settings", {})
            preferred = str(settings.get("ttsBackend") or "indextts").strip()
            auto_flag = settings.get("autoStartTts")
            enabled = True if auto_flag is None else bool(auto_flag)
            auto_start_preferred_tts(preferred_backend=preferred, auto_start_enabled=enabled)
        except Exception:
            pass

    threading.Thread(target=_boot_tts, daemon=True, name="tts-autostart").start()
    try:
        yield
    finally:
        cleanup_all_services()


app = FastAPI(title="TakeZero · 一遍过", lifespan=_lifespan)


class SaveEnvReq(BaseModel):
    api_key: str = ""
    base_url: str = ""
    model: str = ""


class TestAiReq(BaseModel):
    call_mode: str = "api"
    api_key: str = ""
    base_url: str = ""
    llm_model: str = ""
    cli_command: str = ""


class UserdataReq(BaseModel):
    settings: dict[str, Any] | None = None
    hotword_presets: dict[str, str] | None = None
    lang: str | None = None
    theme: str | None = None


class AnalyzeReq(BaseModel):
    video_path: str
    model_size: str = "large-v3-turbo"
    language: str = "zh"
    intensity: str = "standard"
    hotwords: str = ""
    script_text: str = ""
    pause_threshold: float = 0.5
    call_mode: str = "api"
    api_key: str = ""
    base_url: str = ""
    llm_model: str = ""
    cli_command: str = ""


class PickPathReq(BaseModel):
    mode: str = "video"
    initial_path: str = ""


class ExportReq(BaseModel):
    video_path: str
    output_dir: str = ""
    segments: list[dict[str, Any]]
    keep_ids: list[int]
    min_pause: float = 0.25
    padding: float = 0.05
    audio_fade_ms: int = 15
    normalize_audio: bool = True
    clean_voice: bool = True
    denoise_level: str = "light"
    max_inner_pause: float = 0.35
    keep_demo_pauses: bool = False
    export_srt: bool = True
    export_edl: bool = False
    low_resource: bool = False
    mute_deleted_only: bool = False
    export_speed: float = 1.0
    dub_map: dict[str, str] = {}


class ExtractRefReq(BaseModel):
    video_path: str
    start: float
    end: float


class DubOneReq(BaseModel):
    seg_id: int
    text: str
    backend: str = "indextts"
    base_url: str = "http://127.0.0.1:8000"
    ref_audio_path: str = ""
    ref_text: str = ""


class DubAllReq(BaseModel):
    segments: list[dict[str, Any]]
    keep_ids: list[int]
    backend: str = "indextts"
    base_url: str = "http://127.0.0.1:8000"
    ref_audio_path: str = ""
    ref_text: str = ""


class SetGptWeightsReq(BaseModel):
    base_url: str = "http://127.0.0.1:9880"
    gpt_path: str = ""
    sovits_path: str = ""


class DeleteGptWeightReq(BaseModel):
    weight_path: str


class TrainGptReq(BaseModel):
    media_path: str = ""
    exp_name: str = "MyVoice"
    asr_model: str = "paraformer-zh"
    language: str = "zh"
    hotwords: str = ""
    base_url: str = "http://127.0.0.1:9880"


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_file = STATIC_DIR / "index.html"
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/i18n.js")
def i18n_js():
    return FileResponse(STATIC_DIR / "i18n.js", media_type="application/javascript")


@app.get("/favicon.svg")
@app.get("/favicon.ico")
def favicon():
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


_FUNASR_AVAILABLE_CACHE: bool | None = None


def _is_funasr_available() -> bool:
    """Check if FunASR is installed in current Python or configured TTS/worker Python."""
    global _FUNASR_AVAILABLE_CACHE
    if _FUNASR_AVAILABLE_CACHE is not None:
        return _FUNASR_AVAILABLE_CACHE
    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("funasr") is not None:
        _FUNASR_AVAILABLE_CACHE = True
        return True

    worker_py = resolve_python_exe(("TTS_ENV_PYTHON", "TTS_PYTHON"))
    try:
        if worker_py.is_file() and worker_py.resolve() != Path(sys.executable).resolve():
            proc = subprocess.run(
                [str(worker_py), "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('funasr') else 1)"],
                capture_output=True,
                timeout=8,
            )
            _FUNASR_AVAILABLE_CACHE = proc.returncode == 0
            return _FUNASR_AVAILABLE_CACHE
    except Exception:
        pass
    _FUNASR_AVAILABLE_CACHE = False
    return False


@app.get("/api/health")
def health() -> dict[str, Any]:
    import importlib.util

    ffmpeg_ok, ffmpeg_msg = check_ffmpeg()
    return {
        "version": read_version_info(),
        "path_safety": check_path_safety(_PROJECT_ROOT),
        "ffmpeg_ok": ffmpeg_ok,
        "ffmpeg_msg": ffmpeg_msg,
        "installed_asr": {
            "funasr": _is_funasr_available(),
            "onnx": importlib.util.find_spec("sherpa_onnx") is not None,
            "whisper": importlib.util.find_spec("faster_whisper") is not None,
        },
        "default_lang": os.getenv("APP_LANG", "zh").strip().lower() or "zh",
        "nvenc": detect_nvenc(),
        "env_base_url": os.getenv(
            "LLM_BASE_URL",
            "https://api.deepseek.com/v1",
        ),
        "env_model": os.getenv("LLM_MODEL", "deepseek-flash"),
        "has_env_key": bool(os.getenv("LLM_API_KEY", "").strip()),
        "provider_presets": PROVIDER_PRESETS,
        "cli_presets": CLI_PRESETS,
        "tts_backends": TTS_BACKENDS,
    }


@app.get("/api/diagnostics")
def api_diagnostics() -> dict[str, Any]:
    return collect_diagnostics()


@app.post("/api/test-ai")
def api_test_ai(req: TestAiReq) -> dict[str, Any]:
    return test_ai_connectivity(
        call_mode=req.call_mode,
        api_key=req.api_key.strip() or None,
        base_url=req.base_url.strip() or None,
        model=req.llm_model.strip() or None,
        cli_command=req.cli_command,
    )


@app.get("/api/userdata")
def api_get_userdata() -> dict[str, Any]:
    return load_userdata()


@app.post("/api/userdata")
def api_save_userdata(req: UserdataReq) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if req.settings is not None:
        payload["settings"] = req.settings
    if req.hotword_presets is not None:
        payload["hotword_presets"] = req.hotword_presets
    if req.lang is not None:
        payload["lang"] = req.lang
    if req.theme is not None:
        payload["theme"] = req.theme
    return save_userdata(payload)


@app.post("/api/save-env")
def api_save_env(req: SaveEnvReq) -> dict[str, str]:
    saved = save_env_config(req.api_key, req.base_url, req.model)
    return {"message": f"已保存到 {saved}"}


@app.get("/api/media")
def stream_local_media(request: Request, path: str = Query(...)):
    """Stream local video with HTTP Range (206) support for instant seeking & live preview."""
    cleaned = path.strip().strip('"').strip("'")
    file_path = Path(cleaned)
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"找不到视频文件: {cleaned}")

    file_size = file_path.stat().st_size
    content_type, _ = mimetypes.guess_type(str(file_path))
    content_type = content_type or "video/mp4"

    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(file_path, media_type=content_type)

    # Parse "bytes=start-end"
    try:
        units, byte_range = range_header.split("=", 1)
        if units.strip().lower() != "bytes":
            raise ValueError
        start_s, end_s = byte_range.split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else min(start + 2 * 1024 * 1024 - 1, file_size - 1)
        end = min(end, file_size - 1)
        if start > end or start < 0:
            raise ValueError
    except ValueError:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    chunk_len = end - start + 1

    def file_iter() -> Iterator[bytes]:
        with file_path.open("rb") as f:
            f.seek(start)
            remaining = chunk_len
            while remaining > 0:
                data = f.read(min(65536, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(chunk_len),
    }
    return StreamingResponse(file_iter(), status_code=206, headers=headers, media_type=content_type)


@app.post("/api/analyze")
def api_analyze(req: AnalyzeReq):
    """Run ASR + LLM analysis and stream real-time progress & LLM tokens over SSE."""
    q: queue.Queue[str | None] = queue.Queue()

    def worker() -> None:
        try:
            cleaned_path = req.video_path.strip().strip('"').strip("'")
            if not cleaned_path or not Path(cleaned_path).is_file():
                raise FileNotFoundError(f"找不到视频文件：{cleaned_path}")

            last_asr_desc = ""

            def asr_cb(ratio: float, desc: str) -> None:
                nonlocal last_asr_desc
                q.put(_sse("progress", {"ratio": round(ratio * 0.65, 3), "desc": f"[1/2 语音听写] {desc}"}))
                if desc and desc != last_asr_desc:
                    last_asr_desc = desc
                    q.put(_sse("llm_chunk", {"text": f"[1/2 语音听写] {desc}\n"}))

            # Auto-extract English/alphanumeric terms from optional reference script to enrich ASR hotwords
            effective_hotwords = (req.hotwords or "").strip()
            if req.script_text and req.script_text.strip():
                import re as _re
                extra_terms = list(dict.fromkeys(_re.findall(r"[A-Za-z][A-Za-z0-9._-]{2,}", req.script_text)))[:40]
                if extra_terms:
                    effective_hotwords = (effective_hotwords + "," if effective_hotwords else "") + ",".join(extra_terms)

            segments, duration, from_cache = transcribe_video(
                video_path=cleaned_path,
                model_size=req.model_size,
                language=req.language,
                pause_threshold=float(req.pause_threshold),
                hotwords=effective_hotwords,
                progress_cb=asr_cb,
            )
            if not segments:
                raise RuntimeError("未识别到有效语音内容，请检查视频音轨或语言设置。")

            q.put(_sse("llm_chunk", {"text": "\n[2/2 AI 分析] 开始分析字幕与粗剪决策...\n"}))

            def llm_cb(ratio: float, desc: str) -> None:
                q.put(_sse("progress", {"ratio": round(0.65 + ratio * 0.35, 3), "desc": f"[2/2 AI 分析] {desc}"}))

            def stream_cb(text: str) -> None:
                q.put(_sse("llm_chunk", {"text": text}))

            result = analyze_segments(
                segments=segments,
                intensity=req.intensity,
                api_key=req.api_key.strip() or None,
                base_url=req.base_url.strip() or None,
                model=req.llm_model.strip() or None,
                call_mode=req.call_mode,
                cli_command=req.cli_command,
                hotwords=effective_hotwords,
                script_text=req.script_text,
                progress_cb=llm_cb,
                stream_cb=stream_cb,
            )

            ai_delete_ids = set(result["delete_ids"])
            reasons = result["reasons"]
            corrections = result.get("corrections", {})
            partial_deletes = result.get("partial_deletes", {})

            # Apply word-level partial_deletes by splitting matching segments cleanly
            if partial_deletes:
                expanded: list[dict[str, Any]] = []
                next_id = max((int(s["id"]) for s in segments), default=0) + 1
                for seg in segments:
                    sid = int(seg["id"])
                    partials = partial_deletes.get(str(sid))
                    if not partials or sid in ai_delete_ids:
                        expanded.append(seg)
                        continue
                    text = str(seg["text"])
                    words = seg.get("words") or []

                    # Locate first non-overlapping match for each requested partial delete
                    cuts: list[tuple[int, int, str]] = []
                    search_from = 0
                    for p_item in partials:
                        sub = p_item["text"]
                        pos = text.find(sub, search_from)
                        if pos != -1 and len(sub) < len(text):
                            cuts.append((pos, pos + len(sub), p_item["reason"]))
                            search_from = pos + len(sub)
                    if not cuts:
                        expanded.append(seg)
                        continue

                    def _slice_seg(c0: int, c1: int) -> tuple[float, float, list[dict[str, Any]]]:
                        if words:
                            cur = 0
                            picked = []
                            for w in words:
                                wl = len(str(w.get("word", "")))
                                if cur + wl > c0 and cur < c1:
                                    picked.append(w)
                                cur += wl
                            if picked:
                                return float(picked[0]["start"]), float(picked[-1]["end"]), picked
                        dur = max(0.05, float(seg["end"]) - float(seg["start"]))
                        r0 = c0 / max(1, len(text))
                        r1 = c1 / max(1, len(text))
                        return float(seg["start"]) + dur * r0, float(seg["start"]) + dur * r1, []

                    cursor = 0
                    for c0, c1, p_reason in cuts:
                        if c0 > cursor:
                            st, en, pw = _slice_seg(cursor, c0)
                            expanded.append({"id": next_id, "start": round(st, 3), "end": round(en, 3), "text": text[cursor:c0], "words": pw})
                            next_id += 1
                        st, en, pw = _slice_seg(c0, c1)
                        expanded.append({"id": next_id, "start": round(st, 3), "end": round(en, 3), "text": text[c0:c1], "words": pw})
                        ai_delete_ids.add(next_id)
                        reasons[str(next_id)] = p_reason
                        next_id += 1
                        cursor = c1
                    if cursor < len(text):
                        st, en, pw = _slice_seg(cursor, len(text))
                        expanded.append({"id": next_id, "start": round(st, 3), "end": round(en, 3), "text": text[cursor:], "words": pw})
                        next_id += 1
                segments = expanded

            corrected_count = 0
            for seg in segments:
                sid = int(seg["id"])
                fixed = corrections.get(str(sid))
                if fixed and fixed != seg["text"] and sid not in ai_delete_ids:
                    seg["orig_text"] = seg["text"]
                    seg["text"] = fixed
                    seg["corrected"] = True
                    corrected_count += 1

            q.put(
                _sse(
                    "done",
                    {
                        "video_path": cleaned_path,
                        "duration": duration,
                        "from_cache": from_cache,
                        "segments": segments,
                        "ai_delete_ids": sorted(ai_delete_ids),
                        "reasons": reasons,
                        "corrected_count": corrected_count,
                    },
                )
            )
        except Exception as exc:
            record_error(f"/api/analyze failed: {exc}")
            q.put(_sse("error", {"message": str(exc)}))
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen() -> Iterator[str]:
        while True:
            item = q.get()
            if item is None:
                break
            yield item

    return StreamingResponse(gen(), media_type="text/event-stream")


def _resolve_initial_dir(raw_path: str) -> str:
    cleaned = (raw_path or "").strip().strip('"').strip("'")
    if not cleaned:
        return ""
    p = Path(cleaned)
    if p.is_dir():
        return str(p)
    if p.is_file() or p.parent.is_dir():
        return str(p.parent)
    return ""


def _win32_pick_file(mode: str, init_dir: str) -> str | None:
    """Fast native Win32 file picker via comdlg32.GetOpenFileNameW (immune to shell-extension stdout noise)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class OPENFILENAMEW(ctypes.Structure):
            _fields_ = [
                ("lStructSize", wintypes.DWORD),
                ("hwndOwner", wintypes.HWND),
                ("hInstance", wintypes.HINSTANCE),
                ("lpstrFilter", wintypes.LPCWSTR),
                ("lpstrCustomFilter", wintypes.LPWSTR),
                ("nMaxCustFilter", wintypes.DWORD),
                ("nFilterIndex", wintypes.DWORD),
                ("lpstrFile", wintypes.LPWSTR),
                ("nMaxFile", wintypes.DWORD),
                ("lpstrFileTitle", wintypes.LPWSTR),
                ("nMaxFileTitle", wintypes.DWORD),
                ("lpstrInitialDir", wintypes.LPCWSTR),
                ("lpstrTitle", wintypes.LPCWSTR),
                ("Flags", wintypes.DWORD),
                ("nFileOffset", wintypes.WORD),
                ("nFileExtension", wintypes.WORD),
                ("lpstrDefExt", wintypes.LPCWSTR),
                ("lCustData", wintypes.LPARAM),
                ("lpfnHook", wintypes.LPVOID),
                ("lpTemplateName", wintypes.LPCWSTR),
                ("pvReserved", wintypes.LPVOID),
                ("dwReserved", wintypes.DWORD),
                ("FlagsEx", wintypes.DWORD),
            ]

        if mode == "media":
            flt = "音视频文件\0*.wav;*.mp3;*.m4a;*.flac;*.ogg;*.mp4;*.mov;*.mkv;*.avi;*.webm\0所有文件\0*.*\0\0"
            title = "选择训练音频或视频"
        else:
            flt = "视频文件\0*.mp4;*.mov;*.mkv;*.avi;*.flv;*.webm;*.m4v;*.ts;*.wmv\0所有文件\0*.*\0\0"
            title = "选择本地视频"

        user32 = ctypes.windll.user32
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
        ]
        user32.SetWindowPos.restype = wintypes.BOOL
        user32.SetWindowPos.argtypes = [
            wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, wintypes.UINT,
        ]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.DestroyWindow.restype = wintypes.BOOL
        user32.DestroyWindow.argtypes = [wintypes.HWND]

        # Hidden topmost toolwindow owner forces GetOpenFileNameW above the browser immediately
        # WS_EX_TOPMOST (0x00000008) | WS_EX_TOOLWINDOW (0x00000080), WS_POPUP (0x80000000)
        owner_hwnd = user32.CreateWindowExW(
            0x00000008 | 0x00000080, "STATIC", "", 0x80000000,
            0, 0, 0, 0, None, None, None, None,
        )
        try:
            if owner_hwnd:
                # HWND_TOPMOST = -1, SWP_NOSIZE | SWP_NOMOVE = 0x0003
                user32.SetWindowPos(owner_hwnd, wintypes.HWND(-1), 0, 0, 0, 0, 0x0003)
                user32.SetForegroundWindow(owner_hwnd)

            buf = ctypes.create_unicode_buffer(32768)
            ofn = OPENFILENAMEW()
            ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
            ofn.hwndOwner = owner_hwnd or 0
            ofn.lpstrFilter = flt
            ofn.nFilterIndex = 1
            ofn.lpstrFile = ctypes.cast(buf, wintypes.LPWSTR)
            ofn.nMaxFile = len(buf)
            ofn.lpstrInitialDir = init_dir if init_dir and os.path.isdir(init_dir) else None
            ofn.lpstrTitle = title
            # OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR
            ofn.Flags = 0x00080000 | 0x00001000 | 0x00000800 | 0x00000008

            comdlg32 = ctypes.windll.comdlg32
            if comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
                val = buf.value.strip()
                return os.path.normpath(val) if val else ""
            if comdlg32.CommDlgExtendedError() == 0:
                return ""
        finally:
            if owner_hwnd:
                user32.DestroyWindow(owner_hwnd)
    except Exception:
        return None
    return None


def _pick_local_path(mode: str, initial_path: str = "") -> str:
    """Open a native OS file/folder picker and return the selected path (empty string if cancelled)."""
    norm_mode = mode if mode in ("dir", "media") else "video"
    init_dir = _resolve_initial_dir(initial_path)

    # Windows: prefer direct Win32 GetOpenFileNameW for file picking (<50ms, zero stdout pollution)
    if os.name == "nt" and norm_mode in ("video", "media"):
        win_picked = _win32_pick_file(norm_mode, init_dir)
        if win_picked is not None:
            return win_picked

    # macOS: prefer native Finder dialog via osascript (avoids missing Tk in Homebrew Python)
    if sys.platform == "darwin":
        escaped_dir = init_dir.replace("\\", "\\\\").replace('"', '\\"')
        loc_clause = (
            f' default location (POSIX file "{escaped_dir}")'
            if init_dir and os.path.isdir(init_dir)
            else ""
        )
        if norm_mode == "dir":
            osa = f'POSIX path of (choose folder with prompt "选择导出目录"{loc_clause})'
        elif norm_mode == "media":
            osa = (
                'POSIX path of (choose file with prompt "选择训练音频或视频" '
                'of type {"public.audio", "public.movie", "wav", "mp3", "m4a", "flac", "ogg", "mp4", "mov", "mkv", "avi", "webm"}'
                f"{loc_clause})"
            )
        else:
            osa = (
                'POSIX path of (choose file with prompt "选择本地视频" '
                'of type {"public.movie", "mp4", "mov", "mkv", "avi", "flv", "webm", "m4v", "ts", "wmv"}'
                f"{loc_clause})"
            )
        try:
            proc = subprocess.run(
                ["osascript", "-e", osa],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
            if proc.returncode == 0:
                picked = (proc.stdout or "").strip()
                return picked.rstrip("/") if picked and picked != "/" else picked
            stderr_txt = proc.stderr or ""
            if "-128" in stderr_txt or "User canceled" in stderr_txt:
                return ""
        except subprocess.TimeoutExpired:
            return ""
        except Exception:
            pass

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out_file = TMP_DIR / f"pick_{uuid.uuid4().hex}.txt"
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    env = {**os.environ, "PYTHONUTF8": "1"}
    tk_code = (
        "import os, sys, tkinter as tk\n"
        "from tkinter import filedialog\n"
        "mode = sys.argv[1]\n"
        "init_dir = sys.argv[2] if len(sys.argv) > 2 else ''\n"
        "out_file = sys.argv[3]\n"
        "root = tk.Tk()\n"
        "root.withdraw()\n"
        "try:\n"
        "    root.attributes('-topmost', True)\n"
        "except Exception:\n"
        "    pass\n"
        "root.update()\n"
        "kw = {'initialdir': init_dir} if init_dir and os.path.isdir(init_dir) else {}\n"
        "if mode == 'dir':\n"
        "    picked = filedialog.askdirectory(title='选择导出目录', **kw)\n"
        "elif mode == 'media':\n"
        "    picked = filedialog.askopenfilename(\n"
        "        title='选择训练音频或视频',\n"
        "        filetypes=[('音视频文件', '*.wav *.mp3 *.m4a *.flac *.ogg *.mp4 *.mov *.mkv *.avi *.webm'), ('所有文件', '*.*')],\n"
        "        **kw,\n"
        "    )\n"
        "else:\n"
        "    picked = filedialog.askopenfilename(\n"
        "        title='选择本地视频',\n"
        "        filetypes=[('视频文件', '*.mp4 *.mov *.mkv *.avi *.flv *.webm *.m4v *.ts *.wmv'), ('所有文件', '*.*')],\n"
        "        **kw,\n"
        "    )\n"
        "root.destroy()\n"
        "if picked:\n"
        "    with open(out_file, 'w', encoding='utf-8') as _f:\n"
        "        _f.write(os.path.normpath(picked))\n"
    )
    try:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", tk_code, norm_mode, init_dir, str(out_file)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                timeout=300,
                creationflags=no_win,
            )
            if proc.returncode == 0:
                return out_file.read_text(encoding="utf-8").strip() if out_file.is_file() else ""
        except subprocess.TimeoutExpired:
            return ""
        except Exception:
            pass

        # Fallback when portable Python lacks Tcl/Tk on Windows (write via temp file to avoid shell stdout pollution)
        if os.name == "nt":
            escaped_dir = init_dir.replace("'", "''")
            escaped_out = str(out_file).replace("'", "''")
            write_line = (
                f"[System.IO.File]::WriteAllText('{escaped_out}', $val, [System.Text.UTF8Encoding]::new($false))"
            )
            if norm_mode == "dir":
                ps_script = (
                    "Add-Type -AssemblyName System.Windows.Forms; "
                    "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
                    "$d.Description = '选择导出目录'; "
                    + (f"if (Test-Path -LiteralPath '{escaped_dir}') {{ $d.SelectedPath = '{escaped_dir}' }}; " if escaped_dir else "")
                    + f"if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ $val = $d.SelectedPath; {write_line} }}"
                )
            elif norm_mode == "media":
                ps_script = (
                    "Add-Type -AssemblyName System.Windows.Forms; "
                    "$d = New-Object System.Windows.Forms.OpenFileDialog; "
                    "$d.Title = '选择训练音频或视频'; "
                    "$d.Filter = '音视频文件|*.wav;*.mp3;*.m4a;*.flac;*.ogg;*.mp4;*.mov;*.mkv;*.avi;*.webm|所有文件|*.*'; "
                    + (f"if (Test-Path -LiteralPath '{escaped_dir}') {{ $d.InitialDirectory = '{escaped_dir}' }}; " if escaped_dir else "")
                    + f"if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ $val = $d.FileName; {write_line} }}"
                )
            else:
                ps_script = (
                    "Add-Type -AssemblyName System.Windows.Forms; "
                    "$d = New-Object System.Windows.Forms.OpenFileDialog; "
                    "$d.Title = '选择本地视频'; "
                    "$d.Filter = '视频文件|*.mp4;*.mov;*.mkv;*.avi;*.flv;*.webm;*.m4v;*.ts;*.wmv|所有文件|*.*'; "
                    + (f"if (Test-Path -LiteralPath '{escaped_dir}') {{ $d.InitialDirectory = '{escaped_dir}' }}; " if escaped_dir else "")
                    + f"if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{ $val = $d.FileName; {write_line} }}"
                )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=300,
                creationflags=no_win,
            )
            if proc.returncode == 0:
                return out_file.read_text(encoding="utf-8").strip() if out_file.is_file() else ""
    finally:
        out_file.unlink(missing_ok=True)

    raise RuntimeError("当前运行环境无法打开系统文件选择对话框，请直接粘贴本地路径。")


@app.post("/api/pick-path")
def api_pick_path(req: PickPathReq) -> dict[str, Any]:
    try:
        picked = _pick_local_path(req.mode, req.initial_path)
        return {"ok": True, "path": picked, "cancelled": not bool(picked)}
    except Exception as exc:
        record_error(f"/api/pick-path failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/export")
def api_export(req: ExportReq):
    """Run fast-seek NVENC cut + 0.5s copy concat + SRT + EDL export with SSE progress."""
    q: queue.Queue[str | None] = queue.Queue()

    def worker() -> None:
        try:
            src_path = Path(req.video_path.strip().strip('"').strip("'"))
            custom_out = (req.output_dir or "").strip().strip('"').strip("'")
            out_dir = Path(custom_out) if custom_out else src_path.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            out_video = out_dir / f"{src_path.stem}_cut_{stamp}.mp4"
            out_srt = out_dir / f"{src_path.stem}_cut_{stamp}.srt"

            def cut_cb(ratio: float, desc: str) -> None:
                q.put(_sse("progress", {"ratio": round(ratio, 3), "desc": desc}))

            video_out, srt_out, edl_out, final_dur = cut_and_export(
                video_path=src_path,
                segments=req.segments,
                keep_ids={int(x) for x in req.keep_ids},
                output_video_path=out_video,
                output_srt_path=out_srt,
                min_pause=float(req.min_pause),
                padding=float(req.padding),
                audio_fade_ms=int(req.audio_fade_ms),
                normalize_audio=bool(req.normalize_audio),
                clean_voice=bool(req.clean_voice),
                denoise_level=req.denoise_level,
                max_inner_pause=float(req.max_inner_pause),
                keep_demo_pauses=bool(req.keep_demo_pauses),
                export_srt=bool(req.export_srt),
                export_edl=bool(req.export_edl),
                low_resource=bool(req.low_resource),
                mute_deleted_only=bool(req.mute_deleted_only),
                export_speed=float(req.export_speed),
                dub_map={int(k): str(v) for k, v in (req.dub_map or {}).items()},
                progress_cb=cut_cb,
            )
            q.put(
                _sse(
                    "done",
                    {
                        "final_duration": round(final_dur, 2),
                        "video_name": video_out.name,
                        "srt_name": srt_out.name if srt_out else "",
                        "edl_name": edl_out.name if edl_out else "",
                        "video_path": str(video_out),
                        "srt_path": str(srt_out) if srt_out else "",
                        "edl_path": str(edl_out) if edl_out else "",
                    },
                )
            )
        except Exception as exc:
            record_error(f"/api/export failed: {exc}")
            q.put(_sse("error", {"message": str(exc)}))
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen() -> Iterator[str]:
        while True:
            item = q.get()
            if item is None:
                break
            yield item

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/tts/extract-ref")
def api_extract_ref(req: ExtractRefReq) -> dict[str, Any]:
    cleaned = req.video_path.strip().strip('"').strip("'")
    if not cleaned or not Path(cleaned).is_file():
        raise HTTPException(status_code=404, detail=f"找不到视频文件：{cleaned}")
    ref_out = DUB_DIR / "ref_voice.wav"
    try:
        extract_ref_audio(cleaned, req.start, req.end, ref_out)
    except Exception as exc:
        record_error(f"/api/tts/extract-ref failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))
    return {"ref_audio_path": str(ref_out), "audio_url": f"/api/tts/audio?path={ref_out}"}


@app.get("/api/tts/gptsovits/weights")
def api_gptsovits_weights() -> dict[str, Any]:
    gdir = get_gptsovits_dir()
    webui = get_gptsovits_webui_status()
    weights = list_gptsovits_weights(gdir)
    return {
        "installed": bool(webui.get("installed")),
        "webui": webui,
        "gpt_weights": weights["gpt_weights"],
        "sovits_weights": weights["sovits_weights"],
    }


@app.post("/api/tts/gptsovits/set-weights")
def api_gptsovits_set_weights(req: SetGptWeightsReq) -> dict[str, Any]:
    try:
        return set_gptsovits_weights(
            base_url=req.base_url,
            gpt_path=req.gpt_path,
            sovits_path=req.sovits_path,
        )
    except Exception as exc:
        record_error(f"/api/tts/gptsovits/set-weights failed: {exc}")
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tts/gptsovits/delete-weight")
def api_gptsovits_delete_weight(req: DeleteGptWeightReq) -> dict[str, Any]:
    try:
        return delete_gptsovits_weight(get_gptsovits_dir(), req.weight_path)
    except Exception as exc:
        record_error(f"/api/tts/gptsovits/delete-weight failed: {exc}")
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/tts/gptsovits/webui/start")
def api_gptsovits_webui_start() -> dict[str, Any]:
    try:
        return start_gptsovits_webui()
    except Exception as exc:
        record_error(f"/api/tts/gptsovits/webui/start failed: {exc}")
        return {"ok": False, "message": str(exc)}


@app.post("/api/tts/gptsovits/webui/stop")
def api_gptsovits_webui_stop() -> dict[str, Any]:
    try:
        return stop_gptsovits_webui()
    except Exception as exc:
        record_error(f"/api/tts/gptsovits/webui/stop failed: {exc}")
        return {"ok": False, "message": str(exc)}


@app.post("/api/tts/gptsovits/train")
def api_gptsovits_train(req: TrainGptReq):
    """One-click GPT-SoVITS v2 fine-tuning using the currently selected ASR engine."""
    q: queue.Queue[str | None] = queue.Queue()

    def worker() -> None:
        try:
            def prog_cb(ratio: float, desc: str) -> None:
                q.put(_sse("progress", {"ratio": round(ratio, 3), "desc": desc}))

            def log_cb(line: str) -> None:
                q.put(_sse("log", {"line": line}))

            result = run_one_click_finetune(
                media_path=req.media_path,
                exp_name=req.exp_name,
                asr_model=req.asr_model,
                language=req.language,
                hotwords=req.hotwords,
                base_url=req.base_url,
                progress_cb=prog_cb,
                log_cb=log_cb,
            )
            q.put(_sse("done", result))
        except Exception as exc:
            record_error(f"/api/tts/gptsovits/train failed: {exc}")
            q.put(_sse("error", {"message": str(exc)}))
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen() -> Iterator[str]:
        while True:
            item = q.get()
            if item is None:
                break
            yield item

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/tts/dub-one")
def api_dub_one(req: DubOneReq) -> dict[str, Any]:
    try:
        ok, err_msg = ensure_tts_service_ready(req.backend, req.base_url)
        if not ok:
            raise RuntimeError(err_msg)
        wav_path, dur = synthesize_segment(
            text=req.text,
            out_dir=DUB_DIR,
            seg_id=req.seg_id,
            backend=req.backend,
            base_url=req.base_url,
            ref_audio_path=req.ref_audio_path,
            ref_text=req.ref_text,
        )
    except Exception as exc:
        record_error(f"/api/tts/dub-one failed: {exc}")
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "seg_id": req.seg_id,
        "wav_path": str(wav_path),
        "duration": dur,
        "audio_url": f"/api/tts/audio?path={wav_path}",
    }


@app.post("/api/dub/upload")
async def api_dub_upload(
    seg_id: int = Form(...),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    """Accept browser mic recording or local audio upload and convert to 48kHz WAV for dub_map."""
    try:
        raw_bytes = await file.read()
        wav_path, dur = save_manual_dub(raw_bytes, DUB_DIR, seg_id)
    except Exception as exc:
        record_error(f"/api/dub/upload failed: {exc}")
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "seg_id": seg_id,
        "wav_path": str(wav_path),
        "duration": dur,
        "audio_url": f"/api/tts/audio?path={wav_path}",
    }


@app.post("/api/tts/dub-all")
def api_dub_all(req: DubAllReq):
    """Batch-synthesize all kept segments with SSE live progress."""
    q: queue.Queue[str | None] = queue.Queue()

    def worker() -> None:
        try:
            keep_set = {int(x) for x in req.keep_ids}
            targets = [s for s in req.segments if int(s["id"]) in keep_set and str(s.get("text", "")).strip()]
            if not targets:
                raise RuntimeError("没有可配音的保留片段。")
            q.put(_sse("progress", {"ratio": 0.0, "desc": "正在确认语音合成引擎就绪..."}))
            ok, err_msg = ensure_tts_service_ready(req.backend, req.base_url)
            if not ok:
                raise RuntimeError(err_msg)
            dub_map: dict[str, str] = {}
            total = len(targets)
            for idx, seg in enumerate(targets, start=1):
                sid = int(seg["id"])
                q.put(
                    _sse(
                        "progress",
                        {
                            "ratio": round((idx - 1) / total, 3),
                            "desc": f"正在 AI 重配第 {idx}/{total} 句 (#{sid})...",
                        },
                    )
                )
                wav_path, _dur = synthesize_segment(
                    text=str(seg["text"]),
                    out_dir=DUB_DIR,
                    seg_id=sid,
                    backend=req.backend,
                    base_url=req.base_url,
                    ref_audio_path=req.ref_audio_path,
                    ref_text=req.ref_text,
                )
                dub_map[str(sid)] = str(wav_path)
            q.put(_sse("done", {"dub_map": dub_map, "count": len(dub_map)}))
        except Exception as exc:
            record_error(f"/api/tts/dub-all failed: {exc}")
            q.put(_sse("error", {"message": str(exc)}))
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def gen() -> Iterator[str]:
        while True:
            item = q.get()
            if item is None:
                break
            yield item

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/tts/audio")
def api_tts_audio(path: str = Query(...)):
    target = Path(path).resolve()
    if not target.is_file():
        raise HTTPException(status_code=404, detail="音频不存在")
    return FileResponse(target, media_type="audio/wav")


@app.get("/api/services")
def api_list_services() -> dict[str, Any]:
    return {"services": list_services()}


@app.post("/api/services/{service_id}/start")
def api_start_service(service_id: str) -> dict[str, Any]:
    return start_service(service_id)


@app.post("/api/services/{service_id}/stop")
def api_stop_service(service_id: str) -> dict[str, Any]:
    return stop_service(service_id)


@app.get("/api/download")
def download_output_by_path(path: str = Query(...)):
    target = Path(path).resolve()
    if not target.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(target, filename=target.name)


@app.get("/api/download/{filename}")
def download_output(filename: str):
    target = (OUTPUT_DIR / Path(filename).name).resolve()
    if not target.is_file() or target.parent != OUTPUT_DIR.resolve():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(target, filename=target.name)


if __name__ == "__main__":
    ver = read_version_info()
    path_info = check_path_safety(_PROJECT_ROOT)
    ok, msg = check_ffmpeg()
    print(f"=== {ver.get('name', 'TakeZero · 一遍过')} v{ver.get('version', '1.0.0')} ({ver.get('edition', 'lite')}) ===")
    print(msg)
    if path_info["has_non_ascii"]:
        print(
            f"[警告] 检测到安装路径包含中文或非 ASCII 字符 ({path_info['non_ascii_chars']})，"
            "部分本地语音引擎（IndexTTS-2 / FunASR）可能报错，建议将整个文件夹移至纯英文路径。"
        )
    port = resolve_app_port()
    url = f"http://127.0.0.1:{port}"
    print(f"TakeZero · 一遍过 已启动: {url}")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
