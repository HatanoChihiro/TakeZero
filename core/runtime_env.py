"""Centralized portable path resolution, zero-C-drive cache pinning, userdata & logging helpers."""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import os
import shutil
import sys
from collections import deque
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
VERSION_FILE = PROJECT_ROOT / "version.json"

CACHE_DIR = PROJECT_ROOT / "cache"
TMP_DIR = CACHE_DIR / "tmp"
DUB_DIR = CACHE_DIR / "dubs"
LOGS_DIR = PROJECT_ROOT / "logs"
USERDATA_DIR = PROJECT_ROOT / "userdata"
ASR_CACHE_DIR = USERDATA_DIR / "asr_cache"
LEGACY_CACHE_DIR = PROJECT_ROOT / ".cache"

_ERROR_RING: deque[str] = deque(maxlen=200)
_LOGGING_READY = False


def load_project_env() -> None:
    """Load project-local .env without overwriting explicitly passed process env vars."""
    if ENV_FILE.is_file():
        load_dotenv(ENV_FILE, override=False)


def resolve_project_path(raw: str | Path, default_rel: str) -> Path:
    """Resolve an absolute or project-relative path cleanly."""
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        return (PROJECT_ROOT / default_rel).resolve()
    p = Path(text)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.resolve()


def get_models_dir() -> Path:
    """Return configured local models root (default ./models)."""
    load_project_env()
    return resolve_project_path(os.getenv("LOCAL_MODELS_DIR", ""), "models")


def build_cache_env() -> dict[str, str]:
    """Return all cache/temp env vars pinned strictly inside the project ./cache directory."""
    dirs = {
        "HF_HOME": CACHE_DIR / "hf",
        "HUGGINGFACE_HUB_CACHE": CACHE_DIR / "hf" / "hub",
        "MODELSCOPE_CACHE": CACHE_DIR / "modelscope",
        "TORCH_HOME": CACHE_DIR / "torch",
        "TIMM_CACHE_DIR": CACHE_DIR / "timm",
        "UV_CACHE_DIR": CACHE_DIR / "uv",
        "PIP_CACHE_DIR": CACHE_DIR / "pip",
        "XDG_CACHE_HOME": CACHE_DIR / "xdg",
        "GRADIO_TEMP_DIR": TMP_DIR / "gradio",
        "TTS_CACHE_ROOT": CACHE_DIR,
        "TMP": TMP_DIR,
        "TEMP": TMP_DIR,
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    env_map = {k: str(v) for k, v in dirs.items()}
    env_map["HF_HUB_DISABLE_XET"] = "1"
    env_map["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    return env_map


def configure_runtime_env() -> dict[str, str]:
    """Load .env, pin all caches inside ./cache, and prepend portable FFmpeg to PATH."""
    load_project_env()
    USERDATA_DIR.mkdir(parents=True, exist_ok=True)
    ASR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DUB_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    cache_env = build_cache_env()
    for k, v in cache_env.items():
        os.environ[k] = v

    ff_bin_dir = PROJECT_ROOT / "runtime" / "ffmpeg" / "bin"
    if ff_bin_dir.is_dir():
        cur_path = os.environ.get("PATH", "")
        ff_str = str(ff_bin_dir)
        if ff_str.lower() not in cur_path.lower():
            os.environ["PATH"] = ff_str + os.pathsep + cur_path

    return cache_env


def resolve_app_port() -> int:
    """Resolve web server port from APP_PORT or PORT in .env (default 7860)."""
    load_project_env()
    raw = os.getenv("APP_PORT", "").strip() or os.getenv("PORT", "").strip() or "7860"
    try:
        port = int(raw)
        if 1 <= port <= 65535:
            return port
    except ValueError:
        pass
    return 7860


def resolve_python_exe(env_keys: tuple[str, ...] = ("TTS_ENV_PYTHON", "TTS_PYTHON")) -> Path:
    """Locate portable runtime Python first, then .venv, then current interpreter."""
    load_project_env()
    for key in env_keys:
        raw = os.getenv(key, "").strip().strip('"').strip("'")
        if raw:
            cand = Path(raw) if Path(raw).is_absolute() else (PROJECT_ROOT / raw)
            if cand.is_file():
                return cand.resolve()

    candidates = [
        PROJECT_ROOT / "runtime" / "python" / "python.exe",
        PROJECT_ROOT / "runtime" / "python" / "Scripts" / "python.exe",
        PROJECT_ROOT / "runtime" / "python" / "bin" / "python",
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        PROJECT_ROOT / ".venv" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return Path(sys.executable).resolve()


def resolve_ffmpeg_bin(name: str = "ffmpeg") -> str:
    """Resolve portable runtime FFmpeg/FFprobe binary first, falling back to PATH."""
    exe_name = f"{name}.exe" if os.name == "nt" else name
    local_bin = PROJECT_ROOT / "runtime" / "ffmpeg" / "bin" / exe_name
    if local_bin.is_file():
        return str(local_bin)
    found = shutil.which(name)
    return found or name


def check_path_safety(target: Path | None = None) -> dict[str, Any]:
    """Detect spaces and non-ASCII characters in the installation path."""
    path_str = str((target or PROJECT_ROOT).resolve())
    has_spaces = " " in path_str
    non_ascii = sorted({ch for ch in path_str if ord(ch) > 127})
    return {
        "path": path_str,
        "has_spaces": has_spaces,
        "has_non_ascii": bool(non_ascii),
        "non_ascii_chars": "".join(non_ascii),
    }


def read_version_info() -> dict[str, Any]:
    """Read root version.json with safe defaults."""
    default = {
        "name": "TakeZero · 一遍过",
        "version": "1.0.0",
        "edition": "lite",
        "build_date": "2026-12-18",
    }
    if VERSION_FILE.is_file():
        try:
            data = json.loads(VERSION_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                default.update({k: v for k, v in data.items() if v is not None})
        except Exception:
            pass
    return default


class _RingErrorHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.WARNING:
            try:
                _ERROR_RING.append(self.format(record))
            except Exception:
                pass


def setup_logging() -> logging.Logger:
    """Configure UTF-8 rotating file log and in-memory error ring buffer."""
    global _LOGGING_READY
    logger = logging.getLogger("takezero")
    if _LOGGING_READY:
        return logger

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    file_handler = RotatingFileHandler(
        LOGS_DIR / "main.log",
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.INFO)

    ring_handler = _RingErrorHandler()
    ring_handler.setFormatter(fmt)
    ring_handler.setLevel(logging.WARNING)

    logger.addHandler(file_handler)
    logger.addHandler(ring_handler)
    _LOGGING_READY = True
    return logger


def record_error(message: str) -> None:
    """Record an error string to both main.log and the diagnostics ring buffer."""
    logger = setup_logging()
    logger.error(message)


def get_recent_main_errors(limit: int = 50) -> list[str]:
    """Return up to `limit` recent warning/error lines from memory or logs/main.log."""
    if _ERROR_RING:
        return list(_ERROR_RING)[-limit:]
    log_file = LOGS_DIR / "main.log"
    if not log_file.is_file():
        return []
    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        err_lines = [ln for ln in lines if "[ERROR]" in ln or "[WARNING]" in ln or "Traceback" in ln]
        return err_lines[-limit:]
    except Exception:
        return []
