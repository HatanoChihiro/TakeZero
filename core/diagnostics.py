"""Sanitized environment & runtime diagnostics collector for TakeZero."""

from __future__ import annotations

import getpass
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from core.runtime_env import (
    CACHE_DIR,
    ENV_FILE,
    PROJECT_ROOT,
    USERDATA_DIR,
    check_path_safety,
    get_models_dir,
    get_recent_main_errors,
    read_version_info,
    resolve_app_port,
    resolve_ffmpeg_bin,
    resolve_python_exe,
)
from core.service_manager import get_tts_recent_errors, is_port_open
from core.transcriber import check_ffmpeg
from core.video_cutter import detect_nvenc

_SENSITIVE_KEY_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|AUTH|CREDENTIAL)", re.IGNORECASE)

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-[A-Za-z0-9_-]{8,}"), "sk-***"),
    (re.compile(r"AIza[A-Za-z0-9_-]{10,}"), "AIza***"),
    (re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{10,}"), "<GH_TOKEN_REDACTED>"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{10,}"), "<GH_PAT_REDACTED>"),
    (re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"), "<SLACK_TOKEN_REDACTED>"),
    (re.compile(r"(Bearer\s+)[^\s,;\"']+", re.IGNORECASE), r"\1***"),
    (
        re.compile(r"([A-Za-z0-9_]*(?:API_KEY|KEY|TOKEN|SECRET|PASSWORD|AUTH)\s*[=:]\s*)([^\s'\",;]+)", re.IGNORECASE),
        r"\1***",
    ),
]


def _collect_usernames() -> list[str]:
    names: set[str] = set()
    for cand in (
        os.environ.get("USERNAME", ""),
        os.environ.get("USER", ""),
        Path.home().name,
    ):
        clean = cand.strip()
        if len(clean) >= 2:
            names.add(clean)
    try:
        u = getpass.getuser().strip()
        if len(u) >= 2:
            names.add(u)
    except Exception:
        pass
    return sorted(names, key=len, reverse=True)


def _collect_env_secrets() -> list[str]:
    secrets: set[str] = set()
    if ENV_FILE.is_file():
        try:
            for line in ENV_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                k, v = stripped.split("=", 1)
                v_clean = v.strip().strip('"').strip("'")
                if _SENSITIVE_KEY_RE.search(k) and len(v_clean) >= 4:
                    secrets.add(v_clean)
        except Exception:
            pass
    for k, v in os.environ.items():
        if _SENSITIVE_KEY_RE.search(k) and len(v.strip()) >= 6:
            secrets.add(v.strip())
    return sorted(secrets, key=len, reverse=True)


def sanitize_text(text: str, extra_secrets: list[str] | None = None, usernames: list[str] | None = None) -> str:
    """Mask secrets, API keys, tokens, and local OS usernames in paths/logs."""
    if not text:
        return ""
    out = text
    for sec in (extra_secrets or _collect_env_secrets()):
        if sec and sec in out:
            out = out.replace(sec, "***")
    for pat, repl in _SECRET_PATTERNS:
        out = pat.sub(repl, out)
    for uname in (usernames or _collect_usernames()):
        # Replace username when bounded by path separators or start/end
        pat = re.compile(rf"(?<=[\\/:]){re.escape(uname)}(?=[\\/:]|$)", re.IGNORECASE)
        out = pat.sub("<USER>", out)
    return out


def _detect_gpu_info() -> dict[str, str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"present": "false", "summary": "无 NVIDIA 显卡或未安装驱动 (未检测到 nvidia-smi)"}
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        line = (proc.stdout or "").strip().splitlines()[0].strip() if proc.stdout and proc.stdout.strip() else ""
        if proc.returncode == 0 and line:
            return {"present": "true", "summary": line}
    except Exception:
        pass
    return {"present": "false", "summary": "未检测到可用 NVIDIA GPU"}


def _detect_torch_info() -> dict[str, Any]:
    py_exe = resolve_python_exe(("TTS_ENV_PYTHON", "TTS_PYTHON"))
    code = (
        "import json; "
        "import torch; "
        "cu = getattr(torch.version, 'cuda', None); "
        "print(json.dumps({'installed': True, 'version': torch.__version__, "
        "'cuda_available': bool(torch.cuda.is_available()), 'cuda_version': cu}))"
    )
    try:
        proc = subprocess.run(
            [str(py_exe), "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            import json

            info = json.loads(proc.stdout.strip().splitlines()[-1])
            ver = str(info.get("version", ""))
            cu = info.get("cuda_version")
            if "+cu" in ver:
                build = ver.split("+")[-1]
            elif cu:
                build = "cu" + str(cu).replace(".", "")
            else:
                build = "cpu"
            info["build"] = build
            info["python_exe"] = str(py_exe)
            return info
    except Exception:
        pass
    return {
        "installed": False,
        "version": "未安装",
        "cuda_available": False,
        "cuda_version": None,
        "build": "none",
        "python_exe": str(py_exe),
    }


def _read_sanitized_env(usernames: list[str], secrets: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    if not ENV_FILE.is_file():
        return result
    try:
        for line in ENV_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            key = k.strip()
            val = v.strip()
            if _SENSITIVE_KEY_RE.search(key):
                result[key] = f"***REDACTED (len={len(val)})***" if val else "<EMPTY>"
            else:
                result[key] = sanitize_text(val, secrets, usernames)
    except Exception:
        pass
    return result


def _dir_status(path: Path) -> dict[str, Any]:
    exists = path.is_dir()
    non_empty = False
    if exists:
        try:
            non_empty = any(path.iterdir())
        except Exception:
            non_empty = False
    return {
        "exists": exists,
        "non_empty": non_empty,
    }


def collect_diagnostics() -> dict[str, Any]:
    """Collect full, privacy-sanitized runtime diagnostics."""
    usernames = _collect_usernames()
    secrets = _collect_env_secrets()

    version = read_version_info()
    gpu = _detect_gpu_info()
    torch_info = _detect_torch_info()
    ff_ok, ff_msg = check_ffmpeg()
    nvenc_ok = detect_nvenc() if ff_ok else False
    disk = shutil.disk_usage(PROJECT_ROOT)
    free_gb = round(disk.free / (1024 ** 3), 2)
    path_safety = check_path_safety(PROJECT_ROOT)

    models_dir = get_models_dir()
    dirs = {
        "runtime/python": _dir_status(PROJECT_ROOT / "runtime" / "python"),
        "runtime/ffmpeg": _dir_status(PROJECT_ROOT / "runtime" / "ffmpeg"),
        "engines/index-tts": _dir_status(PROJECT_ROOT / "engines" / "index-tts"),
        "engines/GPT-SoVITS": _dir_status(PROJECT_ROOT / "engines" / "GPT-SoVITS"),
        "models": _dir_status(models_dir),
        "userdata": _dir_status(USERDATA_DIR),
        "cache": _dir_status(CACHE_DIR),
    }

    app_port = resolve_app_port()
    indextts_port = int(os.getenv("INDEXTTS_PORT", "8000") or "8000")
    gptsovits_port = int(os.getenv("GPTSOVITS_PORT", "9880") or "9880")
    ports = {
        str(app_port): is_port_open(app_port),
        str(indextts_port): is_port_open(indextts_port),
        str(gptsovits_port): is_port_open(gptsovits_port),
    }

    raw_main_errs = get_recent_main_errors(50)
    raw_tts_errs = get_tts_recent_errors(50)
    main_errs = [sanitize_text(ln, secrets, usernames) for ln in raw_main_errs]
    tts_errs = {
        sid: [sanitize_text(ln, secrets, usernames) for ln in lines]
        for sid, lines in raw_tts_errs.items()
    }
    env_safe = _read_sanitized_env(usernames, secrets)

    safe_path = sanitize_text(path_safety["path"], secrets, usernames)
    safe_ff_msg = sanitize_text(ff_msg, secrets, usernames)
    safe_py = sanitize_text(str(torch_info.get("python_exe", "")), secrets, usernames)
    safe_ff_bin = sanitize_text(resolve_ffmpeg_bin("ffmpeg"), secrets, usernames)

    lines: list[str] = [
        f"=== TakeZero · 一遍过 诊断报告 ===",
        f"产品版本: {version.get('name')} v{version.get('version')} ({version.get('edition')}, build {version.get('build_date')})",
        f"操作系统: {platform.platform()} ({platform.machine()})",
        f"安装路径: {safe_path}",
        f"路径检测: 含空格={path_safety['has_spaces']}, 含非ASCII={path_safety['has_non_ascii']}"
        + (f" ({path_safety['non_ascii_chars']})" if path_safety["has_non_ascii"] else ""),
        f"所在盘剩余空间: {free_gb} GB",
        f"GPU 与驱动: {gpu['summary']}",
        f"PyTorch: {torch_info['version']} | build={torch_info['build']} | CUDA可用={torch_info['cuda_available']} | Python={safe_py}",
        f"FFmpeg: {'可用' if ff_ok else '不可用'} ({safe_ff_bin}) | h264_nvenc={'支持' if nvenc_ok else '不支持'}",
        f"FFmpeg详情: {safe_ff_msg}",
        "",
        "--- 核心目录完整性 ---",
    ]
    for name, st in dirs.items():
        flag = "就绪(非空)" if st["non_empty"] else ("空目录" if st["exists"] else "缺失")
        lines.append(f"- {name}: {flag}")

    lines.extend(["", "--- 端口监听状态 ---"])
    for p, opened in ports.items():
        lines.append(f"- 127.0.0.1:{p}: {'已监听' if opened else '未监听'}")

    lines.extend(["", "--- .env 配置摘要 (已脱敏) ---"])
    if env_safe:
        for k, v in env_safe.items():
            lines.append(f"- {k}={v}")
    else:
        lines.append("- (无 .env 文件或为空)")

    lines.extend(["", "--- 主服务最近错误日志 (最多 50 行) ---"])
    lines.extend(main_errs if main_errs else ["(无错误日志)"])

    for sid, errs in tts_errs.items():
        lines.extend(["", f"--- {sid} 最近错误日志 (最多 50 行) ---"])
        lines.extend(errs if errs else ["(无错误日志)"])

    report_text = sanitize_text("\n".join(lines), secrets, usernames)

    return {
        "version": version,
        "os": {
            "platform": platform.platform(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "gpu": gpu,
        "pytorch": {
            "installed": torch_info["installed"],
            "version": torch_info["version"],
            "cuda_available": torch_info["cuda_available"],
            "cuda_version": torch_info["cuda_version"],
            "build": torch_info["build"],
            "python_exe": safe_py,
        },
        "ffmpeg": {
            "available": ff_ok,
            "nvenc": nvenc_ok,
            "message": safe_ff_msg,
        },
        "disk": {"free_gb": free_gb},
        "path_safety": {
            "path": safe_path,
            "has_spaces": path_safety["has_spaces"],
            "has_non_ascii": path_safety["has_non_ascii"],
            "non_ascii_chars": path_safety["non_ascii_chars"],
        },
        "directories": dirs,
        "ports": ports,
        "env_summary": env_safe,
        "main_errors": main_errs,
        "tts_errors": tts_errs,
        "report_text": report_text,
    }
