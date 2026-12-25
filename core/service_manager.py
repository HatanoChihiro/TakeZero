"""Local service manager for IndexTTS and GPT-SoVITS subprocesses."""

from __future__ import annotations

import atexit
import os
import platform
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from core.runtime_env import (
    LOGS_DIR,
    PROJECT_ROOT,
    build_cache_env,
    get_models_dir,
    load_project_env,
    resolve_app_port,
    resolve_project_path,
    resolve_python_exe,
)

load_project_env()

_TTS_PYTHON = str(resolve_python_exe(("TTS_PYTHON", "TTS_ENV_PYTHON")))
_MODELS_ROOT = get_models_dir()


def _build_service_env() -> dict[str, str]:
    env = build_cache_env()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


@dataclass
class ServiceSpec:
    id: str
    name: str
    port: int
    cwd: str
    cmd: list[str]
    marker_files: tuple[str, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)


_GPTSOVITS_PORT = int(os.getenv("GPTSOVITS_PORT", "9880") or "9880")
_GPTSOVITS_DIR = str(resolve_project_path(os.getenv("GPTSOVITS_DIR", ""), "engines/GPT-SoVITS"))
_GPTSOVITS_WEBUI_PORT = int(os.getenv("GPTSOVITS_WEBUI_PORT", "9874") or "9874")

SERVICE_SPECS: dict[str, ServiceSpec] = {
    "indextts": ServiceSpec(
        id="indextts",
        name="IndexTTS-2",
        port=int(os.getenv("INDEXTTS_PORT", "8000") or "8000"),
        cwd=str(resolve_project_path(os.getenv("INDEXTTS_DIR", ""), "engines/index-tts")),
        cmd=[_TTS_PYTHON, "api_server.py"],
        marker_files=("api_server.py", "indextts"),
        extra_env={
            "INDEXTTS_CKPT_DIR": str(_MODELS_ROOT / "IndexTTS-2"),
        },
    ),
    "gptsovits": ServiceSpec(
        id="gptsovits",
        name="GPT-SoVITS",
        port=_GPTSOVITS_PORT,
        cwd=_GPTSOVITS_DIR,
        cmd=[_TTS_PYTHON, "api_v2.py", "-a", "127.0.0.1", "-p", str(_GPTSOVITS_PORT)],
        marker_files=("api_v2.py",),
        extra_env={
            "CUDAGraph": "0",
        },
    ),
    "gptsovits_webui": ServiceSpec(
        id="gptsovits_webui",
        name="GPT-SoVITS 微调台",
        port=_GPTSOVITS_WEBUI_PORT,
        cwd=_GPTSOVITS_DIR,
        cmd=[_TTS_PYTHON, "webui.py"],
        marker_files=("webui.py",),
        extra_env={
            "is_share": "False",
            "webui_port_main": str(_GPTSOVITS_WEBUI_PORT),
        },
    ),
}


def is_port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


_JOB_HANDLE: int | None = None
_JOB_LOCK = threading.Lock()


def _get_kill_on_close_job() -> int | None:
    """Create a Windows Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE once per process."""
    global _JOB_HANDLE
    if os.name != "nt":
        return None
    with _JOB_LOCK:
        if _JOB_HANDLE is not None:
            return _JOB_HANDLE
        try:
            import ctypes
            from ctypes import wintypes

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return None
            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                job,
                9,  # JobObjectExtendedLimitInformation
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                kernel32.CloseHandle(job)
                return None
            _JOB_HANDLE = int(job)
            return _JOB_HANDLE
        except Exception:
            return None


def _assign_to_kill_on_close_job(pid: int) -> None:
    """Attach a spawned child process to the KILL_ON_JOB_CLOSE Job Object on Windows."""
    if os.name != "nt":
        return
    job = _get_kill_on_close_job()
    if not job:
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        PROCESS_SET_QUOTA_AND_TERMINATE = 0x0101
        hproc = kernel32.OpenProcess(PROCESS_SET_QUOTA_AND_TERMINATE, False, int(pid))
        if hproc:
            try:
                kernel32.AssignProcessToJobObject(job, hproc)
            finally:
                kernel32.CloseHandle(hproc)
    except Exception:
        pass


def _kill_listening_port(port: int) -> bool:
    """Terminate process(es) listening on a local TCP port (used when stopping orphaned services)."""
    if port <= 0:
        return False
    try:
        if os.name == "nt":
            ps_cmd = (
                f"$c = Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction SilentlyContinue; "
                "if ($c) { "
                "  $c | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { "
                "    if ($_ -and $_ -gt 0 -and $_ -ne $PID) { taskkill /PID $_ /T /F 2>$null | Out-Null } "
                "  } "
                "}"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                timeout=8,
            )
        else:
            res = subprocess.run(
                ["lsof", "-ti", f"tcp:{int(port)}", "-sTCP:LISTEN"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            pids = [p.strip() for p in (res.stdout or "").splitlines() if p.strip().isdigit()]
            for pid in pids:
                subprocess.run(["kill", "-TERM", pid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
            time.sleep(0.4)
            if is_port_open(port):
                for pid in pids:
                    subprocess.run(["kill", "-KILL", pid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
    except Exception:
        pass

    for _ in range(8):
        if not is_port_open(port):
            return True
        time.sleep(0.25)
    return not is_port_open(port)


class _ManagedService:
    def __init__(self, spec: ServiceSpec) -> None:
        self.spec = spec
        self.proc: subprocess.Popen[str] | None = None
        self.logs: deque[str] = deque(maxlen=200)
        self.error_logs: deque[str] = deque(maxlen=100)
        self.lock = threading.Lock()
        self.started_at: float | None = None
        self.log_file = LOGS_DIR / f"{spec.id}.log"

    def _append_log(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        self.logs.append(clean)
        lowered = clean.lower()
        if any(tok in lowered for tok in ("error", "traceback", "exception", "failed", "fatal", "errno", "exited: code=")):
            if "exited: code=0" not in lowered:
                self.error_logs.append(clean)
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(clean + "\n")
        except Exception:
            pass

    def _read_output(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                self._append_log(line)
        except Exception:
            pass
        finally:
            code = proc.poll()
            self._append_log(f"[service exited: code={code}]")

    def _check_installed(self) -> tuple[bool, str]:
        cwd_path = Path(self.spec.cwd)
        if not cwd_path.is_dir():
            return False, "未检测到本地引擎，请使用完整整合包或按文档配置路径"
        if not Path(self.spec.cmd[0]).is_file():
            return False, "未检测到可用 Python 运行时，请按 README 配置 .venv 或使用完整整合包"
        if self.spec.marker_files:
            has_marker = any((cwd_path / m).exists() for m in self.spec.marker_files)
            if not has_marker:
                return False, "未检测到本地引擎入口文件，请使用完整整合包或按文档配置路径"
        return True, ""

    def status(self) -> dict[str, Any]:
        with self.lock:
            port_open = is_port_open(self.spec.port)
            proc_alive = self.proc is not None and self.proc.poll() is None
            if port_open:
                state = "running"
            elif proc_alive:
                state = "starting"
            else:
                state = "stopped"
            installed, hint = self._check_installed()
            return {
                "id": self.spec.id,
                "name": self.spec.name,
                "port": self.spec.port,
                "url": f"http://127.0.0.1:{self.spec.port}",
                "status": state,
                "managed": proc_alive,
                "installed": installed,
                "install_hint": hint,
                "pid": self.proc.pid if proc_alive and self.proc else None,
                "logs": list(self.logs)[-60:],
            }

    def get_recent_errors(self, limit: int = 50) -> list[str]:
        with self.lock:
            if self.error_logs:
                return list(self.error_logs)[-limit:]
        if self.log_file.is_file():
            try:
                lines = self.log_file.read_text(encoding="utf-8", errors="replace").splitlines()
                errs = [
                    ln for ln in lines
                    if any(k in ln.lower() for k in ("error", "traceback", "exception", "failed", "fatal"))
                ]
                return errs[-limit:]
            except Exception:
                pass
        return []

    def start(self) -> dict[str, Any]:
        with self.lock:
            if is_port_open(self.spec.port):
                return {"ok": True, "message": f"{self.spec.name} 已在运行中"}
            if self.proc is not None and self.proc.poll() is None:
                return {"ok": True, "message": f"{self.spec.name} 正在启动中"}
            installed, hint = self._check_installed()
            if not installed:
                return {"ok": False, "message": f"{self.spec.name}: {hint}"}

            if self.spec.id in ("gptsovits", "gptsovits_webui"):
                (Path(self.spec.cwd) / "GPT_SoVITS" / "pretrained_models" / "fast_langdetect").mkdir(
                    parents=True, exist_ok=True
                )

            env = os.environ.copy()
            env.update(_build_service_env())
            env.update(self.spec.extra_env)

            self.logs.clear()
            self._append_log(f"[starting] {' '.join(self.spec.cmd)}")

            creationflags = 0
            if os.name == "nt":
                creationflags = subprocess.CREATE_NO_WINDOW

            self.proc = subprocess.Popen(
                self.spec.cmd,
                cwd=self.spec.cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
            _assign_to_kill_on_close_job(self.proc.pid)
            self.started_at = time.time()
            threading.Thread(target=self._read_output, args=(self.proc,), daemon=True).start()
            return {"ok": True, "message": f"已触发启动 {self.spec.name} (:{self.spec.port})"}

    def stop(self) -> dict[str, Any]:
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                pid = self.proc.pid
                try:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(pid), "/T", "/F"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                        )
                    else:
                        self.proc.terminate()
                        self.proc.wait(timeout=5)
                except Exception:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
                self.proc = None
                self._append_log("[stopped by console]")
                if is_port_open(self.spec.port):
                    _kill_listening_port(self.spec.port)
                if not is_port_open(self.spec.port):
                    return {"ok": True, "message": f"已停止 {self.spec.name}"}

            if is_port_open(self.spec.port):
                if _kill_listening_port(self.spec.port):
                    self._append_log("[stopped orphaned process by port]")
                    return {"ok": True, "message": f"已停止 {self.spec.name}"}
                return {
                    "ok": False,
                    "message": f"未能关闭 {self.spec.name} (:{self.spec.port})，请手动关闭对应进程",
                }
            return {"ok": True, "message": f"{self.spec.name} 未在运行"}


_MANAGED: dict[str, _ManagedService] = {
    sid: _ManagedService(spec) for sid, spec in SERVICE_SPECS.items()
}


def list_services() -> list[dict[str, Any]]:
    app_port = resolve_app_port()
    items = [
        {
            "id": "main",
            "name": "口播粗剪主服务",
            "port": app_port,
            "url": f"http://127.0.0.1:{app_port}",
            "status": "running",
            "managed": True,
            "installed": True,
            "install_hint": "",
            "pid": os.getpid(),
            "logs": [],
            "readonly": True,
        }
    ]
    for sid in ("indextts", "gptsovits"):
        items.append(_MANAGED[sid].status())
    return items


def get_tts_recent_errors(limit: int = 50) -> dict[str, list[str]]:
    return {sid: svc.get_recent_errors(limit=limit) for sid, svc in _MANAGED.items()}


def start_service(service_id: str) -> dict[str, Any]:
    svc = _MANAGED.get(service_id)
    if not svc:
        return {"ok": False, "message": f"未知服务: {service_id}"}
    return svc.start()


def stop_service(service_id: str) -> dict[str, Any]:
    svc = _MANAGED.get(service_id)
    if not svc:
        return {"ok": False, "message": f"未知服务: {service_id}"}
    return svc.stop()


def detect_gpu_vram_gb() -> float:
    """Detect max GPU VRAM in GiB (NVIDIA via nvidia-smi, Apple Silicon via half unified memory)."""
    try:
        if sys.platform == "darwin" and platform.machine().lower() == "arm64":
            res = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip().isdigit():
                return (int(res.stdout.strip()) / (1024 ** 3)) * 0.5
            return 0.0

        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 2.5,
            "check": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            **kwargs,
        )
        if res.returncode != 0:
            return 0.0
        vals: list[int] = []
        for line in res.stdout.splitlines():
            s = line.strip()
            if s.isdigit():
                vals.append(int(s))
        if vals:
            return max(vals) / 1024.0
    except Exception:
        pass
    return 0.0


def _is_local_service_url(base_url: str, port: int) -> bool:
    cleaned = (base_url or "").strip()
    if not cleaned:
        return True
    try:
        parsed = urlparse(cleaned if "://" in cleaned else f"http://{cleaned}")
        host = (parsed.hostname or "").lower()
        if host not in {"127.0.0.1", "localhost", "::1"}:
            return False
        url_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        return url_port == port
    except Exception:
        return False


def ensure_tts_service_ready(
    backend: str,
    base_url: str = "",
    timeout_s: float = 90.0,
) -> tuple[bool, str]:
    """Auto-start the requested local TTS engine on demand and wait until its port is open."""
    backend_map = {"indextts": "indextts", "gpt_sovits": "gptsovits"}
    sid = backend_map.get((backend or "").strip())
    if not sid:
        return True, ""

    svc = _MANAGED[sid]
    if not _is_local_service_url(base_url, svc.spec.port):
        return True, ""
    if is_port_open(svc.spec.port):
        return True, ""

    installed, hint = svc._check_installed()
    if not installed:
        return False, hint or f"未检测到本地 {svc.spec.name} 引擎"

    other_sid = "gptsovits" if sid == "indextts" else "indextts"
    if is_port_open(_MANAGED[other_sid].spec.port) and detect_gpu_vram_gb() < 14.0:
        stop_service(other_sid)

    res = start_service(sid)
    if not res.get("ok"):
        return False, str(res.get("message") or f"启动 {svc.spec.name} 失败")

    deadline = time.monotonic() + max(5.0, float(timeout_s))
    while time.monotonic() < deadline:
        if is_port_open(svc.spec.port):
            return True, f"已自动启动 {svc.spec.name}"
        if svc.proc is not None and svc.proc.poll() is not None and not is_port_open(svc.spec.port):
            return False, f"{svc.spec.name} 启动后意外退出，请检查服务日志"
        time.sleep(0.4)
    return False, f"等待 {svc.spec.name} 启动超时 (:{svc.spec.port})"


def auto_start_preferred_tts(
    preferred_backend: str = "indextts",
    auto_start_enabled: bool = True,
    min_vram_gb: float = 7.5,
) -> dict[str, Any]:
    """Auto-start at most one installed local TTS engine on app launch when VRAM is sufficient."""
    env_flag = os.getenv("AUTO_START_TTS", "").strip().lower()
    if env_flag in ("0", "false", "no"):
        return {"started": False, "reason": "disabled_by_env"}
    if not auto_start_enabled and env_flag not in ("1", "true", "yes"):
        return {"started": False, "reason": "disabled_by_user"}
    if preferred_backend == "openai_tts":
        return {"started": False, "reason": "external_backend"}

    vram_gb = detect_gpu_vram_gb()
    if vram_gb < min_vram_gb:
        print(f"[AutoStart] 检测到可用显存不足 8GB ({vram_gb:.1f}GB)，跳过自动启动本地 TTS（首次补录时将按需启动）")
        return {"started": False, "reason": "low_vram", "vram_gb": vram_gb}

    order = ("gptsovits", "indextts") if preferred_backend == "gpt_sovits" else ("indextts", "gptsovits")
    chosen = ""
    for sid in order:
        if _MANAGED[sid]._check_installed()[0]:
            chosen = sid
            break
    if not chosen:
        return {"started": False, "reason": "not_installed"}

    if is_port_open(_MANAGED[chosen].spec.port):
        return {"started": False, "service": chosen, "reason": "already_running"}

    res = start_service(chosen)
    if res.get("ok"):
        print(f"[AutoStart] 已随主程序自动后台启动 {_MANAGED[chosen].spec.name} (:{_MANAGED[chosen].spec.port})")
    return {"started": bool(res.get("ok")), "service": chosen, "vram_gb": vram_gb, "message": res.get("message", "")}


def get_gptsovits_dir() -> Path:
    return Path(_GPTSOVITS_DIR)


def get_gptsovits_webui_status() -> dict[str, Any]:
    return _MANAGED["gptsovits_webui"].status()


def start_gptsovits_webui() -> dict[str, Any]:
    svc = _MANAGED["gptsovits_webui"]
    installed, hint = svc._check_installed()
    if not installed:
        return {"ok": False, "message": hint or "未检测到 GPT-SoVITS 微调台（缺少 engines/GPT-SoVITS/webui.py）"}

    url = f"http://127.0.0.1:{_GPTSOVITS_WEBUI_PORT}"
    if is_port_open(_GPTSOVITS_WEBUI_PORT):
        return {"ok": True, "url": url, "status": "running", "message": "GPT-SoVITS 微调台已在运行"}

    # Auto-install missing training-only dependencies into the same TTS Python environment
    env = os.environ.copy()
    env.update(_build_service_env())
    probe = subprocess.run(
        [_TTS_PYTHON, "-c", "import gradio, pytorch_lightning"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        timeout=20,
    )
    if probe.returncode != 0:
        uv_exe = PROJECT_ROOT / "runtime" / "tools" / ("uv.exe" if os.name == "nt" else "uv")
        mirror_url = "https://pypi.tuna.tsinghua.edu.cn/simple"
        if uv_exe.is_file():
            install_cmd = [
                str(uv_exe), "pip", "install",
                "--python", _TTS_PYTHON,
                "-i", mirror_url,
                "gradio<5", "pytorch-lightning",
            ]
        else:
            install_cmd = [
                _TTS_PYTHON, "-m", "pip", "install",
                "-i", mirror_url,
                "gradio<5", "pytorch-lightning",
            ]
        svc._append_log("[auto-install] Installing missing training deps: gradio<5, pytorch-lightning")
        inst = subprocess.run(
            install_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=300,
        )
        if inst.returncode != 0:
            err = (inst.stderr or inst.stdout or "")[-600:]
            svc._append_log(f"[auto-install failed] {err}")
            return {"ok": False, "message": f"自动补装训练依赖失败，请检查网络或查看日志：\n{err}"}

    res = svc.start()
    if not res.get("ok"):
        return res

    # Wait briefly so the browser tab opens smoothly when ready
    ready = False
    for _ in range(16):
        if is_port_open(_GPTSOVITS_WEBUI_PORT):
            ready = True
            break
        if svc.proc is not None and svc.proc.poll() is not None:
            return {"ok": False, "message": "GPT-SoVITS 微调台启动后异常退出，请查看 logs/gptsovits_webui.log"}
        time.sleep(0.5)

    return {
        "ok": True,
        "url": url,
        "status": "running" if ready else "starting",
        "message": (
            f"GPT-SoVITS 微调台已就绪：{url}"
            if ready
            else f"GPT-SoVITS 微调台启动中，请稍候刷新页面：{url}"
        ),
    }


def stop_gptsovits_webui() -> dict[str, Any]:
    res = _MANAGED["gptsovits_webui"].stop()
    if not res.get("ok") or is_port_open(_GPTSOVITS_WEBUI_PORT):
        if os.name == "nt":
            esc_dir = str(Path(_GPTSOVITS_DIR)).replace("'", "''")
            ps_cmd = (
                f"$port = {_GPTSOVITS_WEBUI_PORT}; "
                "$pids = @(); "
                "$conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue; "
                "if ($conns) { $pids += $conns | Select-Object -ExpandProperty OwningProcess }; "
                f"$dir = [regex]::Escape('{esc_dir}'); "
                "$procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { "
                "  $_.CommandLine -and $_.CommandLine -match $dir -and $_.CommandLine -match '(webui\\.py|s1_train\\.py|s2_train\\.py|subfix_webui\\.py)' "
                "}; "
                "if ($procs) { $pids += $procs | Select-Object -ExpandProperty ProcessId }; "
                "$pids = $pids | Where-Object { $_ -and $_ -gt 0 } | Sort-Object -Unique; "
                "foreach ($p in $pids) { taskkill /PID $p /T /F 2>$null | Out-Null; Write-Output $p }"
            )
            try:
                subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10,
                )
            except Exception:
                pass
        else:
            try:
                subprocess.run(
                    ["pkill", "-f", f"{_GPTSOVITS_DIR}.*webui\\.py"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            except Exception:
                pass

        for _ in range(8):
            if not is_port_open(_GPTSOVITS_WEBUI_PORT):
                break
            time.sleep(0.25)

    if is_port_open(_GPTSOVITS_WEBUI_PORT):
        return {
            "ok": False,
            "message": f"未能关闭 GPT-SoVITS 微调台 (:{_GPTSOVITS_WEBUI_PORT})，请手动关闭对应进程或终端窗口",
        }
    return {"ok": True, "message": "已停止 GPT-SoVITS 微调台"}


def cleanup_all_services() -> None:
    """Stop all managed child engine processes cleanly when the main server shuts down."""
    for svc in _MANAGED.values():
        try:
            if svc.proc is not None and svc.proc.poll() is None:
                svc.stop()
        except Exception:
            pass


_cleanup_all = cleanup_all_services


def _install_signal_cleanup() -> None:
    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        prev = signal.getsignal(sig)
        if callable(prev):
            def _make_handler(prev_fn):
                def _handler(signum, frame):
                    cleanup_all_services()
                    prev_fn(signum, frame)
                return _handler
            try:
                signal.signal(sig, _make_handler(prev))
            except Exception:
                pass


_install_signal_cleanup()
atexit.register(cleanup_all_services)
