"""Local service manager for IndexTTS and GPT-SoVITS subprocesses."""

from __future__ import annotations

import atexit
import os
import socket
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.runtime_env import (
    LOGS_DIR,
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
        cwd=str(resolve_project_path(os.getenv("GPTSOVITS_DIR", ""), "engines/GPT-SoVITS")),
        cmd=[_TTS_PYTHON, "api_v2.py", "-a", "127.0.0.1", "-p", str(_GPTSOVITS_PORT)],
        marker_files=("api_v2.py",),
    ),
}


def is_port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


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
                return {"ok": True, "message": f"已停止 {self.spec.name}"}

            if is_port_open(self.spec.port):
                return {
                    "ok": False,
                    "message": f"{self.spec.name} 由外部窗口启动，请在对应终端窗口关闭",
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


def _cleanup_all() -> None:
    for svc in _MANAGED.values():
        try:
            if svc.proc is not None and svc.proc.poll() is None:
                svc.stop()
        except Exception:
            pass


atexit.register(_cleanup_all)
