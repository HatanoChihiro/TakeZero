"""Persistent user preferences & hotword presets stored inside ./userdata/."""

from __future__ import annotations

import json
from typing import Any

from core.runtime_env import USERDATA_DIR

PREFS_FILE = USERDATA_DIR / "preferences.json"


def load_userdata() -> dict[str, Any]:
    """Load persisted UI settings and hotword presets from ./userdata/preferences.json."""
    USERDATA_DIR.mkdir(parents=True, exist_ok=True)
    if not PREFS_FILE.is_file():
        return {"settings": {}, "hotword_presets": {}, "lang": None, "theme": None}
    try:
        data = json.loads(PREFS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"settings": {}, "hotword_presets": {}, "lang": None, "theme": None}
        return {
            "settings": data.get("settings") if isinstance(data.get("settings"), dict) else {},
            "hotword_presets": data.get("hotword_presets") if isinstance(data.get("hotword_presets"), dict) else {},
            "lang": data.get("lang") if isinstance(data.get("lang"), str) else None,
            "theme": data.get("theme") if isinstance(data.get("theme"), str) else None,
        }
    except Exception:
        return {"settings": {}, "hotword_presets": {}, "lang": None, "theme": None}


def save_userdata(payload: dict[str, Any]) -> dict[str, Any]:
    """Atomically save UI settings and hotword presets to ./userdata/preferences.json."""
    USERDATA_DIR.mkdir(parents=True, exist_ok=True)
    current = load_userdata()
    if isinstance(payload.get("settings"), dict):
        current["settings"] = payload["settings"]
    if isinstance(payload.get("hotword_presets"), dict):
        current["hotword_presets"] = payload["hotword_presets"]
    if isinstance(payload.get("lang"), str) and payload["lang"]:
        current["lang"] = payload["lang"]
    if isinstance(payload.get("theme"), str) and payload["theme"]:
        current["theme"] = payload["theme"]

    tmp_file = PREFS_FILE.with_suffix(".json.tmp")
    tmp_file.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_file.replace(PREFS_FILE)
    return current
