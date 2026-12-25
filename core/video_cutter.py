"""Step 4: High-speed FFmpeg fast-seek rough-cut, anti-pop audio fading, optional loudnorm, and SRT sync."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from core.runtime_env import TMP_DIR, resolve_ffmpeg_bin
from core.transcriber import check_ffmpeg, extract_audio, get_video_duration, has_audio_stream
from core.tts_client import get_wav_duration

_NVENC_AVAILABLE: Optional[bool] = None


def detect_nvenc() -> bool:
    """Check whether FFmpeg supports NVIDIA h264_nvenc hardware encoding."""
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE
    try:
        probe = subprocess.run(
            [
                resolve_ffmpeg_bin("ffmpeg"),
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=8,
        )
        _NVENC_AVAILABLE = probe.returncode == 0
    except Exception:
        _NVENC_AVAILABLE = False
    return _NVENC_AVAILABLE


_VIDEOTOOLBOX_AVAILABLE: Optional[bool] = None


def detect_videotoolbox() -> bool:
    """Return True if macOS h264_videotoolbox hardware encoder is available."""
    global _VIDEOTOOLBOX_AVAILABLE
    if _VIDEOTOOLBOX_AVAILABLE is not None:
        return _VIDEOTOOLBOX_AVAILABLE
    if os.name == "nt":
        _VIDEOTOOLBOX_AVAILABLE = False
        return False
    try:
        probe = subprocess.run(
            [
                resolve_ffmpeg_bin("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=128x128:d=0.1",
                "-c:v", "h264_videotoolbox", "-f", "null", "-",
            ],
            capture_output=True, text=True, timeout=8,
        )
        _VIDEOTOOLBOX_AVAILABLE = probe.returncode == 0
    except Exception:
        _VIDEOTOOLBOX_AVAILABLE = False
    return _VIDEOTOOLBOX_AVAILABLE


TRAILING_SUBTITLE_PUNCT = "。，、；：！？.,;:!?… \t"


def build_keep_intervals(
    segments: list[dict[str, Any]],
    keep_ids: set[int],
    min_pause: float = 0.25,
    padding: float = 0.10,
    video_duration: Optional[float] = None,
    max_inner_pause: float = 0.40,
    dub_map: Optional[dict[int, str]] = None,
    keep_demo_pauses: bool = False,
) -> list[dict[str, Any]]:
    """
    Build merged keep intervals with safety padding, trimming long silences both
    between and within kept segments (using word-level timestamps), and compute
    new timeline offsets.
    """
    kept = [seg for seg in segments if int(seg["id"]) in keep_ids]
    deleted = [seg for seg in segments if int(seg["id"]) not in keep_ids]
    if not kept:
        return []

    kept.sort(key=lambda s: float(s["start"]))
    deleted.sort(key=lambda s: float(s["start"]))

    def _has_deleted_between(t1: float, t2: float) -> bool:
        for d in deleted:
            ds, de = float(d["start"]), float(d["end"])
            if de > t1 + 0.01 and ds < t2 - 0.01:
                return True
        return False

    def _clamp_away_from_deleted(s: float, e: float, raw_s: float, raw_e: float) -> tuple[float, float]:
        for d in deleted:
            ds, de = float(d["start"]), float(d["end"])
            # Deleted segment immediately before this kept span: never pad backward into it
            if de <= raw_s + 0.02 and s < de:
                s = max(s, de)
            # Deleted segment immediately after this kept span: never pad forward into it
            if ds >= raw_e - 0.02 and e > ds:
                e = min(e, ds)
        return s, e

    # Expand kept segments into word-group sub-spans whenever an inner word gap exceeds max_inner_pause
    dub_lookup = dub_map or {}
    atomic_spans: list[dict[str, Any]] = []
    for seg in kept:
        sid = int(seg["id"])
        dub_wav = dub_lookup.get(sid)
        if dub_wav and Path(dub_wav).is_file():
            atomic_spans.append(
                {
                    "start": float(seg["start"]),
                    "end": float(seg["end"]),
                    "seg": seg,
                    "dub_wav": str(dub_wav),
                }
            )
            continue

        words = seg.get("words") or []
        if max_inner_pause > 0 and len(words) >= 2:
            def _norm_word(w: dict[str, Any]) -> tuple[float, float]:
                ws = float(w["start"])
                we = float(w["end"])
                # Only clamp extreme leading silence (>1.2s) on 1-2 char tokens to avoid swallowing words
                if (we - ws) > 1.2 and len(str(w.get("word", "")).strip()) <= 2:
                    ws = max(ws, we - 0.7)
                return ws, we

            sub_start, sub_end = _norm_word(words[0])
            first_span = True
            for w in words[1:]:
                w_start, w_end = _norm_word(w)
                if (w_start - sub_end) > max_inner_pause:
                    atomic_spans.append(
                        {
                            "start": sub_start,
                            "end": sub_end,
                            "seg": seg if first_span else None,
                        }
                    )
                    first_span = False
                    sub_start = w_start
                    sub_end = w_end
                else:
                    sub_end = max(sub_end, w_end)
            atomic_spans.append(
                {
                    "start": sub_start,
                    "end": sub_end,
                    "seg": seg if first_span else None,
                }
            )
        else:
            atomic_spans.append(
                {
                    "start": float(seg["start"]),
                    "end": float(seg["end"]),
                    "seg": seg,
                }
            )

    raw_intervals: list[dict[str, Any]] = []
    for span in atomic_spans:
        raw_s = float(span["start"])
        raw_e = float(span["end"])
        span_dub = span.get("dub_wav")
        if span_dub:
            s = max(0.0, raw_s)
            e = min(video_duration, raw_e) if video_duration is not None else raw_e
            if e <= s:
                e = s + 0.1
            raw_intervals.append(
                {
                    "orig_start": round(s, 4),
                    "orig_end": round(e, 4),
                    "segments": [span["seg"]] if span["seg"] is not None else [],
                    "dub_wav": span_dub,
                }
            )
            continue

        s = max(0.0, raw_s - padding)
        e = raw_e + padding
        if video_duration is not None:
            e = min(video_duration, e)
        s, e = _clamp_away_from_deleted(s, e, raw_s, raw_e)
        if e <= s:
            continue

        can_merge = (
            bool(raw_intervals)
            and not raw_intervals[-1].get("dub_wav")
            and (keep_demo_pauses or (s - raw_intervals[-1]["orig_end"]) < min_pause)
            and not _has_deleted_between(raw_intervals[-1]["orig_end"], raw_s)
        )
        if can_merge:
            raw_intervals[-1]["orig_end"] = max(raw_intervals[-1]["orig_end"], e)
            if span["seg"] is not None:
                raw_intervals[-1]["segments"].append(span["seg"])
        else:
            raw_intervals.append(
                {
                    "orig_start": round(s, 4),
                    "orig_end": round(e, 4),
                    "segments": [span["seg"]] if span["seg"] is not None else [],
                }
            )

    cursor = 0.0
    for iv in raw_intervals:
        if iv.get("dub_wav"):
            dur = max(0.1, get_wav_duration(iv["dub_wav"]))
        else:
            dur = iv["orig_end"] - iv["orig_start"]
        iv["new_start"] = round(cursor, 4)
        cursor += dur
        iv["new_end"] = round(cursor, 4)

    return raw_intervals


def _format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


_SINGLE_CHAR_FILLERS = {"嗯", "啊", "呃", "哦", "哎", "唉", "哇", "哈", "嘿", "喂", "嘛", "呀", "呢", "吧"}


def _is_ascii_word_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in ("_", "-", "'", "."))


def _snap_cut_away_from_word(text: str, pos: int) -> int:
    """Ensure `pos` never splits an English word/number in half and leaves >=2 chars on both sides."""
    n = len(text)
    if pos <= 1 or pos >= n - 1:
        return -1
    if not (_is_ascii_word_char(text[pos - 1]) and _is_ascii_word_char(text[pos])):
        return pos

    # Find left and right boundaries of this ASCII token
    left = pos
    while left > 0 and _is_ascii_word_char(text[left - 1]):
        left -= 1
    right = pos
    while right < n and _is_ascii_word_char(text[right]):
        right += 1

    candidates = [c for c in (left, right) if 2 <= c <= n - 2]
    if not candidates:
        return -1
    return min(candidates, key=lambda c: abs(c - pos))


def _is_mostly_ascii(text: str) -> bool:
    if not text:
        return False
    ascii_cnt = sum(1 for c in text if c.isascii() and (c.isalnum() or c.isspace()))
    return (ascii_cnt / len(text)) >= 0.7


def _split_long_subtitle_line(
    text: str,
    start: float,
    end: float,
    words: list[dict[str, Any]],
    max_chars: int = 16,
) -> list[tuple[float, float, str]]:
    """Split a long subtitle into crisp short lines without breaking English words or leaving 1-char orphans."""
    cleaned = text.strip().rstrip(TRAILING_SUBTITLE_PUNCT)
    effective_max = 42 if _is_mostly_ascii(cleaned) else max_chars
    if len(cleaned) <= effective_max:
        return [(start, end, cleaned)]

    # 1) Prefer splitting at internal comma/pause punctuation
    for sep in ("，", ",", "；", ";", "、", "："):
        if sep in cleaned:
            raw_parts = [p.strip().rstrip(TRAILING_SUBTITLE_PUNCT) for p in cleaned.split(sep) if p.strip()]
            # Merge any 1-char fragment into its neighbor
            parts: list[str] = []
            for p in raw_parts:
                if len(p) == 1 and p not in _SINGLE_CHAR_FILLERS and parts:
                    parts[-1] = parts[-1] + p
                elif parts and len(parts[-1]) == 1 and parts[-1] not in _SINGLE_CHAR_FILLERS:
                    parts[-1] = parts[-1] + p
                else:
                    parts.append(p)
            if len(parts) >= 2:
                total_len = sum(len(p) for p in parts) or 1
                dur = max(0.1, end - start)
                out: list[tuple[float, float, str]] = []
                cur_t = start
                for p in parts:
                    p_dur = dur * (len(p) / total_len)
                    out.append((cur_t, cur_t + p_dur, p))
                    cur_t += p_dur
                return out

    # 2) Otherwise split `cleaned` (always preserving proofread text) near the largest micro-pause or midpoint
    split_ratio = 0.5
    if len(words) >= 4:
        lo = max(1, len(words) // 3)
        hi = min(len(words) - 1, (len(words) * 2) // 3)
        best_i = lo
        best_gap = -1.0
        for i in range(lo, hi + 1):
            gap = float(words[i]["start"]) - float(words[i - 1]["end"])
            if gap > best_gap:
                best_gap = gap
                best_i = i
        split_ratio = best_i / len(words)

    raw_cut = max(2, min(len(cleaned) - 2, int(round(len(cleaned) * split_ratio))))
    cut_pos = _snap_cut_away_from_word(cleaned, raw_cut)
    if cut_pos != -1:
        left_txt = cleaned[:cut_pos].strip().rstrip(TRAILING_SUBTITLE_PUNCT)
        right_txt = cleaned[cut_pos:].strip().rstrip(TRAILING_SUBTITLE_PUNCT)
        if len(left_txt) >= 2 and len(right_txt) >= 2:
            mid_t = start + (end - start) * (len(left_txt) / max(1, len(left_txt) + len(right_txt)))
            return [(start, mid_t, left_txt), (mid_t, end, right_txt)]

    return [(start, end, cleaned)]


def generate_srt(
    intervals: list[dict[str, Any]],
    output_srt_path: str | Path,
    max_line_chars: int = 16,
) -> Path:
    """Recalculate timestamps on the cut timeline and write a standard UTF-8 .srt file with short lines."""
    output_srt_path = Path(output_srt_path)
    output_srt_path.parent.mkdir(parents=True, exist_ok=True)

    raw_entries: list[list[Any]] = []
    for iv in intervals:
        orig_start = iv["orig_start"]
        orig_dur = max(0.001, iv["orig_end"] - orig_start)
        new_start = iv["new_start"]
        new_end = iv["new_end"]
        new_dur = max(0.001, new_end - new_start)
        scale = new_dur / orig_dur

        for seg in iv["segments"]:
            seg_new_start = max(new_start, new_start + (float(seg["start"]) - orig_start) * scale)
            seg_new_end = min(new_end, new_start + (float(seg["end"]) - orig_start) * scale)
            if seg_new_end <= seg_new_start:
                seg_new_end = min(new_end, seg_new_start + 0.1)

            text = str(seg["text"]).strip()
            if not text:
                continue

            sub_lines = _split_long_subtitle_line(
                text=text,
                start=seg_new_start,
                end=seg_new_end,
                words=seg.get("words") or [],
                max_chars=max_line_chars,
            )
            seg_ended_punct = bool(text) and (text[-1] in "。！？，；,.!?;")
            for sub_i, (s_t, e_t, sub_txt) in enumerate(sub_lines):
                if sub_txt:
                    is_last_sub = sub_i == len(sub_lines) - 1
                    raw_entries.append([s_t, e_t, sub_txt, seg_ended_punct if is_last_sub else True])

    # Merge orphan single-character non-filler Chinese subtitles into their neighbor
    # Respect sentence-ending punctuation first, then nearest time gap
    merged: list[list[Any]] = []
    i = 0
    while i < len(raw_entries):
        s_t, e_t, txt, end_punct = raw_entries[i]
        is_orphan = len(txt) == 1 and txt not in _SINGLE_CHAR_FILLERS and not _is_ascii_word_char(txt)
        if is_orphan:
            prev_ended_punct = bool(merged and merged[-1][3])
            prev_gap = (s_t - merged[-1][1]) if merged else 999.0
            next_gap = (raw_entries[i + 1][0] - e_t) if (i + 1 < len(raw_entries)) else 999.0
            can_merge_prev = bool(merged) and (not prev_ended_punct) and prev_gap <= 0.6
            can_merge_next = (i + 1 < len(raw_entries)) and next_gap <= 0.6

            if can_merge_next and (not can_merge_prev or next_gap < prev_gap):
                raw_entries[i + 1][0] = min(s_t, raw_entries[i + 1][0])
                raw_entries[i + 1][2] = txt + raw_entries[i + 1][2]
                i += 1
                continue
            if can_merge_prev:
                merged[-1][1] = max(merged[-1][1], e_t)
                merged[-1][2] = merged[-1][2] + txt
                merged[-1][3] = end_punct
                i += 1
                continue
        merged.append([s_t, e_t, txt, end_punct])
        i += 1

    lines: list[str] = []
    for idx, (s_t, e_t, sub_txt, _) in enumerate(merged, start=1):
        lines.append(str(idx))
        lines.append(f"{_format_srt_time(s_t)} --> {_format_srt_time(e_t)}")
        lines.append(sub_txt)
        lines.append("")

    output_srt_path.write_text("\n".join(lines), encoding="utf-8")
    return output_srt_path


def _format_edl_tc(seconds: float, fps: float = 30.0) -> str:
    total_frames = max(0, int(round(seconds * fps)))
    fps_int = max(1, int(round(fps)))
    frames = total_frames % fps_int
    total_secs = total_frames // fps_int
    hours, rem = divmod(total_secs, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}:{frames:02d}"


def generate_edl(
    intervals: list[dict[str, Any]],
    source_name: str,
    output_edl_path: str | Path,
    fps: float = 30.0,
) -> Path:
    """Export a standard CMX 3600 .edl timeline for Premiere Pro / DaVinci / CapCut."""
    output_edl_path = Path(output_edl_path)
    output_edl_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"TITLE: {Path(source_name).stem}",
        "FCM: NON-DROP FRAME",
        "",
    ]
    for idx, iv in enumerate(intervals, start=1):
        src_in = _format_edl_tc(iv["orig_start"], fps)
        src_out = _format_edl_tc(iv["orig_end"], fps)
        rec_in = _format_edl_tc(iv["new_start"], fps)
        rec_out = _format_edl_tc(iv["new_end"], fps)
        lines.append(f"{idx:03d}  AX       AA/V  C        {src_in} {src_out} {rec_in} {rec_out}")
        lines.append(f"* FROM CLIP NAME: {source_name}")
        lines.append("")

    output_edl_path.write_text("\n".join(lines), encoding="utf-8")
    return output_edl_path


DENOISE_FILTERS: dict[str, str] = {
    "off": "",
    "light": "afftdn=nr=10:nf=-40:tn=1",
    "medium": "afftdn=nr=16:nf=-32:tn=1",
}

CLEAN_VOICE_FILTERS: list[str] = [
    "highpass=f=80",
    "adeclick",
    "deesser=i=0.25:m=0.4:f=0.5:s=o",
]


def _measure_loudnorm_stats(
    input_args: list[str],
    pre_filters: Optional[list[str]] = None,
    target_i: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> Optional[dict[str, float]]:
    """Run FFmpeg loudnorm pass-1 scan to measure global EBU R128 stats without dynamic pumping."""
    af_parts = list(pre_filters or [])
    af_parts.append(f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json")
    cmd = [
        resolve_ffmpeg_bin("ffmpeg"),
        "-hide_banner",
        "-nostats",
        *input_args,
        "-vn",
        "-af",
        ",".join(af_parts),
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return None
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, flags=re.DOTALL)
    if not matches:
        return None
    try:
        raw = json.loads(matches[-1])
        stats = {
            "input_i": float(raw["input_i"]),
            "input_tp": float(raw["input_tp"]),
            "input_lra": float(raw["input_lra"]),
            "input_thresh": float(raw["input_thresh"]),
            "target_offset": float(raw["target_offset"]),
        }
        if any(not math.isfinite(v) for v in stats.values()):
            return None
        if stats["input_i"] <= -65.0:
            return None
        return stats
    except Exception:
        return None


def _build_linear_loudnorm_filter(
    input_args: list[str],
    pre_filters: Optional[list[str]] = None,
    target_i: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> Optional[str]:
    """Build two-pass linear loudnorm filter so pauses/breaths never pump background noise."""
    stats = _measure_loudnorm_stats(
        input_args=input_args,
        pre_filters=pre_filters,
        target_i=target_i,
        target_tp=target_tp,
        target_lra=target_lra,
    )
    if not stats:
        return None
    return (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"
        f":measured_I={stats['input_i']:.2f}"
        f":measured_TP={stats['input_tp']:.2f}"
        f":measured_LRA={stats['input_lra']:.2f}"
        f":measured_thresh={stats['input_thresh']:.2f}"
        f":offset={stats['target_offset']:.2f}"
        f":linear=true:print_format=summary"
    )


def _compute_dub_gain_db(source_lufs: Optional[float], dub_wav: str) -> Optional[float]:
    """Compute bounded gain (dB) to align a dub clip's loudness to the original video voice."""
    if source_lufs is None or not Path(dub_wav).is_file():
        return None
    dub_stats = _measure_loudnorm_stats(["-i", str(dub_wav)], pre_filters=[])
    if not dub_stats:
        return None
    delta = source_lufs - dub_stats["input_i"]
    if abs(delta) < 0.4:
        return None
    return max(-18.0, min(18.0, delta))


def _build_atempo_filters(tempo: float) -> list[str]:
    """Chain FFmpeg atempo filters within [0.5, 2.0] for any positive tempo ratio."""
    rem = max(0.05, float(tempo))
    filters: list[str] = []
    while rem > 2.0:
        filters.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        filters.append("atempo=0.5")
        rem /= 0.5
    if abs(rem - 1.0) >= 1e-4:
        filters.append(f"atempo={rem:.6f}")
    return filters


def _cut_single_segment(
    video_path: Path,
    seg_out: Path,
    start: float,
    end: float,
    include_audio: bool,
    audio_fade_ms: int,
    use_nvenc: bool,
    normalize_audio: bool = True,
    clean_voice: bool = True,
    denoise_level: str = "light",
    dub_wav: Optional[str] = None,
    cpu_threads: int = 0,
    export_speed: float = 1.0,
    dub_gain_db: Optional[float] = None,
) -> None:
    """Two-step fast + accurate seek; supports AI dubbing with automatic video speed-sync and global export speed."""
    orig_dur = max(0.05, end - start)
    speed = max(0.5, min(3.0, float(export_speed)))
    fast_seek = max(0.0, start - 2.0)
    accurate_seek = max(0.0, start - fast_seek)

    has_dub = bool(dub_wav and Path(dub_wav).is_file())
    if has_dub:
        dub_dur = max(0.1, get_wav_duration(dub_wav))
        out_dur = max(0.05, dub_dur / speed)
    else:
        out_dur = max(0.05, orig_dur / speed)

    cmd = [
        resolve_ffmpeg_bin("ffmpeg"),
        "-y",
        "-v",
        "error",
        "-ss",
        f"{fast_seek:.4f}",
        "-i",
        str(video_path),
    ]
    if has_dub:
        cmd.extend(["-i", str(dub_wav)])
        # Convert VFR screen recordings to CFR 30fps BEFORE trim so static-screen clips never have 0 frames!
        raw_ratio = out_dur / orig_dur
        pts_factor = max(0.25, min(4.0, raw_ratio))
        vf_parts = [
            "fps=30",
            f"trim=start={accurate_seek:.4f}:duration={orig_dur:.4f}",
            "setpts=PTS-STARTPTS",
            f"setpts={pts_factor:.5f}*PTS",
        ]
        scaled_v_dur = orig_dur * pts_factor
        if out_dur > scaled_v_dur + 0.02:
            extra_pad = out_dur - scaled_v_dur
            vf_parts.append(f"tpad=stop_mode=clone:stop_duration={extra_pad:.4f}")
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-vf", ",".join(vf_parts), "-r", "30"])
    else:
        # Trim BOTH video and audio inside filters BEFORE afade (never use output -ss after -i!)
        vf_parts = [
            "fps=30",
            f"trim=start={accurate_seek:.4f}:duration={orig_dur:.4f}",
            "setpts=PTS-STARTPTS",
        ]
        if abs(speed - 1.0) >= 1e-3:
            vf_parts.append(f"setpts={1.0 / speed:.6f}*PTS")
        cmd.extend(["-vf", ",".join(vf_parts), "-r", "30"])

    if use_nvenc:
        cmd.extend(
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p1",
                "-cq",
                "20",
                "-pix_fmt",
                "yuv420p",
            ]
        )
    elif detect_videotoolbox():
        cmd.extend(
            [
                "-c:v",
                "h264_videotoolbox",
                "-q:v",
                "65",
                "-pix_fmt",
                "yuv420p",
            ]
        )
    else:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
            ]
        )
        if cpu_threads > 0:
            cmd.extend(["-threads", str(cpu_threads)])

    if has_dub:
        af_chain: list[str] = ["asetpts=PTS-STARTPTS"]
        if dub_gain_db is not None:
            af_chain.append(f"volume={dub_gain_db:+.2f}dB")
            af_chain.append("alimiter=limit=0.95:level=disabled")
        af_chain.extend(_build_atempo_filters(speed))
        fade_s = min(max(0.0, audio_fade_ms / 1000.0), out_dur / 3.0)
        if fade_s >= 0.002:
            fade_out_st = max(0.0, out_dur - fade_s)
            af_chain.append(f"afade=t=in:st=0:d={fade_s:.4f}")
            af_chain.append(f"afade=t=out:st={fade_out_st:.4f}:d={fade_s:.4f}")
        af_chain.append(f"apad=whole_dur={out_dur:.4f}")
        cmd.extend(["-af", ",".join(af_chain), "-c:a", "aac", "-b:a", "320k", "-ac", "2", "-ar", "48000"])
        cmd.extend(["-t", f"{out_dur:.4f}", "-f", "mpegts", str(seg_out)])
    elif include_audio:
        # 切片阶段仅做裁剪、倍速、防爆音淡入淡出和统一双声道；人声清理/降噪/线性响度移至整轨统一处理
        af_chain = [
            f"atrim=start={accurate_seek:.4f}:duration={orig_dur:.4f}",
            "asetpts=PTS-STARTPTS",
        ]
        af_chain.extend(_build_atempo_filters(speed))
        fade_s = min(max(0.0, audio_fade_ms / 1000.0), out_dur / 3.0)
        if fade_s >= 0.002:
            fade_out_st = max(0.0, out_dur - fade_s)
            af_chain.append(f"afade=t=in:st=0:d={fade_s:.4f}")
            af_chain.append(f"afade=t=out:st={fade_out_st:.4f}:d={fade_s:.4f}")
        af_chain.append(f"apad=whole_dur={out_dur:.4f}")
        cmd.extend(["-af", ",".join(af_chain)])
        cmd.extend(["-c:a", "aac", "-b:a", "320k", "-ac", "2", "-ar", "48000"])
        cmd.extend(["-t", f"{out_dur:.4f}", "-f", "mpegts", str(seg_out)])
    else:
        cmd.append("-an")
        cmd.extend(["-t", f"{out_dur:.4f}", "-f", "mpegts", str(seg_out)])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg 切片失败 ({start:.2f}s-{end:.2f}s):\n{proc.stderr[-800:]}")


def _analyze_audio_rms_10ms(wav_path: Path) -> tuple[np.ndarray, float]:
    """Compute 10ms RMS energy curve and adaptive silence threshold from 16kHz mono WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    hop = max(1, int(sr * 0.01))  # 10ms frame
    n_frames = len(samples) // hop
    if n_frames == 0:
        return np.zeros(1, dtype=np.float32), 0.01
    frames = samples[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    noise_floor = float(np.percentile(rms, 15))
    peak = float(np.percentile(rms, 95))
    # Adaptive threshold between noise floor and speech level
    threshold = max(noise_floor * 2.8, min(peak * 0.12, 0.025))
    return rms, threshold


def _snap_to_silence_midpoint(
    t: float,
    rms: np.ndarray,
    threshold: float,
    search_radius: float = 0.15,
) -> float:
    """Snap a cut timestamp to the quietest / silence midpoint within ±search_radius seconds."""
    n = len(rms)
    if n <= 1:
        return t
    idx = int(round(t * 100.0))
    lo = max(0, idx - int(round(search_radius * 100.0)))
    hi = min(n - 1, idx + int(round(search_radius * 100.0)))
    window = rms[lo : hi + 1]
    silent_rel = np.where(window <= threshold)[0]
    if len(silent_rel) > 0:
        # Pick the midpoint of the longest contiguous silent run near the cut point
        best_start = best_end = int(silent_rel[0])
        cur_start = cur_end = int(silent_rel[0])
        for pos in silent_rel[1:]:
            p = int(pos)
            if p == cur_end + 1:
                cur_end = p
            else:
                if (cur_end - cur_start) > (best_end - best_start):
                    best_start, best_end = cur_start, cur_end
                cur_start = cur_end = p
        if (cur_end - cur_start) > (best_end - best_start):
            best_start, best_end = cur_start, cur_end
        mid = lo + (best_start + best_end) / 2.0
        return round(mid / 100.0, 4)
    # Fallback: quietest 10ms frame in window
    best_rel = int(np.argmin(window))
    return round((lo + best_rel) / 100.0, 4)


def refine_intervals_with_waveform(
    intervals: list[dict[str, Any]],
    wav_path: Path,
    max_silence: float = 0.35,
    keep_silence: float = 0.20,
    video_duration: Optional[float] = None,
) -> list[dict[str, Any]]:
    """
    Use 10ms RMS waveform analysis to:
    1) Compress any internal silence run > max_silence down to keep_silence;
    2) Snap cut boundaries to nearby silence midpoints to prevent word swallowing.
    """
    if not intervals or not wav_path.is_file():
        return intervals

    rms, threshold = _analyze_audio_rms_10ms(wav_path)
    n_frames = len(rms)
    min_sil_frames = max(1, int(round(max_silence * 100.0)))
    keep_half = keep_silence / 2.0

    refined: list[dict[str, Any]] = []
    for iv in intervals:
        if iv.get("dub_wav"):
            refined.append(iv)
            continue
        # Only snap inward/very slightly (±0.04s) so we never pull deleted speech back in
        s = _snap_to_silence_midpoint(iv["orig_start"], rms, threshold, search_radius=0.04)
        e = _snap_to_silence_midpoint(iv["orig_end"], rms, threshold, search_radius=0.04)
        if video_duration is not None:
            e = min(video_duration, e)
        if e - s < 0.05:
            continue

        # Find long internal silence runs inside [s, e]
        f_s = max(0, min(n_frames - 1, int(round(s * 100.0))))
        f_e = max(f_s, min(n_frames, int(round(e * 100.0))))
        is_sil = rms[f_s:f_e] <= threshold

        splits: list[tuple[float, float]] = []
        run_start: Optional[int] = None
        for i, val in enumerate(is_sil):
            if val and run_start is None:
                run_start = i
            elif not val and run_start is not None:
                if (i - run_start) >= min_sil_frames:
                    sil_s = (f_s + run_start) / 100.0
                    sil_e = (f_s + i) / 100.0
                    splits.append((sil_s + keep_half, sil_e - keep_half))
                run_start = None

        if not splits:
            refined.append(
                {
                    "orig_start": round(s, 4),
                    "orig_end": round(e, 4),
                    "segments": iv["segments"],
                }
            )
        else:
            cur_s = s
            first_piece = True
            for cut_s, cut_e in splits:
                if cut_s > cur_s + 0.05:
                    refined.append(
                        {
                            "orig_start": round(cur_s, 4),
                            "orig_end": round(cut_s, 4),
                            "segments": iv["segments"] if first_piece else [],
                        }
                    )
                    first_piece = False
                cur_s = max(cur_s, cut_e)
            if e > cur_s + 0.05:
                refined.append(
                    {
                        "orig_start": round(cur_s, 4),
                        "orig_end": round(e, 4),
                        "segments": iv["segments"] if first_piece else [],
                    }
                )

    cursor = 0.0
    for iv in refined:
        if iv.get("dub_wav"):
            dur = max(0.1, get_wav_duration(iv["dub_wav"]))
        else:
            dur = iv["orig_end"] - iv["orig_start"]
        iv["new_start"] = round(cursor, 4)
        cursor += dur
        iv["new_end"] = round(cursor, 4)
    return refined


def _apply_mute_region(arr: np.ndarray, s_idx: int, e_idx: int, fade_samples: int) -> None:
    """Smoothly fade out, zero, and fade back in a region of stereo int16 PCM."""
    n = len(arr)
    s_idx = max(0, min(n, s_idx))
    e_idx = max(0, min(n, e_idx))
    if e_idx <= s_idx:
        return
    f = min(max(0, fade_samples), (e_idx - s_idx) // 3)
    if f > 0:
        fade_out = np.linspace(1.0, 0.0, f, dtype=np.float32)[:, None]
        fade_in = np.linspace(0.0, 1.0, f, dtype=np.float32)[:, None]
        arr[s_idx : s_idx + f] = np.clip(
            arr[s_idx : s_idx + f].astype(np.float32) * fade_out, -32768, 32767
        ).astype(np.int16)
        arr[e_idx - f : e_idx] = np.clip(
            arr[e_idx - f : e_idx].astype(np.float32) * fade_in, -32768, 32767
        ).astype(np.int16)
    arr[s_idx + f : e_idx - f] = 0


def _subtract_intervals(
    start: float,
    end: float,
    kept_spans: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Subtract kept intervals from [start, end] so kept speech is never muted."""
    cur = [(start, end)]
    for ks, ke in kept_spans:
        nxt: list[tuple[float, float]] = []
        for s, e in cur:
            if ke <= s or ks >= e:
                nxt.append((s, e))
            else:
                if ks > s:
                    nxt.append((s, ks))
                if ke < e:
                    nxt.append((ke, e))
        cur = nxt
        if not cur:
            break
    return cur


def _export_mute_only(
    video_path: Path,
    segments: list[dict[str, Any]],
    keep_ids: set[int],
    output_video_path: Path,
    output_srt_path: Path,
    duration: float,
    include_audio: bool,
    audio_fade_ms: int,
    normalize_audio: bool,
    clean_voice: bool,
    denoise_level: str,
    dub_map: Optional[dict[int, str]],
    export_srt: bool,
    export_edl: bool,
    low_resource: bool,
    export_speed: float,
    progress_cb: Optional[Callable[[float, str], None]],
) -> tuple[Path, Optional[Path], Optional[Path], float]:
    """Keep full source video timeline; mute deleted segments and fit AI dubs into original windows."""
    speed = max(0.5, min(3.0, float(export_speed)))
    sr = 48000
    ch = 2
    total_samples = max(1, int(round(duration * sr)))

    kept = sorted(
        [s for s in segments if int(s["id"]) in keep_ids],
        key=lambda s: float(s["start"]),
    )
    deleted = sorted(
        [s for s in segments if int(s["id"]) not in keep_ids],
        key=lambda s: float(s["start"]),
    )
    if not kept:
        raise ValueError("没有保留任何片段，无法导出视频。")

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="tz_mute_", dir=str(TMP_DIR)))
    ffmpeg_bin = resolve_ffmpeg_bin("ffmpeg")
    try:
        if progress_cb:
            speed_tip = f" × {speed:g}x" if abs(speed - 1.0) >= 1e-3 else ""
            progress_cb(0.10, f"静音模式导出：正在提取并处理音轨{speed_tip}...")

        base_lufs: Optional[float] = None
        if include_audio:
            base_wav = tmp_dir / "base_48k.wav"
            dec_cmd = [ffmpeg_bin, "-y", "-v", "error", "-i", str(video_path), "-vn"]
            af_base: list[str] = []
            if clean_voice:
                af_base.extend(CLEAN_VOICE_FILTERS)
            denoise_f = DENOISE_FILTERS.get(denoise_level, "")
            if denoise_f:
                af_base.append(denoise_f)
            if af_base:
                dec_cmd.extend(["-af", ",".join(af_base)])
            dec_cmd.extend(["-ac", str(ch), "-ar", str(sr), "-c:a", "pcm_s16le", str(base_wav)])
            proc = subprocess.run(dec_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg 音频提取失败:\n{proc.stderr[-800:]}")
            if dub_map:
                base_stats = _measure_loudnorm_stats(["-i", str(base_wav)], pre_filters=[])
                if base_stats:
                    base_lufs = base_stats["input_i"]
            with wave.open(str(base_wav), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            decoded = np.frombuffer(raw, dtype=np.int16).reshape(-1, ch)
            buf = np.zeros((total_samples, ch), dtype=np.int16)
            copy_n = min(total_samples, len(decoded))
            buf[:copy_n] = decoded[:copy_n]
        else:
            buf = np.zeros((total_samples, ch), dtype=np.int16)

        fade_samples = int(sr * max(0.005, min(0.05, audio_fade_ms / 1000.0)))
        kept_spans = [(max(0.0, float(s["start"])), min(duration, float(s["end"]))) for s in kept]
        for d in deleted:
            ds = max(0.0, float(d["start"]))
            de = min(duration, float(d["end"]))
            if de <= ds:
                continue
            for sub_s, sub_e in _subtract_intervals(ds, de, kept_spans):
                if sub_e - sub_s > 0.01:
                    _apply_mute_region(buf, int(round(sub_s * sr)), int(round(sub_e * sr)), fade_samples)

        dub_lookup = dub_map or {}
        dub_edge_fade = int(sr * 0.005)
        dub_count = 0
        for seg in kept:
            sid = int(seg["id"])
            dub_wav = dub_lookup.get(sid)
            if not (dub_wav and Path(dub_wav).is_file()):
                continue
            ss = max(0.0, float(seg["start"]))
            se = min(duration, float(seg["end"]))
            win_dur = se - ss
            if win_dur < 0.05:
                continue
            dub_dur = max(0.05, get_wav_duration(dub_wav))
            fit_wav = tmp_dir / f"dub_{sid}.wav"
            af_parts: list[str] = []
            gain_db = _compute_dub_gain_db(base_lufs, dub_wav)
            if gain_db is not None:
                af_parts.append(f"volume={gain_db:+.2f}dB")
                af_parts.append("alimiter=limit=0.95:level=disabled")
            if dub_dur > win_dur + 0.01:
                af_parts.extend(_build_atempo_filters(dub_dur / win_dur))
            af_parts.append(f"atrim=duration={win_dur:.4f}")
            af_parts.append("asetpts=PTS-STARTPTS")
            fit_cmd = [
                ffmpeg_bin, "-y", "-v", "error", "-i", str(dub_wav),
                "-af", ",".join(af_parts),
                "-ac", str(ch), "-ar", str(sr), "-c:a", "pcm_s16le",
                str(fit_wav),
            ]
            fproc = subprocess.run(fit_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if fproc.returncode != 0:
                raise RuntimeError(f"FFmpeg 补录音频适配失败 (#{sid}):\n{fproc.stderr[-800:]}")
            with wave.open(str(fit_wav), "rb") as wf:
                dub_raw = wf.readframes(wf.getnframes())
            dub_arr = np.frombuffer(dub_raw, dtype=np.int16).reshape(-1, ch).copy()

            ss_idx = max(0, min(total_samples, int(round(ss * sr))))
            se_idx = max(ss_idx, min(total_samples, int(round(se * sr))))
            max_len = se_idx - ss_idx
            if len(dub_arr) > max_len:
                dub_arr = dub_arr[:max_len]
            _apply_mute_region(buf, ss_idx, se_idx, fade_samples)
            ef = min(dub_edge_fade, len(dub_arr) // 3)
            if ef > 0:
                fin = np.linspace(0.0, 1.0, ef, dtype=np.float32)[:, None]
                fout = np.linspace(1.0, 0.0, ef, dtype=np.float32)[:, None]
                dub_arr[:ef] = np.clip(dub_arr[:ef].astype(np.float32) * fin, -32768, 32767).astype(np.int16)
                dub_arr[-ef:] = np.clip(dub_arr[-ef:].astype(np.float32) * fout, -32768, 32767).astype(np.int16)
            buf[ss_idx : ss_idx + len(dub_arr)] = dub_arr
            dub_count += 1

        mute_wav_path = tmp_dir / "mute_audio.wav"
        with wave.open(str(mute_wav_path), "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(buf.tobytes())

        use_speed = abs(speed - 1.0) >= 1e-3
        use_nvenc = detect_nvenc()
        use_vt = (not use_nvenc) and detect_videotoolbox()
        if progress_cb:
            mode_desc = "视频无损直出 (-c:v copy)" if not use_speed else f"视频 {speed:g}x 倍速重编码"
            dub_desc = f"，已适配 {dub_count} 句补录" if dub_count else ""
            progress_cb(0.55, f"正在封装静音成片（{mode_desc}{dub_desc}）...")

        mux_cmd = [
            ffmpeg_bin, "-y", "-v", "error",
            "-i", str(video_path),
            "-i", str(mute_wav_path),
            "-map", "0:v:0",
            "-map", "1:a:0",
        ]
        if not use_speed:
            mux_cmd.extend(["-c:v", "copy"])
        else:
            mux_cmd.extend(["-vf", f"setpts={1.0 / speed:.6f}*PTS"])
            if use_nvenc:
                mux_cmd.extend(["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "20", "-pix_fmt", "yuv420p"])
            elif use_vt:
                mux_cmd.extend(["-c:v", "h264_videotoolbox", "-q:v", "65", "-pix_fmt", "yuv420p"])
            else:
                mux_cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"])
                if low_resource:
                    mux_cmd.extend(["-threads", str(max(2, (os.cpu_count() or 4) // 2))])

        af_out = _build_atempo_filters(speed)
        if normalize_audio:
            lin_ln = _build_linear_loudnorm_filter(["-i", str(mute_wav_path)], pre_filters=af_out)
            if lin_ln:
                af_out.append(lin_ln)
        if af_out:
            mux_cmd.extend(["-af", ",".join(af_out)])
        mux_cmd.extend(["-c:a", "aac", "-b:a", "320k", "-ac", "2", "-ar", "48000", "-shortest", "-movflags", "+faststart", str(output_video_path)])

        mproc = subprocess.run(mux_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if mproc.returncode != 0:
            raise RuntimeError(f"FFmpeg 静音成片封装失败:\n{mproc.stderr[-1000:]}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    final_dur = get_video_duration(output_video_path) or (duration / speed)
    scale = (final_dur / duration) if duration > 0 else (1.0 / speed)
    final_srt_path: Optional[Path] = None
    final_edl_path: Optional[Path] = None
    if export_srt or export_edl:
        if progress_cb:
            progress_cb(0.95, "正在生成同步字幕 / 工程文件...")
        if export_srt:
            srt_intervals = [
                {
                    "orig_start": 0.0,
                    "orig_end": duration,
                    "new_start": 0.0,
                    "new_end": final_dur,
                    "segments": kept,
                }
            ]
            final_srt_path = generate_srt(srt_intervals, output_srt_path)
        if export_edl:
            edl_intervals = [
                {
                    "orig_start": float(seg["start"]),
                    "orig_end": float(seg["end"]),
                    "new_start": float(seg["start"]) * scale,
                    "new_end": float(seg["end"]) * scale,
                    "segments": [seg],
                }
                for seg in kept
            ]
            final_edl_path = generate_edl(edl_intervals, video_path.name, output_srt_path.with_suffix(".edl"))

    if progress_cb:
        progress_cb(1.0, f"导出完成！成片时长 {final_dur:.1f}s")

    return output_video_path, final_srt_path, final_edl_path, final_dur


def cut_and_export(
    video_path: str | Path,
    segments: list[dict[str, Any]],
    keep_ids: set[int],
    output_video_path: str | Path,
    output_srt_path: str | Path,
    min_pause: float = 0.25,
    padding: float = 0.05,
    audio_fade_ms: int = 15,
    normalize_audio: bool = True,
    clean_voice: bool = True,
    denoise_level: str = "light",
    max_inner_pause: float = 0.35,
    dub_map: Optional[dict[int, str]] = None,
    keep_demo_pauses: bool = False,
    export_srt: bool = True,
    export_edl: bool = False,
    low_resource: bool = False,
    mute_deleted_only: bool = False,
    export_speed: float = 1.0,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> tuple[Path, Optional[Path], Optional[Path], float]:
    """
    Execute fast-seek per-segment cutting + concat demuxer merge + synced SRT export.
    When mute_deleted_only=True, keeps the original video timeline and mutes deleted segments.
    """
    ok, msg = check_ffmpeg()
    if not ok:
        raise RuntimeError(msg)

    video_path = Path(video_path)
    output_video_path = Path(output_video_path)
    output_srt_path = Path(output_srt_path)
    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    speed = max(0.5, min(3.0, float(export_speed)))
    duration = get_video_duration(video_path)
    include_audio = has_audio_stream(video_path)

    if mute_deleted_only:
        return _export_mute_only(
            video_path=video_path,
            segments=segments,
            keep_ids=keep_ids,
            output_video_path=output_video_path,
            output_srt_path=output_srt_path,
            duration=duration,
            include_audio=include_audio,
            audio_fade_ms=audio_fade_ms,
            normalize_audio=normalize_audio,
            clean_voice=clean_voice,
            denoise_level=denoise_level,
            dub_map=dub_map,
            export_srt=export_srt,
            export_edl=export_edl,
            low_resource=low_resource,
            export_speed=speed,
            progress_cb=progress_cb,
        )

    intervals = build_keep_intervals(
        segments=segments,
        keep_ids=keep_ids,
        min_pause=min_pause,
        padding=padding,
        video_duration=duration,
        max_inner_pause=0.0 if keep_demo_pauses else max_inner_pause,
        dub_map=dub_map,
        keep_demo_pauses=keep_demo_pauses,
    )
    if not intervals:
        raise ValueError("没有保留任何片段，无法导出视频。")

    target_duration = intervals[-1]["new_end"] / speed
    use_nvenc = detect_nvenc()
    use_vt = (not use_nvenc) and detect_videotoolbox()
    encoder_label = (
        "NVIDIA GPU (h264_nvenc)" if use_nvenc
        else "Apple Silicon (h264_videotoolbox)" if use_vt
        else "CPU (libx264)"
    )

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="tz_segs_", dir=str(TMP_DIR)))
    total_clips = len(intervals)
    if progress_cb:
        speed_label = f"，倍速 {speed:g}x" if abs(speed - 1.0) >= 1e-3 else ""
        progress_cb(
            0.05,
            f"开始极速切片（共 {total_clips} 段，预计成片 {target_duration:.1f}s{speed_label}，编码器: {encoder_label}）...",
        )

    if low_resource and not use_nvenc and not use_vt:
        max_workers = 1
        cpu_threads = max(2, (os.cpu_count() or 4) // 2)
    else:
        max_workers = 4 if use_nvenc else 2
        cpu_threads = 0
    try:
        # 若存在补录音频，先测一次原片人声响度并缓存各补录片段对齐增益，消除拼接音量落差
        dub_gain_cache: dict[str, Optional[float]] = {}
        has_any_dub = any(iv.get("dub_wav") and Path(str(iv.get("dub_wav"))).is_file() for iv in intervals)
        if has_any_dub and include_audio:
            src_stats = _measure_loudnorm_stats(["-i", str(video_path)], pre_filters=[])
            src_lufs = src_stats["input_i"] if src_stats else None
            if src_lufs is not None:
                for iv in intervals:
                    dw = iv.get("dub_wav")
                    if dw and dw not in dub_gain_cache and Path(str(dw)).is_file():
                        dub_gain_cache[str(dw)] = _compute_dub_gain_db(src_lufs, str(dw))

        seg_files: list[Path] = [tmp_dir / f"seg_{idx:04d}.ts" for idx in range(1, total_clips + 1)]
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    _cut_single_segment,
                    video_path,
                    seg_files[idx - 1],
                    iv["orig_start"],
                    iv["orig_end"],
                    include_audio,
                    audio_fade_ms,
                    use_nvenc,
                    normalize_audio,
                    clean_voice,
                    denoise_level,
                    iv.get("dub_wav"),
                    cpu_threads,
                    speed,
                    dub_gain_cache.get(str(iv.get("dub_wav"))) if iv.get("dub_wav") else None,
                ): idx
                for idx, iv in enumerate(intervals, start=1)
            }
            for fut in as_completed(futures):
                fut.result()
                completed += 1
                if progress_cb:
                    ratio = 0.05 + 0.85 * (completed / total_clips)
                    progress_cb(
                        ratio,
                        f"正在极速切片 {completed}/{total_clips}（{encoder_label} × {max_workers}路）...",
                    )

        # Probe actual physical duration of each encoded .ts segment to eliminate cumulative SRT/EDL drift
        with ThreadPoolExecutor(max_workers=8) as probe_pool:
            actual_durs = list(probe_pool.map(get_video_duration, seg_files))
        cur_t = 0.0
        for iv, real_dur in zip(intervals, actual_durs):
            if real_dur <= 0.0:
                real_dur = max(0.05, iv["new_end"] - iv["new_start"])
            iv["new_start"] = cur_t
            iv["new_end"] = cur_t + real_dur
            cur_t += real_dur
        target_duration = cur_t

        concat_list = tmp_dir / "concat.txt"
        concat_lines = [f"file '{p.as_posix()}'" for p in seg_files]
        concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        concat_input_args = ["-f", "concat", "-safe", "0", "-i", str(concat_list)]
        whole_track_af: list[str] = []
        if include_audio or has_any_dub:
            if clean_voice:
                whole_track_af.extend(CLEAN_VOICE_FILTERS)
            denoise_f = DENOISE_FILTERS.get(denoise_level, "")
            if denoise_f:
                whole_track_af.append(denoise_f)

        if progress_cb:
            if normalize_audio and (include_audio or has_any_dub):
                progress_cb(0.91, "正在执行整轨人声精修与两遍线性响度均衡 (无抽吸底噪)...")
            elif whole_track_af:
                progress_cb(0.92, "正在拼接成片并执行整轨人声清理/降噪...")
            else:
                progress_cb(0.92, "正在极速无损拼接成片 (-c copy)...")

        if normalize_audio and (include_audio or has_any_dub):
            lin_ln = _build_linear_loudnorm_filter(concat_input_args, pre_filters=whole_track_af)
            if lin_ln:
                whole_track_af.append(lin_ln)

        merge_cmd = [
            resolve_ffmpeg_bin("ffmpeg"),
            "-y",
            "-v",
            "error",
            *concat_input_args,
        ]
        if whole_track_af:
            merge_cmd.extend(
                [
                    "-c:v",
                    "copy",
                    "-af",
                    ",".join(whole_track_af),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "320k",
                    "-ac",
                    "2",
                    "-ar",
                    "48000",
                ]
            )
        else:
            merge_cmd.extend(["-c", "copy"])
        merge_cmd.extend(["-movflags", "+faststart", str(output_video_path)])

        merge_proc = subprocess.run(
            merge_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if merge_proc.returncode != 0:
            raise RuntimeError(f"FFmpeg 拼接失败:\n{merge_proc.stderr[-1000:]}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    final_srt_path: Optional[Path] = None
    final_edl_path: Optional[Path] = None
    if export_srt or export_edl:
        if progress_cb:
            progress_cb(0.96, "正在生成同步字幕 / 工程文件...")
        if export_srt:
            final_srt_path = generate_srt(intervals, output_srt_path)
        if export_edl:
            final_edl_path = generate_edl(intervals, video_path.name, output_srt_path.with_suffix(".edl"))

    if progress_cb:
        progress_cb(1.0, f"导出完成！成片时长 {target_duration:.1f}s")

    return output_video_path, final_srt_path, final_edl_path, target_duration
