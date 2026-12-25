"""Subprocess worker running PyTorch CUDA FunASR (Paraformer-zh + VAD + ct-punc + native hotwords)."""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
from pathlib import Path
from typing import Any

# Pin all ModelScope / HuggingFace / Torch / Timm / XDG caches inside project ./cache
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CACHE_ROOT = Path(os.getenv("TTS_CACHE_ROOT", str(_PROJECT_ROOT / "cache")))
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
for _k, _sub in (
    ("HF_HOME", "hf"),
    ("HUGGINGFACE_HUB_CACHE", os.path.join("hf", "hub")),
    ("MODELSCOPE_CACHE", "modelscope"),
    ("TORCH_HOME", "torch"),
    ("TIMM_CACHE_DIR", "timm"),
    ("XDG_CACHE_HOME", "xdg"),
    ("TMP", "tmp"),
    ("TEMP", "tmp"),
):
    _d = _CACHE_ROOT / _sub
    _d.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(_k, str(_d))

_FUNASR_MODEL: Any = None
_FUNASR_LOCK = threading.Lock()


PUNCT_SET = set("。！？；?!;，,、：:\"'‘’“”（）()【】[]《》<>—…·~～-")


def _estimate_token_weight(core_tok: str) -> float:
    """Estimate approximate ASR timestamp count emitted for a spoken token."""
    if core_tok.isascii() and core_tok.isalpha():
        return float(max(1, (len(core_tok) + 2) // 3))
    if core_tok.isascii() and core_tok.isdigit():
        return float(max(1, len(core_tok)))
    return float(max(1, len(core_tok)))


def _align_sentence_tokens_to_timestamps(
    s_text: str,
    s_start: float,
    s_end: float,
    s_ts: list[Any],
) -> list[dict[str, Any]]:
    """Align spoken tokens to ASR timestamps without discarding real pauses on CN/EN/digit mismatches."""
    raw_tokens = re.findall(r"[A-Za-z]+|[0-9]+|[^\s]", s_text)
    if not raw_tokens:
        return []

    spoken: list[dict[str, Any]] = []
    leading_punct = ""
    prev_was_ascii = False
    for tok in raw_tokens:
        if tok in PUNCT_SET:
            if spoken:
                spoken[-1]["word"] += tok
            else:
                leading_punct += tok
            prev_was_ascii = False
            continue
        is_ascii = tok.isascii() and tok.isalnum()
        display = tok
        if leading_punct:
            display = leading_punct + display
            leading_punct = ""
        elif spoken and prev_was_ascii and is_ascii:
            display = " " + display
        spoken.append({"word": display, "core": tok})
        prev_was_ascii = is_ascii

    if not spoken:
        return []

    # Normalize valid timestamp pairs (ms -> seconds)
    ts_pairs: list[tuple[float, float]] = []
    for pair in (s_ts or []):
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            try:
                st = float(pair[0]) / 1000.0
                en = float(pair[1]) / 1000.0
                if s_end > s_start:
                    st = max(s_start, min(st, s_end))
                    en = max(st, min(en, s_end))
                ts_pairs.append((st, max(en, st + 0.01)))
            except Exception:
                continue

    n_tok = len(spoken)
    n_ts = len(ts_pairs)
    dur = max(0.05, s_end - s_start)
    result: list[dict[str, Any]] = []

    if n_ts == n_tok and n_ts > 0:
        for i, item in enumerate(spoken):
            st, en = ts_pairs[i]
            st = round(st, 3)
            en = round(max(en, st + 0.04), 3)
            result.append({"word": item["word"], "start": st, "end": en})
        return result

    if n_ts > 0:
        weights = [_estimate_token_weight(item["core"]) for item in spoken]
        cum = [0.0]
        for w in weights:
            cum.append(cum[-1] + w)
        total_w = cum[-1] or 1.0

        # Anchor boundaries to nearest ts_pair edge so inter-word pauses are preserved
        edges = [round((c / total_w) * n_ts) for c in cum]
        edges[0] = 0
        edges[-1] = n_ts

        prev_st = ts_pairs[0][0]
        for i, item in enumerate(spoken):
            a, b = edges[i], edges[i + 1]
            if b > a:
                raw_st = ts_pairs[a][0]
                raw_en = ts_pairs[b - 1][1]
            else:
                # Multiple short tokens share one ts_pair: subdivide that pair evenly
                pair_idx = max(0, min(n_ts - 1, a if a < n_ts else n_ts - 1))
                p_st, p_en = ts_pairs[pair_idx]
                sub_start = i
                while sub_start > 0 and edges[sub_start - 1] == a and edges[sub_start] == a:
                    sub_start -= 1
                sub_end = i + 1
                while sub_end < n_tok and edges[sub_end] == a and edges[sub_end + 1] == a:
                    sub_end += 1
                span = max(1, sub_end - sub_start)
                raw_st = p_st + (p_en - p_st) * ((i - sub_start) / span)
                raw_en = p_st + (p_en - p_st) * ((i - sub_start + 1) / span)

            st = round(max(prev_st, raw_st), 3)
            en = round(max(raw_en, st + 0.04), 3)
            prev_st = st
            result.append({"word": item["word"], "start": st, "end": en})
        return result

    # Last-resort linear fallback when ASR emitted no timestamps at all
    for i, item in enumerate(spoken):
        st = round(s_start + dur * (i / n_tok), 3)
        en = round(max(st + 0.04, s_start + dur * ((i + 1) / n_tok)), 3)
        result.append({"word": item["word"], "start": st, "end": en})
    return result


def run_funasr_transcribe(
    wav_path: str | Path,
    hotwords: str = "",
    progress_cb: Any = None,
) -> list[dict[str, Any]]:
    """Run FunASR (SeACo-Paraformer + VAD + ct-punc + hotwords) with an in-process cached model."""
    global _FUNASR_MODEL
    with _FUNASR_LOCK:
        if _FUNASR_MODEL is None:
            import torch
            from funasr import AutoModel  # type: ignore

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            if progress_cb:
                progress_cb(0.25, f"正在加载/检查 SeACo-Paraformer 热词模型 ({device})...")
            # 必须使用 SeACo-Paraformer 才支持原生热词注入；若离线仅缓存了普通版则自动回退
            try:
                _FUNASR_MODEL = AutoModel(
                    model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                    vad_model="fsmn-vad",
                    punc_model="ct-punc",
                    device=device,
                    disable_update=True,
                )
                if progress_cb:
                    progress_cb(0.45, f"SeACo-Paraformer + VAD + 标点模型就绪 ({device})")
            except Exception as exc:
                if progress_cb:
                    progress_cb(0.40, f"SeACo-Paraformer 加载失败({exc})，回退至普通 paraformer-zh...")
                _FUNASR_MODEL = AutoModel(
                    model="paraformer-zh",
                    vad_model="fsmn-vad",
                    punc_model="ct-punc",
                    device=device,
                    disable_update=True,
                )
        elif progress_cb:
            progress_cb(0.45, "复用已加载的 FunASR 内存模型...")

        # FunASR SeACo-Paraformer 使用空格分隔热词
        raw_hw = re.sub(r"[\r\n，、;；]+", ",", hotwords or "")
        hw_tokens = [tok.strip() for tok in raw_hw.split(",") if tok.strip()]
        hw = " ".join(hw_tokens)

        if progress_cb:
            hw_tip = f"（已注入 {len(hw_tokens)} 个热词）" if hw_tokens else ""
            progress_cb(0.55, f"正在进行语音识别与时间戳对齐{hw_tip}...")

        res = _FUNASR_MODEL.generate(
            input=str(wav_path),
            batch_size_s=300,
            hotword=hw if hw else None,
            sentence_timestamp=True,
        )

    words: list[dict[str, Any]] = []
    if res and isinstance(res, list):
        item = res[0]
        sentence_info = item.get("sentence_info") or []
        if sentence_info:
            # Use FunASR's native sentence_info so timestamps NEVER drift across long videos
            for sent in sentence_info:
                s_text = str(sent.get("text", "")).strip()
                s_start = round(float(sent.get("start", 0)) / 1000.0, 3)
                s_end = round(float(sent.get("end", 0)) / 1000.0, 3)
                s_ts = sent.get("timestamp") or []
                if not s_text:
                    continue
                words.extend(_align_sentence_tokens_to_timestamps(s_text, s_start, s_end, s_ts))
        else:
            text = str(item.get("text", "")).strip()
            timestamps = item.get("timestamp") or []
            if text:
                if timestamps and isinstance(timestamps[0], (list, tuple)) and len(timestamps[0]) >= 2:
                    s_start = float(timestamps[0][0]) / 1000.0
                    s_end = float(timestamps[-1][1]) / 1000.0
                else:
                    s_start = 0.0
                    s_end = 0.0
                words.extend(_align_sentence_tokens_to_timestamps(text, s_start, s_end, timestamps))

    return words


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hotwords", default="")
    args = ap.parse_args()

    words = run_funasr_transcribe(Path(args.wav), args.hotwords)
    Path(args.out).write_text(json.dumps({"words": words}, ensure_ascii=False), encoding="utf-8")
    print(f"FUNASR_DONE:{len(words)}", flush=True)


if __name__ == "__main__":
    main()
