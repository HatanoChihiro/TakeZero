"""Subprocess worker running PyTorch CUDA FunASR (Paraformer-zh + VAD + ct-punc + native hotwords)."""

from __future__ import annotations

import argparse
import json
import os
import re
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hotwords", default="")
    args = ap.parse_args()

    import torch
    from funasr import AutoModel  # type: ignore

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = AutoModel(
        model="paraformer-zh",
        vad_model="fsmn-vad",
        punc_model="ct-punc",
        device=device,
        disable_update=True,
    )

    # FunASR expects hotwords separated by spaces
    hw = " ".join(
        tok.strip()
        for tok in args.hotwords.replace("，", ",").replace("、", ",").split(",")
        if tok.strip()
    )

    res = model.generate(
        input=args.wav,
        batch_size_s=300,
        hotword=hw if hw else None,
        sentence_timestamp=True,
    )

    words: list[dict[str, Any]] = []
    if res and isinstance(res, list):
        item = res[0]
        sentence_info = item.get("sentence_info") or []
        punct_set = set("。！？；?!;，,、：:")
        if sentence_info:
            # Use FunASR's native sentence_info so timestamps NEVER drift across long videos
            for sent in sentence_info:
                s_text = str(sent.get("text", "")).strip()
                s_start = round(float(sent.get("start", 0)) / 1000.0, 3)
                s_end = round(float(sent.get("end", 0)) / 1000.0, 3)
                s_ts = sent.get("timestamp") or []
                if not s_text:
                    continue
                tokens = re.findall(r"[A-Za-z0-9_'-]+|[。！？；?!;，,、：:]|[^\s]", s_text)
                non_punct = [t for t in tokens if t not in punct_set]
                n_tok = max(1, len(non_punct))
                dur = max(0.05, s_end - s_start)
                ti = 0
                sent_words: list[dict[str, Any]] = []
                for tok in tokens:
                    if tok in punct_set:
                        if sent_words:
                            sent_words[-1]["word"] += tok
                        continue
                    if ti < len(s_ts) and len(s_ts) == len(non_punct):
                        st = round(float(s_ts[ti][0]) / 1000.0, 3)
                        en = round(float(s_ts[ti][1]) / 1000.0, 3)
                    else:
                        st = round(s_start + dur * (ti / n_tok), 3)
                        en = round(s_start + dur * ((ti + 1) / n_tok), 3)
                    ti += 1
                    sent_words.append({"word": tok, "start": st, "end": max(en, st + 0.04)})
                words.extend(sent_words)
        else:
            text = str(item.get("text", "")).strip()
            timestamps = item.get("timestamp") or []
            tokens = re.findall(r"[A-Za-z0-9_'-]+|[。！？；?!;，,、：:]|[^\s]", text)
            ts_idx = 0
            n_ts = len(timestamps)
            for tok in tokens:
                if tok in punct_set:
                    if words:
                        words[-1]["word"] += tok
                    continue
                if ts_idx < n_ts:
                    st_ms, en_ms = timestamps[ts_idx]
                    st = round(float(st_ms) / 1000.0, 3)
                    en = round(float(en_ms) / 1000.0, 3)
                    ts_idx += 1
                else:
                    st = words[-1]["end"] if words else 0.0
                    en = round(st + 0.15, 3)
                words.append({"word": tok, "start": st, "end": max(en, st + 0.05)})

    Path(args.out).write_text(json.dumps({"words": words}, ensure_ascii=False), encoding="utf-8")
    print(f"FUNASR_DONE:{len(words)}", flush=True)


if __name__ == "__main__":
    main()
