"""Step 2: LLM-based semantic & fluency rough-cut analyzer with batching & resilient JSON parsing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from openai import OpenAI

from core.runtime_env import ENV_FILE, build_cache_env, load_project_env

load_project_env()

PROVIDER_PRESETS: dict[str, tuple[str, str]] = {
    "DeepSeek (国内直连推荐)": ("https://api.deepseek.com/v1", "deepseek-flash"),
    "硅基流动 SiliconFlow (国内直连)": ("https://api.siliconflow.cn/v1", "Qwen/Qwen3.6-27B"),
    "阿里云百炼 DashScope (国内直连)": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen3.7-plus"),
    "本地 Ollama (免费离线)": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
    "Gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-3.5-flash-lite"),
    "OpenAI": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "自定义 OpenAI 兼容": ("", ""),
}

CLI_PRESETS: dict[str, str] = {
    "agy": "agy --disable-slash-commands -p {prompt}",
    "Codex CLI": "codex exec --skip-git-repo-check --sandbox read-only -",
    "Claude Code CLI": "claude -p --no-session-persistence",
    "自定义 CLI 命令": "",
}

INTENSITY_DESCRIPTIONS: dict[str, str] = {
    "loose": (
        "【宽松模式】：仅删除非常明显的口误重录、严重卡壳/说半截作废的句子、以及纯无意义的长叹气/废话。"
        "尽量保留说话人原本的表达习惯与自然过渡，拿不准的片段优先保留。"
    ),
    "standard": (
        "【标准模式（推荐）】：删除口误重录（只保留最后最流畅的一遍）、明显卡壳与说错重来的片段、"
        "独立出现的无意义口癖/填充词（如“嗯、啊、呃、那个、就是说”）以及明显多余的废话气口，"
        "确保成片自然流畅、语义完整。"
    ),
    "tight": (
        "【紧凑模式】：按极速短视频节奏强力粗剪。除彻底剔除所有重录、卡壳和口癖外，"
        "也删除重复啰嗦的解释、无信息量的暖场/过渡废话，只保留高信息密度、连贯紧凑的核心表达。"
    ),
}

BASE_SYSTEM_PROMPT = """你是一名顶级的口播视频粗剪导演与文字编辑。你的任务是通读带编号和时间戳的口播逐字稿片段列表，按【语义完整度】与【表达流畅度】挑出需要删除的片段 ID。

必须严格遵守以下核心剪辑规则：
1. **重录与换措辞去重（最核心，按语义判断）**：
   - 如果说话人某句话说错、卡壳、嘴瓢或停顿后，紧接着重新说了一遍，**必须删除前面卡壳/不完整的那几遍，只保留最后最流畅、最准确的一遍**。
   - **换说法重说**：如果说话人说完一句（或只说了前半截条件如“如果……的话”没接主句）觉得措辞不妥，紧接着换了另一种说法重新表达同一层意思，**即使字面不完全相同，也必须把前面作废的草稿句整句删除**，只留最后完整说完的那一遍。
2. **流畅度与口癖优化**：删除无意义的口癖、填充词和辅助垫词（如“嗯、啊、呃、那个、这个、就是说、然后呢、对吧、其实呢、那这里、那我们”等纯垫话）；无论是独立成句还是**粘在句首/句中**（如“呃如果…”里的“呃”、“然后呢我们…”里的“然后呢”），都要分别通过 `delete_ids` 或 `partial_deletes` 清理掉，但不要破坏正常句子的语法连贯性。
3. **逻辑完整**：确保保留下来的片段拼在一起语义通顺、不缺主语或关键转折词。
4. **句内局部删词（针对长句里的局部卡壳/词重复）**：如果某条保留片段内部夹杂了局部词重复、口误改口或卡壳短语（例如“则是直接是直接出现在”里的前一个“是直接”，或“节点上方节点下方”里的“节点上方”），请不要删除整句，而是在 `partial_deletes` 中精确标出要删除的原文字串（必须是该句中**逐字完全匹配**的子串）。
5. **字幕语境纠错与短句断句（针对保留片段）**：检查未被删除的片段，如发现明显的语音转写同音错别字、专有名词误识别，或**超过 16 字的长句缺少自然停顿逗号**（如“我们将原来比较冗余的单列布局改为了三列的并排布局”可加逗号改为“我们将原来比较冗余的单列布局，改为了三列的并排布局”），请在不改变说话人原意和口语风格的前提下，在 `corrections` 中给出修正后的句子；没有错误且长度合适的片段不要列入 `corrections`（若某句已列入 `partial_deletes`，不要同时列入 `corrections`）。
6. **严格输出 JSON**：只返回如下格式的合法 JSON 对象，禁止输出任何多余解释、前言、后语或注释：
{"delete_ids": [2, 5], "reasons": {"2": "口误重录", "5": "卡壳废话"}, "partial_deletes": {"12": [{"text": "是直接", "reason": "词重复"}]}, "corrections": {"3": "修正后的正确文本"}}

其中 `reasons` 的原因请控制在 2~8 个汉字以内（如：口误重录、卡壳废话、无意义口癖、词重复）。如果无需删除、局部删词或纠错，对应字段返回空数组/空对象即可。"""


def get_llm_config(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> tuple[str, str, str]:
    """Resolve LLM credentials from arguments or .env environment variables."""
    resolved_key = (api_key or os.getenv("LLM_API_KEY") or "").strip()
    resolved_url = (
        base_url or os.getenv("LLM_BASE_URL") or "https://api.deepseek.com/v1"
    ).strip()
    resolved_model = (model or os.getenv("LLM_MODEL") or "deepseek-flash").strip()

    if not resolved_key:
        raise ValueError(
            "未配置 LLM_API_KEY。请在项目根目录创建 .env 文件（可参考 .env.example）并填入有效的 API Key，或切换为「本地规则（免 AI）」。"
        )
    return resolved_key, resolved_url, resolved_model


def _format_segments_for_prompt(segments: list[dict[str, Any]]) -> str:
    lines = []
    for seg in segments:
        lines.append(f"[{seg['id']}] ({seg['start']:.2f}s - {seg['end']:.2f}s) {seg['text']}")
    return "\n".join(lines)


def _split_into_batches(
    segments: list[dict[str, Any]],
    max_batch_duration: float = 720.0,
    max_batch_segments: int = 160,
    overlap_segments: int = 8,
) -> list[list[dict[str, Any]]]:
    """Split long transcripts (>15 min or many segments) into overlapping batches."""
    if not segments:
        return []

    total_dur = segments[-1]["end"] - segments[0]["start"]
    if total_dur <= 900.0 and len(segments) <= max_batch_segments:
        return [segments]

    batches: list[list[dict[str, Any]]] = []
    start_idx = 0
    n = len(segments)

    while start_idx < n:
        end_idx = start_idx
        batch_start_time = segments[start_idx]["start"]
        while end_idx < n:
            seg_dur = segments[end_idx]["end"] - batch_start_time
            if (end_idx - start_idx) >= max_batch_segments or (
                seg_dur >= max_batch_duration and end_idx > start_idx
            ):
                break
            end_idx += 1

        batches.append(segments[start_idx:end_idx])
        if end_idx >= n:
            break
        start_idx = max(start_idx + 1, end_idx - overlap_segments)

    return batches


def parse_llm_json(
    raw_text: str, valid_ids: set[int]
) -> tuple[list[int], dict[str, str], dict[str, str], dict[str, list[dict[str, str]]]]:
    """Resiliently parse LLM output into validated (delete_ids, reasons, corrections, partial_deletes)."""
    text = (raw_text or "").strip()

    # Strip reasoning blocks such as <think>...</think>
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    # Extract content inside markdown code fences if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        # Fallback: grab outermost JSON object
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            text = text[first_brace : last_brace + 1]

    # Remove trailing commas before } or ]
    text = re.sub(r",\s*([}\]])", r"\1", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM 返回内容无法解析为 JSON: {exc}\n原始输出: {raw_text[:400]}") from exc

    raw_ids = data.get("delete_ids", [])
    if not isinstance(raw_ids, list):
        raw_ids = []

    delete_ids: list[int] = []
    for item in raw_ids:
        try:
            seg_id = int(item)
            if seg_id in valid_ids and seg_id not in delete_ids:
                delete_ids.append(seg_id)
        except (TypeError, ValueError):
            continue

    raw_reasons = data.get("reasons", {})
    reasons: dict[str, str] = {}
    if isinstance(raw_reasons, dict):
        for k, v in raw_reasons.items():
            try:
                seg_id = int(k)
            except (TypeError, ValueError):
                continue
            if seg_id in valid_ids:
                reasons[str(seg_id)] = str(v).strip() or "AI 建议删除"

    for seg_id in delete_ids:
        reasons.setdefault(str(seg_id), "AI 建议删除")

    raw_corrections = data.get("corrections", {})
    corrections: dict[str, str] = {}
    if isinstance(raw_corrections, dict):
        for k, v in raw_corrections.items():
            try:
                seg_id = int(k)
            except (TypeError, ValueError):
                continue
            fixed_text = str(v).strip()
            if seg_id in valid_ids and fixed_text:
                corrections[str(seg_id)] = fixed_text

    raw_partials = data.get("partial_deletes", {})
    partial_deletes: dict[str, list[dict[str, str]]] = {}
    if isinstance(raw_partials, dict):
        for k, v in raw_partials.items():
            try:
                seg_id = int(k)
            except (TypeError, ValueError):
                continue
            if seg_id not in valid_ids or not isinstance(v, list):
                continue
            items: list[dict[str, str]] = []
            for entry in v:
                if isinstance(entry, dict):
                    sub_text = str(entry.get("text", "")).strip()
                    sub_reason = str(entry.get("reason", "")).strip() or "局部重说"
                    if sub_text:
                        items.append({"text": sub_text, "reason": sub_reason})
                elif isinstance(entry, str) and entry.strip():
                    items.append({"text": entry.strip(), "reason": "局部重说"})
            if items:
                partial_deletes[str(seg_id)] = items

    return sorted(delete_ids), reasons, corrections, partial_deletes


def _call_llm_with_retry(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 3,
    timeout: float = 90.0,
    stream_cb: Optional[Callable[[str], None]] = None,
) -> str:
    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "timeout": timeout,
            }
            if stream_cb is not None:
                try:
                    stream = client.chat.completions.create(
                        **kwargs,
                        response_format={"type": "json_object"},
                        stream=True,
                    )
                except Exception:
                    stream = client.chat.completions.create(**kwargs, stream=True)

                chunks: list[str] = []
                for event in stream:
                    if not event.choices:
                        continue
                    delta = event.choices[0].delta
                    piece = getattr(delta, "content", None) or ""
                    if piece:
                        chunks.append(piece)
                        stream_cb("".join(chunks))
                content = "".join(chunks)
            else:
                try:
                    response = client.chat.completions.create(
                        **kwargs,
                        response_format={"type": "json_object"},
                    )
                except Exception:
                    response = client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content or ""

            if content.strip():
                return content
            raise ValueError("LLM 返回了空响应")
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"调用 LLM 失败（已重试 {max_retries} 次）: {last_error}") from last_error


def save_env_config(api_key: str, base_url: str, model: str, env_path: Optional[Path] = None) -> Path:
    """Persist LLM API settings into project .env file and update current process env."""
    target = env_path or ENV_FILE
    existing_lines: list[str] = []
    if target.exists():
        existing_lines = target.read_text(encoding="utf-8").splitlines()

    updates = {
        "LLM_API_KEY": api_key.strip(),
        "LLM_BASE_URL": base_url.strip(),
        "LLM_MODEL": model.strip(),
    }
    seen: set[str] = set()
    new_lines: list[str] = []
    for line in existing_lines:
        matched = False
        for k, v in updates.items():
            if line.strip().startswith(f"{k}="):
                if v:
                    new_lines.append(f"{k}={v}")
                    os.environ[k] = v
                else:
                    new_lines.append(line)
                seen.add(k)
                matched = True
                break
        if not matched:
            new_lines.append(line)

    for k, v in updates.items():
        if k not in seen and v:
            new_lines.append(f"{k}={v}")
            os.environ[k] = v

    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return target


def _split_cli_command(cmd_str: str) -> list[str]:
    """Split a CLI command string safely across Windows and POSIX platforms."""
    tokens = shlex.split(cmd_str, posix=(os.name != "nt"))
    if os.name == "nt":
        # posix=False preserves enclosing quotes around tokens (e.g. "C:\\Program Files\\tool.exe");
        # strip only outer matching quotes while keeping inner key="value" syntax intact.
        cleaned: list[str] = []
        for tok in tokens:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                cleaned.append(tok[1:-1])
            else:
                cleaned.append(tok)
        return cleaned
    return tokens


def _call_local_cli(
    cli_command: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float = 180.0,
    stream_cb: Optional[Callable[[str], None]] = None,
) -> str:
    """Invoke a local CLI tool (e.g., agy, codex, claude) and stream stdout."""
    cmd_str = (cli_command or "").strip()
    if not cmd_str:
        raise ValueError("已选择「本地 CLI」模式，请填写要执行的 CLI 命令（例如 agy --disable-slash-commands -p {prompt}）。")

    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    raw_tokens = _split_cli_command(cmd_str)
    if not raw_tokens:
        raise ValueError("本地 CLI 命令不能为空。")
    if "{prompt}" in cmd_str:
        args = [tok.replace("{prompt}", full_prompt) for tok in raw_tokens]
        stdin_text = None
    else:
        args = raw_tokens
        stdin_text = full_prompt

    # Resolve executable on Windows (e.g. .exe / .cmd) so we can run with shell=False safely
    resolved_bin = shutil.which(args[0])
    if resolved_bin:
        args[0] = resolved_bin

    sub_env = os.environ.copy()
    sub_env.update(build_cache_env())

    proc = subprocess.Popen(
        args,
        env=sub_env,
        stdin=subprocess.PIPE if stdin_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=False,
    )

    stderr_lines: list[str] = []

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        for err_line in proc.stderr:
            stderr_lines.append(err_line)

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    if stdin_text is not None and proc.stdin is not None:
        try:
            proc.stdin.write(stdin_text)
        except BrokenPipeError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    lines: list[str] = []
    start_ts = time.monotonic()
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append(line)
        if stream_cb is not None:
            stream_cb("".join(lines))
        if (time.monotonic() - start_ts) > timeout:
            proc.kill()
            stderr_thread.join(timeout=1.0)
            raise RuntimeError(f"本地 CLI 执行超过 {int(timeout)} 秒已自动中止。")

    ret = proc.wait()
    stderr_thread.join(timeout=2.0)
    output = "".join(lines).strip()
    stderr_output = "".join(stderr_lines).strip()
    if ret != 0:
        err_detail = "\n".join(part for part in (stderr_output, output) if part)
        raise RuntimeError(f"本地 CLI 调用失败 (exit {ret}):\n{err_detail[-800:]}")
    if not output:
        hint = f"\nstderr:\n{stderr_output[-800:]}" if stderr_output else ""
        raise ValueError(f"本地 CLI 返回了空输出。{hint}")
    return output


_FILLER_EXACT = {
    "嗯", "啊", "呃", "哦", "唉", "额", "呐", "嘛", "哎",
    "那个", "这个", "就是", "就是说", "然后呢", "对吧", "其实呢", "那这里", "那我们",
}
_LEADING_FILLERS = ("就是说", "然后呢", "那个", "其实呢", "呃", "嗯", "啊", "额")
_DANGLING_TAILS = ("如果", "因为", "但是", "所以", "就是", "然后")
_PUNCT_STRIP_RE = re.compile(r"[。！？；?!;，,、：:\s\"'“”‘’（）()【】\[\]]+")


def _norm_cmp_text(text: str) -> str:
    return _PUNCT_STRIP_RE.sub("", text or "").lower()


def _common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def analyze_segments_with_rules(
    segments: list[dict[str, Any]],
    intensity: str = "standard",
    hotwords: str = "",
    script_text: str = "",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> dict[str, Any]:
    """Zero-dependency, zero-API deterministic rough-cut analyzer for low-spec PCs."""
    if not segments:
        return {"delete_ids": [], "reasons": {}, "corrections": {}, "partial_deletes": {}}

    if progress_cb:
        progress_cb(0.25, "正在执行本地规则粗剪（口癖/重录/热词检测）...")

    delete_ids: set[int] = set()
    reasons: dict[str, str] = {}
    partial_deletes: dict[str, list[dict[str, str]]] = {}
    corrections: dict[str, str] = {}

    norm_list = [_norm_cmp_text(str(s.get("text", ""))) for s in segments]
    n = len(segments)

    # 1) Exact filler words, dangling false starts, and leading filler partial deletes
    for i, seg in enumerate(segments):
        sid = int(seg["id"])
        raw_text = str(seg.get("text", "")).strip()
        norm = norm_list[i]
        if not norm:
            delete_ids.add(sid)
            reasons[str(sid)] = "空片段"
            continue

        if norm in _FILLER_EXACT:
            delete_ids.add(sid)
            reasons[str(sid)] = "无意义口癖"
            continue

        if intensity != "loose" and len(norm) <= 4:
            if any(norm.endswith(tail) for tail in _DANGLING_TAILS):
                next_gap = (float(segments[i + 1]["start"]) - float(seg["end"])) if i + 1 < n else 0.0
                if next_gap >= 0.35 or i + 1 < n:
                    delete_ids.add(sid)
                    reasons[str(sid)] = "卡壳半句"
                    continue

        if intensity != "loose":
            for lf in _LEADING_FILLERS:
                if raw_text.startswith(lf) and len(norm) >= len(lf) + 4:
                    partial_deletes[str(sid)] = [{"text": lf, "reason": "句首口癖"}]
                    break

    # 2) Cross-segment retake / prefix repetition detection (sliding window)
    sim_thresh = 0.78 if intensity == "loose" else (0.52 if intensity == "tight" else 0.62)
    min_prefix = 5 if intensity == "loose" else 3
    for i in range(n):
        sid = int(segments[i]["id"])
        if sid in delete_ids:
            continue
        a = norm_list[i]
        if len(a) < 2:
            continue
        end_i = float(segments[i]["end"])
        for j in range(i + 1, min(n, i + 4)):
            next_id = int(segments[j]["id"])
            if next_id in delete_ids:
                continue
            if float(segments[j]["start"]) - end_i > 4.5:
                break
            b = norm_list[j]
            if len(b) < 2:
                continue
            cp = _common_prefix_len(a, b)
            ratio = SequenceMatcher(None, a, b).ratio()
            is_prefix_retake = cp >= min_prefix and len(b) >= len(a) * 0.75
            is_similar_retake = ratio >= sim_thresh and len(b) >= len(a) * 0.65
            if is_prefix_retake or is_similar_retake:
                delete_ids.add(sid)
                reasons[str(sid)] = "疑似重录"
                partial_deletes.pop(str(sid), None)
                break

    # 3) Hotword & script proper-noun correction (case-insensitive ASCII + optional pypinyin)
    hw_tokens = [
        tok.strip()
        for tok in (hotwords or "").replace("，", ",").replace("、", ",").split(",")
        if tok.strip()
    ]
    if script_text and script_text.strip():
        script_ascii = re.findall(r"[A-Za-z][A-Za-z0-9._-]{2,}", script_text)
        hw_tokens.extend(script_ascii[:30])
    hw_tokens = list(dict.fromkeys(hw_tokens))

    ascii_terms = [t for t in hw_tokens if t.isascii() and len(t) >= 2]
    zh_terms = [t for t in hw_tokens if not t.isascii() and 2 <= len(t) <= 8]

    lazy_pinyin = None
    if zh_terms:
        try:
            from pypinyin import lazy_pinyin as _lp  # type: ignore

            lazy_pinyin = _lp
        except Exception:
            lazy_pinyin = None
    zh_pinyin_map: dict[tuple[str, ...], str] = {}
    if lazy_pinyin is not None:
        for term in zh_terms:
            if all("\u4e00" <= ch <= "\u9fff" for ch in term):
                zh_pinyin_map[tuple(lazy_pinyin(term))] = term

    for seg in segments:
        sid = int(seg["id"])
        if sid in delete_ids or str(sid) in partial_deletes:
            continue
        orig = str(seg.get("text", ""))
        fixed = orig
        for term in ascii_terms:
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE)
            fixed = pat.sub(term, fixed)

        if lazy_pinyin is not None and zh_pinyin_map:
            chars = list(fixed)
            ci = 0
            while ci < len(chars):
                matched = False
                for term_len in sorted({len(t) for t in zh_pinyin_map.values()}, reverse=True):
                    if ci + term_len > len(chars):
                        continue
                    sub = "".join(chars[ci : ci + term_len])
                    if all("\u4e00" <= c <= "\u9fff" for c in sub):
                        py = tuple(lazy_pinyin(sub))
                        target_term = zh_pinyin_map.get(py)
                        if target_term and sub != target_term:
                            chars[ci : ci + term_len] = list(target_term)
                            ci += term_len
                            matched = True
                            break
                if not matched:
                    ci += 1
            fixed = "".join(chars)

        if fixed != orig:
            corrections[str(sid)] = fixed

    if progress_cb:
        progress_cb(
            1.0,
            f"本地规则分析完成：删 {len(delete_ids)} 段，局部删词 {len(partial_deletes)} 处，校对 {len(corrections)} 处",
        )

    return {
        "delete_ids": sorted(delete_ids),
        "reasons": reasons,
        "corrections": corrections,
        "partial_deletes": partial_deletes,
    }


def analyze_segments(
    segments: list[dict[str, Any]],
    intensity: str = "standard",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    call_mode: str = "api",
    cli_command: Optional[str] = None,
    hotwords: str = "",
    script_text: str = "",
    progress_cb: Optional[Callable[[float, str], None]] = None,
    stream_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """
    Analyze transcript segments using local rules, LLM API, or local CLI and return
    {"delete_ids": [...], "reasons": {...}, "corrections": {...}, "partial_deletes": {...}}.
    """
    if not segments:
        return {"delete_ids": [], "reasons": {}, "corrections": {}, "partial_deletes": {}}

    if call_mode == "rules":
        res = analyze_segments_with_rules(
            segments=segments,
            intensity=intensity,
            hotwords=hotwords,
            script_text=script_text,
            progress_cb=progress_cb,
        )
        if stream_cb is not None:
            stream_cb(
                f"[本地规则引擎 · 免 AI 模式]\n"
                f"整句标删: {len(res['delete_ids'])} 段 | 局部删词: {len(res['partial_deletes'])} 处 | 热词校对: {len(res['corrections'])} 处"
            )
        return res

    client: Optional[OpenAI] = None
    resolved_model = ""
    if call_mode == "api":
        resolved_key, resolved_url, resolved_model = get_llm_config(api_key, base_url, model)
        client = OpenAI(api_key=resolved_key, base_url=resolved_url)
    else:
        resolved_model = f"CLI: {(cli_command or '').strip()}"

    intensity_rule = INTENSITY_DESCRIPTIONS.get(intensity, INTENSITY_DESCRIPTIONS["standard"])
    system_prompt = f"{BASE_SYSTEM_PROMPT}\n\n当前剪辑力度要求：\n{intensity_rule}"
    cleaned_hotwords = (hotwords or "").strip()
    if cleaned_hotwords:
        system_prompt += (
            "\n\n本视频高频专有名词/热词表（**强制校对**）：\n"
            f"{cleaned_hotwords}\n"
            "注意：中文语音识别极易把英文专有名词误识别为中英混杂的近音词、中文谐音或残缺英文"
            "（例如把 Obsidian 识别为「oppc点」「奥布西迪安」，把 GitHub 识别为「给哈布」）。"
            "凡是读音相近且语境明显指向上述热词表的片段，**必须**在 `corrections` 中直接将其完整替换为热词表里的准确拼写与大小写。"
        )

    cleaned_script = (script_text or "").strip()
    if cleaned_script:
        clipped = cleaned_script[:12000]
        system_prompt += (
            "\n\n本视频参考底稿/口播文案（**重要参考**）：\n"
            f"{clipped}\n"
            "请结合参考底稿完成两件事：\n"
            "1. **精准识别重录与念错**：对照底稿更容易判断哪句是念岔/卡壳重录的废片、哪句是完整念完的正文；但说话人临场发挥且逻辑通顺的新增内容请保留，不要机械删除。\n"
            "2. **精准校对字幕与断句**：按底稿中的专有名词、准确用词与自然标点节奏修正 `corrections` 中的错别字和长句逗号。"
        )

    batches = _split_into_batches(segments)
    all_delete_ids: set[int] = set()
    all_reasons: dict[str, str] = {}
    all_corrections: dict[str, str] = {}
    all_partials: dict[str, list[dict[str, str]]] = {}

    total_batches = len(batches)
    for idx, batch in enumerate(batches, start=1):
        if progress_cb:
            progress_cb(
                (idx - 1) / total_batches,
                f"正在调用 AI 分析语义与校对字幕（第 {idx}/{total_batches} 批，{resolved_model}）...",
            )

        valid_ids = {int(s["id"]) for s in batch}
        user_prompt = (
            "以下是口播视频的逐字稿片段（格式：[ID] (开始时间 - 结束时间) 文本）。"
            "请通读上下文，输出需要删除的片段 ID、简短原因，以及保留片段的错别字修正 JSON：\n\n"
            f"{_format_segments_for_prompt(batch)}"
        )
        def batch_stream_cb(text: str) -> None:
            if stream_cb is not None:
                header = f"[第 {idx}/{total_batches} 批 | {resolved_model} | 已接收 {len(text)} 字符]\n"
                stream_cb(header + text)

        if call_mode == "cli":
            raw_output = _call_local_cli(
                cli_command=cli_command or "",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                stream_cb=batch_stream_cb if stream_cb is not None else None,
            )
        else:
            assert client is not None
            raw_output = _call_llm_with_retry(
                client=client,
                model=resolved_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                stream_cb=batch_stream_cb if stream_cb is not None else None,
            )
        batch_delete_ids, batch_reasons, batch_corrections, batch_partials = parse_llm_json(
            raw_output, valid_ids
        )
        all_delete_ids.update(batch_delete_ids)
        all_reasons.update(batch_reasons)
        all_corrections.update(batch_corrections)
        all_partials.update(batch_partials)

    if progress_cb:
        progress_cb(
            1.0,
            f"AI 分析完成：整句删 {len(all_delete_ids)} 段，局部删词 {len(all_partials)} 处，校对 {len(all_corrections)} 处",
        )

    return {
        "delete_ids": sorted(all_delete_ids),
        "reasons": all_reasons,
        "corrections": all_corrections,
        "partial_deletes": all_partials,
    }


def _classify_api_error(exc: Exception) -> str:
    """Turn OpenAI/HTTP client exceptions into clear Chinese troubleshooting hints."""
    msg = str(exc)
    low = msg.lower()
    if "401" in low or "unauthorized" in low or "api key" in low or "invalid_api_key" in low or "authentication" in low:
        return f"API Key 无效或未授权 ({msg[:240]})"
    if "404" in low or "model_not_found" in low or ("model" in low and "not found" in low):
        return f"模型名称不存在或当前渠道未开通该模型 ({msg[:240]})"
    if "timed out" in low or "timeout" in low:
        return f"请求超时，请检查网络或代理设置 ({msg[:200]})"
    if "connection" in low or "connect" in low or "dns" in low or "name or service" in low or "getaddrinfo" in low:
        return f"无法连接到 Base URL，请检查地址拼写、本地服务是否启动或网络代理 ({msg[:220]})"
    return f"接口返回异常: {msg[:260]}"


def test_ai_connectivity(
    call_mode: str = "api",
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    cli_command: Optional[str] = None,
) -> dict[str, Any]:
    """Run a lightweight connectivity & auth/binary probe for OpenAI-compatible APIs or local CLIs."""
    t0 = time.monotonic()
    if call_mode == "rules":
        return {
            "ok": True,
            "latency_ms": 0,
            "message": "本地规则引擎已就绪（无需 API Key 或网络连接，可直接开始听写与分析）。",
        }
    if call_mode == "cli":
        cmd_str = (cli_command or "").strip()
        if not cmd_str:
            return {"ok": False, "latency_ms": 0, "message": "请先选择或填写本地 CLI 命令。"}
        try:
            tokens = _split_cli_command(cmd_str)
        except ValueError as exc:
            return {"ok": False, "latency_ms": 0, "message": f"CLI 命令语法有误：{exc}"}
        if not tokens:
            return {"ok": False, "latency_ms": 0, "message": "CLI 命令不能为空。"}

        exe_name = tokens[0]
        resolved = shutil.which(exe_name)
        if not resolved:
            return {
                "ok": False,
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "message": f"未在系统 PATH 中找到可执行文件 `{exe_name}`，请确认已安装并重启终端。",
            }

        # Lightweight version/help probe (never executes arbitrary prompt payload)
        probe_out = ""
        probe_ok = False
        for flag in ("--version", "-V", "--help"):
            try:
                proc = subprocess.run(
                    [resolved, flag],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=8,
                    shell=False,
                )
                txt = (proc.stdout or proc.stderr or "").strip()
                if proc.returncode == 0 or txt:
                    probe_out = txt.splitlines()[0][:120] if txt else "可执行"
                    probe_ok = proc.returncode == 0 or flag == "--help"
                    if probe_ok:
                        break
            except subprocess.TimeoutExpired:
                return {
                    "ok": False,
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                    "message": f"已找到 `{exe_name}` ({resolved})，但版本探测超时。",
                }
            except Exception as exc:
                probe_out = str(exc)

        latency = int((time.monotonic() - t0) * 1000)
        if probe_ok:
            detail = f" · {probe_out}" if probe_out else ""
            return {
                "ok": True,
                "latency_ms": latency,
                "message": f"CLI 可用：{exe_name} ({resolved}){detail}",
            }
        return {
            "ok": False,
            "latency_ms": latency,
            "message": f"找到 `{exe_name}` ({resolved})，但探测失败：{probe_out or '非零退出'}",
        }

    # OpenAI-compatible API probe
    try:
        resolved_key, resolved_url, resolved_model = get_llm_config(api_key, base_url, model)
    except ValueError as exc:
        return {"ok": False, "latency_ms": 0, "message": str(exc)}

    if not resolved_url.startswith(("http://", "https://")):
        return {
            "ok": False,
            "latency_ms": 0,
            "message": f"Base URL 格式无效（应以 http:// 或 https:// 开头）：{resolved_url}",
        }

    try:
        client = OpenAI(api_key=resolved_key, base_url=resolved_url)
        resp = client.chat.completions.create(
            model=resolved_model,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
            temperature=0,
            timeout=15.0,
        )
        latency = int((time.monotonic() - t0) * 1000)
        used_model = getattr(resp, "model", None) or resolved_model
        return {
            "ok": True,
            "latency_ms": latency,
            "message": f"连通正常：{used_model} ({latency} ms)",
        }
    except Exception as exc:
        latency = int((time.monotonic() - t0) * 1000)
        return {
            "ok": False,
            "latency_ms": latency,
            "message": _classify_api_error(exc),
        }
