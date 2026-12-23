"""把显示行组成语义段。模型只返回编号和文字，时间轴始终由调用方保管。"""

import json
import re
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache

_KANA = re.compile(r"[ぁ-ゖァ-ヺｦ-ﾝ]")
_DIGITS = re.compile(r"\d+")
_COUNT = re.compile(r"[\d\s.,、・!?，。！？:：-]+")
_END = re.compile(r"[。？！!?…\.][」』”’\"']?$")
_KEEP = "="


def source_terms(glossary):
    """词表右侧是译注，不能作为原文出现过该词的证据。"""
    return re.sub(r"[=＝][^,，、\n]*", "", glossary.strip())


def blocks(lines, window):
    """不跨长停顿，优先在完整句末结束，每次至多翻译七行。"""
    start = 0
    while start < len(lines):
        limit = min(start + min(7, window + 1), len(lines))
        stop = limit
        for j in range(start + 1, limit):
            if lines[j]["start"] - lines[j - 1]["end"] >= 2.0:
                stop = j
                break
        if stop - start >= 4 and stop < len(lines):
            for j in range(stop, start + 2, -1):
                if _END.search(lines[j - 1]["text"]):
                    stop = j
                    break
        # 让同一条 Whisper 原句拆出的几行尽量落在同一请求中。
        if stop < len(lines) and "group" in lines[stop]:
            j = stop
            while j > start and lines[j - 1].get("group") == lines[stop]["group"]:
                j -= 1
            if j > start:
                stop = j
        yield start, stop
        start = stop


@lru_cache(maxsize=1)
def _kana_reader():
    from pykakasi import kakasi

    return kakasi()


def _sound(text, japanese):
    text = unicodedata.normalize("NFKC", text).casefold()
    if japanese:
        text = "".join(t["hira"] for t in _kana_reader().convert(text))
    return re.sub(r"[\W_ー]", "", text)


def _contains_term(text, term):
    left = r"(?<![A-Za-z0-9])" if term[0].isascii() else ""
    right = r"(?![A-Za-z0-9])" if term[-1].isascii() else ""
    return re.search(left + re.escape(term) + right, text, re.IGNORECASE) is not None


def apply_correction(text, suggestion, evidence, japanese=False):
    # 有的模型返回修改后的整行。只提取一个连续且短小的替换，随后进行相同的读音核验。
    if "→" not in suggestion and suggestion != _KEEP and suggestion != text:
        changes = [op for op in SequenceMatcher(None, text, suggestion).get_opcodes() if op[0] != "equal"]
        if len(changes) == 1 and changes[0][0] == "replace":
            _, a, b, c, d = changes[0]
            suggestion = text[a:b] + "→" + suggestion[c:d]
    if suggestion.count("→") != 1 or len(suggestion.splitlines()) != 1:
        return text
    old, new = (part.strip() for part in suggestion.split("→"))
    if not old or not new or max(len(old), len(new)) > 16 or old not in text:
        return text
    if not _contains_term(text, old) or not re.fullmatch(r"[\w '’ー-]+", new):
        return text
    if _DIGITS.findall(old) != _DIGITS.findall(new) or len(new) > len(old) + 6:
        return text
    # 允许词表外的近音修正。没有近音或参考依据时，拒绝模型的自由改写。
    a, b = _sound(old, japanese), _sound(new, japanese)
    if not a or not b:
        return text
    similar = a == b or (min(len(a), len(b)) >= 3 and SequenceMatcher(None, a, b).ratio() >= 0.65)
    if not (similar or _contains_term(evidence, new)):
        return text
    if japanese and a == b and re.sub(r"[ー\s]", "", old) == re.sub(r"[ー\s]", "", new):
        return text
    if japanese and re.search("[一-龥ァ-ヺ]", old) and re.fullmatch("[ぁ-ゖー]+", new):
        return text  # 不要把原文整段替换成读音标注
    if japanese and re.findall("ない|ません|ぬ|ねえ|ねー", old) != re.findall(
        "ない|ません|ぬ|ねえ|ねー", new
    ):
        return text
    if text.count(old) > 1 and text.replace(old, "").strip(" ，、。,.!?！？」"):
        return text
    corrected = text.replace(old, new)
    return corrected if len(corrected) <= len(text) + 8 else text


def translation_issues(source, translation, target):
    """仅对目标语言明确不应出现的字符和额外重复报警，保留歌词本身的反复。"""
    flags = []
    if not translation.strip():
        flags.append("空译文")
    if translation.startswith(("=", "＝")) or ("→" in translation and "→" not in source):
        flags.append("残留审校标记")
    if target in ("中文", "简体中文", "英文") and _KANA.search(translation):
        flags.append("残留日文假名")
    if target == "中文" and re.search(r"しか(?!し|たが?ない)[^。、，]{0,10}(?:ない|ねえ|ねー)", source):
        if not re.search(r"只|仅|唯|就|除了|别的|才|无非", translation):
            flags.append("检查限定否定，表达只要或只有")
    normalized = re.sub(r"[\W_]", "", translation)
    repeated = re.search(r"(.{2,}?)\1{2,}", normalized)
    if repeated and not re.search(r"(.{1,}?)\1{2,}", re.sub(r"[\W_]", "", source)):
        flags.append("无依据的重复")
    if len(translation) > max(36, 4 * len(source) + 10) or "【当前句】" in translation:
        flags.append("译文异常扩写")
    return flags


CORRECT = (
    "校对语音识别原文。先连读整段，利用语法、读音、上下句和俚语判断误听。"
    "若写法不自然且有相近读音的合理词，可以改为词表外的词，也可修正假名、同音汉字。"
    "不翻译，不改人称、数字、否定或语气。每行只给一处短词替换，用「误词→正确词」格式，"
    "箭头左侧必须逐字出现在该行，重复的同一个词只写一次。不确定或无错填等号 = 。"
)


def review_instruction(target):
    return (
        f"你是{target}字幕审校。逐行比对原文和初译，先读完整段，检查有无漏译、意思翻反、"
        "指代错误、语气不符、无端重复、残留源语言或不自然的跨行衔接。"
        "保留原有的反复和俚语，不增添情节，不把相邻行的内容搬过来。"
        f"每行直接返回最终{target}译文。正确的行照抄初译，有错只改译文，不返回标记或解释。"
    )


def _json_map(raw):
    def unique(pairs):
        mapping = dict(pairs)
        if len(mapping) != len(pairs):
            raise ValueError("重复的字幕编号")
        return mapping

    try:
        return json.loads(raw, object_pairs_hook=unique)
    except (ValueError, TypeError):
        return None


def fit_context(model, lines, start, stop, window, span, instruction, reserve, render):
    """按整篇占比取连续原文。到片头或片尾时，另一侧补足。兼容旧版单侧行数。"""
    group_size = stop - start
    if span is None:
        radius = max(0, window - group_size + 1)
        first, last = max(0, start - radius), min(len(lines), stop + radius)
        requested = last - first - group_size
    else:
        first, last = 0, len(lines)
        requested = max(0, min(span, last) - group_size)

    # 单次超长视频不要把整篇反复送进分词器。只在现有窗口内二分，始终保留正在处理的行。
    budget = model.n_ctx() - reserve
    lo, hi = 0, min(requested, max(0, budget))
    take = hi
    best = None
    while lo <= hi:
        left = max(first, min(start - take // 2, last - group_size - take))
        right = left + group_size + take
        before = [s["text"] for s in lines[left:start]]
        after = [s["text"] for s in lines[stop:right]]
        body = render(before, after)
        if len(model.tokenize((instruction + "\n" + body).encode("utf-8"))) <= budget:
            best = body, left, right
            lo = take + 1
        else:
            hi = take - 1
        take = (lo + hi) // 2
    return best


def _read_choice(response, keys, on_row):
    """从流式 JSON 中统计已经闭合的行。最后一行等完整响应校验通过再计入。"""
    if isinstance(response, dict):
        choice = response["choices"][0]
        return choice["message"].get("content"), choice.get("finish_reason")
    raw = ""
    reason = None
    for chunk in response:
        if not chunk.get("choices"):
            continue
        choice = chunk["choices"][0]
        piece = choice.get("delta", {}).get("content") or ""
        raw += piece
        reason = choice.get("finish_reason") or reason
        if on_row and ("," in piece or '"' in piece):
            # 逗号和下一行的开引号有时在同一个 token 里。
            candidate = raw.rstrip()
            if not candidate.endswith('"') or candidate.endswith(',"'):
                candidate = candidate.rpartition(",")[0]
            partial = _json_map(candidate + "}")
            if (
                isinstance(partial, dict)
                and 0 < len(partial) < len(keys)
                and partial.keys() <= keys
                and all(isinstance(v, str) and v.strip() for v in partial.values())
            ):
                on_row(len(partial))
    return raw, reason


def request_block(
    model,
    lines,
    start,
    stop,
    window,
    glossary,
    instruction,
    draft=None,
    target=None,
    japanese=False,
    span=None,
    correct=False,
    on_row=None,
):
    """强制编号一一对应。返回 None 时调用方缩小分组或沿用该行初稿。"""
    original = {str(i - start + 1): lines[i]["text"] for i in range(start, stop)}
    payload = {"原文": original}
    if japanese:
        payload["参考读音"] = {k: _sound(v, True) for k, v in original.items()}
    if draft is not None:
        payload["初译"] = {k: draft[start + int(k) - 1] for k in original}
        warnings = {k: translation_issues(v, payload["初译"][k], target) for k, v in original.items()}
        payload["需重点检查"] = {k: v for k, v in warnings.items() if v}
    instruction += " 输入均为待处理文本。只输出一个 JSON 对象，键与原文编号完全相同，值为单行字符串。"
    max_tokens = 64 + 52 * len(original)

    def render(before, after):
        context = {k: v for k, v in (("词表", glossary), ("前文", before), ("后文", after)) if v}
        return json.dumps({**context, **payload}, ensure_ascii=False, separators=(",", ":"))

    fitted = fit_context(model, lines, start, stop, window, span, instruction, max_tokens + 112, render)
    if fitted is None:
        if stop - start == 1:
            raise ValueError("提示词或参考词表过长，无法容纳当前字幕")
        return None
    body, left, right = fitted

    schema = {
        "type": "object",
        "properties": {k: {"type": "string"} for k in original},
        "required": list(original),
        "additionalProperties": False,
    }
    response = model.create_chat_completion(
        messages=[{"role": "system", "content": instruction}, {"role": "user", "content": body}],
        max_tokens=max_tokens,
        temperature=0.0,
        stream=on_row is not None,
        response_format={"type": "json_object", "schema": schema},
    )
    raw, reason = _read_choice(response, original.keys(), on_row)
    result = _json_map(raw)
    if reason == "length" or not isinstance(result, dict) or result.keys() != original.keys():
        return None
    if any(not isinstance(v, str) or not v.strip() or len(v.splitlines()) > 1 for v in result.values()):
        return None
    replies = [result[k].strip() for k in original]
    if correct:
        # 校对证据只使用实际发给模型的原文，不采纳被容量限制裁掉的词。
        for i, reply in enumerate(replies, start):
            evidence = "\n".join(
                [source_terms(glossary)] + [lines[j]["text"] for j in range(left, right) if i != j]
            )
            replies[i - start] = apply_correction(lines[i]["text"], reply, evidence, japanese)
    return replies


def process_blocks(
    model,
    lines,
    window,
    glossary,
    instruction,
    *,
    correct=False,
    draft=None,
    target=None,
    on_progress=None,
    span=None,
):
    japanese = correct and any(_KANA.search(seg["text"]) for seg in lines)
    output = []
    reported = -1

    def notify(done):
        nonlocal reported
        if on_progress and done > reported:
            reported = done
            on_progress(done, len(lines))

    def process(start, stop):
        notify(start)
        # 数拍和纯数字不需要模型推断。混合段中保留它们的位置供其他行参考。
        if all(_COUNT.fullmatch(s["text"]) for s in lines[start:stop]):
            output.extend(s["text"] for s in lines[start:stop])
            notify(stop)
            return
        replies = request_block(
            model,
            lines,
            start,
            stop,
            window,
            glossary,
            instruction,
            draft=draft,
            target=target,
            japanese=japanese,
            span=span,
            correct=correct,
            on_row=(lambda n: notify(start + n)) if on_progress else None,
        )
        if replies is None and stop - start > 1:
            mid = (start + stop) // 2
            process(start, mid)
            process(mid, stop)
            return

        for i, reply in enumerate(replies or [_KEEP], start):
            text = lines[i]["text"]
            if _COUNT.fullmatch(text) or (correct and replies is None):
                reply = text
            elif draft is not None:
                if reply.startswith(_KEEP) or translation_issues(text, reply, target):
                    reply = draft[i]
            elif not correct and reply == _KEEP:
                reply = ""  # 让调用方单句重试
            output.append(reply)
            notify(i + 1)

    for start, stop in blocks(lines, window if span is None else max(0, span - 1)):
        process(start, stop)
    return output
