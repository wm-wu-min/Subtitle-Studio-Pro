"""按 Whisper 词时间戳划分字幕。每个输入片段独立切分，保留原文和停顿。"""

import math
import re
from dataclasses import dataclass
from unicodedata import east_asian_width

MAX_WIDTH = 40  # 半角字符数，约 20 个汉字或假名
MAX_SECONDS = 6.0
PAUSE_SECONDS = 0.7
_PUNCTUATION = "，。、；：？！,.!?;:…"
# 没有词时间戳时，优先把带撇号的西文单词、数字和结尾标点留在一起。
_FALLBACK_WORD = re.compile(r"\s*(?:[a-zA-ZÀ-ɏ0-9]+(?:[’'-][a-zA-ZÀ-ɏ0-9]+)*|\S)[，。、；：？！,.!?;:…]*")


@dataclass(frozen=True)
class _Word:
    text: str
    start: float
    end: float


def _width(text):
    return sum(2 if east_asian_width(c) in "WF" else 1 for c in text)


def _interpolate(text, start, end, max_width):
    """仅在词时间不可用或单个词块过长时，按字符位置插值。"""

    def time_at(pos):
        return start + (end - start) * pos / len(text)

    for match in _FALLBACK_WORD.finditer(text):
        if _width(match.group().strip()) <= max_width:
            yield _Word(match.group(), time_at(match.start()), time_at(match.end()))
        else:
            # 超长英文连写或重复标点也要能继续切分。
            start_at = match.start()
            for i in range(start_at, match.end()):
                if not text[i].isspace():
                    yield _Word(text[start_at : i + 1], time_at(start_at), time_at(i + 1))
                    start_at = i + 1


def _aligned_words(segment, text):
    # 只用 words 定位，不用它覆盖原文。部分模型会吞掉空格或漏词。
    positions = [i + 1 for i, c in enumerate(text) if not c.isspace()]
    words = []
    index = offset = 0
    for item in segment.get("words") or ():
        token = "".join(item.get("word", "").split())
        if not token:
            continue
        index += len(token)
        if index > len(positions):
            return []
        stop = positions[index - 1]
        piece = text[offset:stop]
        if "".join(piece.split()) != token:
            return []
        try:
            start, end = float(item["start"]), float(item["end"])
        except (KeyError, TypeError, ValueError):
            return []
        if not (0 <= start <= end < math.inf) or (words and start < words[-1].end - 0.001):
            return []
        # Whisper 会把 I'm、专有名词等拆成多个词元。恢复完整单词再选断点。
        if words and (
            (re.search(r"[A-Za-z0-9'’]$", words[-1].text) and re.match(r"[A-Za-z0-9'’]", piece))
            or piece[0] in "ーゃゅょぁぃぅぇぉャュョァィゥェォ"
            or (words[-1].text[-1] in ".," and piece[0].isdigit() and words[-1].text[0].isdigit())
        ):
            previous = words.pop()
            piece = previous.text + piece
            start = previous.start
        words.append(_Word(piece, start, end))
        offset = stop
    if offset != len(text) or not words or words[-1].end <= words[0].start:
        return []
    return words


def _break_cost(left, right):
    """优先在标点、句间停顿和词界处换行，避免从英文单词中间断开。"""
    if left.text[-1] in _PUNCTUATION or right.start - left.end >= 0.15:
        return 0
    if right.text[0] in _PUNCTUATION:
        return 3
    if right.text.startswith(" "):
        if left.text[-1].isascii() and right.text.lstrip()[0].isupper():
            return 0.1
        return 0.4
    if left.text[-1].isascii() and right.text[0].isascii():
        return 3
    return 0.8


def _split_phrase(words, max_width, max_seconds):
    # 从后往前选断点，兼顾下一行的长度，避免把短尾巴硬塞回上一行。
    n = len(words)
    costs = [math.inf] * n + [0.0]
    cuts = [n] * n
    for i in range(n - 1, -1, -1):
        width = 0
        for j in range(i, n):
            width += _width(words[j].text.lstrip() if j == i else words[j].text)
            duration = words[j].end - words[i].start
            if width > max_width or (duration > max_seconds and j > i):
                break
            if duration <= 0:
                continue
            # 拉长的单个唱词保留完整时间，不伪造重复歌词。
            fullness = min(1, max(width / max_width, duration / max_seconds))
            cost = costs[j + 1] + 1 + (1 - fullness) ** 2
            if j + 1 < n:
                cost += _break_cost(words[j], words[j + 1])
            if cost < costs[i]:
                costs[i], cuts[i] = cost, j + 1

    if not math.isfinite(costs[0]):
        # 连续很多个词被挤在同一时间点，无法组成有时长的字幕。
        text = "".join(w.text for w in words).strip()
        start, end = words[0].start, words[-1].end
        if end > start:
            yield from _split_phrase(
                list(_interpolate(text, start, end, max_width)), max_width, max_seconds
            )
        return

    i = 0
    while i < n:
        stop = cuts[i]
        yield {
            "text": "".join(w.text for w in words[i:stop]).strip(),
            "start": words[i].start,
            "end": words[stop - 1].end,
        }
        i = stop


def split_segments(segments, max_width=MAX_WIDTH, max_seconds=MAX_SECONDS, keep_groups=False):
    if max_width < 2 or max_seconds <= 0:
        raise ValueError("字幕宽度至少为 2，时长必须为正数")
    result = []
    for group, segment in enumerate(segments):
        first = len(result)
        text = " ".join(segment["text"].split())
        if not text:
            continue
        words = _aligned_words(segment, text)
        if not words:
            start, end = max(0.0, float(segment["start"])), float(segment["end"])
            if not (start < end < math.inf):
                continue
            words = list(_interpolate(text, start, end, max_width))

        phrase = []
        remaining_width = _width(text)
        phrase_width = 0
        for word in words:
            if phrase and phrase[-1].end > phrase[0].start and word.end > word.start:
                gap = word.start - phrase[-1].end
                # 日语和中文歌词的句间空格即使只伴随短暂停顿，也常表示下一句。
                spaced = word.text.startswith(" ") and east_asian_width(word.text.lstrip()[0]) in "WF"
                # 短称呼、助词等不要因微小停顿独立成行。
                if gap >= PAUSE_SECONDS or (
                    spaced
                    and gap >= 0.18
                    and min(remaining_width, phrase_width) >= 12
                    and word.start - phrase[0].start >= 1
                ):
                    result.extend(_split_phrase(phrase, max_width, max_seconds))
                    phrase = []
                    phrase_width = 0
            phrase_width += _width(word.text)
            remaining_width -= _width(word.text)
            token = word.text.strip()
            if _width(token) > max_width or (
                word.end - word.start > max_seconds and (" " in token or _width(token) > len(token))
            ):
                phrase.extend(_interpolate(word.text, word.start, word.end, max_width))
            else:
                phrase.append(word)
        result.extend(_split_phrase(phrase, max_width, max_seconds))
        if keep_groups and len(result) - first > 1:
            for line in result[first:]:
                line["group"] = group

    # 对重叠的识别段收短上一行，避免播放器同时显示两组字幕。
    for prev, cur in zip(result, result[1:]):
        if prev["end"] > cur["start"]:
            boundary = max(prev["start"] + 0.01, cur["start"])
            prev["end"] = cur["start"] = boundary
            cur["end"] = max(cur["end"], boundary + 0.01)
    return result
