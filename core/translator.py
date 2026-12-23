"""对时间轴固定的片段做校对、翻译和译文复核。"""

import atexit
import logging
import os
import re

from .config import (
    DEFAULT_CONTEXT,
    DEFAULT_PERCENT,
    MAX_CONTEXT,
    MODELS,
    configured_percentage,
    context_percentage,
    context_size,
)
from .segmentation import MAX_WIDTH, split_segments
from .translation_blocks import (
    CORRECT,
    fit_context,
    process_blocks,
    review_instruction,
    translation_issues,
)
from .translation_blocks import (
    apply_correction as _apply_correction,
)

__all__ = [
    "DEFAULT_CONTEXT",
    "DEFAULT_PERCENT",
    "MAX_CONTEXT",
    "SubtitleTranslator",
    "context_size",
    "context_percentage",
    "configured_percentage",
    "context_span",
    "release_translation_models",
    "_apply_correction",
]

logger = logging.getLogger(__name__)
_BASIC_MODEL = None
_LLM_MODEL = None

_default_gemma_path = str(MODELS / "Gemma4-e4b" / "gemma-4-E4B-it-Q4_K_M.gguf")


def context_span(total, percent):
    """选取的总行数包含正在处理的行。None 仅供按行数调用的旧 API 使用。"""
    if percent is None:
        return None
    percent = context_percentage(percent)
    return min(total, max(2, (total * percent + 99) // 100) if percent else 1)


def release_translation_models():
    """串行队列切到独立分轨时释放已缓存的翻译模型，下次翻译再加载。"""
    global _LLM_MODEL, _BASIC_MODEL
    if _LLM_MODEL is not None:
        atexit.unregister(_LLM_MODEL.close)
        _LLM_MODEL.close()
        _LLM_MODEL = None
    _BASIC_MODEL = None


def _get_llm():
    global _LLM_MODEL
    if _LLM_MODEL is None:
        path = os.environ.get("LOCAL_GEMMA_PATH", "").strip() or _default_gemma_path
        if not os.path.isfile(path):
            raise FileNotFoundError(f"找不到模型文件: {path}\n请检查路径是否正确！")
        from llama_cpp import Llama

        _LLM_MODEL = Llama(model_path=path, n_gpu_layers=-1, n_ctx=2048, verbose=False)
        atexit.register(_LLM_MODEL.close)
    return _LLM_MODEL


def _translation_instruction(style, target_lang, custom_prompt, use_context):
    if "自定义" in style:
        tone = custom_prompt.strip()
    elif "歌词" in style or "诗意" in style:
        tone = "请像母语者一样理解歌词，保留歌词的叙事、俚语、反讽、粗口和反复，口吻自然，不为押韵或文采改变意思。"
    elif "口语" in style:
        tone = "这是影视字幕，用自然的口语表达。"
    else:
        tone = "这是专业字幕，准确翻译技术术语，同一名词的译法保持一致。"
    scope = (
        "先把整段连起来理解，弄清人称、指代和被拆开的词句，再按编号把译文分配回各行。"
        "每行承接前后句，前文和后文仅供参考，不能另外翻译。"
        if use_context
        else "仅处理当前句。"
    )
    return (
        f"{tone}\n请将原文翻译成{target_lang}。{scope}注意否定、限定、条件、数字和语气，"
        "不凭空添加或删去重复。每行只写译文，不加读音、注释或解释。"
    )


def _complete(segments, index, window, glossary, instruction, span=None):
    model = _get_llm()

    def render(before, after):
        parts = []
        if glossary:
            parts.append("【参考词表】\n" + glossary)
        if before:
            parts.append("【前文】\n" + "\n".join(before))
        if after:
            parts.append("【后文】\n" + "\n".join(after))
        return "\n\n".join([*parts, "【当前句】\n" + segments[index]["text"]])

    fitted = fit_context(model, segments, index, index + 1, window, span, instruction, 256, render)
    if fitted is None:
        raise ValueError("自定义提示词或参考词表过长，请缩短后重试。")
    user_text = fitted[0]

    response = model.create_chat_completion(
        messages=[{"role": "system", "content": instruction}, {"role": "user", "content": user_text}],
        max_tokens=128,
        temperature=0.1,
    )
    choice = response["choices"][0]
    if choice.get("finish_reason") == "length":
        return ""
    return (choice["message"].get("content") or "").strip()


class SubtitleTranslator:
    """先统一切轴，再用同一组原句分别生成各语种的字幕。"""

    def _is_noise_segment(self, text):
        clean_text = re.sub(r"[^\w]", "", text).lower()
        noise_tags = {
            "",
            "music",
            "song",
            "audio",
            "音乐",
            "歌",
            "歌曲",
            "伴奏",
            "前奏",
            "间奏",
            "尾奏",
            "掌声",
            "笑声",
            "叹气",
            "ご視聴ありがとうございました",
        }
        if clean_text in noise_tags:
            return True
        return bool(
            re.search(
                r"^(作词|作詞|作曲|编曲|編曲|演唱|后期|混音|原唱|制作人|字幕|翻译)[\s:：・]"
                r"|订阅频道|观看观看|谢谢观看|未经允许|禁止转载|请提供您需要翻译",
                text,
            )
        )

    def _split_long_segments(self, segments, max_len=MAX_WIDTH):
        valid = (seg for seg in segments if not self._is_noise_segment(seg["text"].strip()))
        return split_segments(valid, max_width=max_len, keep_groups=True)

    def prepare_segments(
        self,
        segments,
        context_window=0,
        correct_source=False,
        glossary="",
        on_progress=None,
        *,
        context_percent=None,
    ):
        lines = self._split_long_segments(segments)
        window = context_size(context_window)
        span = context_span(len(lines), context_percent)
        enabled = window > 0 if context_percent is None else context_percentage(context_percent) > 0
        if not lines or not enabled or not correct_source:
            return lines
        texts = process_blocks(
            _get_llm(), lines, window, glossary, CORRECT, correct=True, on_progress=on_progress, span=span
        )
        return [{**seg, "text": text} for seg, text in zip(lines, texts, strict=True)]

    def translate(
        self,
        segments,
        target_lang="中文",
        style="自然口语 (推荐)",
        custom_prompt="",
        enable_context=None,
        context_window=None,
        glossary="",
        correct_source=False,
        review=True,
        *,
        context_percent=None,
    ):
        """context_percent 按整份字幕计算，兼容原来的开关和行数参数。"""
        if context_window is None:
            context_window = DEFAULT_CONTEXT if enable_context else 0
        window = context_size(context_window)
        if enable_context is False or "基础机翻" in style:
            window = 0
            context_percent = 0
        lines = self.prepare_segments(
            segments, window, correct_source, glossary, context_percent=context_percent
        )
        return self.translate_prepared(
            lines,
            target_lang,
            style,
            custom_prompt,
            window,
            glossary,
            review,
            context_percent=context_percent,
        )

    def translate_prepared(
        self,
        segments,
        target_lang,
        style,
        custom_prompt="",
        context_window=0,
        glossary="",
        review=True,
        on_progress=None,
        *,
        context_percent=None,
    ):
        global _BASIC_MODEL
        if not segments:
            return []
        if "基础机翻" in style:
            if _BASIC_MODEL is None:
                import torch
                from transformers import pipeline

                _BASIC_MODEL = pipeline(
                    "translation",
                    model="Helsinki-NLP/opus-mt-en-zh",
                    device=0 if torch.cuda.is_available() else -1,
                )
            translations = []
            size = min(16, max(1, len(segments) // 20))
            for first in range(0, len(segments), size):
                batch = [seg["text"] for seg in segments[first : first + size]]
                results = _BASIC_MODEL(batch, batch_size=size)
                translations.extend(result["translation_text"] for result in results)
                if on_progress:
                    on_progress("翻译", len(translations), len(segments))
        else:
            window = context_size(context_window)
            span = context_span(len(segments), context_percent)
            instruction = _translation_instruction(
                style, target_lang, custom_prompt, window > 0 if span is None else span > 1
            )
            model = _get_llm()

            def progress(stage):
                if not on_progress:
                    return None

                def notify(done, total):
                    on_progress(stage, done, total)

                return notify

            drafts = process_blocks(
                model,
                segments,
                window,
                glossary,
                instruction,
                target=target_lang,
                on_progress=progress("翻译"),
                span=span,
            )
            for i, draft in enumerate(drafts):
                if not draft or draft.startswith(("=", "＝")):
                    drafts[i] = _complete(
                        segments, i, window, glossary, instruction + "仅输出当前句的译文。", span
                    )
            translations = drafts.copy()
            if review:
                translations = process_blocks(
                    model,
                    segments,
                    window,
                    glossary,
                    review_instruction(target_lang),
                    draft=drafts,
                    target=target_lang,
                    on_progress=progress("复核"),
                    span=span,
                )
            for i, reply in enumerate(translations):
                source = segments[i]["text"]
                issues = translation_issues(source, reply, target_lang)
                if issues and review:
                    # 单独再译，避免把相邻副歌或重复句再次抄入当前行。
                    retry = _complete(
                        segments,
                        i,
                        0,
                        glossary,
                        f"只将【当前句】翻译成{target_lang}，只输出一行译文。注意避免" + "、".join(issues),
                    )
                    if not translation_issues(source, retry, target_lang):
                        reply = retry
                    elif not translation_issues(source, drafts[i], target_lang):
                        reply = drafts[i]
                    else:
                        logger.warning("复核未通过，保留原文 %.2f 秒", segments[i]["start"])
                        reply = source
                if (
                    not reply
                    or reply.startswith(("=", "＝"))
                    or ("提供" in reply and ("翻译" in reply or "歌词" in reply))
                ):
                    reply = source
                translations[i] = " ".join(reply.split())

        return [
            {
                "start": seg["start"],
                "end": seg["end"],
                "original_text": seg["text"],
                "translated_text": translated,
            }
            for seg, translated in zip(segments, translations, strict=True)
        ]
