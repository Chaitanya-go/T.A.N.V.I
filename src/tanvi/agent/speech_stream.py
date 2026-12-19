"""
src/tanvi/agent/speech_stream.py — Turns a streaming LLM reply into speakable sentences.

Linear in the reply length: code fences and tool tags are tracked incrementally as
tokens arrive, instead of rescanning the whole reply on every token.
"""

import re
from typing import Callable, List, Optional

_SENTENCE_RE = re.compile(r"^(.*?[.!?])(?:\s+|\n+)(.*)$", re.DOTALL)
_TAG_PAIR_RE = re.compile(r"<(\w+)[^>]*>.*?</\1>", re.DOTALL)
_ANY_TAG_RE = re.compile(r"</?[^>]+>")
_SPACES_RE = re.compile(r"[ \t]+")
_TOOL_TAG_OPENERS = ("<action", "<search", "<screen", "<task")
_LONGEST_OPENER = max(len(t) for t in _TOOL_TAG_OPENERS)
CODE_NOTICE = "I have generated the code."


def clean_for_speech(text: str) -> str:
    """Strips tool tags (with their contents), stray tags and backticks; collapses spaces."""
    cleaned = _TAG_PAIR_RE.sub("", text)
    cleaned = _ANY_TAG_RE.sub("", cleaned)
    cleaned = cleaned.replace("`", "")
    cleaned = _SPACES_RE.sub(" ", cleaned)
    return cleaned.strip()


def has_unclosed_tag(text: str) -> bool:
    """True if a '<' is still waiting for its '>' (a tag is mid-stream)."""
    return "<" in _ANY_TAG_RE.sub("", text)


def should_defer_speech(full_response: str) -> bool:
    """True once the reply contains a tool tag, so nothing is promised before the tool runs."""
    lower = full_response.lower()
    return any(tag in lower for tag in _TOOL_TAG_OPENERS)


class SpeechStream:
    """
    Incremental sentence splitter for one LLM step.

    feed() each token; complete sentences go to `on_sentence` immediately, or are held in
    `deferred` once a tool call appears (XML tag in the text, or a native tool call
    reported by `tool_calls_seen`). Call flush() at the end of the step.
    """

    def __init__(
        self,
        on_sentence: Optional[Callable[[str], None]],
        tool_calls_seen: Callable[[], bool] = lambda: False,
        on_code_notice: Optional[Callable[[str], None]] = None,
        defer_all: bool = False,
    ):
        self.on_sentence = on_sentence
        self.tool_calls_seen = tool_calls_seen
        self.on_code_notice = on_code_notice
        self.defer_all = bool(defer_all)
        self._parts: List[str] = []
        self._length = 0
        self._tail = ""            # last few chars, to catch fences/tags split across tokens
        self._fence_count = 0
        self._tag_seen = False
        self.in_code_block = False
        self.sentence_buffer = ""
        self.deferred: List[str] = []

    @property
    def full_response(self) -> str:
        return "".join(self._parts)

    def _deferring(self) -> bool:
        return self.defer_all or self._tag_seen or bool(self.tool_calls_seen())

    def _scan(self, token: str):
        """Updates fence count and tool-tag flag using only the new token plus a short tail."""
        window = self._tail + token
        # Count fences that end inside the new token (non-overlapping, left to right).
        start, carry = 0, len(self._tail)
        while True:
            j = window.find("```", start)
            if j < 0:
                break
            if j + 3 > carry:
                self._fence_count += 1
            start = j + 3
        if not self._tag_seen and any(t in window.lower() for t in _TOOL_TAG_OPENERS):
            self._tag_seen = True
        keep = max(2, _LONGEST_OPENER - 1)
        # Never let a counted fence's backticks be recounted from the tail.
        tail_from = max(len(window) - keep, start)
        self._tail = window[tail_from:]

    def _emit(self, sentence: str):
        if self._deferring():
            self.deferred.append(sentence)
        elif self.on_sentence:
            self.on_sentence(sentence)

    def feed(self, token: str):
        self._parts.append(token)
        self._length += len(token)
        self._scan(token)

        if self._fence_count % 2 == 1 and not self.in_code_block:
            self.in_code_block = True
            self._emit(CODE_NOTICE)
            if self.on_code_notice:
                self.on_code_notice(CODE_NOTICE)
            self.sentence_buffer = ""
        elif self._fence_count % 2 == 0 and self.in_code_block:
            self.in_code_block = False

        if self.in_code_block or not self.on_sentence:
            return

        self.sentence_buffer += token
        m = _SENTENCE_RE.search(self.sentence_buffer)
        while m:
            complete = m.group(1).strip()
            self.sentence_buffer = m.group(2)
            if has_unclosed_tag(complete):
                self.sentence_buffer = complete + " " + self.sentence_buffer
                break
            clean = clean_for_speech(complete)
            if clean:
                self._emit(clean)
            m = _SENTENCE_RE.search(self.sentence_buffer)

    def flush(self):
        """Speaks held-back sentences and any unfinished last sentence."""
        if not self.on_sentence:
            return
        for sentence in self.deferred:
            self.on_sentence(sentence)
        self.deferred = []
        if self.sentence_buffer.strip():
            rest = clean_for_speech(self.sentence_buffer)
            if rest and not self.in_code_block:
                self.on_sentence(rest)
        self.sentence_buffer = ""
