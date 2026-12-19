"""The conversation in the model's chat template, and the tool that edits it.

Open-Reasoner-Zero was trained on one exchange. Its template extends to several by repetition:

    <preamble>User: question
    Assistant: <think> ... </think> <answer> ... </answer>
    User: next question
    Assistant: <think>
"""

import re
from dataclasses import dataclass

import regex

PREAMBLE = (
    "A conversation between User and Assistant. The User asks a question, and the Assistant solves it. "
    "The Assistant first thinks about the reasoning process in the mind and then provides the User with "
    "the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within "
    "<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer "
    "here </answer>. "
)
THINK = "<think>"

TOOL_HELP = """\
[Context tool. This conversation can hold {limit} tokens. To free space, the Assistant can replace \
earlier text using a Python regex. It first finishes thinking, and then, between the think block and the answer \
block, writes:
<replace><pattern>REGEX</pattern><with>NEW TEXT</with></replace>
Inside a think or answer block this does nothing. Every match is replaced, and the Assistant is then told how it went. The regex can span lines: "." also matches \
newlines, and "^" and "$" match at each line. Begin it with (?<=^Assistant: ) to match only where a reply \
starts. \\1 in the new text inserts group 1. Leave the new text empty to delete, or write a short summary to \
compact. Only text between the first and the latest User \
turn can change. Keep the "User: " and "Assistant: " turns alternating, and keep every tag paired. \
Removing a whole think block, from its opening tag to its closing tag, is allowed. \
Use the tool only when asked to or when space is short.]

"""

ANCHOR_HINT = "Begin the regex with (?<=^Assistant: ) to match only where a reply starts"

CALL = re.compile(r"<replace>\s*<pattern>(.*?)</pattern>\s*<with>(.*?)</with>\s*</replace>", re.S)
RESULT = re.compile(r"<result>.*?</result>", re.S)
QUOTED_CALL = re.compile(  # as CALL, but not running on from an unfinished call into the next one
    r"<replace>\s*<pattern>(?:(?!<replace>\s*<pattern>).)*?</pattern>\s*<with>.*?</with>\s*</replace>", re.S
)
CALL_OR_TAG = re.compile(r"<replace>|</?(think|answer)>")
MARKER = re.compile(r"^(User|Assistant): ", re.M)
TAG = re.compile(r"</?(?:think|answer)>")
THINK_PAIR = ["<think>", "</think>"]
ANSWER_PAIR = ["<answer>", "</answer>"]


class ReplaceError(Exception):
    """The edit was refused and the context is unchanged."""


@dataclass
class Turn:
    role: str  # "User" or "Assistant"
    text: str


def _call_starts(reply: str, thinking: bool) -> list[int]:
    """Where "<replace>" occurs outside think and answer blocks. `thinking`: the reply starts in one."""
    block, starts, at = "think" if thinking else None, [], 0
    while m := CALL_OR_TAG.search(reply, at):
        at = m.end()
        if m[0] == "<replace>":
            if not block:
                starts.append(m.start())
            # Tags in the pattern of a call, even one only quoted in a think block, are not real ones.
            call = (QUOTED_CALL if block else CALL).match(reply, m.start())
            at = call.end() if call else at
        elif not m[0].startswith("</"):
            block = block or m[1]
        elif m[1] == block:
            block = None
    return starts


def find_call(reply: str, thinking: bool) -> tuple[int, str, str] | None:
    """(end, pattern, replacement) of the first complete tool call outside think and answer blocks."""
    m = next(filter(None, (CALL.match(reply, at) for at in _call_starts(reply, thinking))), None)
    if not m:
        return None
    pattern, replacement = (g[1:] if g.startswith("\n") else g for g in m.groups())
    if pattern.endswith("\n") and m[1].startswith("\n"):  # tags on their own lines
        pattern = pattern[:-1]
    return m.end(), pattern, replacement


def is_malformed_call(reply: str, thinking: bool) -> bool:
    """Whether the reply just closed such a call without following the syntax."""
    starts = _call_starts(reply, thinking)
    if not reply.rstrip().endswith("</replace>") or not starts or find_call(reply, thinking):
        return False
    openings = [m for at in starts if (m := re.compile(r"<replace>\s*<pattern>").match(reply, at))]
    if not openings:
        return True
    # "</replace>" may be part of a pattern or replacement that is still being written.
    _, closed, rest = reply[openings[-1].end() :].partition("</pattern>")
    return bool(closed) and not (re.match(r"\s*<with>", rest) and "</with>" not in rest)


def _expand(m, replacement: str) -> str:
    """Expand \\1 and \\g<name> only. Other backslashes are literal: the model writes LaTeX."""

    def group(ref):
        try:
            return m[int(ref[1])] or "" if ref[1] else m[int(ref[2]) if ref[2].isdigit() else ref[2]] or ""
        except IndexError:
            raise ReplaceError(f"the regex has no group {ref[0]}") from None

    return re.sub(r"\\([1-9]\d?)|\\g<(\w+)>", group, replacement)


def _tags(text: str) -> list[str]:
    return TAG.findall(RESULT.sub("", CALL.sub("", text)))


def _check_reply(text: str, original: str | None):
    """An edited reply must be well formed, or as it was, or as it was without its think block."""
    tags = _tags(text)
    allowed = [THINK_PAIR + ANSWER_PAIR, ANSWER_PAIR]
    if original is not None:
        before = _tags(original)
        allowed.append(before)
        if before[:2] == THINK_PAIR:
            allowed.append(before[2:])
    if tags not in allowed:
        raise ReplaceError(
            f"an Assistant turn would be left with the tags {' '.join(tags) or '(none)'}. Remove a think block "
            "whole, from <think> to its own </think>, and keep <answer> ... </answer>"
        )
    if "<think>" in tags and not text.startswith(THINK):
        raise ReplaceError('<think> must come directly after "Assistant: "')


class Context:
    """Alternating turns, starting with the user. While the model writes, its turn is the last."""

    def __init__(self, turns: list[Turn] = ()):
        self.turns = list(turns)

    def copy(self) -> "Context":
        return Context([Turn(t.role, t.text) for t in self.turns])

    def add_user(self, text: str, limit: int):
        if not self.turns:
            text = TOOL_HELP.format(limit=limit) + text
        self.turns += [Turn("User", text), Turn("Assistant", THINK)]

    @property
    def thinking(self) -> bool:
        """Whether the next reply starts inside a think block: always, except after a context edit."""
        return self.turns[-1].text == THINK

    def append(self, text: str):
        self.turns[-1].text += text

    def pieces(self) -> list[str]:
        """The template text, split where the model's own tokens start and end.

        Tokenizing each piece separately gives the prompt the same tokens every time, so its KV
        cache can be reused, and keeps the boundary after the "<think>" prefill.
        """
        out, current = [], PREAMBLE
        for i, t in enumerate(self.turns):
            current += f"{t.role}: "
            if t.role == "User":
                current += t.text + "\n"
                continue
            body = t.text
            if body.startswith(THINK):
                out.append(current + THINK)
                current, body = "", body[len(THINK) :]
            out.append(current + body)
            current = "\n" if i + 1 < len(self.turns) else ""
        out.append(current)
        return [p for p in out if p]

    def render(self) -> str:
        return "".join(self.pieces())

    def replace(self, pattern: str, replacement: str) -> int:
        """Replace all matches of `pattern`; returns how many. Raises ReplaceError, changing nothing.

        The search covers the first through the latest user turn. The preamble and the reply being
        written are outside it: the reply usually quotes the pattern and would match itself.
        """
        users = [i for i, t in enumerate(self.turns) if t.role == "User"]
        if not users:
            raise ReplaceError("the conversation is empty")
        first, last = users[0], users[-1]
        text, starts = "", []
        for t in self.turns[: last + 1]:
            starts.append(len(text))
            text += f"{t.role}: {t.text}\n"
        lo, hi = starts[first + 1] if last > first else len(text), starts[last]

        try:
            found = list(regex.compile(pattern, regex.M | regex.S).finditer(text, timeout=5))
        except regex.error as e:
            raise ReplaceError(f"invalid regex: {e}") from None
        except TimeoutError:
            raise ReplaceError("the regex took too long; use a simpler one") from None
        found = [m for m in found if m.end() > m.start()]
        if not found:
            raise ReplaceError("the regex matches nothing")
        for m in found:
            if m.start() < lo:
                raise ReplaceError(f"a match overlaps the first User turn, which cannot change. {ANCHOR_HINT}")
            if m.end() > hi:
                raise ReplaceError(f"a match overlaps the latest User turn, which cannot change. {ANCHOR_HINT}")

        # Rebuild the text between the two protected turns, remembering where kept spans came from.
        middle, kept, at = "", [], lo
        for m in found:
            kept.append((len(middle), at, m.start() - at))
            middle += text[at : m.start()] + _expand(m, replacement)
            at = m.end()
        kept.append((len(middle), at, hi - at))
        middle += text[at:hi]
        if middle == text[lo:hi]:
            raise ReplaceError("the replacement is identical to the text it replaces")

        self.turns[first + 1 : last] = self._parse(middle, kept, text, starts)
        return len(found)

    def _parse(self, middle: str, kept, text: str, starts: list[int]) -> list[Turn]:
        def origin(m):
            """Where an untouched marker was before the edit, or None if the edit wrote it."""
            for new, old, length in kept:
                if new <= m.start() and m.end() <= new + length:
                    return old + m.start() - new

        # Message text can itself contain a line like "User: ". That is not a turn, unless edited.
        quoted = {m.start() for m in MARKER.finditer(text)} - set(starts)
        markers = [(m, origin(m)) for m in MARKER.finditer(middle)]
        markers = [(m, o) for m, o in markers if o not in quoted]
        roles = [m[1] for m, _ in markers]
        if (
            not middle.endswith("\n")
            or not markers
            or markers[0][0].start() != 0
            or len(roles) % 2 == 0
            or any(r != ("Assistant", "User")[i % 2] for i, r in enumerate(roles))
        ):
            raise ReplaceError(
                "the User and Assistant turns would no longer alternate, each starting on its own line"
            )
        turns = []
        ends = [m.start() for m, _ in markers[1:]] + [len(middle)]
        for (m, old), end in zip(markers, ends):
            turn = Turn(m[1], middle[m.end() : end - 1])
            if not turn.text.strip():
                raise ReplaceError(f"a {turn.role} turn would be left empty")
            if turn.role == "Assistant":
                _check_reply(turn.text, self.turns[starts.index(old)].text if old in starts else None)
            turns.append(turn)
        return turns
