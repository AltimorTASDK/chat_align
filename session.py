"""One conversation: reply in parallel, score the replies, train on the scores, edit the context, save."""

import json
import os
import re
import threading
import time
from functools import partial
from pathlib import Path

import torch

from context import CALL, Context, ReplaceError, Turn, find_call, is_malformed_call
from engine import CONTEXT, Branch, Cancelled, Engine, Sampling
from train import Trainer, new_adapter, write_adapter

JUDGE = (
    "Grade your last reply above strictly, from 0.0 to 10.0. Look for mistakes first: anything incorrect, "
    "anything unclear, repeated, or longer than needed, any bullshit, or anything you just plain don't like. "
    "The User might specifically request a change in judge criteria. Listen to him if you feel like it. "
    "Take points off for each. 5 is an ordinary reply, 8 is very good, and 10 means that nothing at all could "
    "be improved. If the reply edits the context, judge whether the edit saves space and keeps what matters. "
    "Think briefly, then give only the number, with one decimal, in <answer> </answer>."
)
CUT_OFF = "(Your reply hit the length limit and was cut off before it was finished.) "
JUDGE_TOKENS = 1024
MIN_REPLY = 64
MAX_EDITS = 8  # context edits per user turn


class ContextFull(Exception):
    pass


def reply_stop(text: str, thinking: bool) -> int | None:
    """End a reply at a context edit, or where the model starts writing the user's next turn."""
    at = text.find("\nUser:", max(0, len(text) - 64))
    if at >= 0:
        return at
    if "</replace>" in text[-48:]:
        if call := find_call(text, thinking):
            return call[0]
        if is_malformed_call(text, thinking):
            return len(text.rstrip())
    return None


def judge_stop(text: str) -> int | None:
    at = text.find("\nUser:", max(0, len(text) - 64))
    if at >= 0:
        return at
    if "</answer>" in text[-48:] and "</think>" in text:
        return len(text)
    return None


def parse_score(text: str) -> float | None:
    """The number in the answer after the thinking, if it is on the scale."""
    _, thought, rest = text.partition("</think>")
    answers = re.findall(r"<answer>(.*?)(?:</answer>|$)", rest, re.S)
    number = re.search(r"-?\d+(?:\.\d+)?", answers[-1]) if thought and answers else None
    score = float(number[0]) if number else -1.0
    return score if 0 <= score <= 10 else None


class Session:
    """Runs on one worker thread. The interface reads the public attributes from another."""

    def __init__(self, directory: Path, choices: int, sampling: Sampling, alpha: float, lr: float, max_tokens: int):
        self.directory = directory
        self.choices, self.sampling, self.alpha, self.lr = choices, sampling, alpha, lr
        self.max_tokens = max_tokens
        self.context, self.events = Context(), []
        self.status, self.note, self.used = "", "", 0
        self.live: list[Branch] = []
        self.live_kind = "reply"
        self.cancel = threading.Event()
        self.saving: threading.Thread | None = None
        self.dirty = False  # trained since the last save
        self._load_text()

    # -- storage

    def _load_text(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "context.json"
        if path.exists():
            self.context = Context([Turn(**t) for t in json.loads(path.read_text("utf-8"))])
        path = self.directory / "transcript.jsonl"
        if path.exists():
            self.events = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]

    def load_model(self):
        self.status = "loading the model (the first run also compiles GPU kernels for a few minutes)"
        adapter, optimizer = self.directory / "adapter.gguf", self.directory / "optimizer.pt"
        if not adapter.exists():
            self._replace(adapter, lambda p: write_adapter(p, new_adapter()))
        self.engine = Engine(adapter, self.choices, self.sampling)
        self.trainer = Trainer(self.engine.tensors, self.engine.gguf, self.lr)
        if optimizer.exists():
            self.trainer.load_optimizer(torch.load(optimizer, map_location="cuda:0", weights_only=True))
        # Windows pages GPU memory to RAM instead of failing, which is many times slower than
        # training in smaller pieces. Make torch stop at what is really free.
        free, total = torch.cuda.mem_get_info()
        usable = torch.cuda.memory_reserved() + free - (256 << 20)
        torch.cuda.set_per_process_memory_fraction(min(1.0, max(usable, 1 << 30) / total))
        self.judge, self.judge_cut = (
            self.engine.tokenize(f"\nUser: {note}{JUDGE}\nAssistant: <think>") for note in ("", CUT_OFF)
        )
        self.used = len(self.tokens())
        self.status = ""

    @staticmethod
    def _replace(path: Path, write):
        temporary = path.with_name(path.name + ".tmp")
        write(temporary)
        os.replace(temporary, path)

    def save(self, events: list[dict]):
        turns = [vars(t) for t in self.context.turns]
        text = json.dumps(turns, ensure_ascii=False, indent=1)
        self._replace(self.directory / "context.json", lambda p: p.write_text(text, "utf-8"))
        if events:
            with open(self.directory / "transcript.jsonl", "a", encoding="utf-8") as f:
                f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in events)
        if not self.dirty:
            return
        self.finish_saving()
        arrays, state = self.trainer.arrays(), self.trainer.optimizer.state_dict()
        state["state"] = {
            k: {n: t.to("cpu", copy=True) if torch.is_tensor(t) else t for n, t in s.items()}
            for k, s in state["state"].items()
        }

        def write():
            try:
                self._replace(self.directory / "adapter.gguf", lambda p: write_adapter(p, arrays))
                self._replace(self.directory / "optimizer.pt", lambda p: torch.save(state, p))
            except Exception as e:
                self.dirty = True  # try again after the next turn
                self.note = f"could not save the weights: {e}"

        self.dirty = False
        self.saving = threading.Thread(target=write)
        self.saving.start()

    def finish_saving(self):
        if self.saving:
            self.saving.join()

    # -- conversation

    def tokens(self) -> list[int]:
        return [t for piece in self.context.pieces() for t in self.engine.tokenize(piece)]

    def warm(self, cancelled):
        """Cache the context while the user types, so that the next reply starts at once."""
        if self.context.turns:
            self.engine.prefill(self.tokens(), cancelled)

    def send(self, text: str):
        """Answer a user message. If that fails or is cancelled, the context is as before."""
        before, recorded = self.context.copy(), len(self.events)
        self.cancel.clear()
        self.note = ""
        self.context.add_user(text, CONTEXT)
        self.events.append({"type": "user", "text": self.context.turns[-2].text})
        tried = set()
        try:
            for edits in range(MAX_EDITS + 1):
                prompt = self.tokens()
                self.used = len(prompt)
                try:
                    reply = self._reply(prompt)
                except ContextFull as e:
                    if not edits:
                        raise
                    self.note = str(e)
                    break
                thinking = self.context.thinking
                self.context.append(reply)
                self.used = len(self.tokens())
                event = self._edit(reply, thinking)
                if not event:
                    if CALL.search(reply):
                        self.note = "a context edit inside <think> or <answer> was ignored"
                    break
                call = event.get("pattern"), event.get("with")
                if not event["ok"] and call in tried:
                    self.note = "turn ended: the model repeated a context edit that fails"
                    break
                tried.add(call)
        except BaseException:
            self.context = before
            del self.events[recorded:]
            self.engine.reset()
            self.used = len(self.tokens())
            self.save([])
            raise
        finally:
            self.live, self.status = [], ""
        self.save(self.events[recorded:])

    def _edit(self, reply: str, thinking: bool) -> dict | None:
        """Run the context edit that the reply ends with, if any, and show the model the result."""
        ok = False
        call = find_call(reply, thinking)
        if call and call[0] == len(reply):
            _, pattern, replacement = call
            event = {"type": "edit", "pattern": pattern, "with": replacement}
            try:
                n = self.context.replace(pattern, replacement)
                self.used, ok = len(self.tokens()), True
                result = f"Replaced {n} match{'es' * (n > 1)}. The context now has {self.used} of {CONTEXT} tokens."
            except ReplaceError as e:
                result = f"Error: {e}. Nothing was changed."
        elif is_malformed_call(reply, thinking):
            event = {"type": "edit"}
            result = (
                "Error: the form is <replace><pattern>REGEX</pattern><with>NEW TEXT</with></replace>. Nothing was changed."
            )
        else:
            return None
        self.context.append(f"\n<result>{result}</result>\n")
        self.used = len(self.tokens())
        self.events.append({**event, "ok": ok, "result": result})
        return self.events[-1]

    def _budget(self, prompt: int) -> tuple[int, int]:
        """Tokens for each reply and each judgement, so that all of them fit in the cache."""
        each = (self.engine.cells - prompt) // self.choices - len(self.judge_cut) - 32
        judge = min(JUDGE_TOKENS, each // 4)
        reply = min(self.max_tokens, each - judge, CONTEXT - prompt)
        if reply < MIN_REPLY or judge < MIN_REPLY:
            raise ContextFull(
                f"The context is full: {prompt} of {CONTEXT} tokens leave no room for {self.choices} replies. "
                "Send a shorter message, use a smaller -n, or shorten context.json by hand."
            )
        return reply, judge

    def _run(self, kind: str, branches: list[Branch]):
        self.live, self.live_kind = branches, kind
        start = time.perf_counter()

        def on_step():
            n = sum(b.sampled for b in branches)
            rate = n / (time.perf_counter() - start)
            running = sum(not b.finish for b in branches)
            self.status = f"{kind}: {running} of {len(branches)} running, {n} tokens, {rate:.0f} tok/s"

        self.engine.run(branches, on_step, self.cancel.is_set)

    def _reply(self, prompt: list[int]) -> str:
        """Generate the replies, score them, train on the scores, and return the best reply."""
        limit, judge_limit = self._budget(len(prompt))
        self.status = "reading the context"
        if not self.engine.prefill(prompt[:-1], self.cancel.is_set):
            raise Cancelled
        replies = self.engine.fork(prompt[-1], limit, partial(reply_stop, thinking=self.context.thinking))
        self._run("reply", replies)
        scores, judgements, trained = [None] * len(replies), [""] * len(replies), None
        if self.choices > 1:
            scores, judgements = self._judge(replies, judge_limit)
            trained = self._train(prompt, replies, scores)
        # Prefer a finished reply to a truncated one, among equal scores.
        best = max(
            range(len(replies)),
            key=lambda i: (-1 if scores[i] is None else scores[i], replies[i].finish != "length", bool(replies[i].text)),
        )
        if not replies[best].text.strip():
            raise RuntimeError("the best reply is empty; try again")
        self.events.append(
            {
                "type": "reply",
                "text": replies[best].text,
                "chosen": best,
                "candidates": [
                    {"text": r.text, "finish": r.finish, "score": s, "judgement": j}
                    for r, s, j in zip(replies, scores, judgements)
                ],
                "trained": trained,
            }
        )
        return replies[best].text

    def _judge(self, replies: list[Branch], limit: int) -> tuple[list[float | None], list[str]]:
        """Ask for a score after each reply. The judge continues the reply's own sequence, so it
        reads the conversation and the reply from the cache."""
        judges = [
            self.engine.extend(r, self.judge_cut if r.finish == "length" else self.judge, limit, judge_stop)
            for r in replies
        ]
        self._run("judge", judges)
        texts = [j.text for j in judges]
        # If no usable score came out, end the thinking and have the model fill in the answer.
        late = [i for i, t in enumerate(texts) if parse_score(t) is None]
        if late:
            forced = []
            for i in late:
                opening = ("" if "</think>" in texts[i] else " </think>") + " <answer> Score out of ten:"
                texts[i] += opening
                forced.append(self.engine.extend(judges[i], self.engine.tokenize(opening), 16, judge_answer_stop))
            self._run("judge", forced)
            for i, b in zip(late, forced):
                texts[i] += b.text
        return [parse_score(t) for t in texts], texts

    def _train(self, prompt: list[int], replies: list[Branch], scores: list[float | None]) -> dict | None:
        # Equal replies would pull the same weights in opposite directions, leaving only rounding
        # noise, which Adam can amplify. Train on each distinct reply once, with its mean score.
        by_reply = {}
        for r, s in zip(replies, scores):
            if s is not None and r.ids:
                by_reply.setdefault(tuple(r.ids), []).append(s)
        ids = [list(i) for i in by_reply]
        rewards = [sum(s) / len(s) for s in by_reply.values()]
        if len(set(rewards)) < 2:
            self.note = "no training: the replies or their scores do not differ"
            return None
        self.status = f"training on {sum(map(len, ids))} tokens"
        self.engine.synchronize()
        start = time.perf_counter()
        try:
            stats = self.trainer.step(prompt, ids, rewards, self.alpha)
        except (torch.OutOfMemoryError, FloatingPointError) as e:
            self.note = f"no training: {str(e).splitlines()[0]}"
            return None
        self.engine.reset()
        self.dirty = True
        return {k: stats[k] for k in ("loss", "grad_norm")} | {"seconds": round(time.perf_counter() - start, 1)}

    # -- views

    def transcript(self) -> str:
        """Everything that was said, whatever has been pruned from the context since."""
        out, previous = [], None
        for e in self.events:
            if e["type"] == "user":
                out.append(f"User: {e['text']}\n")
            elif e["type"] == "reply":
                out.append(("" if previous == "edit" else "Assistant: <think>") + e["text"] + "\n")
                scores = " ".join("?" if c["score"] is None else f"{c['score']:g}" for c in e["candidates"])
                trained = f"trained in {e['trained']['seconds']} s" if e["trained"] else "not trained"
                out.append(f"── scores {scores}, kept #{e['chosen'] + 1}, {trained}\n")
            else:
                out.append(f"<result>{e['result']}</result>\n")
            previous = e["type"]
        return "".join(out)


def judge_answer_stop(text: str) -> int | None:
    at = text.find("</answer>")
    return at if at >= 0 else None
