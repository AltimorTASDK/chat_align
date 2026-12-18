"""Chat with Open-Reasoner-Zero-7B, which scores its own replies and learns from them."""

import argparse
import queue
import re
import textwrap
import threading
import traceback
from pathlib import Path

from prompt_toolkit.application import Application
from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Dimension, FormattedTextControl, HSplit, Layout, UIContent, UIControl, Window
from prompt_toolkit.mouse_events import MouseEventType
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import TextArea

ROOT = Path(__file__).resolve().parent

# Consoles send Ctrl-Enter as a line feed, which is Ctrl-J. Some terminals send these instead.
ANSI_SEQUENCES["\x1b[13;5u"] = ANSI_SEQUENCES["\x1b[27;5;13~"] = Keys.ControlJ


def parse_args(argv=None) -> argparse.Namespace:
    def checked(kind, test, what):
        def convert(value):
            try:
                number = kind(value)
            except ValueError:
                number = None
            if number is None or not test(number):
                raise argparse.ArgumentTypeError(f"{value!r} is not {what}")
            return number

        return convert

    positive = checked(float, lambda x: 0 < x < float("inf"), "a positive number")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("-n", "--choices", type=checked(int, lambda x: 1 <= x <= 32, "from 1 to 32"), default=6,
                   help="replies generated in parallel; 1 disables scoring and training")  # fmt: skip
    p.add_argument("-k", "--top-k", type=checked(int, lambda x: x >= 0, "0 or more"), default=64,
                   help="sample from the k likeliest tokens; 0 for all, which is slower")  # fmt: skip
    p.add_argument("-p", "--top-p", type=checked(float, lambda x: 0 < x <= 1, "in (0, 1]"), default=0.95,
                   help="sample from the likeliest tokens with this total probability")  # fmt: skip
    p.add_argument("-t", "--temperature", type=checked(float, lambda x: 0 <= x < 100, "0 or more"), default=1.0,
                   help="0 always picks the likeliest token, which makes all replies equal")  # fmt: skip
    p.add_argument("--id", default="default", type=checked(str, is_id, "a plain directory name"),
                   help="subdirectory of checkpoints/ with the weights, context and transcript")  # fmt: skip
    p.add_argument("--lr", type=positive, default=5e-5, help="learning rate")
    p.add_argument("--alpha", type=positive, default=1.0,
                   help="InfoNCA reward temperature; lower favors the top-scored reply more")  # fmt: skip
    p.add_argument("--max-tokens", type=checked(int, lambda x: x >= 64, "64 or more"), default=4096,
                   help="longest reply")  # fmt: skip
    return p.parse_args(argv)


def is_id(name: str) -> bool:
    reserved = re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", name)
    return bool(re.fullmatch(r"[\w-][\w. -]*", name)) and name[-1] not in ". " and not reserved


def wrap(text: str, width: int) -> list[str]:
    lines = []
    for line in text.expandtabs(4).split("\n"):
        if len(line) <= width and get_cwidth(line) <= width:
            lines.append(line)
        elif get_cwidth(line) == len(line):
            lines += textwrap.wrap(line, width, drop_whitespace=False, replace_whitespace=False) or [""]
        else:  # wide characters
            part, used = "", 0
            for c in line:
                if used + get_cwidth(c) > width:
                    lines.append(part)
                    part, used = "", 0
                part += c
                used += get_cwidth(c)
            lines.append(part)
    return lines


class Viewer(UIControl):
    """Scrollable text that follows its end until the user scrolls up."""

    def __init__(self, get_text, get_live):
        self.get_text, self.get_live = get_text, get_live
        self.back = 0  # rows scrolled up from the end
        self.height = 1
        self.cached = (None, [])

    def scroll(self, rows: int):
        self.back = max(0, self.back + rows)

    def create_content(self, width, height):
        self.height, text = height, self.get_text()
        if self.cached[0] != (text, width):
            self.cached = (text, width), wrap(text, width)
        lines = self.cached[1] + (wrap(live, width) if (live := self.get_live()) else [])
        self.back = min(self.back, max(0, len(lines) - height))
        end = len(lines) - self.back
        shown = lines[max(0, end - height) : end]

        def style(line):
            for prefix, name in (("User: ", "user"), ("Assistant: ", "assistant"), ("── ", "note")):
                if line.startswith(prefix):
                    return f"class:{name}"
            return ""

        return UIContent(lambda i: [(style(shown[i]), shown[i])], line_count=len(shown), show_cursor=False)

    def mouse_handler(self, event):
        if event.event_type == MouseEventType.SCROLL_UP:
            self.scroll(3)
        elif event.event_type == MouseEventType.SCROLL_DOWN:
            self.scroll(-3)
        else:
            return NotImplemented


def meter(used: int, total: int, width: int = 30) -> list[tuple[str, str]]:
    share = min(1.0, used / total)
    filled = max(round(share * width), used > 0)
    color = "class:meter.full" if share > 0.85 else "class:meter.high" if share > 0.6 else "class:meter.low"
    return [
        ("", "context "),
        (color, "█" * filled),
        ("class:meter.empty", "░" * (width - filled)),
        (color, f" {used:,} / {total:,}"),
        ("", f" ({100 * used / total:.0f}%)"),
    ]


class Chat:
    def __init__(self, session, total: int, **app_options):
        self.session, self.total = session, total
        self.inbox: queue.Queue[str | None] = queue.Queue()
        self.ready = self.busy = self.full = False
        self.error = ""
        self.viewer = Viewer(self._text, self._live)
        self.input = TextArea(multiline=True, wrap_lines=True, height=Dimension(min=3, max=10), prompt="> ",
                              dont_extend_height=True)  # fmt: skip
        self.app = Application(
            layout=Layout(
                HSplit(
                    [
                        Window(self.viewer),
                        Window(FormattedTextControl(self._status), height=1, style="class:bar"),
                        Window(FormattedTextControl(self._meter), height=1, style="class:bar"),
                        self.input,
                        Window(FormattedTextControl(self._help), height=1, style="class:help"),
                    ]
                ),
                focused_element=self.input,
            ),
            key_bindings=self._keys(),
            style=Style.from_dict(
                {
                    "user": "bold ansicyan",
                    "assistant": "bold ansigreen",
                    "note": "ansiyellow",
                    "bar": "bg:#303030 #e0e0e0",
                    "error": "bold ansired",
                    "help": "ansibrightblack",
                    "meter.low": "ansigreen",
                    "meter.high": "ansiyellow",
                    "meter.full": "ansired",
                    "meter.empty": "#808080",
                }
            ),
            full_screen=True,
            mouse_support=True,
            refresh_interval=0.2,
            **app_options,
        )

    # -- display

    def _text(self) -> str:
        return (self.session.transcript() if self.full else self.session.context.render()).rstrip("\n")

    def _live(self) -> str:
        s, parts = self.session, []
        for i, b in enumerate(s.live):
            state = {"": "", "length": ", cut off"}.get(b.finish, ", done")
            parts.append(f"── {s.live_kind} {i + 1}: {b.sampled} tokens{state}\n{b.text[-240:].strip()}")
        return "\n".join(parts)

    def _status(self):
        if self.error:
            return [("class:error", " " + self.error)]
        return [("", " " + (self.session.status or self.session.note or "ready"))]

    def _meter(self):
        view = "full transcript" if self.full else "active context"
        return [("", " ")] + meter(self.session.used, self.total) + [("", f"  │  viewing: {view}")]

    def _help(self):
        stop = "stop" if self.busy else "quit"
        return f" Enter newline · Ctrl-Enter send · Ctrl-O switch view · PgUp/PgDn scroll · Ctrl-C {stop}"

    # -- input

    def _keys(self) -> KeyBindings:
        keys = KeyBindings()

        # Ctrl-Enter arrives as Ctrl-J, or as Escape and Ctrl-J from older Windows consoles.
        # Alt-Enter is for terminals that cannot tell Ctrl-Enter from Enter.
        @keys.add("c-j", eager=True)
        @keys.add("escape", "c-j", eager=True)
        @keys.add("escape", "enter", eager=True)
        def send(event):
            text = self.input.text.strip()
            if text and self.ready and not self.busy:
                self.busy, self.error, self.viewer.back = True, "", 0
                self.input.text = ""
                self.inbox.put(text)

        @keys.add("enter", eager=True)
        def newline(event):
            self.input.buffer.insert_text("\n")

        @keys.add("c-o", eager=True)
        def switch(event):
            self.full = not self.full
            self.viewer.back = 0

        @keys.add("pageup", eager=True)
        def up(event):
            self.viewer.scroll(self.viewer.height - 1)

        @keys.add("pagedown", eager=True)
        def down(event):
            self.viewer.scroll(1 - self.viewer.height)

        @keys.add("c-c", eager=True)
        def stop(event):
            if self.busy:
                self.session.cancel.set()
            else:
                event.app.exit()

        return keys

    # -- work

    def _restore(self, text: str):
        """Give a message that was not answered back, ahead of anything typed since."""
        typed = self.input.text
        self.input.text = text + ("\n" + typed if typed else "")

    def work(self):
        """The worker thread: everything that touches the model."""
        from engine import Cancelled
        from session import ContextFull

        try:
            self.session.load_model()
            self.ready = True
            while True:
                self.session.warm(lambda: not self.inbox.empty())
                text = self.inbox.get()
                if text is None:
                    return
                try:
                    self.session.send(text)
                except Exception as e:
                    if isinstance(e, Cancelled):
                        self.error = "stopped; the message was not answered"
                    else:
                        self.error = " ".join(str(e).split()) or type(e).__name__
                        if not isinstance(e, ContextFull):
                            self._log()
                    self.app.loop.call_soon_threadsafe(self._restore, text)
                finally:
                    self.busy = False
        except Exception as e:
            self.ready = self.busy = False
            self._log()
            self.session.status = ""
            self.error = f"{' '.join(str(e).split())[:300]} (details in {self.session.directory / 'error.log'})"

    def _log(self):
        with open(self.session.directory / "error.log", "a", encoding="utf-8") as f:
            f.write(traceback.format_exc() + "\n")

    def run(self):
        worker = threading.Thread(target=self.work)
        self.app.run(pre_run=worker.start)
        self.session.cancel.set()
        self.inbox.put(None)
        print("Saving ...")
        worker.join()
        self.session.finish_saving()


def main():
    args = parse_args()
    print("Starting ...", flush=True)
    import engine
    from session import Session

    engine.fetch_model()
    engine.fetch_library()
    sampling = engine.Sampling(args.top_k, args.top_p, args.temperature)
    session = Session(
        ROOT / "checkpoints" / args.id, args.choices, sampling, args.alpha, args.lr, args.max_tokens
    )
    Chat(session, engine.CONTEXT).run()


if __name__ == "__main__":
    main()
