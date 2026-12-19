"""The interface and the turn logic, without the model."""

import threading
import time

import pytest
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

import chat
from chat import Chat, meter, parse_args, wrap
from context import Context, Turn
from engine import Cancelled, Sampling
from session import ContextFull, Session, judge_stop, parse_score, reply_stop


class FakeSession:
    def __init__(self, directory):
        self.directory = directory
        self.context = Context([Turn("User", "q"), Turn("Assistant", "<think> a")])
        self.status = self.note = ""
        self.used, self.live, self.live_kind = 10, [], "reply"
        self.cancel = threading.Event()
        self.sent, self.error, self.block = [], None, False

    def load_model(self):
        pass

    def warm(self, cancelled):
        pass

    def transcript(self):
        return "everything"

    def finish_saving(self):
        pass

    def send(self, text):
        self.sent.append(text)
        if self.block:
            self.cancel.wait(5)
            raise Cancelled
        if self.error:
            raise self.error


def wait(condition):
    end = time.time() + 5
    while not condition():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def drive(tmp_path, script, **attributes):
    session = FakeSession(tmp_path)
    vars(session).update(attributes)
    failure = []
    with create_pipe_input() as keys:
        app = Chat(session, 100, input=keys, output=DummyOutput())

        def run():
            try:
                wait(lambda: app.ready)
                script(app, session, keys.send_text)
            except BaseException as e:
                failure.append(e)
                session.cancel.set()
                wait(lambda: not app.busy)
            keys.send_text("\x03")

        threading.Thread(target=run).start()
        app.run()
    if failure:
        raise failure[0]
    return session


@pytest.mark.parametrize("ctrl_enter", ["\n", "\x1b\n", "\x1b[13;5u", "\x1b[27;5;13~"])
def test_enter_is_newline_and_ctrl_enter_sends(tmp_path, ctrl_enter):
    def script(app, session, type_):
        type_("one\rtwo")
        wait(lambda: app.input.text == "one\ntwo")
        assert session.sent == []
        type_(ctrl_enter)
        wait(lambda: session.sent)
        wait(lambda: not app.busy)
        assert app.input.text == ""

    assert drive(tmp_path, script).sent == ["one\ntwo"]


def test_ctrl_o_switches_the_view_and_back(tmp_path):
    def script(app, session, type_):
        assert "Assistant: <think> a" in app._text()
        type_("\x0f")
        wait(lambda: app.full)
        assert app._text() == "everything"
        type_("\x0f")
        wait(lambda: not app.full)

    drive(tmp_path, script)


def test_ctrl_c_stops_a_reply_and_gives_the_message_back(tmp_path):
    def script(app, session, type_):
        type_("hello\n")
        wait(lambda: session.sent)
        type_("typed since\n")  # not sent while busy
        wait(lambda: app.input.text == "typed since")
        type_("\x03")
        wait(lambda: app.input.text == "hello\ntyped since")
        assert session.sent == ["hello"]
        assert "stopped" in app.error

    drive(tmp_path, script, block=True)


def test_errors_are_shown(tmp_path):
    def script(app, session, type_):
        type_("hello\n")
        wait(lambda: app.error == "no room")
        wait(lambda: app.input.text == "hello")

    drive(tmp_path, script, error=ContextFull("no room"))


def test_viewer_follows_the_end_until_scrolled():
    text = "\n".join(map(str, range(100)))
    v = chat.Viewer(lambda: text, lambda: "")

    def shown():
        content = v.create_content(20, 10)
        return [content.get_line(i)[0][1] for i in range(content.line_count)]

    assert shown()[-1] == "99"
    v.scroll(30)
    assert shown()[-1] == "69"
    v.scroll(1000)
    assert shown()[0] == "0"
    v.scroll(-1000)
    assert shown()[-1] == "99"


def test_wrap_loses_no_text():
    for text in ("a b  c" * 30, "x" * 95, "日本語テキスト" * 9, "", "short\n\nlines"):
        assert "".join(wrap(text, 10)) == text.replace("\n", "")


def test_meter():
    assert "1,234 / 32,768" in "".join(t for _, t in meter(1234, 32768))


def test_arguments():
    a = parse_args([])
    assert (a.choices, a.id) == (6, "default")
    a = parse_args("-n 3 -k 5 -p 0.5 -t 0.7 --id my-chat".split())
    assert (a.choices, a.top_k, a.top_p, a.temperature, a.id) == (3, 5, 0.5, 0.7, "my-chat")
    for bad in ("--id ../x", "--id ..", "--id a/b", "--id nul", "-p 0", "-n 0", "-t -1", "-k x"):
        with pytest.raises(SystemExit):
            parse_args(bad.split())


@pytest.mark.parametrize(
    "text, score",
    [
        (" hm </think> <answer> 7.5 </answer>", 7.5),
        (" hm </think> <answer> <answer>\n\\boxed{10}\n</answer>", 10),
        (" hm </think> <answer> 8/10", 8),
        (" <answer> 3 </answer> still thinking", None),
        (" hm </think> <answer> 85 </answer>", None),
        (" hm </think> <answer> good </answer>", None),
        (" hm </think> 9", None),
        (" hm </think> <answer> x </answer> <answer> Score out of ten: 6.5", 6.5),
    ],
)
def test_parse_score(text, score):
    assert parse_score(text) == score


def test_stops():
    call = "<replace><pattern>a</pattern><with>b</with></replace>"
    assert reply_stop("so " + call + " and", False) == 3 + len(call)
    assert reply_stop("so " + call + " and", True) is None
    assert reply_stop("answer\nUser: next", True) == 6
    assert reply_stop("answer", True) is None
    assert judge_stop("<answer> 1 </answer>") is None
    assert judge_stop("x </think> <answer> 1 </answer>") is not None


class FakeEngine:
    cells = 45056

    def tokenize(self, text):
        return list(text.encode())

    def reset(self):
        pass


@pytest.fixture
def session(tmp_path):
    s = Session(tmp_path / "chat", 6, Sampling(), 1.0, 1e-5, 4096)
    s.engine, s.judge_cut = FakeEngine(), [0] * 150
    return s


def replies(session, *texts):
    texts = iter(texts)

    def reply(prompt):
        text = next(texts)
        if isinstance(text, Exception):
            raise text
        session.events.append({"type": "reply", "text": text, "chosen": 0, "candidates": [], "trained": None})
        return text

    session._reply = reply


GOOD = "<replace><pattern>(?<=^Assistant: )<think>.*?</think> </pattern><with></with></replace>"


def test_edit_shrinks_the_context_and_not_the_transcript(session):
    replies(session, " one </think> <answer> 1 </answer>", " I prune. </think> " + GOOD, " <answer> done </answer>")
    session.send("first")
    used = session.used
    session.send("prune with " + GOOD)  # quoting the call does not break it
    active, full = session.context.render(), session.transcript()
    assert "Assistant: <answer> 1 </answer>\n" in active and "<think> one" not in active
    assert "<think> one </think>" in full and "Replaced 1 match." in full
    assert active.endswith("</result>\n <answer> done </answer>")
    assert session.used > used

    again = Session(session.directory, 6, Sampling(), 1.0, 1e-5, 4096)
    assert again.context.render() == active and again.transcript() == full


def test_a_repeated_failing_edit_ends_the_turn(session):
    bad = "<replace><pattern>absent</pattern><with></with></replace>"
    replies(session, " </think> " + bad, bad, "never reached")
    session.send("go")
    assert "never reached" not in session.context.render()
    assert "repeated" in session.note


def test_an_edit_inside_the_think_block_is_ignored(session):
    replies(session, " one </think> <answer> 1 </answer>", f" maybe {GOOD} </think> <answer> 2 </answer>")
    session.send("first")
    session.send("second")
    assert "<think> one </think>" in session.context.render()
    assert [e["type"] for e in session.events] == ["user", "reply"] * 2
    assert "ignored" in session.note


def test_failure_restores_the_conversation(session):
    replies(session, " a </think> <answer> b </answer>", " </think> " + GOOD, Cancelled())
    session.send("first")
    active, full = session.context.render(), session.transcript()
    with pytest.raises(Cancelled):
        session.send("second")
    assert session.context.render() == active and session.transcript() == full
    assert Session(session.directory, 6, Sampling(), 1.0, 1e-5, 1).context.render() == active


def test_budget_always_fits(session):
    for choices in (1, 2, 6, 16):
        session.choices = choices
        for used in range(100, 32768, 997):
            try:
                reply, judge = session._budget(used)
            except ContextFull:
                assert used > 24000
                continue
            assert used + reply <= 32768
            assert used + choices * (reply + judge + len(session.judge_cut) + 32) <= session.engine.cells
