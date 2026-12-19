import pytest

from context import PREAMBLE, TOOL_HELP, Context, ReplaceError, Turn, find_call, is_malformed_call

A1 = "<think> long thoughts\nabout one </think> <answer> 1 </answer>"
A2 = "<think> thoughts about two </think> <answer> 2 </answer>"


def make(*middle, last="now?"):
    turns = [Turn("User", "first")]
    for i, text in enumerate(middle):
        turns.append(Turn("Assistant" if i % 2 == 0 else "User", text))
    return Context(turns + [Turn("User", last), Turn("Assistant", "<think> working on it")])


def texts(c):
    return [t.text for t in c.turns]


def refused(c, pattern, replacement="", match=None):
    before = texts(c)
    with pytest.raises(ReplaceError, match=match):
        c.replace(pattern, replacement)
    assert texts(c) == before


def test_template_matches_the_model_for_several_turns():
    c = Context()
    c.add_user("hi", 32768)
    help_text = TOOL_HELP.format(limit=32768)
    assert c.render() == f"{PREAMBLE}User: {help_text}hi\nAssistant: <think>"
    c.append(" a </think> <answer> b </answer>")
    c.add_user("more", 32768)
    assert c.render() == (
        f"{PREAMBLE}User: {help_text}hi\nAssistant: <think> a </think> <answer> b </answer>\nUser: more\nAssistant: <think>"
    )


def test_pieces_of_earlier_turns_stay_the_same_as_the_conversation_grows():
    c = Context()
    c.add_user("hi", 1)
    c.append(" reply")
    before = c.pieces()
    c.add_user("next", 1)
    assert c.pieces()[: len(before)] == before


def test_prunes_every_think_block_but_not_the_one_being_written():
    c = make(A1, "second", A2)
    assert c.replace(r"<think>.*?</think> ", "") == 2
    assert texts(c) == ["first", "<answer> 1 </answer>", "second", "<answer> 2 </answer>", "now?", "<think> working on it"]


def test_thinking_is_kept_unless_pruned():
    c = make(A1)
    c.add_user("again", 1)
    assert A1 in c.render()


def test_compacts_whole_exchanges():
    c = make(A1, "second", A2)
    c.replace(r"^Assistant: <think> long.*2 </answer>$", "Assistant: <answer> one, two </answer>")
    assert texts(c)[1:3] == ["<answer> one, two </answer>", "now?"]


def test_groups_expand_and_other_backslashes_are_literal():
    c = make(A1)
    c.replace(r"<answer> (\d) </answer>", r"<answer> \frac{\1}{2} \nabla </answer>")
    assert texts(c)[1].endswith(r"<answer> \frac{1}{2} \nabla </answer>")
    refused(c, "thoughts", r"\3", "no group")


def test_protected_turns():
    c = make(A1, "second", A2)
    refused(c, "first", match="first User turn")
    refused(c, "now", match="latest User turn")
    refused(c, r".*", match="first User turn")
    refused(c, r"second.*now\?", "x", match="latest User turn")
    refused(c, r"\nUser: now", "", match="latest User turn")
    refused(make(), "first", match="first User turn")


def test_one_bad_match_refuses_all():
    c = make("<think> first </think> <answer> x </answer>")
    refused(c, "first", "z", match="first User turn")


@pytest.mark.parametrize(
    "pattern, replacement",
    [
        ("</think>", ""),  # half a pair
        ("<think>", ""),
        ("long", "</think>"),
        (r"<answer>.*?</answer>", ""),
        (r"^Assistant: ", ""),  # markers
        (r"^User: second\n", ""),
        (r"^Assistant: <think> thoughts.*?\n", ""),
        (r"second", ""),  # empty turn
        (r"^Assistant: .*2 </answer>\n", ""),  # two user turns in a row
        ("long", "x\nUser: y"),  # new turn in the middle of a reply
        (r"<answer> 1 </answer>\n", "<answer> 1 </answer>"),  # marker no longer on its own line
        ("Assistant: <think> long", "Assistant: so <think> long"),
    ],
)
def test_broken_template(pattern, replacement):
    refused(make(A1, "second", A2), pattern, replacement)


def test_other_errors():
    c = make(A1)
    refused(c, "(", match="invalid regex")
    refused(c, "absent", match="matches nothing")
    refused(c, "x*", match="matches nothing")
    refused(c, "long", "long", match="identical")


def test_catastrophic_regex_times_out():
    refused(make("<think> " + "a" * 5000 + " </think> <answer> 1 </answer>"), r"(a|aa)+b", match="too long")


def test_quoted_markers_in_messages_are_text():
    c = make(A1, "log:\nAssistant: hello\nUser: bye", A2)
    c.replace("thoughts", "ideas")
    assert texts(c)[2] == "log:\nAssistant: hello\nUser: bye"
    assert len(c.turns) == 6


def test_unusual_replies_can_still_be_edited():
    c = make("<think> cut off in the middle")
    c.replace("cut off ", "")
    assert texts(c)[1] == "<think> in the middle"
    c = make("<think> a </think> plain answer")
    c.replace("<think>.*?</think> ", "")
    assert texts(c)[1] == "plain answer"


def test_finds_calls():
    call = "<replace><pattern>a.b</pattern><with></with></replace>"
    assert find_call("text " + call, False) == (5 + len(call), "a.b", "")
    assert find_call("<replace>\n<pattern>\na\n</pattern>\n<with>\nb\n</with>\n</replace>", False)[1:] == ("a", "b\n")
    assert find_call("I could use <replace> here. " + call, False)[1] == "a.b"
    assert find_call("<replace><pattern>a", False) is None
    nested = "<replace><pattern><replace>.*?</replace>"
    assert find_call(nested, False) is None and not is_malformed_call(nested, False)
    assert find_call(nested + "</pattern><with>x</with></replace>", False)[1] == "<replace>.*?</replace>"
    assert is_malformed_call("<replace>a</replace>", False)
    assert is_malformed_call("<replace><pattern>a</pattern></replace>", False)
    assert not is_malformed_call("nothing here </replace>", False)


def test_calls_inside_think_and_answer_are_text():
    call = "<replace><pattern>a</pattern><with></with></replace>"
    prune = "<replace><pattern><think>.*?</think></pattern><with></with></replace>"
    for c in (call, prune):
        for text in (f" maybe {c}", f" x </think> <answer> {c}", f" x </think> <answer> <answer> {c}"):
            assert find_call(text, True) is None and not is_malformed_call(text, True)
        # A quoted call, with tags of its own, does not end the think block; the real one is found.
        for text in (f" maybe {c} or {c} </think> {c}", f" use <replace><pattern> then </think>\n{c}"):
            assert find_call(text, True)[0] == len(text)
        text = f" x </think> <answer> y </answer> {c}"
        assert find_call(text, True)[0] == len(text)
        assert find_call(f" then {c}", False) is not None
    assert not is_malformed_call(" <replace>a</replace>", True)
    assert is_malformed_call(" </think> <replace>a</replace>", True)
