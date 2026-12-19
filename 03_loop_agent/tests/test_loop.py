"""Each controller policy gets its own scripted scenario. No Ollama needed."""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import AutoHuman, LoopAgent, LoopPolicy  # noqa: E402
from eval import classify, is_correct  # noqa: E402
from llm import ScriptedLLM  # noqa: E402
from tools import Toolbox, ToolError  # noqa: E402


def act(action, **args):
    return json.dumps({"thought": "t", "action": action, "args": args})


class SeqRng:
    def __init__(self, seq):
        self.seq = list(seq)

    def random(self):
        return self.seq.pop(0)


@pytest.fixture
def ws(tmp_path):
    shutil.copytree(ROOT / "workspace", tmp_path / "ws")
    return tmp_path / "ws"


def make(ws, replies, human=None, **pol):
    pol.setdefault("backoff_base", 0)
    return LoopAgent(ScriptedLLM(replies), Toolbox(ws), human=human or AutoHuman(),
                     policy=LoopPolicy(**pol), verbose=False)


def test_tools_basics(ws):
    tb = Toolbox(ws, flaky_rate=0)
    assert tb.call("calculator", {"expression": "48,250 * 18 / 100"}) == "8685.0"
    assert tb.call("calculator", {"expression": "round(10/3, 2)"}) == "3.33"
    assert "1 USD = 84.62 INR" == tb.call("exchange_rate", {"currency": "usd"})
    with pytest.raises(ToolError) as e:
        tb.call("read_file", {"path": "../../etc/passwd"})
    assert e.value.kind == "permanent"
    with pytest.raises(ToolError) as e:
        tb.call("calculator", {"expression": "__import__('os')"})
    assert e.value.kind == "bad_args"


def test_happy_path(ws):
    out = make(ws, [act("calculator", expression="48250*0.18"),
                    act("finish", answer="Rs 8685", confidence=0.95)]).run("gst")
    assert out.status == "solved" and is_correct(out.answer, 8685)


def test_transient_errors_retried_without_llm_steps(ws):
    agent = make(ws, [act("exchange_rate", currency="USD"), act("finish", answer="21155", confidence=0.9)])
    agent.tools.rng = SeqRng([0.1, 0.1, 0.9])       # fail, fail, succeed
    out = agent.run("fx")
    assert out.status == "solved"
    assert out.stats["transient_retries"] == 2 and out.stats["llm_steps"] == 2


def test_repeat_detection_nudges_then_escalates_then_quits(ws):
    r = act("read_file", path="notes.txt")
    replies = [r, r, r,                                   # observe, nudge, escalate
               json.dumps({"question": "hint?"}),        # escalation question
               act("give_up", reason="cannot proceed")]
    out = make(ws, replies).run("loop")
    assert out.stats["repeats_nudged"] == 1 and out.stats["escalations"] == 1
    assert out.status == "gave_up"


def test_error_streak_escalates_and_forced_stop_when_budget_gone(ws):
    replies = [act("read_file", path=f"missing{i}.txt") for i in range(3)]
    out = make(ws, replies, max_human_asks=0).run("x")
    assert out.status == "gave_up" and "tool errors in a row" in out.reason


def test_confidence_gate_verifies_then_asks_human(ws):
    replies = [act("finish", answer="42", confidence=0.3),          # -> verify
               act("calculator", expression="6*7"),
               act("finish", answer="42", confidence=0.4)]          # -> human check
    human = AutoHuman({"accept": "yes"})
    out = make(ws, replies, human=human).run("x")
    assert out.status == "solved" and out.stats["verifications"] == 1 and out.reason == "accepted by human"


def test_low_confidence_withheld_when_human_rejects(ws):
    replies = [act("finish", answer="42", confidence=0.3), act("finish", answer="42", confidence=0.3),
               act("finish", answer="42", confidence=0.3), act("finish", answer="42", confidence=0.3)]
    out = make(ws, replies, max_human_asks=1).run("x")     # AutoHuman says "I don't know" -> rejected
    assert out.status == "gave_up" and "withheld" in out.reason


def test_budget_exhausted(ws):
    replies = [act("calculator", expression=f"{i}+1") for i in range(5)] + \
              [json.dumps({"progress": 0.9})] * 3
    out = make(ws, replies, max_steps=3).run("x")
    assert out.status == "budget_exhausted"


def test_classify_labels():
    class O:
        def __init__(self, s, a=None):
            self.status, self.answer = s, a
    assert classify({"impossible": True}, O("gave_up")) == "appropriate_quit"
    assert classify({"impossible": True}, O("solved", "85")) == "confident_wrong"
    assert classify({"expected": "South"}, O("solved", "The South region")) == "solved_correctly"
    assert classify({"expected": 100}, O("gave_up")) == "premature_quit"
