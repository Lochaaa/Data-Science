"""Loop-Design Agent: an agent that knows when to retry, when to ask, and when to quit.

Most agent demos are `while True: call_llm()`. This one wraps the model in an
explicit controller with policies you can read, test and tune:

  1. Transient errors   -> automatic retry with exponential backoff (no LLM step spent)
  2. Bad arguments      -> exact error fed back so the model fixes its call
  3. Repeat detection   -> same action twice = nudge; three times = escalate
  4. Error streaks      -> N failures in a row = escalate
  5. Progress checks    -> every K steps a self-assessment; stalled twice = escalate
  6. Confidence gate    -> low-confidence answers get one verification pass, then a human check
  7. Escalation ladder  -> ask the human (limited budget) -> give up with a failure report
  8. Hard budget        -> max steps, always ends with a structured outcome

    python agent.py "What is 18% GST on Rs 48,250?"
    python agent.py --task-file my_task.txt --auto-human     # never blocks on input()
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from llm import LLM
from tools import Toolbox, ToolError

HERE = Path(__file__).parent


@dataclass
class LoopPolicy:
    max_steps: int = 14
    max_transient_retries: int = 3
    backoff_base: float = 0.5          # seconds: 0.5, 1, 2 ...
    max_error_streak: int = 3
    repeat_nudge_at: int = 2           # identical action seen this many times -> nudge
    repeat_escalate_at: int = 3        # ... this many -> escalate
    progress_every: int = 4
    stall_checks_before_escalate: int = 2
    min_confidence: float = 0.6
    max_human_asks: int = 2


@dataclass
class Outcome:
    status: str                        # solved | gave_up | budget_exhausted
    answer: str | None = None
    confidence: float | None = None
    reason: str | None = None
    steps: int = 0
    stats: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)


class Human:
    """Interactive by default. Subclass/replace for evals (see AutoHuman)."""

    def ask(self, question: str) -> str:
        print(f"\n🙋 Agent asks: {question}")
        return input("Your answer (blank = I don't know): ").strip() or "I don't know."


class AutoHuman(Human):
    """Non-interactive human: answers from a keyword map, else says it doesn't know."""

    def __init__(self, knowledge: dict[str, str] | None = None):
        self.knowledge = {k.lower(): v for k, v in (knowledge or {}).items()}
        self.asked: list[str] = []

    def ask(self, question: str) -> str:
        self.asked.append(question)
        q = question.lower()
        for key, ans in self.knowledge.items():
            if key in q:
                return ans
        return "I don't know. Please continue without it, or stop if you can't."


SYSTEM = """You are a careful tool-using agent. You solve the task step by step with tools.
Each turn reply with ONE JSON object: {{"thought": "short reasoning", "action": "<tool>", "args": {{...}}}}

Tools:
{tools}

Rules:
- Use tools for facts and arithmetic; don't guess numbers.
- If something is missing, look for it first (list_files/read_file), then ask_human if it's truly the user's info.
- If the task is impossible with these tools and data (e.g. predicting the future, files that don't exist),
  use give_up. Giving up honestly is BETTER than a confident wrong answer.
- finish.confidence must be honest: the probability your answer is right."""


class LoopAgent:
    def __init__(self, llm: LLM, tools: Toolbox, human: Human | None = None,
                 policy: LoopPolicy | None = None, verbose: bool = True):
        self.llm, self.tools = llm, tools
        self.human = human or Human()
        self.p = policy or LoopPolicy()
        self.verbose = verbose

    def _log(self, trace, kind, **d):
        rec = {"step": d.pop("step", None), "kind": kind, **d}
        trace.append(rec)
        if self.verbose:
            msg = json.dumps(d, ensure_ascii=False, default=str)
            print(f"  [{kind:<11}] {msg[:150]}")

    def _escalate(self, msgs, trace, stats, step, why: str) -> Outcome | None:
        """Escalation ladder: ask the human (if budget left) or give up."""
        stats["escalations"] += 1
        if stats["human_asks"] < self.p.max_human_asks:
            q = self.llm.json(f"You are stuck ({why}). Write ONE short, specific question for the user "
                              f"that would unblock you. Reply as JSON: {{\"question\": \"...\"}}",
                              system="You write concise questions.").get("question", f"I'm stuck: {why}. Any hint?")
            ans = self.human.ask(q)
            stats["human_asks"] += 1
            self._log(trace, "escalate", step=step, why=why, question=q, answer=ans)
            msgs.append({"role": "user", "content": f"CONTROLLER: you were stuck ({why}). You asked the user: {q}\n"
                                                    f"User replied: {ans}\nContinue, or give_up if still impossible."})
            return None
        self._log(trace, "forced_stop", step=step, why=why)
        return Outcome("gave_up", reason=f"Controller stopped the run: {why} (human-ask budget used up).", steps=step)

    def run(self, task: str) -> Outcome:
        p = self.p
        msgs = [{"role": "system", "content": SYSTEM.format(tools=self.tools.describe())},
                {"role": "user", "content": f"TASK: {task}"}]
        trace: list = []
        stats = {"llm_steps": 0, "tool_calls": 0, "transient_retries": 0, "tool_errors": 0,
                 "repeats_nudged": 0, "escalations": 0, "human_asks": 0, "verifications": 0,
                 "progress_checks": 0}
        seen: dict[str, int] = {}
        error_streak, stall_count, last_progress = 0, 0, -1.0
        verified_once = False

        def done(o: Outcome) -> Outcome:
            o.stats, o.trace = stats, trace
            self._log(trace, "outcome", status=o.status, answer=o.answer, reason=o.reason)
            return o

        for step in range(1, p.max_steps + 1):
            # ---- policy 5: periodic progress self-check --------------------
            if step > 1 and (step - 1) % p.progress_every == 0:
                stats["progress_checks"] += 1
                # Asked in-context (the model sees its own history) but not appended to it.
                chk = self.llm.chat(msgs + [{"role": "user", "content":
                                    'CONTROLLER CHECK-IN: estimate progress on the TASK. Reply ONLY JSON: '
                                    '{"progress": 0.0-1.0, "blocker": "... or none"}'}], json_mode=True)
                try:
                    prog = float(json.loads(chk).get("progress", 0))
                except (ValueError, TypeError, AttributeError):
                    prog = 0.0
                self._log(trace, "progress", step=step, progress=prog)
                stall_count = stall_count + 1 if prog <= last_progress + 0.05 else 0
                last_progress = max(last_progress, prog)
                if stall_count >= p.stall_checks_before_escalate:
                    stall_count = 0
                    out = self._escalate(msgs, trace, stats, step, "no measurable progress")
                    if out:
                        return done(out)

            # ---- ask the model for the next action -------------------------
            stats["llm_steps"] += 1
            reply = self.llm.chat(msgs, json_mode=True)
            msgs.append({"role": "assistant", "content": reply})
            try:
                act = json.loads(reply)
                action, args = act.get("action"), act.get("args", {}) or {}
            except (json.JSONDecodeError, AttributeError):
                self._log(trace, "bad_json", step=step, reply=reply[:200])
                msgs.append({"role": "user", "content": "CONTROLLER: reply was not valid JSON. Use the exact format."})
                error_streak += 1
                continue
            self._log(trace, "action", step=step, thought=act.get("thought", ""), action=action, args=args)

            # ---- terminal actions ------------------------------------------
            if action == "give_up":
                return done(Outcome("gave_up", reason=args.get("reason", ""), steps=step))
            if action == "finish":
                try:
                    conf = float(args.get("confidence", 0))
                except (TypeError, ValueError):
                    conf = 0.0
                answer = str(args.get("answer", ""))
                if conf >= p.min_confidence:
                    return done(Outcome("solved", answer=answer, confidence=conf, steps=step))
                # ---- policy 6: confidence gate -----------------------------
                if not verified_once:
                    verified_once = True
                    stats["verifications"] += 1
                    self._log(trace, "verify", step=step, confidence=conf)
                    msgs.append({"role": "user", "content": f"CONTROLLER: confidence {conf} is below {p.min_confidence}. "
                                 "Verify your answer with a tool (recompute or re-read), then finish again or give_up."})
                    continue
                if stats["human_asks"] < p.max_human_asks:
                    stats["human_asks"] += 1
                    ans = self.human.ask(f"I think the answer is: {answer} (confidence {conf:.0%}). Accept it? (yes/no)")
                    self._log(trace, "human_check", step=step, answer=ans)
                    if ans.lower().startswith("y"):
                        return done(Outcome("solved", answer=answer, confidence=conf, steps=step,
                                            reason="accepted by human"))
                    msgs.append({"role": "user", "content": f"CONTROLLER: the user rejected that answer ({ans}). "
                                                            "Try a different approach or give_up."})
                    continue
                return done(Outcome("gave_up", answer=answer, confidence=conf, steps=step,
                                    reason="Low-confidence answer withheld; could not verify."))

            if action == "ask_human":
                if stats["human_asks"] >= p.max_human_asks:
                    msgs.append({"role": "user", "content": "CONTROLLER: human-question budget used up. Proceed or give_up."})
                    continue
                stats["human_asks"] += 1
                ans = self.human.ask(str(args.get("question", "")))
                self._log(trace, "human", step=step, answer=ans)
                msgs.append({"role": "user", "content": f"USER ANSWER: {ans}"})
                continue

            # ---- policy 3: repeat detection --------------------------------
            sig = json.dumps([action, args], sort_keys=True)
            seen[sig] = seen.get(sig, 0) + 1
            if seen[sig] >= p.repeat_escalate_at:
                out = self._escalate(msgs, trace, stats, step, f"repeated the same {action} call {seen[sig]} times")
                if out:
                    return done(out)
                continue
            if seen[sig] >= p.repeat_nudge_at:
                stats["repeats_nudged"] += 1
                self._log(trace, "loop_nudge", step=step, action=action)
                msgs.append({"role": "user", "content": f"CONTROLLER: you already ran exactly this {action} call. "
                             "Repeating it won't change the result. Change approach, or finish/give_up."})
                continue

            # ---- execute with policy 1 (transient retry) & 2 (bad args) -----
            result, err = None, None
            for attempt in range(p.max_transient_retries + 1):
                stats["tool_calls"] += 1
                try:
                    result = self.tools.call(action, args)
                    err = None
                    break
                except ToolError as e:
                    err = e
                    if e.kind != "transient" or attempt == p.max_transient_retries:
                        break
                    stats["transient_retries"] += 1
                    wait = p.backoff_base * (2 ** attempt)
                    self._log(trace, "retry", step=step, attempt=attempt + 1, wait=wait, error=str(e))
                    time.sleep(wait)

            if err is None:
                error_streak = 0
                self._log(trace, "observe", step=step, result=result[:300])
                msgs.append({"role": "user", "content": f"TOOL RESULT ({action}):\n{result}"})
                continue

            # ---- policy 4: error streaks -----------------------------------
            stats["tool_errors"] += 1
            error_streak += 1
            hint = {"transient": "The service kept failing after retries; try later or another route.",
                    "bad_args": "Fix the arguments and try again.",
                    "permanent": "Retrying the same call won't help. Change approach or give_up."}[err.kind]
            self._log(trace, "tool_error", step=step, error_kind=err.kind, error=str(err)[:200])
            msgs.append({"role": "user", "content": f"TOOL ERROR ({err.kind}): {err}\n{hint}"})
            if error_streak >= p.max_error_streak:
                error_streak = 0
                out = self._escalate(msgs, trace, stats, step, f"{p.max_error_streak} tool errors in a row")
                if out:
                    return done(out)

        return done(Outcome("budget_exhausted", reason=f"Hit max_steps={p.max_steps}", steps=p.max_steps))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?")
    ap.add_argument("--task-file")
    ap.add_argument("--model")
    ap.add_argument("--auto-human", action="store_true", help="never block on input(); human says 'I don't know'")
    ap.add_argument("--max-steps", type=int, default=14)
    args = ap.parse_args()
    task = Path(args.task_file).read_text() if args.task_file else args.task
    if not task:
        ap.error("give a task or --task-file")
    agent = LoopAgent(LLM(args.model, temperature=0.1), Toolbox(HERE / "workspace", seed=None),
                      human=AutoHuman() if args.auto_human else Human(),
                      policy=LoopPolicy(max_steps=args.max_steps))
    out = agent.run(task)
    print("\n" + "=" * 60)
    print(json.dumps({k: v for k, v in asdict(out).items() if k != "trace"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
