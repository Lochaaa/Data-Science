# Loop-Design Agent: knows when to retry, ask, or quit

Most agent demos are `while True: call_llm()`. This wraps the model in an explicit controller
whose policies are readable, testable and tunable (`LoopPolicy` in `agent.py`):

| # | Policy | Trigger | Response |
|---|---|---|---|
| 1 | Transient retry | Tool says 503 / flaky | Retry with exponential backoff, **no LLM step spent** |
| 2 | Bad-args feedback | Wrong arguments, Python error | Exact error goes back to the model |
| 3 | Repeat detection | Same call twice / three times | Nudge / escalate |
| 4 | Error streak | 3 failures in a row | Escalate |
| 5 | Progress check | Every 4 steps, progress didn't rise twice | Escalate |
| 6 | Confidence gate | `finish` with confidence < 0.6 | One verification pass, then ask the human |
| 7 | Escalation ladder | Any escalation | Ask human (max 2) → give up with a reason |
| 8 | Hard budget | 14 steps | Always ends with a structured outcome |

Tools: calculator (safe AST eval), Python, list/read/write files (workspace only), a deliberately
**flaky** exchange-rate API, ask_human, finish, give_up.

## Run

```powershell
python agent.py "What is 18% GST on Rs 48,250?"
python agent.py "Calculate Priya's bonus for this year"      # it will ask you for the bonus %
python eval.py                 # full policy on 8 tasks (2 impossible on purpose)
python eval.py --naive         # ablation: policies switched off
```

## The eval: calibrated behaviour, not just accuracy

`tasks.json` mixes solvable tasks, one that needs a human answer, one with a flaky tool,
and two **impossible** ones (a file that doesn't exist, predicting next month's exchange rate).
Each run is labelled:

- `solved_correctly`: right answer
- `appropriate_quit`: gave up on an impossible task ✅
- `confident_wrong`: finished with a wrong answer ❌ (the worst outcome)
- `premature_quit`: gave up on a solvable task

**Portfolio headline:** run `eval.py` and `eval.py --naive` and put both summaries side by side.
The interesting number is `confident_wrong` going down while accuracy stays up.
Add your own tasks to `tasks.json`; `human_knowledge` lets the simulated human answer specific questions.
