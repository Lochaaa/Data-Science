# Four AI-agent data science projects (100% local, free)

Four portfolio projects that go past "I called an LLM API". Each one **measures its own
failures**, which is what interviewers in 2026 actually ask about.

| # | Project | The twist that makes it stand out |
|---|---------|-----------------------------------|
| 1 | [Autonomous Data Analyst Agent](01_data_analyst_agent/) | Fact-checks its own report with code → reports a **hallucination rate**. Scored against planted anomalies. |
| 2 | [Multi-Agent News War Room](02_news_war_room/) | Analyst vs Critic vs Judge debate, with an **evidence audit** in code that catches invented sources and wrong numbers. |
| 3 | [Loop-Design Agent](03_loop_agent/) | Explicit policies for **retry / ask a human / give up**, evaluated on tasks that are impossible on purpose. |
| 4 | [RAG Failure Autopsy](04_rag_failure_autopsy/) | Six RAG configs compared, every miss classified into a **failure taxonomy** with fix hints. |

**See it first:** the [News War Room page](https://lochaaa.github.io/Data-Science/news-war-room/) shows how the model turned 0.13% into 13%, and lets you
try to fool the fact check in your browser.

Everything runs on your own PC with [Ollama](https://ollama.com). No API keys, no cost.

## One-time setup (Windows)

```powershell
# 1. Install Ollama from https://ollama.com/download, then:
ollama pull qwen2.5:14b          # main model, ~9 GB, fits a 16 GB GPU
ollama pull nomic-embed-text     # embeddings for project 4
ollama run qwen2.5:14b "say hi"  # sanity check
ollama ps                        # "PROCESSOR" should say GPU; if it says CPU it will be slow

# 2. Python 3.10+ and a virtual environment
python -m venv .venv
.venv\Scripts\activate
pip install -r 01_data_analyst_agent/requirements.txt -r 02_news_war_room/requirements.txt -r 04_rag_failure_autopsy/requirements.txt
```

**Model choice.** Change the model for any project with `--model` or the `OLLAMA_MODEL` environment variable:

| Model | Size | When |
|---|---|---|
| `qwen2.5:14b` (default) | ~9 GB | Best balance on a 16 GB GPU; good at JSON and pandas |
| `qwen2.5:7b` | ~5 GB | 2x faster; fine for drafts and quick iterations |
| `qwen2.5-coder:14b` | ~9 GB | Try it for project 1 (code-heavy) |
| `qwen3:14b` | ~9 GB | Newer reasoning model; `<think>` blocks are stripped automatically |

Comparing two models on the same eval is itself a great portfolio section ("7B vs 14B: accuracy vs speed").

## Run the tests (no Ollama needed)

Each project ships with tests that use a scripted fake LLM, so you can check the plumbing first:

```powershell
cd 01_data_analyst_agent; python -m pytest -q; cd ..
cd 02_news_war_room;      python -m pytest -q; cd ..
cd 03_loop_agent;         python -m pytest -q; cd ..
cd 04_rag_failure_autopsy; python -m pytest -q; cd ..
```

## Repo layout

Each folder is self-contained (it has its own copy of `llm.py`, the small Ollama client),
so you can publish them as four separate GitHub repos or keep them as one.

## Turning these into portfolio pieces

1. Run each project on **real data** (your own CSV, a stock you follow, your own documents).
2. Put the generated report and charts in the README, with **numbers** ("hallucination rate fell
   from 18% to 6% after adding the fact-check loop").
3. Run one **ablation** per project (bigger vs smaller model, naive vs full loop policy, BM25 vs hybrid).
4. Write a short "What broke and how I fixed it" section. That's the part interviewers read.
