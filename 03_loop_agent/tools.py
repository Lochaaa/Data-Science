"""Tools the loop agent can call. Each raises ToolError with a *kind* so the
controller can react differently:

  transient -> retry automatically with backoff (no LLM step spent)
  bad_args  -> tell the model exactly what was wrong, let it fix the call
  permanent -> no point retrying the same thing; model must change approach
"""
from __future__ import annotations

import ast
import json
import operator
import random
import re
import subprocess
import sys
from pathlib import Path


class ToolError(Exception):
    def __init__(self, kind: str, msg: str):
        super().__init__(msg)
        self.kind = kind


class Toolbox:
    def __init__(self, workspace: str | Path, flaky_rate: float = 0.4, seed: int | None = 0,
                 python_timeout: int = 15):
        self.ws = Path(workspace).resolve()
        self.rng = random.Random(seed)
        self.flaky_rate = flaky_rate
        self.python_timeout = python_timeout

    # ---- catalogue shown to the model ----------------------------------------
    SPECS = {
        "calculator": ('{"expression": "2*(3+4)"}', "Exact arithmetic: + - * / ** % ( ) and round()."),
        "list_files": ('{"path": "."}', "List files in the workspace folder."),
        "read_file": ('{"path": "notes.txt"}', "Read a text/CSV file from the workspace (first 4000 chars)."),
        "write_file": ('{"path": "out.txt", "content": "..."}', "Write a text file in the workspace."),
        "python": ('{"code": "print(1+1)"}', "Run Python (pandas available) with the workspace as cwd. PRINT results. 15s limit."),
        "exchange_rate": ('{"currency": "USD"}', "Get today's rate to INR. It's a flaky API: may fail; the system retries for you."),
        "ask_human": ('{"question": "..."}', "Ask the user. Only when information is genuinely missing or a decision is theirs."),
        "finish": ('{"answer": "...", "confidence": 0.9}', "Final answer. confidence = probability you are right."),
        "give_up": ('{"reason": "...", "tried": ["..."]}', "Stop honestly when the task is impossible with these tools/data."),
    }

    def describe(self) -> str:
        return "\n".join(f"- {name}: {desc} Args: {args}" for name, (args, desc) in self.SPECS.items())

    def call(self, name: str, args: dict) -> str:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            raise ToolError("bad_args", f"Unknown tool {name!r}. Valid tools: {', '.join(self.SPECS)}")
        if not isinstance(args, dict):
            raise ToolError("bad_args", "args must be a JSON object")
        try:
            return fn(**args)
        except TypeError as e:
            raise ToolError("bad_args", f"Wrong arguments for {name}: {e}. Expected like {self.SPECS[name][0]}")

    # ---- helpers ------------------------------------------------------------
    def _path(self, p: str) -> Path:
        full = (self.ws / p).resolve()
        if self.ws != full and self.ws not in full.parents:
            raise ToolError("permanent", "Path escapes the workspace. Only workspace files are allowed.")
        return full

    # ---- tools ---------------------------------------------------------------
    _OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
            ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
            ast.USub: operator.neg, ast.UAdd: operator.pos}

    def t_calculator(self, expression: str) -> str:
        def ev(node):
            if isinstance(node, ast.Expression):
                return ev(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, ast.BinOp) and type(node.op) in self._OPS:
                return self._OPS[type(node.op)](ev(node.left), ev(node.right))
            if isinstance(node, ast.UnaryOp) and type(node.op) in self._OPS:
                return self._OPS[type(node.op)](ev(node.operand))
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "round":
                return round(*[ev(a) for a in node.args])
            raise ToolError("bad_args", f"Unsupported syntax in expression: {ast.dump(node)[:60]}")
        try:
            expr = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", str(expression))  # 48,250 / 1,00,000 -> plain
            return str(ev(ast.parse(expr, mode="eval")))
        except SyntaxError as e:
            raise ToolError("bad_args", f"Not a valid expression: {e}")
        except ZeroDivisionError:
            raise ToolError("bad_args", "Division by zero")

    def t_list_files(self, path: str = ".") -> str:
        p = self._path(path)
        if not p.is_dir():
            raise ToolError("permanent", f"{path} is not a folder")
        return "\n".join(sorted(f.name + ("/" if f.is_dir() else "") for f in p.iterdir())) or "(empty)"

    def t_read_file(self, path: str) -> str:
        p = self._path(path)
        if not p.exists():
            raise ToolError("permanent", f"File {path!r} does not exist. Use list_files to see what exists.")
        return p.read_text(encoding="utf-8", errors="replace")[:4000]

    def t_write_file(self, path: str, content: str) -> str:
        p = self._path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {path}"

    def t_python(self, code: str) -> str:
        try:
            r = subprocess.run([sys.executable, "-I", "-c", code], cwd=self.ws, capture_output=True,
                               text=True, timeout=self.python_timeout)
        except subprocess.TimeoutExpired:
            raise ToolError("bad_args", f"Code ran over {self.python_timeout}s. Make it faster/simpler.")
        out = (r.stdout + r.stderr)[-3000:]
        if r.returncode != 0:
            raise ToolError("bad_args", f"Python error:\n{out}")
        return out or "(no output: remember to print())"

    def t_exchange_rate(self, currency: str) -> str:
        if self.rng.random() < self.flaky_rate:
            raise ToolError("transient", "503 Service Unavailable (rate API is flaky)")
        rates = json.loads((self.ws / "rates.json").read_text())
        cur = str(currency).upper().strip()
        if cur not in rates:
            raise ToolError("permanent", f"No rate for {cur}. Available: {', '.join(rates)}")
        return f"1 {cur} = {rates[cur]} INR"
