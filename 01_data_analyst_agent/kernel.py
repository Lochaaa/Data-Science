"""A tiny persistent Python 'kernel' running in a child process.

The agent's generated code runs here, not in the agent's own process, so a
crash, infinite loop or memory blow-up kills only the kernel. Variables persist
between cells (like Jupyter). On timeout the kernel is killed and restarted,
and the dataset is reloaded.

NOTE: this isolates crashes, it is NOT a security sandbox. Only run it on data
and models you trust, ideally inside a venv / container.
"""
from __future__ import annotations

import ast
import contextlib
import io
import multiprocessing as mp
import re
import traceback

MAX_OUTPUT_CHARS = 6000

# Very small guard-rail against obviously destructive code. Not security.
BLOCKED = re.compile(
    r"\b(shutil\.rmtree|os\.remove|os\.unlink|os\.rmdir|os\.system|subprocess|"
    r"socket|requests\.|urllib|__import__\(['\"]os)"
)


def _worker(conn, setup_code: str):
    ns: dict = {"__name__": "__kernel__"}
    setup_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(setup_buf), contextlib.redirect_stderr(setup_buf):
            exec(setup_code, ns)
        conn.send({"ok": True, "output": setup_buf.getvalue()})
    except Exception:
        conn.send({"ok": False, "output": traceback.format_exc(limit=3)})
        return
    while True:
        code = conn.recv()
        if code is None:
            break
        buf = io.StringIO()
        ok = True
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                # Notebook-style: if the last statement is an expression, print it.
                tree = ast.parse(code, "<cell>", "exec")
                last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                if last is not None:
                    tree.body = tree.body[:-1]
                exec(compile(tree, "<cell>", "exec"), ns)
                if last is not None:
                    val = eval(compile(ast.Expression(last.value), "<cell>", "eval"), ns)
                    if val is not None:
                        print(val.to_string() if hasattr(val, "to_string") else repr(val))
        except Exception:
            ok = False
            buf.write(traceback.format_exc(limit=2))
        out = buf.getvalue()
        if len(out) > MAX_OUTPUT_CHARS:
            out = out[:MAX_OUTPUT_CHARS] + f"\n...[truncated {len(out) - MAX_OUTPUT_CHARS} chars]"
        conn.send({"ok": ok, "output": out})


class Kernel:
    def __init__(self, setup_code: str, timeout: int = 60):
        self.setup_code = setup_code
        self.timeout = timeout
        self.restarts = 0
        self._start()

    def _start(self):
        ctx = mp.get_context("spawn")  # same behaviour on Windows / Linux / macOS
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child, self.setup_code), daemon=True)
        self.proc.start()
        if not self.conn.poll(self.timeout * 2):
            raise RuntimeError("Kernel failed to start")
        msg = self.conn.recv()
        if not msg["ok"]:
            raise RuntimeError("Kernel setup failed:\n" + msg["output"])

    def run(self, code: str) -> dict:
        if BLOCKED.search(code):
            return {"ok": False, "output": "BlockedCode: file deletion, shell and network calls are not allowed here."}
        self.conn.send(code)
        if self.conn.poll(self.timeout):
            return self.conn.recv()
        # Timed out: kill and restart so the agent can keep going.
        self.proc.kill()
        self.proc.join()
        self.restarts += 1
        self._start()
        return {"ok": False, "output": f"TimeoutError: cell ran longer than {self.timeout}s. "
                                       "Kernel restarted; variables were reset (df reloaded)."}

    def close(self):
        try:
            self.conn.send(None)
        except Exception:
            pass
        self.proc.join(timeout=2)
        if self.proc.is_alive():
            self.proc.kill()
