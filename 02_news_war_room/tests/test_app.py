"""The web page, driven without a browser and with a fake model (no Ollama or internet needed)."""
import json
import sys
import time
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import llm  # noqa: E402
import war_room  # noqa: E402
from look import cited  # noqa: E402
from data_sources import offline_news, offline_prices  # noqa: E402
from test_war_room import responder  # noqa: E402


@pytest.fixture
def app(tmp_path, monkeypatch):
    """app.py with its own empty briefings folder, one installed model, and the fake model behind it."""
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    line = 'BRIEFINGS = Path(__file__).resolve().parent / "briefings"'
    assert line in source
    script = tmp_path / "app.py"
    script.write_text(source.replace(line, f"BRIEFINGS = Path({str(tmp_path / 'out')!r})"), encoding="utf-8")

    (tmp_path / "style.css").write_text((ROOT / "style.css").read_text(encoding="utf-8"), encoding="utf-8")

    class Reply:
        def raise_for_status(self): pass
        def json(self): return {"models": [{"name": "qwen2.5:14b"}]}
    monkeypatch.setattr("requests.get", lambda *a, **k: Reply())
    monkeypatch.setattr("data_sources.nse_stocks", lambda: {"TCS.NS": "Tata Consultancy", "TINY-SM.NS": "Tiny Co"})
    monkeypatch.setattr(llm, "LLM", lambda model=None: llm.ScriptedLLM(responder=responder))
    at = st_testing.AppTest.from_file(str(script), default_timeout=30)
    at.out = tmp_path / "out"
    return at


def finish(at):
    for _ in range(50):
        at.run()
        assert not at.exception
        if not at.session_state["job"]:
            return at
        time.sleep(0.1)
    raise AssertionError("the debate never finished")


def test_first_visit_has_no_errors(app):
    app.run()
    assert not app.exception and "Check this stock" in app.info[0].value


def test_demo_debate_runs_and_opens_its_briefing(app):
    app.run()
    app.selectbox(key="stock").select("Demo company (works offline)").run()
    app.button(key="start").click().run()
    finish(app)
    assert any("Ashoka Motors" in h.value for h in app.subheader)
    assert app.metric[3].value == "1"  # the fake analyst insists on N99, and the page says so
    assert any("N99" in w.value for w in app.warning)


def test_saved_briefing_opens(app):
    war_room.WarRoom(llm.ScriptedLLM(responder=responder), "Acme $5 [x]", "ACME.NS", out_dir=str(app.out),
                     on_step=lambda text: None).run(offline_news(), offline_prices())
    app.run()
    assert not app.exception and app.metric[0].label == "Last close"


def test_older_briefing_is_checked_with_todays_rules(app):
    path = war_room.WarRoom(llm.ScriptedLLM(responder=responder), "Acme", "ACME.NS", out_dir=str(app.out),
                            on_step=lambda text: None).run(offline_news(), offline_prices()).with_suffix(".json")
    run = json.loads(path.read_text(encoding="utf-8"))
    run["debate"][1]["content"]["objections"] = ["The stock looks overbought [Q:rsi_14]"]  # the demo's RSI is about 21
    path.write_text(json.dumps(run), encoding="utf-8")
    app.run()
    assert not app.exception and any("overbought means above 70" in w.value for w in app.warning)


def test_no_real_news_stops_the_debate(app, monkeypatch):
    monkeypatch.setattr("data_sources.fetch_news", lambda *a, **k: [{"title": "Compare with"}] * 5)
    monkeypatch.setattr("data_sources.fetch_prices", lambda *a, **k: offline_prices())
    app.run()
    app.selectbox(key="stock").select("Tiny Co (TINY-SM)").run()
    app.button(key="start").click().run()
    finish(app)
    assert any("No real news" in e.value for e in app.error)


def test_citations_become_readable_tags():
    describe = {"N8": ("N8", 'Tax "order"'), "Q:rsi_14": ("RSI", "RSI: 41.8")}.get
    assert cited("Tax <b> [N8, Q:rsi_14].", describe) == (
        'Tax &lt;b&gt; <abbr class="cite" title="Tax &quot;order&quot;">N8</abbr> <abbr class="cite" title="RSI: 41.8">RSI</abbr>.')
    assert cited("30 (up) [sic]", describe) == "30 (up) [sic]"


def test_past_check_opens_from_its_tile(app):
    for name in ("Acme", "Zenith"):
        war_room.WarRoom(llm.ScriptedLLM(responder=responder), name, name.upper() + ".NS", out_dir=str(app.out),
                         on_step=lambda text: None).run(offline_news(), offline_prices())
    app.run()
    shown = app.subheader[0].value
    other = next(b for b in app.button if b.key.startswith("tile_") and "_past_" in b.key)
    other.click().run()
    assert not app.exception and app.subheader[0].value != shown


def test_other_stock_needs_a_ticker_and_a_name(app):
    app.run()
    assert app.button(key="start").disabled  # nothing picked yet
    app.selectbox(key="stock").select("Another stock…").run()
    assert app.button(key="start").disabled


def test_any_nse_stock_can_be_picked(app):
    app.run()
    assert "Tiny Co (TINY-SM)" in app.selectbox(key="stock").options
    app.selectbox(key="stock").select("Tiny Co (TINY-SM)").run()
    assert not app.exception and not app.button(key="start").disabled
