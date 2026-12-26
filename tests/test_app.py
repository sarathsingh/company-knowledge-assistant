"""Runs the real screen with a fake assistant."""

from pathlib import Path

from streamlit.testing.v1 import AppTest
from test_knowledge_ai import PASSAGES

from knowledge_ai.assistant import Assistant, Reply, Source

APP = Path(__file__).parent.parent / "app.py"


def test_examples_follow_ups_and_reset(monkeypatch):
    asked = []

    def answer(self, question, history=None):
        asked.append((question, len(history)))
        source = Source(1, PASSAGES[0], ["GitLab contributes 4%"])
        return Reply(question, "answered", "Between $5 and $9 [1]", [source])

    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setattr(Assistant, "answer", answer)
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    before = len(app.button)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.button) == before
    assert any("Between \\$5 and \\$9" in item.value for item in app.markdown)

    app.chat_input[0].set_value("And in Ireland?").run()
    assert asked[1] == ("And in Ireland?", 1)
    app.button[-1].click().run()
    assert len(app.chat_message) == 0
