"""These tests use a fake model, so they need no API key and cost nothing."""

from types import SimpleNamespace

import numpy as np
import pytest

from knowledge_ai.assistant import Assistant, Draft, Evidence, Ranking, Rewrite, check_evidence
from knowledge_ai.config import Settings
from knowledge_ai.passages import Passage, page_url, split_by_heading, split_long
from knowledge_ai.search import SearchIndex, combine

SETTINGS = Settings(None, "unused", "fast", "strong", "embed")
PASSAGES = [
    Passage("uk.md", "UK > Pension", "GitLab contributes **4%** of your basic salary.", "u1"),
    Passage("ie.md", "Ireland > Pension", "The employer contribution starts at 3%.", "u2"),
    Passage("travel.md", "Travel", "Book flights in Navan. Error code TS-999 means retry.", "u3"),
]


class FakeEmbedder:
    def embed(self, texts):
        return np.array([[1.0, 0.0, 0.0] for _ in texts])


class FakeClient:
    """Returns prepared answers in order and remembers what it was asked."""

    def __init__(self, *answers):
        self.answers, self.requests = list(answers), []
        self.responses = SimpleNamespace(parse=self.parse)

    def parse(self, **request):
        self.requests.append(request)
        usage = SimpleNamespace(input_tokens=10, output_tokens=10)
        return SimpleNamespace(output_parsed=self.answers.pop(0), usage=usage)


def index() -> SearchIndex:
    return SearchIndex(PASSAGES, np.eye(3), FakeEmbedder())


def draft(*evidence, status="answered", answer="It is 4% [1].") -> Draft:
    return Draft(
        evidence=[Evidence(passage=number, quote=quote) for number, quote in evidence],
        status=status,
        answer=answer,
    )


def write(*answers):
    client = FakeClient(*answers)
    reply = Assistant(index(), client, SETTINGS).write("How much?", PASSAGES)
    return reply, client


GOOD = (1, "GitLab contributes 4% of your basic salary")


def test_passages_keep_their_place_in_the_page():
    raw = (
        '---\ntitle: "Leave"\n---\nIntro text that is long enough.\n'
        "## Parental {#parental}\nSixteen weeks of paid leave apply.\n"
        "### Notice\n```\n# not a heading at all here\n```\n"
        "## Sick\nTell your manager on the first day."
    )
    found = [(p.trail, p.url.split("#")[-1]) for p in split_by_heading("france-sas/leave.md", raw)]
    assert found[1:] == [
        ("france sas > Leave > Parental", "parental"),
        ("france sas > Leave > Parental > Notice", "notice"),
        ("france sas > Leave > Sick", "sick"),
    ]


def test_long_tables_repeat_their_header():
    rows = "\n".join(f"| country {n} | {n} days |" for n in range(40))
    chunks = split_long(f"| Country | Leave |\n|---|---|\n{rows}", limit=60)
    assert len(chunks) > 1
    assert all(chunk.startswith("| Country | Leave |") for chunk in chunks)
    assert sum(chunk.count("days") for chunk in chunks) == 40


@pytest.mark.parametrize(
    ("page", "end"), [("it/_index.md", "/it/"), ("finance/expenses.md", "/finance/expenses/")]
)
def test_page_links(page, end):
    assert page_url(page).endswith(end)


def test_word_search_finds_exact_codes_and_survives_symbols():
    assert index().by_words('what is "TS-999"? (NEAR* AND')[0] == 2
    assert index().by_words("what is the") == []


def test_combining_prefers_passages_found_by_both_searches():
    assert combine([[1, 2, 3], [4, 2, 5]])[0] == 2


def test_quotes_must_come_from_the_passage_they_name():
    sources, rejected = check_evidence(
        draft(GOOD, (2, "GitLab contributes 4% of your basic salary"), (9, "anything")), PASSAGES
    )
    assert [source.number for source in sources] == [1]
    assert len(rejected) == 2


def test_formatting_does_not_break_a_true_quote():
    passage = Passage("sg.md", "Singapore", "- **Full cover**: 36 x salary\n| `Max` | $3m |", "u")
    quotes = draft((1, "Full cover: 36 x salary"), (1, "Max $3m"))
    assert check_evidence(quotes, [passage])[1] == []


def test_verified_answer():
    reply, client = write(draft(GOOD))
    assert (reply.status, reply.text, reply.retried) == ("answered", "It is 4% [1].", False)
    assert len(client.requests) == 1


def test_references_are_renumbered_and_unproven_ones_removed():
    second = (2, "The employer contribution starts at 3%")
    reply, _ = write(draft(second, answer="Ireland pays 3% [2, 3]."))
    assert reply.text == "Ireland pays 3% [1]."
    assert [(source.number, source.passage.page) for source in reply.sources] == [(1, "ie.md")]


def test_false_quote_triggers_one_retry():
    reply, client = write(draft((1, "GitLab contributes 40%")), draft(GOOD))
    assert (reply.status, reply.retried, reply.rejected_quotes) == ("answered", True, [])
    assert "GitLab contributes 40%" in client.requests[1]["input"]


def test_answer_without_any_real_quote_is_never_shown():
    false = draft((1, "GitLab contributes 40%"), answer="It is 40% [1].")
    reply, client = write(false, false)
    assert reply.status == "not_found"
    assert "40%" not in reply.text
    assert len(client.requests) == 2


def test_follow_up_is_rewritten_before_searching():
    irish = draft((1, "The employer contribution starts at 3%"))
    client = FakeClient(Rewrite(question="How much is the pension in Ireland?"), irish)
    reply = Assistant(index(), client, SETTINGS).answer("And Ireland?", [("UK pension?", "4%")])
    assert reply.question == "How much is the pension in Ireland?"
    assert "Ireland" in client.requests[1]["input"]


def test_rerank_ignores_numbers_that_do_not_exist():
    client = FakeClient(Ranking(passages=[2, 99, 2, 1]))
    assert Assistant(index(), client, SETTINGS).rerank("q", [0, 1, 2])[0] == [1, 0]
