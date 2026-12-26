"""Drafts test questions from randomly chosen passages. A person should review the output.

The chosen passages come from the documents, not from search results, so the questions
do not favour any search method.
"""

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel, Field

from knowledge_ai.assistant import plain
from knowledge_ai.config import load_settings, make_client
from knowledge_ai.passages import load_passages

ROOT = Path(__file__).parent.parent
COUNT = 60

RULES = """You write test questions for an employee help assistant.

From the passage, pick one specific, useful fact an employee might need. Then write the question.
- Ask it the way a busy employee would type it, in their own words. Do not copy the passage's
  distinctive wording, and never mention "the passage" or "the document".
- It must have one clear answer. If the fact applies only to one country, entity or programme,
  name it in the question.
- quote: the exact words from the passage that contain the answer, 5 to 30 words, unchanged.
- answer: the correct answer in one sentence.
- realism: 1 to 5. Give 4 or 5 only if a real employee would plausibly ask this. Give 1 for trivia,
  link lists, internal team metrics or anything too vague to answer."""


class Question(BaseModel):
    question: str
    quote: str
    answer: str
    realism: int = Field(ge=1, le=5)


def main() -> None:
    settings = load_settings()
    client = make_client(settings)
    by_page: dict[str, list] = {}
    for passage in load_passages(ROOT / "documents"):
        if len(passage.text.split()) >= 50:
            by_page.setdefault(passage.page, []).append(passage)
    rng = random.Random(11)
    # At most one question per page, so long pages do not dominate.
    chosen = [rng.choice(by_page[page]) for page in sorted(by_page)]
    rng.shuffle(chosen)

    def draft(passage):
        response = client.responses.parse(
            model=settings.strong_model,
            instructions=RULES,
            input=passage.searchable(),
            text_format=Question,
            reasoning={"effort": "low"},
        )
        return passage, response.output_parsed

    kept = []
    with ThreadPoolExecutor(2) as pool:
        for passage, item in pool.map(draft, chosen[: COUNT * 2]):
            if item and item.realism >= 4 and plain(item.quote) in plain(passage.text):
                kept.append(
                    {
                        "question": item.question,
                        "page": passage.page,
                        "quote": item.quote,
                        "answer": item.answer,
                    }
                )
    path = ROOT / "data" / "draft_questions.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(kept[:COUNT], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kept {len(kept[:COUNT])} of {len(chosen[: COUNT * 2])} drafts in {path}")


if __name__ == "__main__":
    main()
