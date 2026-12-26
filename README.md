# Company knowledge assistant

Answers employees' questions from company documents, backs each answer with quotes that code has checked, and says so when it can't find an answer.

![The assistant explaining that life insurance cover depends on the country, with sources](docs/screenshot.png)

It searches 175 pages (about 325,000 words) of HR, benefits, finance and IT policy from the public [GitLab Handbook](https://handbook.gitlab.com). These are real documents with real problems: rules that change by country, near-identical pages, and pages that contradict each other.

## How it works

```mermaid
flowchart LR
    Q[Question] --> R{Follow-up?}
    R -- yes --> S[Rewrite as a full question]
    R -- no --> K
    S --> K[Search by exact words]
    S --> M[Search by meaning]
    R -- no --> M
    K --> C[Combine, keep the best 6 passages]
    M --> C
    C --> W[Model writes quotes, then an answer]
    W --> V{Code finds the quotes in the source?}
    V -- all found --> A[Answer with sources]
    V -- some missing --> T[One retry]
    T --> A
    T -- none found --> N[Not found]
```

- **Passages keep their place.** Documents are split at headings, and each passage carries its location, such as *Ireland > Financial Security > Pension Plan*. Many passages never name the country themselves.
- **Two searches.** Exact words find names and codes. Meaning finds questions phrased differently from the policy.
- **Quotes are checked by code.** An answer with no real quote behind it is never shown. If some quotes still fail after a retry, the screen shows a warning.

## Results

Measured on 67 questions: 52 with a known answer, 5 where the answer depends on the country, and 10 that the documents don't answer.

### Did search find the right passage?

| Method | In the top 6 | Ranked first |
|---|---|---|
| Basic RAG: equal-sized pieces, search by meaning | 44 of 52 | 28 |
| Split at headings | 47 | 35 |
| Split at headings, both searches | 49 | 38 |
| Split at headings, both searches, AI re-ranking | **51** | **48** |

### Was the answer right?

| Method | Correct | Median time | Estimated cost per 100 questions |
|---|---|---|---|
| Basic RAG | 60 of 67 | 2.0 s | $0.033 |
| **Split at headings, both searches (used here)** | **65 of 67** | **2.1 s** | **$0.022** |
| The same, with AI re-ranking | 65 of 67 | 3.3 s | $0.055 |

**The decision:** AI re-ranking gave the best search scores but no better answers, and it was slower and cost 2.5 times as much. I left it out. It might earn its place with many more documents.

### What reading the answers taught me

Scores alone would have hidden these:

- **The first design let unproven claims through.** When a quote failed the check, only its reference number was removed. Now the model must try again without that claim.
- **The handbook disagrees with itself.** Some pages say a manager needs *more than 5* survey responses, another says *5 or more*. The assistant now reports both.
- **The quote checker raised false alarms.** Bold text in a source added a stray space, so true quotes were rejected.
- **Some test failures were the test's fault.** It first rejected honest replies such as "the documents don't say" because they weren't worded exactly as expected.

### How far to trust these numbers

- An LLM drafted the 52 factual questions from randomly chosen passages, and weak ones were removed. Real employees' questions would be messier.
- An LLM also graded the answers. Failures were read individually, but the grader was not formally compared with human grading.
- I improved the design using these same questions, so results on new ones may be lower.
- With 67 questions, a difference of one or two means little. A run just before the last bug fix scored 66.

All questions, answers and grades are in [docs/results.json](docs/results.json).

## Run it

You need Python 3.12 or later and an OpenAI or Azure OpenAI key. The search index is included.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -e .
```

Copy `.env.example` to `.env`, add your key, then:

```bash
streamlit run app.py
```

To run the tests, which need no key, or repeat the measurements, which make real model calls:

```bash
pip install -e . --group dev    # needs pip 25.1 or later
pytest
python scripts/build_index.py --method fixed
python scripts/evaluate.py
```

To use your own documents, replace the Markdown files in `documents/` and run `python scripts/build_index.py`.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| No vector database | 2,742 passages fit in memory, and nothing extra needs installing | A much larger collection would need one |
| Quotes checked by code | Catches invented evidence at almost no cost | A real quote can still be misunderstood |
| Low-cost model for answers | It got 65 of 67 with good passages | Harder questions may need a stronger model |
| Direct API calls, no framework | Every step is visible and testable | More of our own code to maintain |

## Known limits

- **Everyone sees everything.** There are no user permissions. A real company would need to filter passages by access rights *before* searching.
- When a rule varies by country and none is given, it lists only the countries in the passages it found, not all of them.
- Documents are a snapshot. Updating them means downloading them and rebuilding the index.
- Reads Markdown only, not PDFs or Word files.

## Credits

Documents are from the [GitLab Handbook](https://gitlab.com/gitlab-com/content-sites/handbook), copyright GitLab B.V., used under its [MIT licence](documents/LICENSE). This is an independent demo, not affiliated with or endorsed by GitLab, and must not be used as a source of GitLab policy.

Code is under the MIT licence. Built with AI coding assistance.
