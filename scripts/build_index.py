"""Splits the documents into passages and creates the search index."""

import argparse
from pathlib import Path

from knowledge_ai.config import load_settings, make_client
from knowledge_ai.passages import load_passages
from knowledge_ai.search import Embedder, save_index

ROOT = Path(__file__).parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("headings", "fixed"), default="headings")
    method = parser.parse_args().method
    settings = load_settings()
    passages = load_passages(ROOT / "documents", method)
    print(f"{len(passages)} passages")
    embedder = Embedder(make_client(settings), settings)
    vectors = embedder.embed([passage.searchable() for passage in passages])
    folder = ROOT / ("index" if method == "headings" else "data/index_fixed")
    save_index(folder, passages, vectors)
    print(f"Saved {folder}. Estimated cost: ${embedder.cost:.4f}")


if __name__ == "__main__":
    main()
