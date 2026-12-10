"""Evaluate offline TF-IDF retrieval against the bundled study documents."""

from __future__ import annotations

import json
from pathlib import Path

from src.document_processor import load_demo_documents
from src.rag_engine import StudyAssistant, source_label


CASE_PATH = Path(__file__).resolve().parents[1] / "evals" / "retrieval_cases.json"


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def matches(passage: dict, expected: dict) -> bool:
    return (
        passage["source"] == expected["source"]
        and passage["page"] == expected["page"]
        and normalize(expected["evidence"]) in normalize(passage["text"])
    )


def main() -> None:
    cases = json.loads(CASE_PATH.read_text(encoding="utf-8"))
    documents, errors = load_demo_documents()
    if errors:
        raise SystemExit("Could not load the demo corpus: " + "; ".join(errors))

    assistant = StudyAssistant()
    assistant.index_documents(documents)

    first_hits = top_three_hits = answerable = missing = unexpected = 0
    for case in cases:
        passages = assistant.retrieve(case["query"], limit=3)
        expected = case["expected"]
        if expected is None:
            missing += 1
            if passages:
                unexpected += 1
                first = passages[0]
                print(f"OUTSIDE CORPUS {case['id']}: {case['query']}")
                print(f"  Retrieved {source_label(first)} (score {first['score']:.3f})")
            continue

        if not any(matches(passage, expected) for passage in assistant.chunks):
            raise SystemExit(f"Missing expected evidence for {case['id']}; check the corpus or labels.")

        answerable += 1
        rank = next((i for i, passage in enumerate(passages, 1) if matches(passage, expected)), None)
        first_hits += rank == 1
        top_three_hits += rank is not None
        if rank != 1:
            status = f"AT RANK {rank}" if rank is not None else "MISS AT 3"
            print(f"{status} {case['id']}: {case['query']}")
            page = f", PDF page {expected['page']}" if expected["page"] else ""
            print(f"  Expected {expected['source']}{page}: {expected['evidence']}")
            retrieved = ", ".join(f"{source_label(p)} ({p['score']:.3f})" for p in passages)
            print(f"  Retrieved: {retrieved or 'no passages'}")

    print()
    print(f"Corpus: {assistant.document_count} documents, {assistant.chunk_count} passages")
    print(f"Answerable questions with correct evidence at rank 1: {first_hits}/{answerable}")
    print(f"Answerable questions with correct evidence in top 3: {top_three_hits}/{answerable}")
    print(f"Out-of-corpus questions that still retrieved a passage: {unexpected}/{missing}")


if __name__ == "__main__":
    main()
