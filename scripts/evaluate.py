"""Evaluate retrieval quality against ground truth QA pairs.

For each PDF directory, takes the first text-only question from the JSONL
file and checks if hybrid search retrieves the correct source document.
Samples a subset to keep runtime reasonable (embedding calls only, no LLM).
"""
import json
import random
import sys
from pathlib import Path

from src.config import get_settings
from src.retrieval.embeddings import embed_query
from src.retrieval.vector_store import VectorStore

SAMPLE_SIZE = 50
TOP_K = 8


def load_qa_pairs(docs_dir: Path) -> list[tuple[str, str, str]]:
    """Load (question, expected_pdf, qa_type) from all JSONL files."""
    pairs: list[tuple[str, str, str]] = []

    for jsonl_path in sorted(docs_dir.rglob("*_qa.jsonl")):
        # Find the PDF in the same directory
        pdf_files = list(jsonl_path.parent.glob("*.pdf"))
        if not pdf_files:
            continue
        pdf_name = pdf_files[0].name

        # Take the first text-only question
        with open(jsonl_path) as f:
            for line in f:
                qa = json.loads(line)
                if qa.get("type") == "text-only":
                    pairs.append((qa["question"], pdf_name, qa.get("answer", "")))
                    break

    return pairs


def evaluate(sample_size: int = SAMPLE_SIZE):
    settings = get_settings()
    store = VectorStore(settings.chroma_dir)

    if store.total_chunks() == 0:
        print("ERROR: No chunks in the store. Run ingestion first.")
        sys.exit(1)

    # Load all QA pairs
    pairs = load_qa_pairs(settings.docs_dir)
    print(f"Found {len(pairs)} text-only QA pairs across {len(pairs)} documents")

    # Sample
    if len(pairs) > sample_size:
        random.seed(42)
        pairs = random.sample(pairs, sample_size)
        print(f"Sampled {sample_size} for evaluation")

    # Evaluate
    hits = 0
    misses = 0
    ranks: list[int] = []
    miss_examples: list[tuple[str, str]] = []

    for i, (question, expected_pdf, _) in enumerate(pairs, 1):
        embedding = embed_query(question, settings)
        results = store.search(embedding, top_k=TOP_K, query_text=question)
        found_docs = [r.document for r in results]

        if expected_pdf in found_docs:
            rank = found_docs.index(expected_pdf) + 1
            hits += 1
            ranks.append(rank)
        else:
            misses += 1
            miss_examples.append((question, expected_pdf))

        if i % 10 == 0:
            print(f"  [{i}/{len(pairs)}] hits={hits} misses={misses}")

    # Summary
    total = hits + misses
    hit_rate = hits / total * 100 if total > 0 else 0

    print()
    print("=" * 60)
    print(f"RETRIEVAL EVALUATION (top-{TOP_K} hybrid search)")
    print("=" * 60)
    print(f"Total tested:  {total}")
    print(f"Hits:          {hits} ({hit_rate:.1f}%)")
    print(f"Misses:        {misses} ({100 - hit_rate:.1f}%)")

    if ranks:
        avg_rank = sum(ranks) / len(ranks)
        rank_1 = sum(1 for r in ranks if r == 1)
        rank_top3 = sum(1 for r in ranks if r <= 3)
        print(f"Avg rank:      {avg_rank:.1f}")
        print(f"Rank 1:        {rank_1} ({rank_1/total*100:.1f}%)")
        print(f"Rank 1-3:      {rank_top3} ({rank_top3/total*100:.1f}%)")

    if miss_examples:
        print()
        print(f"Example misses (showing up to 5):")
        for q, pdf in miss_examples[:5]:
            print(f"  - [{pdf}] {q[:100]}")


if __name__ == "__main__":
    evaluate()
