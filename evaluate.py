"""Measure retrieval quality. This gives you the numbers for your resume.

Usage (after uploading your docs):  python evaluate.py eval_questions.json
Each item: {"question": "...", "expected_keyword": "a word/phrase that must appear in the right chunk"}
Metric: Hit@K = % of questions where a retrieved chunk contains the expected keyword.
Change CHUNK_SIZE / TOP_K / MIN_SIMILARITY in rag.py, re-ingest, re-run, and compare.
"""
import json
import sys

import rag

path = sys.argv[1] if len(sys.argv) > 1 else "eval_questions.json"
items = json.load(open(path, encoding="utf-8"))

hits = 0
for it in items:
    retrieved = rag.retrieve(it["question"])
    found = any(it["expected_keyword"].lower() in h["text"].lower() for h in retrieved)
    hits += found
    print(("PASS" if found else "FAIL"), "-", it["question"])

print(f"\nHit@{rag.TOP_K}: {hits}/{len(items)} = {100 * hits / len(items):.1f}%")
