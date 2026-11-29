"""[ch12] Shows what retrieval hands to the LLM, without calling the LLM.

usage: ../.venv/bin/python retrieval_probe.py ["question" ...]
Score is the L2 distance between question and chunk vectors: smaller = closer.
"""
import sys

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS

load_dotenv()
from index import get_embeddings, INDEX_PATH  # noqa: E402  (after .env is loaded)

QUESTIONS = sys.argv[1:] or [
    "How do I rotate encryption keys?",
    "How often should production API keys be rotated?",
    "What is the capital of Australia?",
]

store = FAISS.load_local(INDEX_PATH, get_embeddings(), allow_dangerous_deserialization=True)
for q in QUESTIONS:
    print(f"\nQ: {q}")
    for doc, score in store.similarity_search_with_score(q, k=5):
        first = doc.page_content.strip().splitlines()[0][:70]
        print(f"  L2={score:.3f}  {doc.metadata.get('source')}  | {first}")
