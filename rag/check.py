"""
Retrieval check with the real embedding model: python -m rag.check

Stores the requirements below, then searches with paraphrases that share few words with them,
and reports how often the right one is ranked first (hit@1) or in the top three (hit@3).
The first run downloads the embedding model (about 80 MB).
"""
import tempfile

from .knowledge_base import KnowledgeBase

# stored requirement -> paraphrased query
PAIRS = [
    ("The password shall be between 8 and 64 characters.", "Minimum and maximum length of the login secret"),
    ("The account shall lock after 5 failed login attempts.", "Block a user who keeps signing in incorrectly"),
    ("The system shall log the user out after 15 minutes of inactivity.", "End idle sessions automatically"),
    ("The user shall be able to upload a PDF file of up to 5 MB.", "Attach a document with a size limit"),
    ("The system shall send an email when an order is shipped.", "Notify the customer once their parcel is on its way"),
    ("The transfer amount shall be at least 1 and at most 50000.", "Limits on how much money can be sent"),
    ("The search page shall return results within 2 seconds.", "Lookups must respond quickly"),
    ("The administrator shall be able to delete user accounts.", "Staff with full rights can remove members"),
    ("The system shall encrypt all stored personal data.", "Protect private information at rest"),
    ("The report shall be exportable as CSV.", "Download the summary as a spreadsheet"),
]


def run(embedder=None):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
        kb = KnowledgeBase(path, embedder)
        kb.add_requirements([{"id": f"R{i}", "description": text} for i, (text, _) in enumerate(PAIRS)], "check")
        queries = [{"id": f"Q{i}", "description": query} for i, (_, query) in enumerate(PAIRS)]
        context = kb.retrieve(queries, k=3, max_distance=2.0)
    rows = []
    for i, (expected, query) in enumerate(PAIRS):
        hits = context[f"Q{i}"]["related_requirements"]
        texts = [h["text"] for h in hits]
        rows.append({"query": query, "top": texts[0], "distance": hits[0]["distance"],
                     "rank": texts.index(expected) + 1 if expected in texts else None})
    return rows


if __name__ == "__main__":
    results = run()
    for r in results:
        print(f"rank {r['rank'] or '>3'}  distance {r['distance']:.2f}  {r['query']}\n    -> {r['top']}")
    print(f"\nhit@1 {sum(r['rank'] == 1 for r in results)}/{len(results)}   "
          f"hit@3 {sum(r['rank'] is not None for r in results)}/{len(results)}")
