"""Retrieval diagnostics against the gold dataset, with and without company filtering."""

import os
import pandas as pd

from .config import DATA_DIR
from .rag import retrieve


# 📂 Load the gold dataset
gold = pd.read_csv(os.path.join(DATA_DIR, "golden_retrieval.csv"))
print(f"{len(gold)} gold questions, balanced across companies:")
print(gold["ticker_hint"].value_counts().to_dict())
gold.head()


# ═══════════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════════
# An LLM-FREE measurement of the retriever using the gold dataset: you write
# the per-question diagnostic; the loop and summary are provided.
# ───────────────────────────────────────────────────────────────────────────
def retrieval_diagnostic(row, use_filter: bool) -> dict:
    """For one gold row: did the expected token reach the retrieved chunks,
    and (for unfiltered retrieval) what share of chunks belong to the right company?"""
    company = row["ticker_hint"] if use_filter else None            # the row's ticker_hint when use_filter, else None
    docs    = retrieve(row["question"], company=company)            # retrieve this row's question with that setting
    text    = " ".join(doc.page_content for doc in docs).lower()    # joined retrieved text, lowercased
    return {
        "hit":    row["expected_substring"].lower() in text,        # is the expected token in the retrieved text?
        "purity": (sum(doc.metadata["company"] == row["ticker_hint"] for doc in docs) / len(docs)
                   if docs else 0.0),                               # fraction of docs from the right company
    }

# ── Provided: run the diagnostic over the whole gold set ──────────────────────
diag_rows = []
for _, row in gold.iterrows():
    with_f    = retrieval_diagnostic(row, use_filter=True)
    without_f = retrieval_diagnostic(row, use_filter=False)
    diag_rows.append({
        "ticker":                row["ticker_hint"],
        "expected":              row["expected_substring"],
        "hit_with_filter":       with_f["hit"],
        "hit_without_filter":    without_f["hit"],
        "purity_without_filter": round(without_f["purity"], 2),
    })

diag_df = pd.DataFrame(diag_rows)
print(f"Retrieval hit-rate WITH company filter   : {diag_df['hit_with_filter'].mean():.0%}")
print(f"Retrieval hit-rate WITHOUT company filter: {diag_df['hit_without_filter'].mean():.0%}")
print(f"Avg. right-company purity without filter : {diag_df['purity_without_filter'].mean():.0%}")
diag_df
