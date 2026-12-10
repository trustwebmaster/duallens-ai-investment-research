"""Decision layer: per-company evidence digests, fused ranking, then a 0-100 confidence score and routing verdict."""

from langchain_core.prompts import ChatPromptTemplate

from .config import COMPANIES, CONF_CLIENT_READY, CONF_FLAGGED, judge_llm, llm
from .market_data import fin_df
from .rag import retrieve
from .evaluation import baseline_gold_df, extract_score, groundedness_prompt, judge_df
from .optimization import compare_df, v2_acc


# ═══════════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════════
# Focused evidence beats a raw document dump — shorter prompt, less noise,
# every passage attributable to its company.
# ───────────────────────────────────────────────────────────────────────────
DIGEST_QUERY = "key AI initiatives, strategic investments, timelines, and risks"

company_digests = {}
for ticker in COMPANIES:
    docs = retrieve(DIGEST_QUERY, company=ticker, k=3)                       # top-3 chunks for this company
    company_digests[ticker] = "\n".join(f"- {doc.page_content}" for doc in docs)   # "- " bulleted lines

# Provided: assemble the evidence block for the ranking prompt
digest_block = "\n\n".join(
    f"#### {ticker} — AI Initiative Evidence\n{company_digests[ticker]}"
    for ticker in COMPANIES
)
print(f"Built digests for {len(company_digests)} companies "
      f"({sum(len(v) for v in company_digests.values())} characters of evidence).")


# ═══════════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════════
# YOU author the system prompt — it must instruct the model to:
#   • analyze the financial data AND the AI-initiative evidence together
#   • rank the five organizations (1 = strongest) by investment potential
#   • justify EVERY rank by explicitly citing at least one financial metric
#     AND at least one NAMED initiative from the evidence
#   • use only the supplied evidence (no outside knowledge)
#   • output a ranked list (1-5) with 2-3 sentence justifications, ending with
#     a one-line caveat naming any company whose evidence felt thin
# ───────────────────────────────────────────────────────────────────────────
ranking_system_message = """
You are a senior investment research analyst at DualLens Analytics.

You will receive two evidence sources for five technology companies:
1. Financial Data — a table of Market Cap, P/E Ratio, Dividend Yield, Beta, and Total Revenue.
2. AI Initiative Evidence — passages retrieved from each company's strategy documents.

Your task:
- Analyze the financial data AND the AI-initiative evidence together — neither lens alone is sufficient.
- Rank the five organizations from 1 (strongest) to 5 (weakest) by investment potential.
- Justify EVERY rank in 2-3 sentences, explicitly citing at least one financial metric (with its value)
  AND at least one NAMED AI initiative or product from that company's evidence.
- Use ONLY the supplied evidence. Do not use outside knowledge or introduce any fact that is not in the inputs.
- Output the ranked list (1-5) with its justifications, and end with a one-line caveat naming any company
  whose supplied evidence felt thin or insufficient for a confident judgement.
"""

# Provided: the user message fusing both lenses, and the call
ranking_user_message = f"""Using the information below, rank these organizations for investment potential.

---
### 1. Financial Data
{fin_df.to_string()}

---
### 2. AI Initiative Evidence (retrieved from source documents)
{digest_block}
"""

ranking_messages = ChatPromptTemplate.from_messages([
    ("system", ranking_system_message),
    ("user", "{payload}"),
]).format_messages(payload=ranking_user_message)

recommendation = llm.invoke(ranking_messages)
print(recommendation.content)


# ═══════════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════════
# Reuse your compiled groundedness_prompt against the exact evidence the
# ranking was given.
# ───────────────────────────────────────────────────────────────────────────
ranking_groundedness_raw = judge_llm.invoke(
    groundedness_prompt.format_messages(
        question="Rank the five companies for investment potential using the supplied financial data and AI initiative evidence.",
        context=ranking_user_message,       # the exact evidence the ranking saw (financial table + digests)
        answer=recommendation.content,      # the ranking output text
    )
).content
ranking_groundedness = extract_score(ranking_groundedness_raw)    # parse the 1-5 score
print(f"Ranking groundedness (1-5): {ranking_groundedness}")


# ═══════════════════════════════════════════════════════════════════════════
# ═══════════════════════════════════════════════════════════════════════════
# Three signals (each 0-1), weighted 40 / 30 / 30, routed with the Section 3.3
# constants. Q4 is excluded from the judge mean — its engineered low scores
# measure the guardrail, not system quality.
# ───────────────────────────────────────────────────────────────────────────
in_scope = judge_df[judge_df["Q#"] != "Q4"]                                  # provided

judge_mean_signal = in_scope[["groundedness", "context_relevance", "answer_relevance"]].mean().mean() / 5
gold_signal       = v2_acc                       # held-out accuracy of the optimized (v2.0) engine
ranking_signal    = ranking_groundedness / 5     # ranking groundedness as a 0-1 value

confidence = round(100 * (0.40 * gold_signal + 0.30 * judge_mean_signal + 0.30 * ranking_signal), 1)

# Route using CONF_CLIENT_READY and CONF_FLAGGED
if confidence >= CONF_CLIENT_READY:
    verdict, advice = "✅ CLIENT-READY", "Send the recommendation to the client with the evaluation evidence archived alongside it."
elif confidence >= CONF_FLAGGED:
    verdict, advice = "⚠️ FLAGGED", "Send with a reviewer cc'd, and flag the weakest component signal for follow-up."
else:
    verdict, advice = "🛑 HELD FOR HUMAN REVIEW", "Do not send — route to a human analyst and remediate the weakest component signal first."

# Provided: the verdict banner
print("=" * 64)
print(f"  COMPONENT SIGNALS")
print(f"  Gold-set accuracy (v2.0, held-out) : {gold_signal:.0%}   (weight 40%)")
print(f"  Judge harness mean (in-scope)      : {judge_mean_signal:.0%}   (weight 30%)")
print(f"  Ranking groundedness               : {ranking_signal:.0%}   (weight 30%)")
print("=" * 64)
print(f"  CONFIDENCE: {confidence} / 100")
print(f"  ROUTING:    {verdict}")
print(f"  ACTION:     {advice}")
print("=" * 64)


# 💾 Persist the deliverables — evaluation evidence travels WITH the recommendation.
judge_df.to_csv("evaluation_judge_results.csv", index=False)
baseline_gold_df.to_csv("goldset_baseline_results.csv", index=False)
compare_df.to_csv("goldset_before_after.csv", index=False)

with open("final_recommendation.txt", "w") as f:
    f.write(f"CONFIDENCE: {confidence}/100 — {verdict}\n\n")
    f.write(recommendation.content)

print("Saved: evaluation_judge_results.csv, goldset_baseline_results.csv,")
print("       goldset_before_after.csv, final_recommendation.txt")
