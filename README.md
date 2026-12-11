# 🔍 DualLens Analytics: Trustworthy AI Investment Research

An **end-to-end AI investment research system** that looks at companies through two lenses: **structured market data** (the financial lens) and **unstructured company documents** (the narrative lens). It fuses both into ranked investment recommendations, each with a **measured confidence score** that decides whether the result is client-ready or goes to human review.

> Built as part of the **Johns Hopkins University Certificate Program in Agentic AI**
> (course: *Generative AI Foundations*).

**Stack:** LangChain · ChromaDB · OpenAI embeddings & `gpt-4o-mini` · DSPy + GEPA · LLM-as-a-Judge · yfinance · Pandas · Matplotlib

---

## 🧠 Architecture

![Layered architecture: investment question, two research lenses in LangChain, grounded synthesis with gpt-4o-mini, LLM-as-a-Judge evaluation and a confidence router, with yfinance, ChromaDB, DSPy GEPA and human review beside them](docs/architecture.png)

### Pipeline

1. **Financial lens:** market data and metrics via `yfinance`, visualised with Matplotlib
2. **Narrative lens:** PDF ingestion (`PyPDFLoader`), chunking (`RecursiveCharacterTextSplitter`), OpenAI embeddings into **ChromaDB**
3. **Grounded RAG Q&A:** company-filtered retrieval with an "I don't know" guardrail for out-of-scope questions, tested on factual, listing, cross-company, multi-hop and trap questions
4. **Quality control: LLM-as-a-Judge**, with three rubrics (groundedness, context relevance, answer relevance) plus objective accuracy on a gold set
5. **Self-improvement:** prompt optimisation with **DSPy + GEPA** on a train split, proven on **held-out** questions (before vs. after)
6. **Decision layer:** fused company ranking with a **0–100 confidence score**

| Confidence signal | Weight |
|---|---|
| Gold-set accuracy (optimised prompt, held-out) | 40% |
| Judge harness mean (in-scope questions) | 30% |
| Groundedness of the ranking itself | 30% |

**Routing:** ≥ 80 → ✅ client-ready · 60–79 → ⚠️ flagged for a reviewer · < 60 → 🛑 held for human review

## 📁 Project structure
```
duallens/
├── config.py                 # shared imports, API keys, models, companies, thresholds
├── market_data.py            # financial lens: yfinance metrics + charts
├── ingestion.py              # narrative lens: PDF loading, chunking, ChromaDB embeddings
├── rag.py                    # grounded Q&A: prompts, company-filtered retrieval, answer fn
├── retrieval_diagnostics.py  # retrieval hit-rate against the gold set
├── evaluation.py             # LLM-as-a-Judge (3 rubrics) + gold-set accuracy baseline
├── optimization.py           # DSPy program + GEPA prompt optimisation, held-out proof
├── decision.py               # evidence digests, fused ranking, confidence score + routing
└── __main__.py               # runs every stage in order
examples/
└── rag_examples.py           # the five RAG test questions
duallens-ai-investment-research.ipynb   # full notebook with outputs
```

## 🚀 Running it
1. `pip install -r requirements.txt`
2. Copy `config.example.json` to `config.json` and add your OpenAI key. **Never commit `config.json`.**
3. Put `Project_Datafiles.zip` and `golden_retrieval.csv` (not included) in a `data/` folder, or set `DATA_DIR`.
4. Run the whole pipeline: `python -m duallens`, or just the RAG examples: `python -m examples.rag_examples`

Or open the notebook in Colab/Jupyter and run the cells in order. The modules hold the same code, organised by function.

## 📚 What I learned
A recommendation without a measured confidence isn't trustworthy. Evaluation (judges plus a gold set) has to come before optimisation, and an optimised prompt only counts if it wins on questions it never saw.

---
*Author: [Trust Musikiri](https://www.linkedin.com/in/trust-musikiri-a85336183/) · AI Engineer*
