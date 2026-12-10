"""Run the full DualLens pipeline end to end:  python -m duallens"""

from . import (  # noqa: F401  (each stage runs on import, in order)
    market_data,
    ingestion,
    rag,
    retrieval_diagnostics,
    evaluation,
    optimization,
    decision,
)
