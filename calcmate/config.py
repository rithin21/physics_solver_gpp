"""Every environment variable and file path CalcMate reads, in one place.

Nothing else in the package touches ``os.environ`` or builds a data path by
hand: components receive a :class:`Settings` (or a path from here) instead.
That keeps "where does this value come from?" a one-file question.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

KNOWLEDGE_GRAPH_PATH = DATA_DIR / "kinematics_graph.json"

CASE_DIR = DATA_DIR / "cases"
# Flat-schema case files (structure stated directly).
FLAT_CASE_PATHS = [
    CASE_DIR / "kinematics_cases.jsonl",
    CASE_DIR / "kinematics_suvat_cases.jsonl",
]
# Schema-v2 corpus: one file per grade band, every *.jsonl in the directory.
V2_CASE_DIRS = [CASE_DIR / "kinematics"]
NODE2VEC_EMBEDDINGS_PATH = CASE_DIR / "node2vec_embeddings.json"
FAISS_INDEX_PATH = CASE_DIR / "kinematics_cases.faiss"
FAISS_META_PATH = CASE_DIR / "kinematics_cases.meta.json"
# Case GNN (backend "gnn"): sentence embeddings cache, the WL case graph, and
# the trained model. Rebuild with `python -m scripts.train_case_gnn`.
SEMANTIC_EMBEDDINGS_PATH = CASE_DIR / "semantic_embeddings.npy"
WL_CASE_GRAPH_PATH = CASE_DIR / "wl_case_graph.json"
CASE_GNN_PATH = CASE_DIR / "case_gnn.pt"

FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
LEGACY_WEB_DIR = PROJECT_ROOT / "web"

# ---------------------------------------------------------------- defaults
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
DEFAULT_REASONING_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_API_BASE = "https://api.groq.com/openai/v1"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class Settings:
    """Runtime configuration, read from the environment (and ``.env``)."""

    groq_api_key: str | None = None
    # Small model for the parsing boundaries (extraction + narration).
    groq_model: str = DEFAULT_GROQ_MODEL
    groq_api_base: str = DEFAULT_GROQ_API_BASE
    # Reasoning-style models (gpt-oss-*, qwen3) emit chain-of-thought tokens
    # before the JSON, so a small budget truncates the payload mid-object.
    groq_max_tokens: int = 4000
    # Stronger model for the experimental planning/fallback stages.
    reasoning_model: str = DEFAULT_REASONING_MODEL
    # "tfidf" (default), "faiss", "memory" or "gnn". Unknown values mean tfidf.
    retrieval_backend: str = "tfidf"
    # GNN backend only: may a voted constraint the text doesn't state be used
    # as an explicit assumption? "strict" (default): no. "flagged": yes, and
    # the answer's trace lists it as an assumption.
    gnn_assumption_mode: str = "strict"
    use_dspy_narrator: bool = True
    use_llm_reasoning: bool = True

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        return cls(
            groq_api_key=env.get("GROQ_API_KEY") or None,
            groq_model=env.get("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            groq_api_base=env.get("GROQ_API_BASE", DEFAULT_GROQ_API_BASE),
            groq_max_tokens=int(env.get("GROQ_MAX_TOKENS", "4000")),
            reasoning_model=env.get("CALCMATE_REASONING_MODEL", DEFAULT_REASONING_MODEL),
            retrieval_backend=env.get("CALCMATE_RETRIEVAL_BACKEND", "tfidf").lower(),
            gnn_assumption_mode=env.get("CALCMATE_GNN_ASSUMPTIONS", "strict").lower(),
            use_dspy_narrator=env.get("CALCMATE_USE_DSPY_NARRATOR", "1") != "0",
            use_llm_reasoning=env.get("CALCMATE_USE_LLM_REASONING", "1") != "0",
        )

    @property
    def llm_narration_enabled(self) -> bool:
        return bool(self.groq_api_key) and self.use_dspy_narrator

    @property
    def llm_reasoning_enabled(self) -> bool:
        return bool(self.groq_api_key) and self.use_llm_reasoning
