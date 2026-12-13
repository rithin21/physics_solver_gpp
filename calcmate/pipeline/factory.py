"""Composition root: the one place the default components are built.

Every component depends on an interface (Extractor, CaseRetriever,
Narrator, AttemptLogger); this module decides which implementation each
one gets. Pass your own (e.g. a fixture extractor in tests) to override.
"""

from __future__ import annotations

from dataclasses import dataclass

from calcmate.cases import load_all_cases
from calcmate.config import Settings
from calcmate.extraction import DSPyPhysicsExtractor, Extractor
from calcmate.fallback import CaseFallbackSolver
from calcmate.knowledge import PhysicsKnowledgeGraph, load_default_graph
from calcmate.narration import Narrator
from calcmate.persistence import AttemptLogger, NoopAttemptLogger
from calcmate.reasoning import PhysicsReasoner
from calcmate.retrieval import CaseRetriever, create_retriever


@dataclass
class PipelineComponents:
    graph: PhysicsKnowledgeGraph
    extractor: Extractor
    retriever: CaseRetriever
    reasoner: PhysicsReasoner
    fallback_solver: CaseFallbackSolver
    narrator: Narrator
    attempt_logger: AttemptLogger


def build_components(
    settings: Settings | None = None,
    extractor: Extractor | None = None,
    retriever: CaseRetriever | None = None,
    narrator: Narrator | None = None,
    attempt_logger: AttemptLogger | None = None,
) -> PipelineComponents:
    settings = settings or Settings.from_env()
    graph = load_default_graph()
    # Loaded once and shared: the retriever's seed search and the fallback
    # solver's node2vec expansion must draw from the exact same case pool,
    # or "similar case" would mean different things at each stage.
    cases = load_all_cases()
    return PipelineComponents(
        graph=graph,
        extractor=extractor or DSPyPhysicsExtractor(settings),
        retriever=retriever or create_retriever(settings.retrieval_backend, cases),
        reasoner=PhysicsReasoner(graph),
        fallback_solver=CaseFallbackSolver(
            graph,
            cases_by_id={case["case_id"]: case for case in cases},
            assumption_mode=settings.gnn_assumption_mode,
        ),
        narrator=narrator or Narrator(graph, settings),
        attempt_logger=attempt_logger or NoopAttemptLogger(),
    )
