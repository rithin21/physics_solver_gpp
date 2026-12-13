"""GNN backend only: build a recipe from the vote over recipe parts.

The vote only suggests (constraints by meaning, equations);
calcmate.gnn.compose.RecipeComposer builds the actual recipe with the app's
own constraint resolution and forward chaining, so it may be a chain no
stored case has. Assumptions beyond the text are allowed only in "flagged"
mode and are written into the trace.
"""

from __future__ import annotations

from calcmate.fallback.result import FallbackResult
from calcmate.knowledge import PhysicsKnowledgeGraph
from calcmate.models import ExtractedProblem, PhaseTrace
from calcmate.phases import Phase


class VoteRecipeComposer:
    def __init__(self, graph: PhysicsKnowledgeGraph, assumption_mode: str = "strict") -> None:
        self.graph = graph
        self.assumption_mode = assumption_mode
        self._composer = None

    def compose(self, problem: ExtractedProblem, vote, trace: list[PhaseTrace]) -> FallbackResult | None:
        from calcmate.gnn.compose import RecipeComposer

        if self._composer is None:  # built on the first vote: keeps the GNN optional
            self._composer = RecipeComposer(self.graph, mode=self.assumption_mode)
        recipe = self._composer.compose(problem, vote.part_scores, vote.constraint_ids)
        if recipe is None:
            trace.append(PhaseTrace.blocked(
                Phase.CASE_FALLBACK,
                f"Could not compose a verified recipe from the GNN vote ({self.assumption_mode} mode); "
                "trying the voted cases' own methods.",
            ))
            return None
        detail = f"Composed a recipe from the GNN vote: {' -> '.join(recipe.chain)}"
        if recipe.assumptions:
            detail += "; ASSUMED (not stated in the text): " + ", ".join(
                f"{a.symbol} = {a.value:g} via {a.constraint_id} (vote {a.vote:.2f})" for a in recipe.assumptions
            )
        trace.append(PhaseTrace.ok(Phase.CASE_FALLBACK, detail + "."))
        source = vote.neighbours[0].case_id if vote.neighbours else "gnn_vote"
        return FallbackResult(
            steps=recipe.steps,
            source_case_id=source,
            applied_constraints=recipe.applied_constraints,
            composed_chain=tuple(recipe.chain),
            assumptions=tuple(recipe.assumptions),
        )
