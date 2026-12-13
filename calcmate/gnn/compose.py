"""Turning votes into a recipe - deterministically.

The GNN only *suggests* parts (constraints by meaning, equations). This
module builds the actual recipe with the app's own machinery:

  1. constraints the text supports      ConstraintResolver (phases 4a-4c)
  2. + voted constraints, if allowed    see ``mode`` below
  3. equation chain                     the real ForwardChainingSolver with
                                        the real EquationGate and SymPy,
                                        trying voted equations first
  4. dimensional check                  DimensionalVerifier

so the chain it finds may be one no stored case has. Every candidate (each
subset of the allowed assumptions, largest first) is solved and verified,
and the one that agrees most with the vote wins.

Agreement matters for safety: a chain can be valid physics and still answer
a different question. "Launched straight up, find the highest point" with
only a = -9.8 assumed solves via time-of-flight to s = 0 (the displacement
after landing). So a candidate that relies on an assumption must also use
equations the neighbours voted for (mean equation vote >= MIN_AGREEMENT).

mode
  "strict"   a voted constraint is only used if the question's text
             corroborates it (one of its trigger phrases is present) - the
             same rule the case fallback has always applied.
  "flagged"  a voted constraint with vote >= threshold may be used even
             without a trigger phrase, and the result lists it as an
             explicit *assumption*.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from calcmate.errors import ReasoningError
from calcmate.models import ExtractedProblem, Quantity, SolutionStep
from calcmate.reasoning.constraints import ConstraintResolver, constraint_implies
from calcmate.reasoning.equation_rules import EquationGate
from calcmate.reasoning.equation_solver import SympyEquationSolver
from calcmate.reasoning.forward_chaining import ForwardChainingSolver
from calcmate.symbols import UNIT_BY_SYMBOL
from calcmate.text_patterns import any_phrase_present
from calcmate.units import DimensionalVerifier

MODES = ("strict", "flagged")
DEFAULT_THRESHOLD = 0.5
MAX_ASSUMPTIONS = 2
MIN_AGREEMENT = 0.5


@dataclass(frozen=True)
class Assumption:
    constraint_id: str
    symbol: str
    value: float
    vote: float
    corroborated: bool  # a trigger phrase for it is in the text


@dataclass(frozen=True)
class ComposedRecipe:
    steps: list[SolutionStep]          # the presented step (path selection: the one that solves the target)
    chain: list[str]                   # every equation the target depended on, in order
    applied_constraints: list[str]
    assumptions: list[Assumption]      # voted constraints used, beyond what the text fired
    quantities: dict[str, Quantity]
    agreement: float                   # mean vote of the chain's equations


class RecipeComposer:
    def __init__(self, graph, mode: str = "strict", threshold: float = DEFAULT_THRESHOLD,
                 max_assumptions: int = MAX_ASSUMPTIONS) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.graph, self.mode, self.threshold, self.max_assumptions = graph, mode, threshold, max_assumptions
        self.resolver = ConstraintResolver.default(graph)
        self.solver = ForwardChainingSolver(SympyEquationSolver(graph), EquationGate())
        self.verifier = DimensionalVerifier()
        self._graph_constraints = dict(graph.nodes_by_type("constraint"))

    def compose(self, problem: ExtractedProblem, part_scores: dict[str, float],
                constraint_ids: dict[str, list[str]] | None = None) -> ComposedRecipe | None:
        """The verified candidate that agrees most with the vote, or None."""
        best = None
        for candidate in self.candidates(problem, part_scores, constraint_ids or {}):
            key = (candidate.agreement, -len(candidate.assumptions))
            if best is None or key > best[0]:
                best = (key, candidate)
        return best[1] if best else None

    def candidates(self, problem: ExtractedProblem, part_scores: dict[str, float],
                   constraint_ids: dict[str, list[str]]):
        state = self.resolver.resolve(problem, [])
        equations = self._ordered_equations(part_scores)
        assumptions = self._allowed_assumptions(problem, state.quantities, part_scores, constraint_ids)

        from itertools import combinations

        seen_chains: set[tuple] = set()
        subsets = [
            list(c) for n in range(min(len(assumptions), self.max_assumptions), -1, -1)
            for c in combinations(assumptions, n)
        ]
        for used in subsets:
            quantities = dict(state.quantities)
            for a in used:
                quantities[a.symbol] = Quantity(a.symbol, a.value, UNIT_BY_SYMBOL.get(a.symbol, ""), a.constraint_id)
            fired = list(state.fired) + [a.constraint_id for a in used if a.constraint_id not in state.fired]
            try:
                steps = self.solver.solve(replace(problem, quantities=quantities), equations, fired, [])
            except (ReasoningError, TypeError, ValueError, ZeroDivisionError):
                continue
            chain = _dependency_chain(steps, problem.target)
            needed = {s for step in chain for s in step.substitution}
            if any(a.symbol not in needed for a in used):
                continue  # an assumption the answer doesn't depend on: not this candidate's to claim
            key = tuple(step.equation_node for step in chain) + tuple(sorted(a.constraint_id for a in used))
            if key in seen_chains:
                continue
            seen_chains.add(key)
            agreement = sum(part_scores.get(f"e:{step.equation_node}", 0.0) for step in chain) / max(len(chain), 1)
            if used and agreement < MIN_AGREEMENT:
                continue  # an assumption-based answer the neighbours don't back up
            presented = [steps[-1]]
            if not self.verifier.verify(presented, quantities).is_valid:
                continue
            yield ComposedRecipe(
                steps=presented,
                chain=[step.equation_node for step in chain],
                applied_constraints=fired,
                assumptions=used,
                quantities=quantities,
                agreement=agreement,
            )

    # ---- helpers

    def _ordered_equations(self, part_scores: dict[str, float]) -> list[tuple[str, dict]]:
        equations = self.graph.nodes_by_type("equation")
        return sorted(equations, key=lambda e: -part_scores.get(f"e:{e[0]}", 0.0))  # stable: ties keep graph order

    def _allowed_assumptions(self, problem: ExtractedProblem, known: dict[str, Quantity],
                             part_scores: dict[str, float], constraint_ids: dict[str, list[str]]) -> list[Assumption]:
        from calcmate.gnn.parts import PartVocabulary, meaning_token

        text = problem.raw_text.lower()
        out: list[Assumption] = []
        for token, score in sorted(part_scores.items(), key=lambda kv: -kv[1]):
            if not token.startswith("c:") or score < self.threshold:
                continue
            symbol, value = PartVocabulary.parse_meaning(token)
            if symbol in known or any(a.symbol == symbol for a in out):
                continue
            ids = list(constraint_ids.get(token, [])) or [
                cid for cid in self._graph_constraints
                if meaning_token(*next(iter(constraint_implies(self.graph, cid).items()), ("", 0))) == token
            ]
            if not ids:
                continue
            corroborated = [cid for cid in ids if cid in self._graph_constraints and any_phrase_present(
                self._graph_constraints[cid].get("trigger_phrases", []), text)]
            if self.mode == "strict" and not corroborated:
                continue
            chosen = corroborated[0] if corroborated else ids[0]
            out.append(Assumption(chosen, symbol, value, float(score), bool(corroborated)))
        return out


def _dependency_chain(steps: list[SolutionStep], target: str) -> list[SolutionStep]:
    """The steps the target actually depends on, in solving order."""
    needed, kept = {target}, []
    for step in reversed(steps):
        if step.solved_symbol in needed:
            kept.append(step)
            needed.discard(step.solved_symbol)
            needed |= set(step.substitution)
    return list(reversed(kept))
