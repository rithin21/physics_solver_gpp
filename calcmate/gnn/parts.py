"""Recipe *parts*: the units neighbours vote on.

A recipe is split into independent parts so votes can recombine them into
recipes no single case has:
  * constraint parts, by meaning:  "c:v=0", "c:a=-9.8"   (see case_recipe)
  * equation parts:                "e:eq_v_u_at"
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from calcmate.cases.corpus import case_recipe


def meaning_token(symbol: str, value: float) -> str:
    return f"c:{symbol}={float(value):g}"


def case_parts(case: dict, graph) -> list[str]:
    _, equations, meanings = case_recipe(case, graph)
    return sorted({meaning_token(s, v) for s, v in meanings} | {f"e:{eq}" for eq in equations})


class PartVocabulary:
    """Part token <-> column index, plus which constraint ids express each
    meaning in the corpus (the composer turns a voted meaning back into a
    concrete constraint)."""

    def __init__(self, cases: list[dict], graph) -> None:
        from calcmate.reasoning.constraints import constraint_implies

        tokens = sorted({p for case in cases for p in case_parts(case, graph)})
        self.tokens = tokens
        self.index = {t: i for i, t in enumerate(tokens)}
        ids_by_meaning: dict[str, Counter] = defaultdict(Counter)
        for case in cases:
            for cid in case.get("constraints_fired") or []:
                for s, v in constraint_implies(graph, cid).items():
                    ids_by_meaning[meaning_token(s, v)][cid] += 1
        # Graph constraints first (they carry trigger phrases), then by use.
        graph_ids = {nid for nid, _ in graph.nodes_by_type("constraint")}
        self.constraint_ids = {
            m: sorted(c, key=lambda cid: (cid not in graph_ids, -c[cid], cid)) for m, c in ids_by_meaning.items()
        }

    def __len__(self) -> int:
        return len(self.tokens)

    def multi_hot(self, cases: list[dict], graph) -> np.ndarray:
        y = np.zeros((len(cases), len(self.tokens)), dtype="float32")
        for row, case in enumerate(cases):
            for part in case_parts(case, graph):
                if part in self.index:
                    y[row, self.index[part]] = 1.0
        return y

    def is_constraint(self, token: str) -> bool:
        return token.startswith("c:")

    @staticmethod
    def parse_meaning(token: str) -> tuple[str, float]:
        symbol, value = token[2:].split("=")
        return symbol, float(value)
