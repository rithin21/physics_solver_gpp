"""Case GNN: features, case graph, voting, composition and pipeline wiring.

Hermetic: no trained model file, no sentence-transformer download, no
network. Semantic vectors are faked with a deterministic hash encoder.
"""

import hashlib
import os
import unittest
import warnings
from unittest import mock

os.environ["CALCMATE_USE_DSPY_NARRATOR"] = "0"

import numpy as np  # noqa: E402
import torch  # noqa: E402

from calcmate.cases import load_all_cases  # noqa: E402
from calcmate.cases.wl_case_graph import knn_adjacency, query_neighbours  # noqa: E402
from calcmate.config import Settings  # noqa: E402
from calcmate.embeddings import WLIndex, case_histogram, structural_vectors  # noqa: E402
from calcmate.gnn.compose import RecipeComposer  # noqa: E402
from calcmate.gnn.features import CaseBank  # noqa: E402
from calcmate.gnn.parts import PartVocabulary  # noqa: E402
from calcmate.gnn.vote import CaseGNN, GNNConfig  # noqa: E402
from calcmate.gnn.voter import CaseVoter, Neighbour, Vote  # noqa: E402
from calcmate.knowledge import load_default_graph  # noqa: E402
from calcmate.models import ExtractedProblem, Quantity  # noqa: E402
from calcmate.pipeline import CalcMatePipeline  # noqa: E402
from calcmate.retrieval import TfidfCaseRetriever, create_retriever  # noqa: E402
from calcmate.retrieval.loading import case_from_dict  # noqa: E402

GRAPH = load_default_graph()
CASES = load_all_cases()
FIXTURE_IDS = [
    "case_max_height_upward_throw", "case_final_velocity_from_rest", "case_displacement_constant_acceleration",
    "kin_g8_firsteq_001", "kin_g8_firsteq_002", "suvat_eq1_find_v_004",
]
FIXTURE = [c for c in CASES if c["case_id"] in FIXTURE_IDS]

# Wording the app's trigger phrases don't cover: neither free fall nor v = 0 at the top is stated.
PARAPHRASE = "A ball is sent skyward with initial velocity 20 m/s. Find the apex of its climb."


class HashEncoder:
    """Deterministic stand-in for the sentence model."""

    def encode(self, texts):
        rows = []
        for text in texts:
            seed = int(hashlib.sha1(text.encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(size=384).astype("float32")
            rows.append(v / np.linalg.norm(v))
        return np.stack(rows)


def fixture_bank(k: int = 3) -> CaseBank:
    encoder = HashEncoder()
    return CaseBank(FIXTURE, GRAPH, PartVocabulary(FIXTURE, GRAPH), encoder=encoder,
                    semantic=encoder.encode([c["problem_text"] for c in FIXTURE]), k=k)


def ball(text: str = PARAPHRASE) -> ExtractedProblem:
    return ExtractedProblem(raw_text=text, target="s", quantities={"u": Quantity("u", 20, "m/s", "20 m/s")})


def max_height_vote(eq_vote: float = 1.0) -> Vote:
    return Vote(
        neighbours=[Neighbour("case_max_height_upward_throw", 1.0, 1.0, 1.0)],
        part_scores={"c:v=0": 0.95, "c:a=-9.8": 0.95, "e:eq_v2_u2_2as": eq_vote},
        constraint_ids={"c:v=0": ["constraint_max_height_v_zero"], "c:a=-9.8": ["constraint_free_fall_upward_a_minus_g"]},
    )


class FeatureAndGraphTests(unittest.TestCase):
    def test_structural_vectors_are_unit_length(self):
        histograms = [case_histogram(case_from_dict(c), GRAPH) for c in FIXTURE]
        vectors = structural_vectors(histograms)
        self.assertEqual(vectors.shape, (len(FIXTURE), 512))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)

    def test_wl_index_is_exact_kernel(self):
        histograms = [case_histogram(case_from_dict(c), GRAPH) for c in FIXTURE]
        np.testing.assert_allclose(np.diag(WLIndex(histograms).pairwise()), 1.0, rtol=1e-5)

    def test_knn_adjacency_is_symmetric_without_self_loops(self):
        sim = np.random.default_rng(0).random((8, 8)).astype("float32")
        adjacency = knn_adjacency(sim, k=3)
        np.testing.assert_array_equal(adjacency, adjacency.T)
        self.assertTrue(np.all(np.diag(adjacency) == 0))
        self.assertTrue(np.all((adjacency > 0).sum(1) >= 3))

    def test_query_neighbours_skips_excluded(self):
        rows = [np.array([0.9, 0.1, 0.5, 0.3])]
        self.assertEqual(query_neighbours(rows, k=2, exclude={0}), [2, 3])


class VotingTests(unittest.TestCase):
    def test_leave_self_out_vote(self):
        bank = fixture_bank()
        model = CaseGNN(GNNConfig(k=3))
        voter = CaseVoter(bank, model)
        case = FIXTURE[0]
        problem = ExtractedProblem(raw_text=case["problem_text"], target=case["unknown"],
                                   quantities={s: Quantity(s, 1.0, "", "t") for s in case["known_symbols"]})
        vote = voter.vote_many([problem], exclude=[{case["case_id"]}])[0]
        self.assertNotIn(case["case_id"], [n.case_id for n in vote.neighbours])
        self.assertAlmostEqual(sum(n.attention for n in vote.neighbours), 1.0, places=5)
        self.assertTrue(all(0.0 <= s <= 1.0 + 1e-6 for s in vote.part_scores.values()))

    def test_case_embeddings_shape(self):
        bank = fixture_bank()
        model = CaseGNN(GNNConfig(k=3))
        h = model.case_embeddings(torch.from_numpy(bank.wl), torch.from_numpy(bank.sem), torch.from_numpy(bank.adjacency))
        self.assertEqual(tuple(h.shape), (len(FIXTURE), 128))


class ComposerTests(unittest.TestCase):
    def test_strict_mode_never_assumes_unstated_constraints(self):
        self.assertIsNone(RecipeComposer(GRAPH, mode="strict").compose(ball(), max_height_vote().part_scores,
                                                                       max_height_vote().constraint_ids))

    def test_flagged_mode_rebuilds_recipe_and_reports_assumptions(self):
        vote = max_height_vote()
        recipe = RecipeComposer(GRAPH, mode="flagged").compose(ball(), vote.part_scores, vote.constraint_ids)
        self.assertIsNotNone(recipe)
        self.assertEqual(recipe.chain, ["eq_v2_u2_2as"])
        self.assertAlmostEqual(recipe.steps[-1].value, 20.4082, places=3)
        self.assertEqual({a.symbol for a in recipe.assumptions}, {"v", "a"})

    def test_flagged_mode_rejects_assumptions_neighbours_dont_back(self):
        # Same constraints voted, but no equation backed: an assumption-based
        # chain (e.g. time of flight -> s = 0) must not be accepted.
        vote = max_height_vote(eq_vote=0.0)
        recipe = RecipeComposer(GRAPH, mode="flagged").compose(ball(), vote.part_scores, vote.constraint_ids)
        self.assertIsNone(recipe)


class FakeVotingRetriever:
    def __init__(self, vote: Vote) -> None:
        self._vote = vote
        self._case = case_from_dict(next(c for c in CASES if c["case_id"] == "case_max_height_upward_throw"))

    def vote(self, problem):
        return self._vote

    def cases_from_vote(self, vote, top_k=3):
        return [self._case]

    def retrieve(self, problem, top_k=3):
        return [self._case]


class Extractor:
    def extract(self, text):
        return ball(text)


class WiringTests(unittest.TestCase):
    def test_gnn_backend_falls_back_to_tfidf_without_a_model(self):
        with mock.patch("calcmate.gnn.voter.CaseVoter.load", side_effect=FileNotFoundError("no model")):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                retriever = create_retriever("gnn", CASES)
        self.assertIsInstance(retriever, TfidfCaseRetriever)
        self.assertTrue(any("falling back to TF-IDF" in str(w.message) for w in caught))

    def solve(self, mode: str, vote: Vote):
        pipeline = CalcMatePipeline(extractor=Extractor(), retriever=FakeVotingRetriever(vote),
                                    settings=Settings(gnn_assumption_mode=mode, use_dspy_narrator=False))
        return pipeline.solve(PARAPHRASE)

    def test_strict_pipeline_stays_unresolved(self):
        solution = self.solve("strict", max_height_vote())
        self.assertTrue(solution.was_unresolved)
        self.assertIsNone(solution.answer_value)

    def test_flagged_pipeline_answers_and_traces_the_assumption(self):
        solution = self.solve("flagged", max_height_vote())
        self.assertFalse(solution.was_unresolved)
        self.assertAlmostEqual(solution.answer_value, 20.4082, places=3)
        details = " ".join(t.detail for t in solution.phase_trace)
        self.assertIn("ASSUMED", details)
        self.assertIn("GNN vote", details)

    def test_unbacked_vote_never_becomes_an_answer(self):
        solution = self.solve("flagged", max_height_vote(eq_vote=0.0))
        self.assertTrue(solution.was_unresolved)


if __name__ == "__main__":
    unittest.main()
