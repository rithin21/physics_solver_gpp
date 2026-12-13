import os
import unittest

# Tests must be hermetic no matter what the developer's environment holds.
# The extractor is faked below, but the narrator is not: with GROQ_API_KEY
# set anywhere in the environment, Narrator() would build a live DSPy program
# and every pipeline test would make real network calls.
os.environ["CALCMATE_USE_DSPY_NARRATOR"] = "0"

from calcmate.models import ExtractedProblem, Quantity  # noqa: E402
from calcmate.pipeline import CalcMatePipeline  # noqa: E402
from calcmate.knowledge import load_default_graph  # noqa: E402
from calcmate.retrieval.loading import load_cases_jsonl  # noqa: E402
from calcmate.config import CASE_DIR  # noqa: E402
from calcmate.wl import wl_histogram, wl_kernel  # noqa: E402
from calcmate.wl_graph import case_to_wl_graph, query_to_wl_graph, result_to_wl_graph  # noqa: E402

HAND_WRITTEN_CASES = CASE_DIR / "kinematics_cases.jsonl"


class FixtureExtractor:
    def extract(self, text: str) -> ExtractedProblem:
        if "maximum height" in text:
            return ExtractedProblem(
                raw_text=text,
                target="s",
                trigger_phrases=["maximum height", "thrown upward"],
                quantities={"u": Quantity("u", 20, "m/s", "initial velocity 20 m/s")},
            )
        if "starts from rest" in text:
            return ExtractedProblem(
                raw_text=text,
                target="v",
                trigger_phrases=["starts from rest"],
                quantities={
                    "u": Quantity("u", 0, "m/s", "starts from rest"),
                    "a": Quantity("a", 2, "m/s^2", "accelerates at 2 m/s^2"),
                    "t": Quantity("t", 5, "s", "for 5 s"),
                },
            )
        return ExtractedProblem(
            raw_text=text,
            target="v",
            trigger_phrases=[],
            quantities={
                "u": Quantity("u", 10, "m/s", "initial velocity 10 m/s"),
                "a": Quantity("a", 2, "m/s^2", "accelerates at 2 m/s^2"),
                "s": Quantity("s", 50, "m", "over 50 m"),
            },
        )


class ReasoningTests(unittest.TestCase):
    def test_max_height_uses_graph_constraints_and_third_equation(self):
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        solution = pipeline.solve(
            "A ball is thrown upward with initial velocity 20 m/s. Find the maximum height.",
        )

        self.assertEqual(solution.answer_symbol, "s")
        self.assertEqual(solution.answer_value, 20.4082)
        self.assertIn("constraint_max_height_v_zero", solution.applied_constraints)
        self.assertIn("constraint_free_fall_upward_a_minus_g", solution.applied_constraints)
        self.assertEqual(solution.steps[0].equation_node, "eq_v2_u2_2as")

    def test_from_rest_uses_first_equation_and_given_find_narration(self):
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        solution = pipeline.solve(
            "A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.",
        )

        self.assertEqual(solution.answer_symbol, "v")
        self.assertEqual(solution.answer_value, 10)
        self.assertEqual(solution.steps[0].equation_node, "eq_v_u_at")
        self.assertIn("Given:", solution.narration)

    def test_distance_given_uses_third_equation(self):
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        solution = pipeline.solve(
            "A train moving at initial velocity 10 m/s accelerates at 2 m/s^2 over 50 m. Find the final velocity.",
        )

        self.assertEqual(solution.answer_symbol, "v")
        self.assertEqual(solution.answer_value, 17.3205)
        self.assertEqual(solution.steps[0].equation_node, "eq_v2_u2_2as")
        self.assertIn("v = 17.3205 m/s", solution.narration)

    def test_nine_phase_trace_and_unit_validation_are_returned(self):
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        solution = pipeline.solve(
            "A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.",
        )

        phases = [trace.phase for trace in solution.phase_trace]
        self.assertIn("1_extraction", phases)
        self.assertIn("5_sympy_solving", phases)
        self.assertIn("7_unit_validation", phases)
        self.assertIn("8_narration", phases)
        self.assertIn("9_output_and_logging", phases)
        self.assertIsNotNone(solution.unit_validation)
        self.assertTrue(solution.unit_validation.is_valid)

        # The graph solver reached the target on trigger/meta-rule
        # constraints alone, so retrieval and case fallback should never
        # have run.
        self.assertNotIn("2_hybrid_retrieval", phases)
        self.assertNotIn("5a_graph_solver_failed", phases)
        self.assertNotIn("5b_case_fallback_solving", phases)
        self.assertIsNone(solution.fallback_case_id)

    def test_retrieval_and_case_fallback_only_run_after_graph_solver_fails(self):
        class UnderConstrainedExtractor:
            def extract(self, text: str) -> ExtractedProblem:
                # Only "u" is known and the text carries no trigger phrases,
                # so neither trigger constraints (4a) nor meta-rules (4c)
                # can supply the missing symbols - the graph solver must
                # fail before retrieval is allowed to run at all.
                return ExtractedProblem(
                    raw_text="A ball has initial velocity 20 m/s. Find the maximum height.",
                    target="s",
                    trigger_phrases=[],
                    quantities={"u": Quantity("u", 20, "m/s", "initial velocity 20 m/s")},
                )

        pipeline = CalcMatePipeline(extractor=UnderConstrainedExtractor())
        solution = pipeline.solve(
            "A ball has initial velocity 20 m/s. Find the maximum height.",
        )

        phases = [trace.phase for trace in solution.phase_trace]
        self.assertIn("5a_graph_solver_failed", phases)
        self.assertIn("2_hybrid_retrieval", phases)
        self.assertIn("5b_case_fallback_solving", phases)

        # Retrieval must appear only after the graph-solver-failed marker.
        failed_index = phases.index("5a_graph_solver_failed")
        retrieval_index = phases.index("2_hybrid_retrieval")
        self.assertLess(failed_index, retrieval_index)

    def test_wl_similarity_matrix(self):
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        problems = {
            "ball_max_height": "A ball is thrown upward with initial velocity 20 m/s. Find the maximum height.",
            "car_from_rest": "A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.",
            "train_over_50m": "A train moving at initial velocity 10 m/s accelerates at 2 m/s^2 over 50 m. Find the final velocity.",
        }
        hists = {}
        for name, text in problems.items():
            sol = pipeline.solve(text)
            hists[name] = wl_histogram(*result_to_wl_graph(sol))

        for a in hists:
            self.assertAlmostEqual(wl_kernel(hists[a], hists[a]), 1.0)
            for b in hists:
                if a != b:
                    self.assertLess(wl_kernel(hists[a], hists[b]), 0.5)

    def test_case_graph_vs_solution_graph(self):
        cases = {c.case_id: c for c in load_cases_jsonl(HAND_WRITTEN_CASES)}
        pipeline = CalcMatePipeline(extractor=FixtureExtractor())
        sol = pipeline.solve(
            "A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.",
        )
        case_nodes, case_edges = case_to_wl_graph(cases["case_final_velocity_from_rest"], load_default_graph())
        h_sol = wl_histogram(*result_to_wl_graph(sol))
        h_case = wl_histogram(case_nodes, case_edges)
        self.assertAlmostEqual(wl_kernel(h_sol, h_case), 1.0)

    def test_query_graph_retrieves_right_case(self):
        graph = load_default_graph()
        cases = {c.case_id: c for c in load_cases_jsonl(HAND_WRITTEN_CASES)}
        texts = {
            "ball": "A ball is thrown upward with initial velocity 20 m/s. Find the maximum height.",
            "car": "A car starts from rest and accelerates at 2 m/s^2 for 5 s. Find the final velocity.",
            "train": "A train moving at initial velocity 10 m/s accelerates at 2 m/s^2 over 50 m. Find the final velocity.",
        }
        case_h = {cid: wl_histogram(*case_to_wl_graph(c, graph)) for cid, c in cases.items()}
        expected = {
            "ball": "case_max_height_upward_throw",
            "car": "case_final_velocity_from_rest",
            "train": "case_displacement_constant_acceleration",
        }
        for name, text in texts.items():
            problem = FixtureExtractor().extract(text)
            qh = wl_histogram(*query_to_wl_graph(problem, graph))
            best = max(case_h, key=lambda cid: wl_kernel(qh, case_h[cid]))
            self.assertEqual(best, expected[name])
            self.assertAlmostEqual(wl_kernel(qh, case_h[best]), 1.0)


class ExtendedPackageTests(unittest.TestCase):
    """Projectile, vectors, rotational, circular and calculus packages,
    solved by the same deterministic reasoner (SI inputs, as after phase 1b)."""

    @classmethod
    def setUpClass(cls):
        from calcmate.reasoning.reasoner import PhysicsReasoner

        cls.reasoner = PhysicsReasoner(load_default_graph())

    def solve(self, text, target, givens, functions=None):
        from calcmate.units import to_si

        quantities = {}
        for symbol, (value, unit) in givens.items():
            si_value, si_unit = to_si(value, unit, symbol)
            quantities[symbol] = Quantity(symbol, si_value, si_unit, f"{value} {unit}")
        problem = ExtractedProblem(raw_text=text, quantities=quantities, target=target, functions=functions or {})
        return self.reasoner.solve(problem)

    def test_projectile_range_and_max_height_at_an_angle(self):
        text = "A ball is kicked at an angle of 30 degrees above the horizontal with a speed of 20 m/s."
        rng = self.solve(text + " Find its range.", "x", {"u0": (20, "m/s"), "theta": (30, "degrees")})
        self.assertAlmostEqual(rng.steps[-1].value, 35.3479, places=3)
        self.assertIn("constraint_projectile_a_minus_g", rng.constraints_fired)
        top = self.solve(text + " Find its maximum height.", "s", {"u0": (20, "m/s"), "theta": (30, "degrees")})
        self.assertAlmostEqual(top.steps[-1].value, 5.102, places=3)

    def test_horizontal_launch_from_a_cliff(self):
        result = self.solve(
            "A stone is thrown horizontally at 15 m/s from the top of a cliff 45 m high. How far from the base does it land?",
            "x", {"u0": (15, "m/s"), "h": (45, "m")})
        self.assertAlmostEqual(result.steps[-1].value, 45.4569, places=3)
        self.assertIn("constraint_horizontal_launch_theta_zero", result.constraints_fired)

    def test_time_of_flight_is_not_used_for_a_horizontal_launch(self):
        result = self.solve("A ball is thrown horizontally at 10 m/s from a 20 m high table. How long is it in the air?",
                            "t", {"u0": (10, "m/s"), "h": (20, "m")})
        self.assertAlmostEqual(result.steps[-1].value, 2.0203, places=3)
        self.assertNotIn("eq_time_of_flight", [step.equation_node for step in result.steps])

    def test_rotational_kinematics_chain_with_rpm(self):
        result = self.solve("A fan rotating at 300 rpm comes to a stop in 10 s. How many radians does it turn?",
                            "ang_disp", {"omega0": (300, "rpm"), "t": (10, "s")})
        self.assertAlmostEqual(result.steps[-1].value, 157.0796, places=3)
        self.assertIn("constraint_angular_comes_to_rest", result.constraints_fired)

    def test_circular_motion(self):
        result = self.solve("A car moves at 20 m/s around a circular track of radius 50 m. Find its centripetal acceleration.",
                            "a_c", {"speed": (20, "m/s"), "radius": (50, "m")})
        self.assertAlmostEqual(result.steps[-1].value, 8.0, places=4)
        result = self.solve("A wheel of radius 0.5 m turns at 120 rpm. Find the speed of a point on its rim.",
                            "speed", {"omega": (120, "rpm"), "radius": (0.5, "m")})
        self.assertAlmostEqual(result.steps[-1].value, 6.2832, places=3)

    def test_vector_resultant_and_direction(self):
        result = self.solve("A boat heads north at 4 m/s across a river flowing east at 3 m/s. Find its resultant velocity.",
                            "v_res", {"vy": (4, "m/s"), "vx": (3, "m/s")})
        self.assertAlmostEqual(result.steps[-1].value, 5.0, places=4)
        result = self.solve("Find the direction of the resultant.", "phi", {"vy": (4, "m/s"), "vx": (3, "m/s")})
        self.assertAlmostEqual(result.steps[-1].value, 0.9273, places=3)  # 53.13 degrees, in rad

    def test_calculus_displacement_distance_and_derivative(self):
        v = {"velocity": "3t^2 - 12t + 9"}
        s = self.solve("v(t) = 3t^2 - 12t + 9. Displacement from t = 0 to 4 s?", "s",
                       {"t1": (0, "s"), "t2": (4, "s")}, v)
        self.assertAlmostEqual(s.steps[-1].value, 4.0, places=4)
        d = self.solve("v(t) = 3t^2 - 12t + 9. Distance from t = 0 to 4 s?", "distance",
                       {"t1": (0, "s"), "t2": (4, "s")}, v)
        self.assertAlmostEqual(d.steps[-1].value, 12.0, places=4)  # turns at t = 1 and t = 3
        a = self.solve("s(t) = 4t^3 - 12t^2 + 9t. Acceleration at t = 2 s?", "a", {"t": (2, "s")},
                       {"position": "4t^3 - 12t^2 + 9t"})
        self.assertAlmostEqual(a.steps[-1].value, 24.0, places=4)

    def test_calculus_integrates_acceleration_from_rest(self):
        result = self.solve("A car starts from rest with acceleration a = 6t m/s^2. Find its velocity at t = 2 s.",
                            "v", {"t": (2, "s")}, {"acceleration": "6t"})
        self.assertAlmostEqual(result.steps[-1].value, 12.0, places=4)
        self.assertIn("constraint_from_rest", result.constraints_fired)

    def test_s_equals_vt_is_not_used_when_velocity_changes(self):
        # from rest to 20 m/s in 10 s covers 100 m, not 20*10 = 200 m
        result = self.solve("A car starts from rest and accelerates uniformly to 20 m/s over 10 s. How far does it travel?",
                            "s", {"v": (20, "m/s"), "t": (10, "s")})
        self.assertAlmostEqual(result.steps[-1].value, 100.0, places=4)
        result = self.solve("A car starts from rest and travels 100 m in 10 s with constant acceleration. Final velocity?",
                            "v", {"s": (100, "m"), "t": (10, "s")})
        self.assertAlmostEqual(result.steps[-1].value, 20.0, places=4)

    def test_vertical_throw_wording_and_stated_g(self):
        result = self.solve("A body is thrown vertically upwards with a velocity of 15 m/s. How long does it take to reach "
                            "its maximum height? (g = 10 m/s^2)", "t", {"u": (15, "m/s"), "g": (10, "m/s^2")})
        self.assertAlmostEqual(result.steps[-1].value, 1.5, places=4)

    def test_returns_to_start_takes_the_non_trivial_time(self):
        result = self.solve("A particle has u = 6 m/s and a = -3 m/s^2. When does it return to the starting point?",
                            "t", {"u": (6, "m/s"), "a": (-3, "m/s^2")})
        self.assertAlmostEqual(result.steps[-1].value, 4.0, places=4)

    def test_distance_in_the_nth_second(self):
        result = self.solve("A body starts from rest with a = 6 m/s^2. Find the distance covered in the 4th second.",
                            "s_int", {"a": (6, "m/s^2"), "t1": (3, "s"), "t2": (4, "s")})
        self.assertAlmostEqual(result.steps[-1].value, 21.0, places=4)

    def test_complex_roots_mean_no_solution_not_a_crash(self):
        from calcmate.errors import ReasoningError

        with self.assertRaises(ReasoningError):
            # thrown up at 5 m/s, never reaches 10 m: the quadratic has no real root
            self.solve("A ball is thrown upward at 5 m/s. When is it 10 m high?", "t",
                       {"u": (5, "m/s"), "s": (10, "m"), "a": (-9.8, "m/s^2")})


if __name__ == "__main__":
    unittest.main()
