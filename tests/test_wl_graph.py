import unittest
from types import SimpleNamespace as NS

from calcmate.wl import wl_histogram, wl_kernel
from calcmate.wl_graph import result_to_wl_graph


def fake_result():
    # car from rest, a=2, t=5, find v  (v = u + a*t)
    quantities = {
        "a": NS(source_text="text"),
        "t": NS(source_text="text"),
        "u": NS(source_text="meta_from_rest_u_zero"),
    }
    step = NS(equation_node="eq_v_u_at", law_node="law_const_accel",
              substitution={"u": 0.0, "a": 2.0, "t": 5.0}, solved_symbol="v")
    return NS(problem=NS(quantities=quantities, target="v"),
              steps=[step], constraints_fired=["meta_from_rest_u_zero"])


class TestWLGraph(unittest.TestCase):
    def test_adapter(self):
        nodes, edges = result_to_wl_graph(fake_result())
        self.assertEqual(nodes["q:u"], "implied:u")
        self.assertEqual(nodes["q:a"], "given:a")
        self.assertEqual(nodes["q:v"], "derived:v*")
        self.assertIn(("eq:0", "q:v", "produces"), edges)
        self.assertIn(("c:meta_from_rest_u_zero", "q:u", "implies"), edges)

    def test_self_similarity(self):
        h = wl_histogram(*result_to_wl_graph(fake_result()))
        self.assertAlmostEqual(wl_kernel(h, h), 1.0)


if __name__ == "__main__":
    unittest.main()