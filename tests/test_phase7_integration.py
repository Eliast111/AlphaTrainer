import unittest

from core.alpha_core import AlphaCore


class TestPhase7CoreIntegration(unittest.TestCase):
    def setUp(self):
        self.alpha = AlphaCore()

    def test_core_exposes_plugin_manager(self):
        self.assertTrue(callable(self.alpha.plugins.register))
        self.assertTrue(callable(self.alpha.plugins.enable))

    def test_core_plugin_requires_explicit_activation(self):
        self.alpha.plugins.register("local-test", lambda value: value + 2)
        with self.assertRaises(RuntimeError):
            self.alpha.plugins.create("local-test", value=3)
        self.alpha.plugins.enable("local-test")
        self.assertEqual(self.alpha.plugins.create("local-test", value=3), 5)

    def test_core_can_run_multi_ai_pipeline(self):
        self.alpha.create_model("pipeline_a", [1, 1], activation="linear")
        self.alpha.create_model("pipeline_b", [1, 1], activation="linear")
        result = self.alpha.run_multi_ai_pipeline([
            {"model": "pipeline_a", "operation": "predict"},
            {"model": "pipeline_b", "operation": "predict"},
        ], [0.5])
        self.assertEqual(len(result["steps"]), 2)
        self.assertEqual(len(result["result"]), 1)

    def test_core_multi_ai_fanout_returns_separate_results(self):
        self.alpha.create_model("fanout_a", [1, 1], activation="linear")
        self.alpha.create_model("fanout_b", [1, 1], activation="linear")
        result = self.alpha.run_multi_ai(["fanout_a", "fanout_b"], "predict", [0.5])
        self.assertEqual(set(result), {"fanout_a", "fanout_b"})


if __name__ == "__main__":
    unittest.main()
