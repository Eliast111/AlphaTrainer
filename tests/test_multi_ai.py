import unittest

from multi_ai import MultiAIManager


class FakeRegistry:
    def __init__(self):
        self.models = {"a": object(), "b": object()}

    def list_models(self):
        return list(self.models)


class FakeModelManager:
    def __init__(self):
        self.registry = FakeRegistry()


class FakeRuntime:
    def __init__(self):
        self.manager = FakeModelManager()
        self.calls = []

    def execute(self, name, operation, *args, **kwargs):
        self.calls.append((name, operation, args, kwargs))
        return {"model": name, "operation": operation, "args": args}


class TestMultiAIManager(unittest.TestCase):
    def setUp(self):
        self.runtime = FakeRuntime()
        self.multi = MultiAIManager(self.runtime)

    def test_lists_registered_models_sorted(self):
        self.assertEqual(self.multi.list_models(), ["a", "b"])

    def test_has_model(self):
        self.assertTrue(self.multi.has_model("a"))
        self.assertFalse(self.multi.has_model("missing"))

    def test_executes_single_model(self):
        result = self.multi.execute("a", "predict", [1, 2])
        self.assertEqual(result["model"], "a")

    def test_executes_multiple_models_and_keeps_results_separate(self):
        results = self.multi.execute_many(["b", "a"], "predict", [3])
        self.assertEqual(list(results), ["b", "a"])
        self.assertEqual(results["a"]["model"], "a")
        self.assertEqual(results["b"]["model"], "b")

    def test_forwards_keyword_options(self):
        self.multi.execute("a", "generate", "ola", temperature=0.2)
        self.assertEqual(self.runtime.calls[0][3], {"temperature": 0.2})

    def test_rejects_empty_model_list(self):
        with self.assertRaises(ValueError):
            self.multi.execute_many([], "predict", [1])
        self.assertEqual(self.runtime.calls, [])

    def test_rejects_duplicate_names_before_execution(self):
        with self.assertRaises(ValueError):
            self.multi.execute_many(["a", "a"], "predict", [1])
        self.assertEqual(self.runtime.calls, [])

    def test_rejects_unknown_model_before_any_execution(self):
        with self.assertRaises(KeyError):
            self.multi.execute_many(["a", "missing"], "predict", [1])
        self.assertEqual(self.runtime.calls, [])

    def test_rejects_invalid_operation(self):
        with self.assertRaises(ValueError):
            self.multi.execute("a", "train", [1])
        self.assertEqual(self.runtime.calls, [])

    def test_rejects_string_instead_of_name_list(self):
        with self.assertRaises(TypeError):
            self.multi.execute_many("a", "predict", [1])
        self.assertEqual(self.runtime.calls, [])

    def test_requires_compatible_runtime(self):
        with self.assertRaises(TypeError):
            MultiAIManager(object())


class TestMultiAIAlphaCoreIntegration(unittest.TestCase):
    def test_alpha_core_exposes_multi_ai_manager(self):
        from core import AlphaCore
        alpha = AlphaCore()
        self.assertIsInstance(alpha.multi_ai, MultiAIManager)

    def test_runs_multiple_real_dense_models(self):
        from core import AlphaCore
        alpha = AlphaCore()
        alpha.create_model("dense_a", [1, 1], activation="linear", seed=1)
        alpha.create_model("dense_b", [1, 1], activation="linear", seed=2)
        results = alpha.multi_ai.execute_many(
            ["dense_a", "dense_b"], "predict", [0.5]
        )
        self.assertEqual(set(results), {"dense_a", "dense_b"})
        self.assertIsInstance(results["dense_a"], list)
        self.assertIsInstance(results["dense_b"], list)

    def test_multi_ai_uses_existing_runtime_capabilities(self):
        from core import AlphaCore
        alpha = AlphaCore()
        alpha.create_model("dense", [1, 1])
        with self.assertRaises(Exception):
            alpha.multi_ai.execute("dense", "generate", "ola")


if __name__ == "__main__":
    unittest.main()
