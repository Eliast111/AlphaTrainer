import unittest

from multi_ai import MultiAIManager


class Registry:
    def list_models(self):
        return ["first", "second"]


class ModelManager:
    registry = Registry()


class Runtime:
    manager = ModelManager()

    def __init__(self):
        self.calls = []

    def execute(self, name, operation, *args, **kwargs):
        self.calls.append((name, operation, args, kwargs))
        value = args[0]
        return value + (1 if name == "first" else 10)


class TestMultiAIPipeline(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime()
        self.manager = MultiAIManager(self.runtime)

    def test_pipeline_passes_output_to_next_model(self):
        result = self.manager.execute_pipeline([
            {"model": "first", "operation": "predict"},
            {"model": "second", "operation": "forward"},
        ], 5)
        self.assertEqual(result["result"], 16)
        self.assertEqual([item["result"] for item in result["steps"]], [6, 16])
        self.assertEqual(self.runtime.calls[1][2], (6,))

    def test_pipeline_forwards_step_options(self):
        self.manager.execute_pipeline([
            {"model": "first", "operation": "generate", "kwargs": {"limit": 3}}
        ], 1)
        self.assertEqual(self.runtime.calls[0][3], {"limit": 3})

    def test_empty_pipeline_is_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.execute_pipeline([], 1)

    def test_invalid_later_step_is_rejected_before_execution(self):
        with self.assertRaises(ValueError):
            self.manager.execute_pipeline([
                {"model": "first", "operation": "predict"},
                {"model": "second", "operation": "unknown"},
            ], 1)
        self.assertEqual(self.runtime.calls, [])

    def test_unknown_later_model_is_rejected_before_execution(self):
        with self.assertRaises(KeyError):
            self.manager.execute_pipeline([
                {"model": "first", "operation": "predict"},
                {"model": "missing", "operation": "predict"},
            ], 1)
        self.assertEqual(self.runtime.calls, [])

    def test_invalid_step_options_are_rejected_before_execution(self):
        with self.assertRaises(TypeError):
            self.manager.execute_pipeline([
                {"model": "first", "operation": "predict", "kwargs": []}
            ], 1)
        self.assertEqual(self.runtime.calls, [])


if __name__ == "__main__":
    unittest.main()
