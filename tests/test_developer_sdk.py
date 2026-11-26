import unittest

from core.alpha_core import AlphaCore
from learning.optimizer import GradientDescent
from sdk import (DeveloperSDK, AlphaTrainerSDK, CallableAIAdapter,
                 AIIntegrationRegistry, IntegrationError)


class FakeCore:
    def __init__(self):
        self.models = {"a": {"train": True, "predict": True, "evaluate": True}}
        self.calls = []

    def create_model(self, *args, **kwargs): return (args, kwargs)
    def create_language_model(self, *args, **kwargs): return (args, kwargs)
    def register_model(self, *args, **kwargs): return args
    def list_models(self): return list(self.models)
    def model_metadata(self, name): return {"name": name}
    def model_capabilities(self, name): return self.models[name]
    def train_universal(self, *args, **kwargs): return {"epochs": kwargs.get("epochs", 1)}
    def runtime_predict(self, name, value): return value
    def runtime_forward(self, name, value): return value
    def runtime_generate(self, name, prompt="", **kwargs): return prompt
    def evaluate_universal(self, name, data): return {"score": 1}
    def run_multi_ai(self, names, operation, value, **kwargs):
        return {name: (operation, value) for name in names}
    def run_multi_ai_pipeline(self, steps, initial_input):
        return {"steps": list(steps), "result": initial_input}


class IntegrationTests(unittest.TestCase):
    def test_adapter_predict_and_generate(self):
        adapter = CallableAIAdapter("external", predict=lambda x, n=1: [v*n for v in x],
                                    generate=lambda p: p + "!")
        self.assertEqual(adapter.execute("predict", [2], n=3), [6])
        self.assertEqual(adapter.execute("generate", "Alpha"), "Alpha!")

    def test_adapter_validation(self):
        with self.assertRaises(ValueError): CallableAIAdapter(" ")
        with self.assertRaises(ValueError): CallableAIAdapter("empty")
        with self.assertRaises(TypeError): CallableAIAdapter("bad", predict=4)

    def test_unsupported_operation(self):
        adapter = CallableAIAdapter("external", predict=lambda x: x)
        with self.assertRaises(IntegrationError): adapter.execute("train", [])
        with self.assertRaises(IntegrationError): adapter.execute("generate", "x")

    def test_registry_explicit_registration_and_duplicate_guard(self):
        registry = AIIntegrationRegistry()
        adapter = CallableAIAdapter("external", predict=lambda x: x)
        registry.register(adapter)
        with self.assertRaises(ValueError): registry.register(adapter)
        self.assertEqual(registry.list(), ["external"])
        self.assertEqual(registry.execute("external", "predict", [1]), [1])

    def test_registry_rejects_unknown_adapter(self):
        with self.assertRaises(KeyError): AIIntegrationRegistry().get("missing")

    def test_registry_replace_and_remove(self):
        registry = AIIntegrationRegistry()
        registry.register(CallableAIAdapter("x", predict=lambda x: x))
        registry.register(CallableAIAdapter("x", generate=lambda x: x), replace=True)
        self.assertTrue(registry.capabilities("x")["generate"])
        registry.remove("x")
        self.assertEqual(registry.list(), [])


class DeveloperSDKTests(unittest.TestCase):
    def test_alias_and_core_validation(self):
        self.assertIs(AlphaTrainerSDK, DeveloperSDK)
        with self.assertRaises(TypeError): DeveloperSDK(object())

    def test_register_and_run_external_ai(self):
        sdk = DeveloperSDK(FakeCore())
        sdk.register_external_ai("demo", predict=lambda x, factor=1: [v*factor for v in x])
        self.assertEqual(sdk.run_external_ai("demo", "predict", [2], factor=4), [8])
        self.assertEqual(sdk.list_external_ais(), ["demo"])
        self.assertTrue(sdk.external_ai_capabilities("demo")["predict"])

    def test_remove_external_ai(self):
        sdk = DeveloperSDK(FakeCore())
        sdk.register_external_ai("demo", generate=lambda x: x)
        self.assertEqual(sdk.remove_external_ai("demo"), "demo")
        self.assertEqual(sdk.list_external_ais(), [])

    def test_multi_ai_and_pipeline_forwarded(self):
        sdk = DeveloperSDK(FakeCore())
        self.assertEqual(sdk.run_many(["a"], "predict", [1]), {"a": ("predict", [1])})
        result = sdk.pipeline([{"model": "a", "operation": "predict"}], [1])
        self.assertEqual(result["result"], [1])

    def test_model_card_is_metadata_only(self):
        sdk = DeveloperSDK(FakeCore())
        card = sdk.model_card("a")
        self.assertEqual(card["format"], "alphatrainer_model_card_v1")
        self.assertNotIn("weights", card)

    def test_dataset_helper(self):
        dataset = DeveloperSDK.dataset([([1], [2])])
        self.assertEqual(len(dataset), 1)


class RealCoreIntegrationTests(unittest.TestCase):
    def test_dense_sdk_workflow(self):
        sdk = DeveloperSDK(AlphaCore())
        sdk.create_dense_model("phase8_dense", [1, 1], activation="linear")
        data = sdk.dataset([([1.0], [2.0]), ([2.0], [4.0])])
        result = sdk.train_and_evaluate(
            "phase8_dense", data, optimizer=GradientDescent(learning_rate=0.01), epochs=2
        )
        self.assertEqual(result["training"]["epochs"], 2)
        self.assertTrue(result["evaluation"])
        self.assertEqual(sdk.model_card("phase8_dense")["format"], "alphatrainer_model_card_v1")


if __name__ == "__main__":
    unittest.main()
