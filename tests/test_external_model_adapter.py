import unittest

from core.alpha_core import AlphaCore
from sdk import DeveloperSDK, ExternalCallableModelAdapter


class ExternalModelAdapterTests(unittest.TestCase):
    def setUp(self):
        self.core = AlphaCore()
        self.sdk = DeveloperSDK(self.core)

    def test_external_predict_is_registered_in_core_runtime(self):
        self.sdk.register_external_model(
            "external_predict",
            predict=lambda values, scale=1: [value * scale for value in values],
        )
        self.assertEqual(
            self.sdk.predict("external_predict", [2, 3]), [2, 3]
        )
        self.assertEqual(
            self.core.runtime_predict("external_predict", [2, 3]), [2, 3]
        )
        capabilities = self.sdk.local.capabilities("external_predict")
        self.assertTrue(capabilities["predict"])
        self.assertFalse(capabilities["generate"])
        self.assertFalse(capabilities["train"])
        self.assertFalse(capabilities["evaluate"])
        self.assertFalse(capabilities["export"])

    def test_external_generate_is_registered_in_core_runtime(self):
        self.sdk.register_external_model(
            "external_generate", generate=lambda prompt, suffix="!": prompt + suffix
        )
        self.assertEqual(
            self.sdk.generate("external_generate", "Alpha", suffix="Trainer"),
            "AlphaTrainer",
        )

    def test_external_model_can_join_multi_ai_execution(self):
        self.sdk.register_external_model(
            "external_multi", predict=lambda values: [value + 1 for value in values]
        )
        result = self.sdk.run_many(
            ["external_multi"], "predict", [4]
        )
        self.assertEqual(result["external_multi"], [5])

    def test_multiple_models_reuse_compatible_adapter(self):
        self.sdk.register_external_model("external_a", predict=lambda x: x)
        self.sdk.register_external_model("external_b", predict=lambda x: x)
        self.assertIsInstance(
            self.core.model_manager.adapter_for("external_a"),
            ExternalCallableModelAdapter,
        )
        self.assertEqual(
            self.core.model_manager.adapter_for("external_a"),
            self.core.model_manager.adapter_for("external_b"),
        )

    def test_empty_or_invalid_external_model_rejected(self):
        with self.assertRaises(ValueError):
            self.sdk.register_external_model("empty")
        with self.assertRaises(TypeError):
            self.sdk.register_external_model("invalid", predict=123)

    def test_duplicate_model_name_does_not_replace_existing_model(self):
        self.sdk.create_dense_model("same_name", [1, 1])
        with self.assertRaises(ValueError):
            self.sdk.register_external_model("same_name", predict=lambda x: x)
        self.assertEqual(
            self.core.model_metadata("same_name")["architecture"], "dense"
        )


if __name__ == "__main__":
    unittest.main()
