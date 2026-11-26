import tempfile
import unittest

from data.dataset import Dataset
from persistence import PersistenceManager

from core import AlphaCore
from models.contracts import ModelCapabilities


class CustomModel:
    def fit(self, data, epochs=1, **options):
        return {"epochs_run": epochs, "loss": 0.1}

    def evaluate(self, data):
        return {"loss": 0.1, "samples": len(data)}

    def predict(self, inputs):
        return sum(inputs) + self.bias

    def __init__(self, bias=0):
        self.bias = bias

    def forward(self, inputs):
        return self.predict(inputs) * 2


class CustomModelAdapter:
    model_type = "custom"
    architecture = "custom_test"
    capabilities = ModelCapabilities(
        train=True,
        evaluate=True,
        predict=True,
        forward=True,
    )

    def validate(self, model):
        if not isinstance(model, CustomModel):
            raise TypeError("Modelo personalizado invalido.")

    def export_state(self, model):
        return {"bias": model.bias}

    def restore_state(self, state):
        return CustomModel(bias=state["bias"])


class InvalidAdapter:
    model_type = "custom"
    architecture = "invalid"
    capabilities = {"predict": True}

    def validate(self, model):
        pass


class CustomModelAdapterTests(unittest.TestCase):
    def setUp(self):
        self.core = AlphaCore()

    def test_legacy_registration_keeps_capabilities_disabled(self):
        self.core.register_model("legacy", object())
        capabilities = self.core.model_capabilities("legacy")
        self.assertFalse(any(capabilities.values()))

    def test_multiple_legacy_models_do_not_register_inferred_adapters(self):
        class LegacyModel:
            pass

        self.core.register_model("legacy_one", LegacyModel())
        self.core.register_model("legacy_two", LegacyModel())

        self.assertEqual(
            self.core.model_capabilities("legacy_one"),
            self.core.model_capabilities("legacy_two"),
        )
        self.assertFalse(any(self.core.model_capabilities("legacy_one").values()))

    def test_custom_adapter_registration(self):
        model = CustomModel()
        adapter = CustomModelAdapter()

        self.core.register_model(
            "custom", model, adapter=adapter
        )

        self.assertIs(self.core.get_model("custom"), model)
        self.assertEqual(
            self.core.model_metadata("custom")["architecture"],
            "custom_test",
        )
        self.assertTrue(
            self.core.model_capabilities("custom")["train"]
        )

    def test_custom_model_runtime_prediction(self):
        self.core.register_model(
            "custom", CustomModel(), adapter=CustomModelAdapter()
        )
        self.assertEqual(
            self.core.runtime_predict("custom", [2, 3]), 5
        )
        self.assertEqual(
            self.core.runtime_forward("custom", [2, 3]), 10
        )

    def test_custom_model_training_and_evaluation(self):
        self.core.register_model(
            "custom", CustomModel(), adapter=CustomModelAdapter()
        )

        result = self.core.train_universal(
            "custom", [1, 2], epochs=3
        )
        self.assertEqual(result["epochs_run"], 3)

        evaluation = self.core.evaluate_universal(
            "custom", [1, 2]
        )
        self.assertEqual(evaluation["metrics"]["loss"], 0.1)

    def test_custom_adapter_state_export_and_restore(self):
        adapter = CustomModelAdapter()
        model = CustomModel(bias=7)
        self.core.register_model("custom", model, adapter=adapter)

        payload = self.core.model_manager.export_custom_state("custom")

        restored = AlphaCore()
        restored.model_manager.register_adapter(adapter)
        restored.model_manager.restore_custom_model("recovered", payload)

        self.assertEqual(
            restored.runtime_predict("recovered", [2, 3]), 12
        )

    def test_custom_restore_rejects_unregistered_adapter(self):
        adapter = CustomModelAdapter()
        self.core.register_model(
            "custom", CustomModel(bias=4), adapter=adapter
        )
        payload = self.core.model_manager.export_custom_state("custom")

        restored = AlphaCore()
        with self.assertRaises((KeyError, ValueError)):
            restored.model_manager.restore_custom_model("recovered", payload)

    def test_custom_model_persistence_roundtrip_with_dataset(self):
        adapter = CustomModelAdapter()
        self.core.register_model("custom", CustomModel(bias=9), adapter=adapter)
        dataset = Dataset([([1, 2], [3]), ([2, 3], [5])])

        with tempfile.TemporaryDirectory() as directory:
            persistence = PersistenceManager(directory)
            persistence.save_all(self.core, {"custom": dataset})

            restored = AlphaCore()
            restored.model_manager.register_adapter(adapter)
            datasets = persistence.load_all(restored)

            self.assertEqual(restored.runtime_predict("custom", [2, 3]), 14)
            self.assertIn("custom", datasets)
            self.assertEqual(len(datasets["custom"]), 2)
            self.assertEqual(
                restored.model_metadata("custom")["architecture"],
                "custom_test",
            )
            self.assertEqual(persistence.warnings, [])

    def test_custom_model_persistence_requires_trusted_adapter(self):
        adapter = CustomModelAdapter()
        self.core.register_model("custom", CustomModel(bias=2), adapter=adapter)

        with tempfile.TemporaryDirectory() as directory:
            persistence = PersistenceManager(directory)
            persistence.save_all(self.core, {})

            restored = AlphaCore()
            persistence.load_all(restored)

            self.assertNotIn("custom", restored.list_models())
            self.assertTrue(persistence.warnings)

    def test_custom_model_persistence_rejects_tampered_non_finite_state(self):
        import json

        adapter = CustomModelAdapter()
        self.core.register_model("custom", CustomModel(bias=2), adapter=adapter)

        with tempfile.TemporaryDirectory() as directory:
            persistence = PersistenceManager(directory)
            persistence.save_all(self.core, {})

            with open(persistence.manifest_path, encoding="utf-8") as file:
                manifest = json.load(file)
            checkpoint = persistence.models_dir / manifest["model_files"]["custom"]
            with open(checkpoint, "w", encoding="utf-8") as file:
                json.dump({
                    "format": "alpha_custom_model_state_v1",
                    "model_type": "custom",
                    "architecture": "custom_test",
                    "state": {"bias": float("nan")},
                }, file)

            restored = AlphaCore()
            restored.model_manager.register_adapter(adapter)
            persistence.load_all(restored)

            self.assertNotIn("custom", restored.list_models())
            self.assertTrue(persistence.warnings)

    def test_invalid_adapter_rejected(self):
        with self.assertRaises((TypeError, ValueError)):
            self.core.register_model(
                "invalid", CustomModel(), adapter=InvalidAdapter()
            )


if __name__ == "__main__":
    unittest.main()
