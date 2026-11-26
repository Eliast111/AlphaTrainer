import tempfile
import unittest

from core import AlphaCore
from persistence import PersistenceManager


class TestPhase12VersionRecovery(unittest.TestCase):
    def setUp(self):
        self.alpha = AlphaCore()
        model = self.alpha.create_model("versioned", [1, 1], activation="linear")

    def _complete_version(self, bias, loss):
        model = self.alpha.get_model("versioned")
        model.layers[-1].neurons[0].bias = float(bias)
        self.alpha.model_manager.update_training(
            "versioned", status="completed", metrics={"loss": loss}
        )

    def _predict(self):
        return self.alpha.predict("versioned", [0.0])[0]

    def test_initial_version_can_be_restored(self):
        self._complete_version(2, 0.2)
        self.assertEqual(self.alpha.model_metadata("versioned")["version"], 2)
        self.alpha.model_manager.restore_version("versioned", 1)
        self.assertAlmostEqual(self._predict(), 0.0)
        self.assertEqual(self.alpha.model_metadata("versioned")["active_version"], 1)

    def test_previous_trained_version_can_be_restored(self):
        self._complete_version(2, 0.2)
        self._complete_version(3, 0.1)
        self.alpha.model_manager.restore_version("versioned", 2)
        self.assertAlmostEqual(self._predict(), 2.0)
        self.assertEqual(self.alpha.model_metadata("versioned")["version"], 3)
        self.assertEqual(self.alpha.model_metadata("versioned")["active_version"], 2)

    def test_restoring_old_version_does_not_overwrite_newest_version_number(self):
        self._complete_version(2, 0.2)
        self.alpha.model_manager.restore_version("versioned", 1)
        self._complete_version(4, 0.05)
        metadata = self.alpha.model_metadata("versioned")
        self.assertEqual(metadata["version"], 3)
        self.assertEqual(metadata["active_version"], 3)
        self.assertEqual([x["version"] for x in metadata["version_history"]], [2, 3])

    def test_version_snapshots_survive_persistence_restart(self):
        self._complete_version(2, 0.2)
        self._complete_version(3, 0.1)
        with tempfile.TemporaryDirectory() as folder:
            persistence = PersistenceManager(folder)
            persistence.save_all(self.alpha, {})
            restored = AlphaCore()
            persistence.load_all(restored)
            restored.model_manager.restore_version("versioned", 2)
            self.assertAlmostEqual(restored.predict("versioned", [0.0])[0], 2.0)
            restored.model_manager.restore_version("versioned", 1)
            self.assertAlmostEqual(restored.predict("versioned", [0.0])[0], 0.0)

    def test_real_training_checkpoint_restart_and_recovery_cycle(self):
        from data.samples import load_sample
        from learning.optimizer import GradientDescent

        initial = self.alpha.predict("versioned", [0.5])
        self.alpha.train_model(
            "versioned", load_sample("linear"), GradientDescent(0.01),
            epochs=3,
        )
        trained = self.alpha.predict("versioned", [0.5])
        metadata = self.alpha.model_metadata("versioned")
        self.assertEqual(metadata["version"], 2)
        self.assertIsNotNone(metadata["version_history"][0]["checkpoint"])

        with tempfile.TemporaryDirectory() as folder:
            persistence = PersistenceManager(folder)
            persistence.save_all(self.alpha, {})
            restored = AlphaCore()
            persistence.load_all(restored)
            restored.model_manager.restore_version("versioned", 1)
            self.assertEqual(restored.predict("versioned", [0.5]), initial)
            restored.model_manager.restore_version("versioned", 2)
            self.assertEqual(restored.predict("versioned", [0.5]), trained)

    def test_missing_version_is_rejected(self):
        with self.assertRaises(ValueError):
            self.alpha.model_manager.restore_version("versioned", 9)

    def test_invalid_version_type_is_rejected(self):
        with self.assertRaises(ValueError):
            self.alpha.model_manager.restore_version("versioned", True)

    def test_checkpoint_payload_is_json_safe(self):
        self._complete_version(2, 0.2)
        metadata = self.alpha.model_manager.export_metadata("versioned")
        self.assertEqual(metadata["initial_checkpoint"]["format"], "alpha_native_checkpoint_v1")
        self.assertEqual(metadata["version_history"][0]["checkpoint"]["format"], "alpha_native_checkpoint_v1")


if __name__ == "__main__":
    unittest.main()
