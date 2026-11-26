import unittest

from continuous_learning import ContinuousLearningManager
from continuous_learning.manager import ContinuousLearningError


class FakeRegistry:
    def __init__(self):
        self.models = {"original": {"weight": 1}}


class FakeModelManager:
    def __init__(self):
        self.registry = FakeRegistry()

    def duplicate(self, source, target):
        from copy import deepcopy
        self.registry.models[target] = deepcopy(self.registry.models[source])
        return self.registry.models[target]


class FakeTraining:
    def __init__(self, manager):
        self.manager = manager

    def train(self, name, data, optimizer=None, epochs=100, **options):
        self.manager.registry.models[name]["weight"] += 1
        return {"epochs": epochs, "loss": 0.1}


class FakeEvaluation:
    def evaluate(self, name, data):
        return {"model": name, "metrics": {"mse": 0.1}}


class ContinuousLearningTests(unittest.TestCase):
    def setUp(self):
        self.models = FakeModelManager()
        self.manager = ContinuousLearningManager(
            self.models, FakeTraining(self.models), FakeEvaluation()
        )

    def test_candidate_is_independent_from_original(self):
        self.manager.create_candidate("original", "candidate")
        self.manager.train_candidate("candidate", [], epochs=2)
        self.assertEqual(self.models.registry.models["original"]["weight"], 1)
        self.assertEqual(self.models.registry.models["candidate"]["weight"], 2)

    def test_cannot_accept_before_evaluation(self):
        self.manager.create_candidate("original", "candidate")
        with self.assertRaises(ContinuousLearningError):
            self.manager.accept_candidate("candidate")

    def test_full_cycle_requires_explicit_acceptance(self):
        self.manager.create_candidate("original", "candidate")
        self.manager.train_candidate("candidate", [[0.0, 1.0]])
        self.manager.evaluate_candidate("candidate", [[1.0, 2.0]])
        self.assertEqual(self.manager.get_candidate("candidate")["state"], "evaluated")
        accepted = self.manager.accept_candidate("candidate")
        self.assertEqual(accepted["state"], "accepted")

    def test_cannot_evaluate_before_training(self):
        self.manager.create_candidate("original", "candidate")
        with self.assertRaises(ContinuousLearningError):
            self.manager.evaluate_candidate("candidate", [])

    def test_validation_data_must_be_separate_from_training_data(self):
        self.manager.create_candidate("original", "candidate")
        training_data = [[0.0, 1.0]]
        self.manager.train_candidate("candidate", training_data)
        with self.assertRaises(ContinuousLearningError):
            self.manager.evaluate_candidate("candidate", [[0.0, 1.0]])

    def test_rejected_candidate_cannot_be_accepted(self):
        self.manager.create_candidate("original", "candidate")
        self.manager.reject_candidate("candidate")
        with self.assertRaises(ContinuousLearningError):
            self.manager.accept_candidate("candidate")

    def test_candidate_results_are_defensive_copies(self):
        self.manager.create_candidate("original", "candidate")
        item = self.manager.get_candidate("candidate")
        item["state"] = "accepted"
        self.assertEqual(self.manager.get_candidate("candidate")["state"], "created")

    def test_duplicate_name_is_rejected(self):
        self.manager.create_candidate("original", "candidate")
        with self.assertRaises(ValueError):
            self.manager.create_candidate("original", "candidate")

    def test_training_failure_does_not_mark_candidate_trained(self):
        class BrokenTraining:
            def train(self, *args, **kwargs):
                raise RuntimeError("training failed")
        manager = ContinuousLearningManager(self.models, BrokenTraining(), FakeEvaluation())
        manager.create_candidate("original", "broken")
        with self.assertRaises(RuntimeError):
            manager.train_candidate("broken", [])
        self.assertEqual(manager.get_candidate("broken")["state"], "created")

    def test_unknown_candidate_raises(self):
        with self.assertRaises(KeyError):
            self.manager.get_candidate("missing")

    def test_original_model_name_is_preserved(self):
        self.manager.create_candidate("original", "candidate")
        self.assertIn("original", self.models.registry.models)
        self.assertIn("candidate", self.models.registry.models)


if __name__ == "__main__":
    unittest.main()
