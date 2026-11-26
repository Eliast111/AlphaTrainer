import unittest

from core import AlphaCore
from continuous_learning import build_continuous_learning_manager
from learning.optimizer import GradientDescent


class ContinuousLearningIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.alpha = AlphaCore()
        self.alpha.create_model(
            "modelo_original", [1, 1], activation="linear",
            output_activation="linear", seed=7,
        )
        self.manager = build_continuous_learning_manager(self.alpha)

    def test_factory_connects_real_alpha_core_engines(self):
        self.assertIs(
            self.manager.model_manager, self.alpha.model_manager
        )
        self.assertIs(
            self.manager.training_engine, self.alpha.training_engine
        )
        self.assertIs(
            self.manager.evaluation_engine, self.alpha.evaluation_engine
        )

    def test_real_training_evaluation_and_manual_acceptance(self):
        original_before = self.alpha.get_model("modelo_original").forward([1.0])
        self.manager.create_candidate("modelo_original", "candidato_v1")

        training_data = [([0.0], [0.0]), ([1.0], [2.0])]
        validation_data = [([0.5], [1.0]), ([1.5], [3.0])]

        training = self.manager.train_candidate(
            "candidato_v1", training_data,
            optimizer=GradientDescent(learning_rate=0.05),
            epochs=20,
        )
        self.assertIn("final_loss", training)
        self.assertEqual(
            self.manager.get_candidate("candidato_v1")["state"],
            "trained",
        )

        evaluation = self.manager.evaluate_candidate(
            "candidato_v1", validation_data
        )
        self.assertIn("metrics", evaluation)
        self.assertEqual(
            self.manager.get_candidate("candidato_v1")["state"],
            "evaluated",
        )

        original_after = self.alpha.get_model("modelo_original").forward([1.0])
        self.assertEqual(original_before, original_after)

        accepted = self.manager.accept_candidate("candidato_v1")
        self.assertEqual(accepted["state"], "accepted")

    def test_rejects_object_without_alpha_core_engines(self):
        with self.assertRaises(TypeError):
            build_continuous_learning_manager(object())


if __name__ == "__main__":
    unittest.main()
