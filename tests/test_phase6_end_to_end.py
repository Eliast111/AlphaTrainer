import tempfile
import unittest
from pathlib import Path

from core import AlphaCore
from continuous_learning import build_phase6_system
from learning.optimizer import GradientDescent


class Phase6EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.alpha = AlphaCore()
        self.alpha.create_model(
            "modelo_ativo", [1, 1], activation="linear",
            output_activation="linear", seed=11,
        )
        self.phase6 = build_phase6_system(
            self.alpha, Path(self.temp.name) / "knowledge.json"
        )

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def converter(record):
        left, right = record["content"].split("=>")
        return ([float(left.strip())], [float(right.strip())])

    def test_complete_cycle_from_persistent_knowledge_to_manual_acceptance(self):
        original_before = self.alpha.get_model("modelo_ativo").forward([1.0])
        first = self.phase6.knowledge.receive("0.0 => 0.0", tags=["train"])
        second = self.phase6.knowledge.receive("1.0 => 2.0", tags=["train"])
        self.assertEqual(self.phase6.memory.count(), 2)

        # A nova informacao e guardada, mas nao inicia treino por si so.
        self.assertEqual(self.phase6.continuous_learning.list_candidates(), [])
        self.phase6.continuous_learning.create_candidate(
            "modelo_ativo", "modelo_candidato"
        )
        prepared = self.phase6.training_bridge.prepare_training_data(
            [first["id"], second["id"]], self.converter
        )
        self.assertEqual(len(prepared), 2)

        training = self.phase6.training_bridge.train_candidate(
            "modelo_candidato",
            [first["id"], second["id"]],
            self.converter,
            optimizer=GradientDescent(learning_rate=0.05),
            epochs=20,
        )
        self.assertEqual(training["sample_count"], 2)
        self.assertEqual(
            self.phase6.continuous_learning.get_candidate("modelo_candidato")["state"],
            "trained",
        )

        # Validacao separada dos exemplos de treino.
        validation = [([0.5], [1.0]), ([1.5], [3.0])]
        evaluation = self.phase6.continuous_learning.evaluate_candidate(
            "modelo_candidato", validation
        )
        self.assertIn("metrics", evaluation)
        self.assertEqual(
            self.phase6.continuous_learning.get_candidate("modelo_candidato")["state"],
            "evaluated",
        )
        self.assertEqual(
            self.alpha.get_model("modelo_ativo").forward([1.0]), original_before
        )

        # Aprovar exige uma chamada explicita; nao substitui o modelo ativo.
        accepted = self.phase6.continuous_learning.accept_candidate("modelo_candidato")
        self.assertEqual(accepted["state"], "accepted")
        self.assertEqual(
            self.alpha.get_model("modelo_ativo").forward([1.0]), original_before
        )

    def test_memory_and_knowledge_survive_restart(self):
        item = self.phase6.knowledge.receive("Conhecimento guardado")
        restored = build_phase6_system(
            self.alpha, Path(self.temp.name) / "knowledge.json"
        )
        self.assertEqual(restored.knowledge.get(item["id"])["content"], "Conhecimento guardado")

    def test_reject_path_does_not_modify_original_model(self):
        before = self.alpha.get_model("modelo_ativo").forward([0.25])
        self.phase6.continuous_learning.create_candidate("modelo_ativo", "descartar")
        self.phase6.continuous_learning.reject_candidate("descartar")
        self.assertEqual(self.alpha.get_model("modelo_ativo").forward([0.25]), before)


if __name__ == "__main__":
    unittest.main()
