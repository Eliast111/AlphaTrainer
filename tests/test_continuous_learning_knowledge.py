import unittest

from continuous_learning.knowledge_bridge import (
    KnowledgeTrainingBridge,
    KnowledgeTrainingError,
)


class FakeKnowledgeManager:
    def __init__(self):
        self.records = [
            {"id": "k1", "content": "Primeiro facto", "source": "user", "tags": []},
            {"id": "k2", "content": "Segundo facto", "source": "user", "tags": ["teste"]},
            {"id": "k3", "content": "Terceiro facto", "source": "import", "tags": []},
        ]

    def list_all(self):
        return self.records


class FakeContinuousLearningManager:
    def __init__(self):
        self.calls = []

    def train_candidate(self, candidate_name, training_data, **options):
        self.calls.append((candidate_name, training_data, options))
        return {"final_loss": 0.25}


class KnowledgeBridgeTests(unittest.TestCase):
    def setUp(self):
        self.knowledge = FakeKnowledgeManager()
        self.continuous = FakeContinuousLearningManager()
        self.bridge = KnowledgeTrainingBridge(self.knowledge, self.continuous)

    def test_only_explicitly_selected_knowledge_is_prepared(self):
        data = self.bridge.prepare_training_data(
            ["k3", "k1"], lambda item: item["content"]
        )
        self.assertEqual(data, ["Terceiro facto", "Primeiro facto"])

    def test_training_uses_selected_knowledge_and_does_not_approve(self):
        result = self.bridge.train_candidate(
            "candidate", ["k2"], lambda item: item["content"], epochs=3
        )
        self.assertEqual(result["sample_count"], 1)
        self.assertEqual(result["knowledge_ids"], ["k2"])
        self.assertEqual(self.continuous.calls[0][0], "candidate")
        self.assertEqual(self.continuous.calls[0][1], ["Segundo facto"])
        self.assertEqual(self.continuous.calls[0][2]["epochs"], 3)

    def test_unknown_knowledge_id_is_rejected(self):
        with self.assertRaises(KeyError):
            self.bridge.prepare_training_data(["missing"], lambda item: item["content"])

    def test_empty_selection_is_rejected(self):
        with self.assertRaises(KnowledgeTrainingError):
            self.bridge.prepare_training_data([], lambda item: item["content"])

    def test_converter_is_required(self):
        with self.assertRaises(TypeError):
            self.bridge.prepare_training_data(["k1"], None)

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(KnowledgeTrainingError):
            self.bridge.prepare_training_data(
                ["k1", "k1"], lambda item: item["content"]
            )

    def test_converter_receives_a_copy(self):
        def mutate(item):
            item["content"] = "alterado"
            return item["content"]

        self.bridge.prepare_training_data(["k1"], mutate)
        self.assertEqual(self.knowledge.records[0]["content"], "Primeiro facto")

    def test_invalid_content_is_rejected(self):
        self.knowledge.records[0]["content"] = "  "
        with self.assertRaises(KnowledgeTrainingError):
            self.bridge.prepare_training_data(["k1"], lambda item: item["content"])

    def test_empty_conversion_is_rejected(self):
        with self.assertRaises(KnowledgeTrainingError):
            self.bridge.prepare_training_data(["k1"], lambda item: None)

    def test_knowledge_intake_does_not_trigger_training(self):
        self.assertEqual(self.continuous.calls, [])

    def test_incompatible_managers_are_rejected(self):
        with self.assertRaises(TypeError):
            KnowledgeTrainingBridge(object(), self.continuous)
        with self.assertRaises(TypeError):
            KnowledgeTrainingBridge(self.knowledge, object())


if __name__ == "__main__":
    unittest.main()
