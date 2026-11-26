import tempfile
import unittest
from pathlib import Path

from knowledge import KnowledgeManager
from memory import MemoryStore


class KnowledgeManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.memory = MemoryStore(Path(self.temp.name) / "knowledge.json")
        self.manager = KnowledgeManager(self.memory)

    def tearDown(self):
        self.temp.cleanup()

    def test_receive_and_list(self):
        item = self.manager.receive("Novo conhecimento", source="user", tags=["novo"])
        self.assertEqual(self.manager.list_all(), [item])

    def test_duplicate_content_is_case_insensitive(self):
        first = self.manager.receive("Alpha aprende")
        second = self.manager.receive(" alpha APRENDE ", source="import")
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(self.manager.count(), 1)

    def test_search(self):
        self.manager.receive("Treino incremental", tags=["fase6"])
        self.assertEqual(len(self.manager.search("incremental")), 1)
        self.assertEqual(len(self.manager.search("fase6")), 1)

    def test_get_and_remove(self):
        item = self.manager.receive("Remover depois")
        self.assertEqual(self.manager.get(item["id"]), item)
        self.assertTrue(self.manager.remove(item["id"]))
        self.assertIsNone(self.manager.get(item["id"]))

    def test_invalid_content_is_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.receive(" ")

    def test_invalid_source_is_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.receive("texto", source=" ")

    def test_invalid_tags_are_rejected(self):
        with self.assertRaises(ValueError):
            self.manager.receive("texto", tags="tag")

    def test_invalid_tags_are_rejected_even_for_duplicate_content(self):
        self.manager.receive("texto repetido")
        with self.assertRaises(ValueError):
            self.manager.receive("TEXTO REPETIDO", tags=[" "])

    def test_requires_memory_store_interface(self):
        with self.assertRaises(TypeError):
            KnowledgeManager(object())

    def test_intake_does_not_start_training(self):
        self.manager.receive("Apenas armazenar")
        self.assertEqual(self.manager.count(), 1)


if __name__ == "__main__":
    unittest.main()
