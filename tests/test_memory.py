import json
import tempfile
import unittest
from pathlib import Path

from memory import MemoryStore, MemoryStoreError


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "nested" / "knowledge.json"
        self.store = MemoryStore(self.path)

    def tearDown(self):
        self.temp.cleanup()

    def test_add_and_get_returns_record(self):
        item = self.store.add("Alpha aprende", source="user", tags=["alpha"])
        self.assertTrue(item["id"])
        self.assertEqual(self.store.get(item["id"])["content"], "Alpha aprende")

    def test_persists_between_instances(self):
        item = self.store.add("Persistente")
        restored = MemoryStore(self.path)
        self.assertEqual(restored.get(item["id"]), item)

    def test_list_and_count(self):
        self.store.add("um")
        self.store.add("dois")
        self.assertEqual(len(self.store.list_all()), 2)
        self.assertEqual(self.store.count(), 2)

    def test_search_content_source_and_tags(self):
        self.store.add("Rede neural", source="manual", tags=["treino"])
        self.assertEqual(len(self.store.search("NEURAL")), 1)
        self.assertEqual(len(self.store.search("manual")), 1)
        self.assertEqual(len(self.store.search("treino")), 1)

    def test_delete(self):
        item = self.store.add("apagar")
        self.assertTrue(self.store.delete(item["id"]))
        self.assertFalse(self.store.delete(item["id"]))
        self.assertEqual(self.store.count(), 0)

    def test_returns_defensive_copies(self):
        item = self.store.add("original", tags=["tag"])
        item["content"] = "alterado"
        item["tags"].append("outra")
        self.assertEqual(self.store.get(item["id"])["content"], "original")
        self.assertEqual(self.store.get(item["id"])["tags"], ["tag"])

    def test_rejects_empty_content(self):
        with self.assertRaises(MemoryStoreError):
            self.store.add("  ")

    def test_rejects_invalid_source_and_tags(self):
        with self.assertRaises(MemoryStoreError):
            self.store.add("conteudo", source=" ")
        with self.assertRaises(MemoryStoreError):
            self.store.add("conteudo", tags="tag")
        with self.assertRaises(MemoryStoreError):
            self.store.add("conteudo", tags=["tag", "tag"])

    def test_invalid_file_is_rejected(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("{broken", encoding="utf-8")
        with self.assertRaises(MemoryStoreError):
            MemoryStore(self.path)

    def test_unknown_format_is_rejected(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"format": "other", "items": []}), encoding="utf-8")
        with self.assertRaises(MemoryStoreError):
            MemoryStore(self.path)


if __name__ == "__main__":
    unittest.main()
