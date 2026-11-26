"""Armazenamento JSON local, atomico e validado para conhecimento."""

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import uuid


class MemoryStoreError(ValueError):
    """Erro de validacao ou integridade da memoria persistente."""


class MemoryStore:
    FORMAT = "alpha_knowledge_memory_v1"

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else Path("memory/saved/knowledge.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._items = self._read()

    @staticmethod
    def _validate_text(value, field):
        if not isinstance(value, str) or not value.strip():
            raise MemoryStoreError(f"{field} deve ser texto nao vazio.")
        return value.strip()

    @classmethod
    def _validate_tags(cls, tags):
        if tags is None:
            return []
        if not isinstance(tags, (list, tuple)):
            raise MemoryStoreError("tags deve ser uma lista de textos.")
        result = []
        for tag in tags:
            result.append(cls._validate_text(tag, "Cada tag"))
        if len(set(result)) != len(result):
            raise MemoryStoreError("As tags nao podem estar duplicadas.")
        return result

    def _read(self):
        if not self.path.exists():
            return {}
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            raise MemoryStoreError("Nao foi possivel ler a memoria persistente.") from error
        if not isinstance(payload, dict) or payload.get("format") != self.FORMAT:
            raise MemoryStoreError("Formato da memoria desconhecido ou invalido.")
        records = payload.get("items")
        if not isinstance(records, list):
            raise MemoryStoreError("A lista de conhecimentos esta invalida.")
        items = {}
        for record in records:
            if not isinstance(record, dict):
                raise MemoryStoreError("Registo de memoria invalido.")
            item_id = record.get("id")
            content = record.get("content")
            source = record.get("source")
            tags = record.get("tags")
            created_at = record.get("created_at")
            if not isinstance(item_id, str) or not item_id.strip() or item_id in items:
                raise MemoryStoreError("ID de conhecimento invalido ou duplicado.")
            self._validate_text(content, "content")
            self._validate_text(source, "source")
            self._validate_tags(tags)
            if not isinstance(created_at, str) or not created_at.strip():
                raise MemoryStoreError("created_at invalido.")
            items[item_id] = {
                "id": item_id,
                "content": content,
                "source": source,
                "tags": list(tags),
                "created_at": created_at,
            }
        return items

    def _write(self):
        payload = {
            "format": self.FORMAT,
            "items": [deepcopy(item) for item in self._items.values()],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=str(self.path.parent),
                prefix=".knowledge-", suffix=".tmp", delete=False
            ) as handle:
                temp_path = Path(handle.name)
                json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(temp_path), str(self.path))
        except (OSError, TypeError, ValueError) as error:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise MemoryStoreError("Nao foi possivel guardar a memoria com seguranca.") from error

    def add(self, content, source="user", tags=None):
        content = self._validate_text(content, "content")
        source = self._validate_text(source, "source")
        tags = self._validate_tags(tags)
        item_id = str(uuid.uuid4())
        record = {
            "id": item_id,
            "content": content,
            "source": source,
            "tags": tags,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._items[item_id] = record
        try:
            self._write()
        except Exception:
            self._items.pop(item_id, None)
            raise
        return deepcopy(record)

    def get(self, item_id):
        if not isinstance(item_id, str):
            raise TypeError("ID deve ser texto.")
        item = self._items.get(item_id)
        return deepcopy(item) if item is not None else None

    def list_all(self):
        return [deepcopy(item) for item in self._items.values()]

    def list(self):
        return self.list_all()

    def search(self, query):
        query = self._validate_text(query, "query").casefold()
        return [
            deepcopy(item) for item in self._items.values()
            if query in item["content"].casefold()
            or query in item["source"].casefold()
            or any(query in tag.casefold() for tag in item["tags"])
        ]

    def delete(self, item_id):
        if not isinstance(item_id, str) or not item_id:
            raise TypeError("ID deve ser texto nao vazio.")
        if item_id not in self._items:
            return False
        removed = self._items.pop(item_id)
        try:
            self._write()
        except Exception:
            self._items[item_id] = removed
            raise
        return True

    def count(self):
        return len(self._items)
