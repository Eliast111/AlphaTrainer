"""Recebe e organiza conhecimento sem iniciar treino automaticamente."""

from copy import deepcopy


class KnowledgeManager:
    def __init__(self, memory):
        if memory is None:
            raise TypeError("memory e obrigatorio.")
        required = ("add", "list_all", "get", "delete", "count", "search")
        missing = [name for name in required if not callable(getattr(memory, name, None))]
        if missing:
            raise TypeError("MemoryStore incompativel; faltam: " + ", ".join(missing))
        self.memory = memory

    @staticmethod
    def _text(value, field):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} deve ser texto nao vazio.")
        return value.strip()

    def receive(self, content, source="user", tags=None):
        content = self._text(content, "content")
        source = self._text(source, "source")
        if tags is not None and not isinstance(tags, (list, tuple)):
            raise ValueError("tags deve ser uma lista de textos.")
        normalized_tags = []
        for tag in tags or []:
            normalized_tags.append(self._text(tag, "tag"))
        if len(set(normalized_tags)) != len(normalized_tags):
            raise ValueError("tags nao podem estar duplicadas.")
        normalized = content.casefold()
        for item in self.memory.list_all():
            if item["content"].strip().casefold() == normalized:
                return deepcopy(item)
        return self.memory.add(content, source=source, tags=normalized_tags)

    def search(self, query):
        return self.memory.search(query)

    def list_all(self):
        return self.memory.list_all()

    def get(self, item_id):
        return self.memory.get(item_id)

    def remove(self, item_id):
        return self.memory.delete(item_id)

    def count(self):
        return self.memory.count()
