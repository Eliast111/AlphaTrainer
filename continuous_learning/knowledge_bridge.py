"""Ligacao explicita entre KnowledgeManager e aprendizagem continua.

O modulo nao transforma texto em numeros por adivinhacao. A aplicacao fornece
um conversor adequado a arquitetura do modelo e seleciona os IDs que podem
ser usados no treino.
"""

from copy import deepcopy


class KnowledgeTrainingError(ValueError):
    """Erro ao preparar conhecimento para treino."""


class KnowledgeTrainingBridge:
    """Prepara conhecimento selecionado e treina apenas candidatos existentes."""

    def __init__(self, knowledge_manager, continuous_learning_manager):
        if knowledge_manager is None or not callable(
            getattr(knowledge_manager, "list_all", None)
        ):
            raise TypeError("knowledge_manager deve disponibilizar list_all().")
        if continuous_learning_manager is None or not callable(
            getattr(continuous_learning_manager, "train_candidate", None)
        ):
            raise TypeError(
                "continuous_learning_manager deve disponibilizar train_candidate()."
            )
        self.knowledge_manager = knowledge_manager
        self.continuous_learning_manager = continuous_learning_manager

    def prepare_training_data(self, knowledge_ids, converter):
        """Converte apenas os registos escolhidos em exemplos de treino.

        converter recebe uma copia do registo e devolve um exemplo compativel
        com o modelo (por exemplo, texto para um Transformer ou (X, y) para
        uma rede densa).
        """
        if not isinstance(knowledge_ids, (list, tuple)) or not knowledge_ids:
            raise KnowledgeTrainingError(
                "Seleciona pelo menos um ID de conhecimento."
            )
        if not callable(converter):
            raise TypeError("É necessário fornecer um converter explicito.")

        selected_ids = []
        for item_id in knowledge_ids:
            if not isinstance(item_id, str) or not item_id.strip():
                raise KnowledgeTrainingError("ID de conhecimento invalido.")
            if item_id in selected_ids:
                raise KnowledgeTrainingError("IDs de conhecimento duplicados.")
            selected_ids.append(item_id)

        records = self.knowledge_manager.list_all()
        if not isinstance(records, (list, tuple)):
            raise KnowledgeTrainingError("list_all() deve devolver uma lista.")

        indexed = {}
        for record in records:
            if not isinstance(record, dict):
                raise KnowledgeTrainingError(
                    "Cada registo de conhecimento deve ser um dicionario."
                )
            record_id = record.get("id")
            if not isinstance(record_id, str) or not record_id:
                raise KnowledgeTrainingError(
                    "Foi encontrado um registo sem ID valido."
                )
            if record_id in indexed:
                raise KnowledgeTrainingError("IDs duplicados no armazenamento.")
            indexed[record_id] = record

        missing = [item_id for item_id in selected_ids if item_id not in indexed]
        if missing:
            raise KeyError("Conhecimento nao encontrado: " + ", ".join(missing))

        training_data = []
        for item_id in selected_ids:
            record = deepcopy(indexed[item_id])
            content = record.get("content")
            if not isinstance(content, str) or not content.strip():
                raise KnowledgeTrainingError(
                    "O conhecimento selecionado nao tem conteudo textual valido."
                )
            example = converter(record)
            empty_container = isinstance(example, (str, list, tuple, dict)) and not example
            if example is None or empty_container:
                raise KnowledgeTrainingError(
                    "O conversor devolveu um exemplo vazio para " + item_id
                )
            training_data.append(example)

        return training_data

    def train_candidate(
        self,
        candidate_name,
        knowledge_ids,
        converter,
        optimizer=None,
        epochs=100,
        **options
    ):
        """Treina um candidato com conhecimento explicitamente selecionado.

        Este metodo nao avalia nem aprova o candidato. Essas decisoes continuam
        a ser passos separados e explicitos.
        """
        training_data = self.prepare_training_data(knowledge_ids, converter)
        result = self.continuous_learning_manager.train_candidate(
            candidate_name,
            training_data,
            optimizer=optimizer,
            epochs=epochs,
            **options
        )
        return {
            "candidate": candidate_name,
            "knowledge_ids": list(knowledge_ids),
            "sample_count": len(training_data),
            "training": deepcopy(result),
        }
