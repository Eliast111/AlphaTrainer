"""Gestao segura de candidatos para aprendizagem continua.

O modelo original nunca e treinado por esta classe: todo o treino ocorre
numa copia independente criada por ModelManager. A promocao e sempre manual.
"""

from copy import deepcopy
import hashlib
import json


class ContinuousLearningError(RuntimeError):
    """Erro no ciclo de aprendizagem continua."""


class ContinuousLearningManager:
    VALID_STATES = {"created", "trained", "evaluated", "accepted", "rejected"}

    def __init__(self, model_manager, training_engine, evaluation_engine):
        for name, value in (
            ("model_manager", model_manager),
            ("training_engine", training_engine),
            ("evaluation_engine", evaluation_engine),
        ):
            if value is None:
                raise ValueError(name + " e obrigatorio.")
        self.model_manager = model_manager
        self.training_engine = training_engine
        self.evaluation_engine = evaluation_engine
        self._candidates = {}

    def create_candidate(self, source_model, candidate_name):
        if not isinstance(source_model, str) or not source_model.strip():
            raise ValueError("Nome do modelo original invalido.")
        if not isinstance(candidate_name, str) or not candidate_name.strip():
            raise ValueError("Nome do candidato invalido.")
        source_model = source_model.strip()
        candidate_name = candidate_name.strip()
        if candidate_name in self._candidates:
            raise ValueError("O candidato ja esta registado.")
        if candidate_name in self.model_manager.registry.models:
            raise ValueError("Ja existe um modelo com esse nome.")

        self.model_manager.duplicate(source_model, candidate_name)
        self._candidates[candidate_name] = {
            "name": candidate_name,
            "source_model": source_model,
            "state": "created",
            "training": None,
            "evaluation": None,
            "_training_data_signature": None,
            "_training_data_identity": None,
        }
        return self.get_candidate(candidate_name)

    def train_candidate(self, candidate_name, training_data, optimizer=None,
                        epochs=100, **options):
        candidate = self._require_candidate(candidate_name)
        if candidate["state"] != "created":
            raise ContinuousLearningError(
                "So candidatos no estado created podem ser treinados."
            )
        result = self.training_engine.train(
            candidate_name, training_data, optimizer=optimizer,
            epochs=epochs, **options
        )
        candidate["training"] = deepcopy(result)
        candidate["_training_data_signature"] = self._data_signature(training_data)
        candidate["_training_data_identity"] = id(training_data)
        candidate["state"] = "trained"
        return deepcopy(result)

    def evaluate_candidate(self, candidate_name, validation_data):
        candidate = self._require_candidate(candidate_name)
        if candidate["state"] != "trained":
            raise ContinuousLearningError(
                "O candidato tem de ser treinado antes da avaliacao."
            )
        validation_signature = self._data_signature(validation_data)
        if id(validation_data) == candidate["_training_data_identity"] or (
            validation_signature is not None
            and validation_signature == candidate["_training_data_signature"]
        ):
            raise ContinuousLearningError(
                "A avaliacao deve usar dados separados dos dados de treino."
            )
        result = self.evaluation_engine.evaluate(candidate_name, validation_data)
        candidate["evaluation"] = deepcopy(result)
        candidate["state"] = "evaluated"
        return deepcopy(result)

    def accept_candidate(self, candidate_name):
        candidate = self._require_candidate(candidate_name)
        if candidate["state"] != "evaluated":
            raise ContinuousLearningError(
                "So um candidato avaliado pode ser aprovado."
            )
        candidate["state"] = "accepted"
        return self.get_candidate(candidate_name)

    def reject_candidate(self, candidate_name):
        candidate = self._require_candidate(candidate_name)
        if candidate["state"] in {"accepted", "rejected"}:
            raise ContinuousLearningError(
                "Este candidato ja terminou o seu ciclo."
            )
        candidate["state"] = "rejected"
        return self.get_candidate(candidate_name)

    def get_candidate(self, candidate_name):
        return self._public_candidate(self._require_candidate(candidate_name))

    def list_candidates(self):
        return [self._public_candidate(item) for item in self._candidates.values()]

    @staticmethod
    def _public_candidate(candidate):
        return deepcopy({key: value for key, value in candidate.items() if not key.startswith("_")})

    @staticmethod
    def _data_signature(data):
        try:
            serialized = json.dumps(
                data, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError):
            return None
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _require_candidate(self, candidate_name):
        if candidate_name not in self._candidates:
            raise KeyError("Candidato nao encontrado: " + str(candidate_name))
        return self._candidates[candidate_name]
