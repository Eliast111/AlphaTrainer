"""
Alpha Core V1.1
Nucleo central de integracao do AlphaTrainer.
"""

from functools import wraps
from threading import RLock

def _synchronized(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper

from models.factory import create_model
from registry.registry import ModelRegistry
from models.manager import ModelManager
from ai_runtime import AIRuntime
from multi_ai import MultiAIManager
from plugins import PluginManager
from training.trainer import Trainer
from training.universal import UniversalTrainingEngine
from evaluation.evaluator import evaluate_model
from evaluation.report import generate_report
from evaluation.classification import classification_report
from evaluation.universal import UniversalEvaluationEngine
from evaluation.benchmark import UniversalBenchmarkEngine
from checkpoints import save_any, load_any
from neural.network import Network
from transformer.language_model import LanguageModel
from hybrid import HybridLearningCoordinator, ResourcePolicy


class AlphaCore:

    def __init__(self):
        self._lock = RLock()
        self.registry = ModelRegistry()
        self.model_manager = ModelManager(self.registry)
        self.runtime = AIRuntime(self.model_manager)
        self.multi_ai = MultiAIManager(self.runtime)
        self.plugins = PluginManager()
        self.training_engine = UniversalTrainingEngine(self.model_manager)
        self.evaluation_engine = UniversalEvaluationEngine(self.model_manager)
        self.benchmark_engine = UniversalBenchmarkEngine(self.model_manager)
        # Coordenador opcional: a aplicacao injeta o executor local/cloud.
        self.hybrid_learning = HybridLearningCoordinator()

    # ------------------------------------------------------------------
    # Gestao de modelos

    @_synchronized
    def create_model(
        self,
        name,
        layer_sizes,
        activation="relu",
        output_activation=None,
        init="auto",
        seed=42
    ):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Nome do modelo invalido.")

        if name in self.registry.models:
            raise ValueError("Ja existe um modelo com esse nome")

        model = create_model(
            layer_sizes,
            activation=activation,
            output_activation=output_activation,
            init=init,
            seed=seed
        )

        return self.model_manager.register(name, model)

    @_synchronized
    def create_language_model(self, name, texts, **options):
        """Cria um modelo de linguagem com vocabulario construido de texts."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Nome do modelo invalido.")

        if name in self.registry.models:
            raise ValueError("Ja existe um modelo com esse nome")

        model = LanguageModel.from_texts(texts, **options)

        return self.model_manager.register(name, model)

    @_synchronized
    def register_model(self, name, model, adapter=None):
        return self.model_manager.register(
            name, model, adapter=adapter
        )

    @_synchronized
    def runtime_predict(self, name, inputs):
        """Executa previsao atraves do AI Runtime."""
        return self.runtime.predict(name, inputs)

    @_synchronized
    def runtime_generate(self, name, prompt="", **options):
        """Executa geracao de texto atraves do AI Runtime."""
        return self.runtime.generate(name, prompt, **options)

    @_synchronized
    def runtime_forward(self, name, inputs):
        """Executa forward atraves do AI Runtime."""
        return self.runtime.forward(name, inputs)

    @_synchronized
    def run_multi_ai(self, model_names, operation, *args, **kwargs):
        """Executa uma operacao em varios modelos registados."""
        return self.multi_ai.execute_many(
            model_names, operation, *args, **kwargs
        )

    @_synchronized
    def run_multi_ai_pipeline(self, steps, initial_input):
        """Coordena um pipeline sequencial de modelos registados."""
        return self.multi_ai.execute_pipeline(steps, initial_input)

    @_synchronized
    def get_model(self, name):
        return self.registry.get(name)

    @_synchronized
    def list_models(self):
        return self.registry.list_models()

    @_synchronized
    def remove_model(self, name):
        return self.model_manager.remove(name)

    @_synchronized
    def model_count(self):
        return self.registry.count()

    @_synchronized
    def model_metadata(self, name):
        """Devolve metadados de ciclo de vida sem expor o objeto interno."""
        from dataclasses import asdict
        return asdict(self.model_manager.metadata(name))

    @_synchronized
    def restore_model_version(self, name, version):
        """Restaura uma versao guardada sem eliminar versoes posteriores."""
        return self.model_manager.restore_version(name, version)

    @_synchronized
    def model_capabilities(self, name):
        from dataclasses import asdict
        return asdict(self.model_manager.capabilities(name))

    @_synchronized
    def list_model_metadata(self):
        from dataclasses import asdict
        return [asdict(item) for item in self.model_manager.list_metadata()]

    @_synchronized
    def rename_model(self, old_name, new_name):
        return self.model_manager.rename(old_name, new_name)

    @_synchronized
    def duplicate_model(self, name, new_name):
        return self.model_manager.duplicate(name, new_name)

    @_synchronized
    def describe_model(self, name):
        """Resumo legivel de um modelo registado."""
        model = self.get_model(name)

        if isinstance(model, Network):
            return {
                "name": name,
                "type": "rede neuronal",
                "layers": model.layer_sizes(),
                "activations": [
                    layer.neurons[0].activation_name
                    for layer in model.layers
                ],
                "parameters": model.parameter_count(),
            }

        if isinstance(model, LanguageModel):
            return {
                "name": name,
                "type": "modelo de linguagem",
                "vocabulary": model.vocabulary.size,
                "embedding_dim": model.embedding_dim,
                "hidden_dim": model.hidden_dim,
                "num_layers": model.num_layers,
                "max_length": model.max_length,
                "parameters": model.parameter_count(),
            }

        return {"name": name, "type": type(model).__name__}

    # ------------------------------------------------------------------
    # Treino / avaliacao

    @_synchronized
    def train_universal(
        self, name, data, optimizer=None, epochs=100, **options
    ):
        """Treina automaticamente segundo a arquitetura do modelo."""
        return self.training_engine.train(
            name,
            data,
            optimizer=optimizer,
            epochs=epochs,
            **options
        )

    @_synchronized
    def train_model(
        self,
        name,
        dataset,
        optimizer,
        epochs=100,
        **options
    ):
        model = self.get_model(name)

        trainer = Trainer(optimizer)
        self.model_manager.update_training(name, status="training")
        try:
            result = trainer.fit(
                model,
                dataset,
                epochs=epochs,
                **options
            )
            self.model_manager.update_training(
                name, status="completed", metrics=result
            )
            return result
        except Exception:
            self.model_manager.update_training(name, status="failed")
            raise

    @_synchronized
    def train_language_model(self, name, texts, epochs=50, **options):
        model = self.get_model(name)

        if not isinstance(model, LanguageModel):
            raise TypeError("O modelo nao e um modelo de linguagem.")

        self.model_manager.update_training(name, status="training")
        try:
            result = model.fit(texts, epochs=epochs, **options)
            self.model_manager.update_training(
                name, status="completed", metrics=result
            )
            return result
        except Exception:
            self.model_manager.update_training(name, status="failed")
            raise



    @_synchronized
    def benchmark_models(self, models, metric="mse", direction="min"):
        """Compara modelos usando metricas compativeis."""
        return self.benchmark_engine.run(
            models, metric=metric, direction=direction
        )

    @_synchronized
    def evaluate_universal(self, name, data):
        """Avalia modelos atraves do motor universal."""
        return self.evaluation_engine.evaluate(name, data)

    @_synchronized
    def evaluate(self, name, dataset):
        model = self.get_model(name)

        return evaluate_model(model, dataset)

    @_synchronized
    def report(self, name, dataset):
        model = self.get_model(name)

        return generate_report(model, dataset)

    @_synchronized
    def evaluate_classification(self, name, dataset, classes=None):
        """Acuracia, matriz de confusao e metricas por classe."""
        model = self.get_model(name)

        return classification_report(model, dataset, classes)

    @_synchronized
    def predict_class(self, name, inputs):
        model = self.get_model(name)

        if not isinstance(model, Network):
            raise TypeError("O modelo nao e uma rede neuronal.")

        return model.predict_class(list(inputs))

    @_synchronized
    def predict(self, name, inputs):
        model = self.get_model(name)

        if not isinstance(model, Network):
            raise TypeError("O modelo nao e uma rede neuronal.")

        return model.forward(list(inputs))

    @_synchronized
    def generate(self, name, prompt="", **options):
        model = self.get_model(name)

        if not isinstance(model, LanguageModel):
            raise TypeError("O modelo nao e um modelo de linguagem.")

        return model.generate(prompt, **options)


    # ------------------------------------------------------------------
    # Aprendizagem hibrida (Fase 13)

    @_synchronized
    def configure_hybrid_learning(self, *, local_runner=None, cloud_submitter=None,
                                  cloud_getter=None, policy=None, resource_monitor=None):
        """Configura os executores local/cloud sem impor dependencias externas."""
        from hybrid import HybridLearningCoordinator
        self.hybrid_learning = HybridLearningCoordinator(
            local_runner=local_runner, cloud_submitter=cloud_submitter,
            cloud_getter=cloud_getter, policy=policy,
            resource_monitor=resource_monitor,
        )
        return self.hybrid_learning.resources()

    @_synchronized
    def submit_hybrid_training(self, owner_id, model_name, payload, mode="auto"):
        return self.hybrid_learning.submit(owner_id, model_name, payload, mode=mode)

    @_synchronized
    def hybrid_training_status(self, owner_id, job_id):
        return self.hybrid_learning.get(owner_id, job_id)

    @_synchronized
    def list_hybrid_training(self, owner_id, limit=50):
        return self.hybrid_learning.list(owner_id, limit=limit)

    @_synchronized
    def cancel_hybrid_training(self, owner_id, job_id):
        return self.hybrid_learning.cancel(owner_id, job_id)

    @_synchronized
    def hybrid_resource_status(self):
        return self.hybrid_learning.resources()

    # ------------------------------------------------------------------
    # Persistencia

    @_synchronized
    def save_model(self, name, path, metadata=None):
        save_any(self.get_model(name), path, metadata=metadata)
        return path

    @_synchronized
    def load_model(self, name, path):
        """Carrega um checkpoint e regista-o com o nome indicado."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Nome do modelo invalido.")

        if name in self.registry.models:
            raise ValueError("Ja existe um modelo com esse nome")

        return self.model_manager.register(name, load_any(path))
