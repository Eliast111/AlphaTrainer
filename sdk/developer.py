"""API publica de alto nivel para programadores AlphaTrainer."""

from data.dataset import Dataset
from sdk.local import LocalLearningSDK, LocalSDKError
from sdk.integrations import AIIntegrationRegistry, CallableAIAdapter
from models.external import ExternalCallableModel, adapter_for_external_model


class DeveloperSDK:
    """Fachada de programador que estende o SDK local da Fase 5.

    Mantem treino e inferencia locais, expoe a orquestracao Multi-AI e permite
    ligar sistemas externos atraves de callbacks fornecidos pela aplicacao.
    """

    def __init__(self, core):
        self.local = LocalLearningSDK(core)
        if not callable(getattr(core, "run_multi_ai", None)):
            raise TypeError("AlphaCore nao disponibiliza Multi-AI.")
        if not callable(getattr(core, "run_multi_ai_pipeline", None)):
            raise TypeError("AlphaCore nao disponibiliza pipelines Multi-AI.")
        self._core = core
        self.integrations = AIIntegrationRegistry()

    def create_dense_model(self, name, layer_sizes, **options):
        return self.local.create_dense_model(name, layer_sizes, **options)

    def create_language_model(self, name, texts, **options):
        return self.local.create_language_model(name, texts, **options)

    def train(self, name, dataset, **options):
        return self.local.train(name, dataset, **options)

    def predict(self, name, inputs):
        return self.local.predict(name, inputs)

    def generate(self, name, prompt="", **options):
        return self.local.generate(name, prompt, **options)

    def evaluate(self, name, dataset):
        return self.local.evaluate(name, dataset)

    def list_models(self):
        return self.local.list_models()

    def run_many(self, names, operation, value, **options):
        return self._core.run_multi_ai(names, operation, value, **options)

    def pipeline(self, steps, initial_input):
        return self._core.run_multi_ai_pipeline(steps, initial_input)

    def train_and_evaluate(self, name, training_data, validation_data=None,
                           **training_options):
        """Treina e avalia; usa validation_data quando fornecido."""
        training = self.train(name, training_data, **training_options)
        evaluation_data = (training_data if validation_data is None
                           else validation_data)
        evaluation = self.evaluate(name, evaluation_data)
        return {"model": name, "training": training,
                "evaluation": evaluation}

    def register_external_ai(self, name, *, predict=None, generate=None,
                             replace=False):
        adapter = CallableAIAdapter(name, predict=predict, generate=generate)
        return self.integrations.register(adapter, replace=replace)

    def register_external_model(self, name, *, predict=None, generate=None):
        """Regista callbacks externos como modelo utilizavel pelo runtime.

        O modelo fica disponivel para predict/generate e Multi-AI. Nao declara
        treino, avaliacao, checkpoints ou exportacao de pesos.
        """
        model = ExternalCallableModel(
            name, predict=predict, generate=generate
        )
        adapter = adapter_for_external_model(model)
        self.local.register_model(name, model, adapter=adapter)
        return name

    def run_external_ai(self, name, operation, value, **options):
        return self.integrations.execute(name, operation, value, **options)

    def list_external_ais(self):
        return self.integrations.list()

    def external_ai_capabilities(self, name):
        return self.integrations.capabilities(name)

    def remove_external_ai(self, name):
        return self.integrations.remove(name)

    def model_card(self, name):
        """Exporta metadados JSON-compativeis, sem pesos ou credenciais."""
        metadata = self.local.metadata(name)
        capabilities = self.local.capabilities(name)
        return {"format": "alphatrainer_model_card_v1",
                "metadata": metadata, "capabilities": capabilities}

    @staticmethod
    def dataset(samples):
        return Dataset(samples)

    @staticmethod
    def dataset_from_csv(path, **options):
        return Dataset.from_csv(path, **options)


# Nome curto alternativo para novos projetos; API LocalLearningSDK preservada.
AlphaTrainerSDK = DeveloperSDK

__all__ = ["DeveloperSDK", "AlphaTrainerSDK", "LocalSDKError"]
