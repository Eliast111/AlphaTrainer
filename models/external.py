"""Adaptador de modelos externos chamaveis para o runtime AlphaTrainer.

Nao importa frameworks, nao faz rede e nao executa codigo vindo de ficheiros.
As funcoes sao fornecidas explicitamente pela aplicacao.
"""

from models.contracts import ModelCapabilities


class ExternalCallableModel:
    """Modelo fino que encaminha previsao/geracao para callbacks confiaveis."""

    def __init__(self, name, *, predict=None, generate=None):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("O nome do modelo externo deve ser valido.")
        if predict is not None and not callable(predict):
            raise TypeError("predict deve ser uma funcao.")
        if generate is not None and not callable(generate):
            raise TypeError("generate deve ser uma funcao.")
        if predict is None and generate is None:
            raise ValueError("Indique predict ou generate.")
        self.name = name.strip()
        self._predict = predict
        self._generate = generate

    def predict(self, inputs, **options):
        if self._predict is None:
            raise RuntimeError("Este modelo externo nao suporta previsao.")
        return self._predict(inputs, **options)

    def generate(self, prompt="", **options):
        if self._generate is None:
            raise RuntimeError("Este modelo externo nao suporta geracao.")
        return self._generate(prompt, **options)


class ExternalCallableModelAdapter:
    """Contrato ModelAdapter com capacidades fixas por tipo de callback."""

    model_type = "external"

    def __init__(self, supports_predict, supports_generate):
        self._supports_predict = bool(supports_predict)
        self._supports_generate = bool(supports_generate)
        operations = []
        if self._supports_predict:
            operations.append("predict")
        if self._supports_generate:
            operations.append("generate")
        self.architecture = "callable_" + "_".join(operations)
        self.capabilities = ModelCapabilities(
            predict=self._supports_predict,
            generate=self._supports_generate,
        )

    def validate(self, model):
        if not isinstance(model, ExternalCallableModel):
            raise TypeError("Era esperado um modelo externo chamavel.")
        if (model._predict is not None) != self._supports_predict:
            raise ValueError("Capacidades de previsao incompativeis.")
        if (model._generate is not None) != self._supports_generate:
            raise ValueError("Capacidades de geracao incompativeis.")


_ADAPTERS = {}


def adapter_for_external_model(model):
    """Reutiliza adaptadores por conjunto de capacidades para o catalogo."""
    if not isinstance(model, ExternalCallableModel):
        raise TypeError("Modelo externo invalido.")
    key = (model._predict is not None, model._generate is not None)
    if key not in _ADAPTERS:
        _ADAPTERS[key] = ExternalCallableModelAdapter(*key)
    return _ADAPTERS[key]
