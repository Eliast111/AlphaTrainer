"""Adaptadores explicitos para integrar sistemas de IA externos.

O modulo nao importa bibliotecas de terceiros nem faz pedidos de rede. O
programador fornece funcoes confiaveis que ligam o seu sistema ao AlphaTrainer.
"""


class IntegrationError(RuntimeError):
    """Erro na configuracao ou utilizacao de uma integracao externa."""


class CallableAIAdapter:
    """Adaptador minimo para funcoes de previsao e/ou geracao.

    As funcoes sao fornecidas explicitamente pela aplicacao. Nunca sao
    descobertas ou importadas automaticamente a partir de ficheiros.
    """

    def __init__(self, name, *, predict=None, generate=None):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("O nome da integracao deve ser valido.")
        if predict is not None and not callable(predict):
            raise TypeError("predict deve ser uma funcao.")
        if generate is not None and not callable(generate):
            raise TypeError("generate deve ser uma funcao.")
        if predict is None and generate is None:
            raise ValueError("Indique pelo menos predict ou generate.")
        self.name = name.strip()
        self._predict = predict
        self._generate = generate

    def capabilities(self):
        return {"predict": self._predict is not None,
                "generate": self._generate is not None}

    def execute(self, operation, value, **options):
        if operation == "predict":
            function = self._predict
        elif operation == "generate":
            function = self._generate
        else:
            raise IntegrationError("Operacao externa nao suportada: " + str(operation))
        if function is None:
            raise IntegrationError("A integracao nao suporta " + operation + ".")
        return function(value, **options)


class AIIntegrationRegistry:
    """Registo em memoria de adaptadores externos adicionados explicitamente."""

    def __init__(self):
        self._adapters = {}

    def register(self, adapter, *, replace=False):
        if not isinstance(adapter, CallableAIAdapter):
            raise TypeError("O adaptador deve ser CallableAIAdapter.")
        if adapter.name in self._adapters and not replace:
            raise ValueError("A integracao ja esta registada: " + adapter.name)
        self._adapters[adapter.name] = adapter
        return adapter.name

    def get(self, name):
        try:
            return self._adapters[name]
        except KeyError as error:
            raise KeyError("Integracao nao encontrada: " + str(name)) from error

    def list(self):
        return sorted(self._adapters)

    def capabilities(self, name):
        return dict(self.get(name).capabilities())

    def execute(self, name, operation, value, **options):
        return self.get(name).execute(operation, value, **options)

    def remove(self, name):
        if name not in self._adapters:
            raise KeyError("Integracao nao encontrada: " + str(name))
        del self._adapters[name]
        return name
