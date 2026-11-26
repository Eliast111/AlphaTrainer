"""Orquestracao segura de varios modelos atraves do AIRuntime."""


class MultiAIError(RuntimeError):
    """Erro de validacao ou execucao da camada Multi-AI."""


class MultiAIManager:
    """Executa modelos registados e coordena pipelines deterministas.

    O gestor nao carrega modelos nem executa codigo externo. Toda a execucao
    e delegada ao AIRuntime e aos adaptadores ja registados pela aplicacao.
    """

    SUPPORTED_OPERATIONS = {"predict", "generate", "forward"}

    def __init__(self, runtime):
        if runtime is None or not callable(getattr(runtime, "execute", None)):
            raise TypeError("E necessario um AIRuntime valido.")
        manager = getattr(runtime, "manager", None)
        registry = getattr(manager, "registry", None)
        if not callable(getattr(registry, "list_models", None)):
            raise TypeError("O AIRuntime deve usar um ModelManager compativel.")
        self.runtime = runtime

    def list_models(self):
        return sorted(self.runtime.manager.registry.list_models())

    def has_model(self, name):
        return name in self.runtime.manager.registry.list_models()

    def execute(self, name, operation, *args, **kwargs):
        self._validate_operation(operation)
        self._validate_name(name)
        if not self.has_model(name):
            raise KeyError("Modelo nao encontrado: " + name)
        return self.runtime.execute(name, operation, *args, **kwargs)

    def execute_many(self, model_names, operation, *args, **kwargs):
        """Executa sequencialmente e devolve resultados separados por modelo."""
        self._validate_operation(operation)
        names = self._validate_names(model_names)
        available = set(self.list_models())
        missing = [name for name in names if name not in available]
        if missing:
            raise KeyError("Modelos nao encontrados: " + ", ".join(missing))
        return {
            name: self.runtime.execute(name, operation, *args, **kwargs)
            for name in names
        }

    def execute_pipeline(self, steps, initial_input):
        """Passa a saida de cada modelo como entrada do seguinte.

        Cada passo e um dicionario com ``model``, ``operation`` e, opcionalmente,
        ``kwargs``. A lista inteira e validada antes da primeira execucao.
        O pipeline e sequencial e fail-fast; nao combina nem altera modelos.
        """
        if isinstance(steps, (str, bytes)):
            raise TypeError("Os passos devem ser uma lista de configuracoes.")
        try:
            steps = list(steps)
        except TypeError as error:
            raise TypeError("Os passos devem ser iteraveis.") from error
        if not steps:
            raise ValueError("O pipeline deve conter pelo menos um passo.")

        available = set(self.list_models())
        validated = []
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                raise TypeError("Cada passo deve ser um dicionario.")
            name = step.get("model")
            operation = step.get("operation")
            self._validate_name(name)
            self._validate_operation(operation)
            if name not in available:
                raise KeyError("Modelo nao encontrado no passo " + str(index) + ": " + name)
            kwargs = step.get("kwargs", {})
            if not isinstance(kwargs, dict):
                raise TypeError("kwargs de cada passo deve ser um dicionario.")
            validated.append((name, operation, dict(kwargs)))

        current = initial_input
        trace = []
        for name, operation, kwargs in validated:
            current = self.runtime.execute(name, operation, current, **kwargs)
            trace.append({"model": name, "operation": operation, "result": current})
        return {"result": current, "steps": trace}

    def _validate_names(self, model_names):
        if isinstance(model_names, (str, bytes)):
            raise TypeError("Indique uma lista de nomes de modelos.")
        try:
            names = list(model_names)
        except TypeError as error:
            raise TypeError("Indique uma lista de nomes de modelos.") from error
        if not names:
            raise ValueError("Indique pelo menos um modelo.")
        for name in names:
            self._validate_name(name)
        if len(set(names)) != len(names):
            raise ValueError("A lista contem modelos repetidos.")
        return names

    @staticmethod
    def _validate_name(name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Nome do modelo invalido.")

    def _validate_operation(self, operation):
        if not isinstance(operation, str) or operation not in self.SUPPORTED_OPERATIONS:
            raise ValueError("Operacao Multi-AI nao suportada: " + str(operation))
