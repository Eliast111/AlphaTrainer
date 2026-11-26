# AlphaTrainer Developer SDK

O SDK publico estende o `LocalLearningSDK` introduzido na Fase 5. Mantem a execucao local e oferece uma API simples para programadores.

## Inicio rapido

```python
from core.alpha_core import AlphaCore
from learning.optimizer import GradientDescent
from sdk import DeveloperSDK

sdk = DeveloperSDK(AlphaCore())
sdk.create_dense_model("Exemplo", [1, 1], activation="linear")
dados = sdk.dataset([([1.0], [2.0]), ([2.0], [4.0])])
resultado = sdk.train_and_evaluate(
    "Exemplo", dados,
    optimizer=GradientDescent(learning_rate=0.01),
    epochs=10,
)
print(resultado["evaluation"])
print(sdk.predict("Exemplo", [3.0]))
```

## Integrar outra IA

```python
from core.alpha_core import AlphaCore
from sdk import DeveloperSDK

sdk = DeveloperSDK(AlphaCore())
sdk.register_external_ai(
    "OutraIA",
    predict=lambda values: [float(v) * 2 for v in values],
    generate=lambda prompt: str(prompt) + "!",
)
print(sdk.run_external_ai("OutraIA", "predict", [1, 2]))
```

Fornece funcoes locais conhecidas e confiaveis. O SDK nao importa codigo externo, nao faz pedidos de rede e nao inclui integracoes de fornecedores pre-configuradas.

## API disponivel

- `create_dense_model`, `create_language_model`
- `train`, `predict`, `generate`, `evaluate`, `train_and_evaluate`
- `list_models`, `run_many`, `pipeline`
- `register_external_ai`, `run_external_ai`, `list_external_ais`, `external_ai_capabilities`, `remove_external_ai`
- `model_card`, `dataset`, `dataset_from_csv`

`AlphaTrainerSDK` e um alias de `DeveloperSDK`. `LocalLearningSDK` continua disponivel e compativel.

## Exemplos

```bash
python -m examples.sdk.quickstart
python -m examples.sdk.external_ai
```

Ver [PHASE8.md](../PHASE8.md) para detalhes, limites e testes.
