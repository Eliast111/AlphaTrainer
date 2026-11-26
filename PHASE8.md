# Fase 8 — Learning SDKU

## Objetivo

Disponibilizar ferramentas reutilizaveis para programadores, simplificar a integracao do AlphaTrainer em outras aplicacoes de IA e fornecer exemplos e documentacao. Esta fase estende o `LocalLearningSDK` da Fase 5; nao cria um segundo motor de treino.

## API publica

- `LocalLearningSDK`: fachada Python local existente, preservada por compatibilidade.
- `DeveloperSDK` / `AlphaTrainerSDK`: API de nivel superior para criar modelos, treinar, prever, gerar, avaliar, executar Multi-AI e pipelines.
- `train_and_evaluate`: executa treino e avalia com dados de validacao opcionais.
- `dataset` / `dataset_from_csv`: auxiliares para construir datasets validados.
- `model_card`: exporta metadados e capacidades em `alphatrainer_model_card_v1`; nao exporta pesos, credenciais ou objetos executaveis.

## Integracao com outras IAs

`CallableAIAdapter` e `AIIntegrationRegistry` permitem ligar funcoes `predict` e/ou `generate` de uma biblioteca ou aplicacao externa. O programador fornece explicitamente os callbacks. Nao ha descoberta/importacao automatica de codigo, pedidos HTTP, chaves de API, dependencias de fornecedores ou envio automatico de dados.

Exemplo minimo:

```python
from core.alpha_core import AlphaCore
from sdk import DeveloperSDK

sdk = DeveloperSDK(AlphaCore())
sdk.register_external_ai(
    "MinhaIA",
    predict=lambda values: [value * 2 for value in values],
)
resultado = sdk.run_external_ai("MinhaIA", "predict", [1, 2])
```

Os callbacks sao codigo executavel fornecido pela aplicacao. Registar apenas funcoes que o programador conhece e considera confiaveis. O adaptador nao e uma sandbox.

## Exemplos executaveis

A partir da raiz do repositorio:

```bash
python -m examples.sdk.quickstart
python -m examples.sdk.external_ai
```

## Testes

```bash
python -m py_compile sdk/*.py examples/sdk/*.py tests/test_developer_sdk.py
python -m unittest tests.test_developer_sdk tests.test_local_sdk tests.test_local_sdk_integration -v
python -m unittest discover -s tests -t . -q
```

## Limites

- SDK Python; nao e um SDK nativo para Java, Kotlin, JavaScript ou outras linguagens.
- Integracao externa e baseada em callbacks locais; conectores HTTP especificos de fornecedores nao estao incluidos.
- As capacidades dependem dos motores/adaptadores existentes no AlphaTrainer.
- O SDK nao executa codigo de plugins ou modelos obtidos de fontes desconhecidas.

**Estado:** implementacao da Fase 8 preparada; requer validacao final no Termux/Android.
