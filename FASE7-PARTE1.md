# AlphaTrainer — Fase 7, Parte 1: Multi-AI Manager

## O que foi acrescentado

- `multi_ai/manager.py`: gestor que lista modelos e encaminha `predict`, `generate` e `forward` para o `AIRuntime` existente.
- `AlphaCore.multi_ai`: ponto de acesso integrado ao núcleo.
- `tests/test_multi_ai.py`: testes unitários e de integração com modelos densos reais.

## Garantias

- Não cria nem duplica modelos automaticamente.
- Não mistura os estados nem os resultados dos modelos.
- Valida todos os nomes antes de executar uma operação em lote.
- Não carrega nem importa plugins ou código externo.
- Respeita as capacidades já declaradas pelos adaptadores e pelo `AIRuntime`.
- `execute_many` devolve um dicionário separado por nome; não calcula uma resposta combinada.

## Utilização

```python
from core import AlphaCore

alpha = AlphaCore()
alpha.create_model("modelo_a", [2, 3, 1])
alpha.create_model("modelo_b", [2, 4, 1])

resultados = alpha.multi_ai.execute_many(
    ["modelo_a", "modelo_b"], "predict", [0.2, 0.8]
)
```

## Instalação no Termux

Extrair este ZIP na raiz de `~/AlphaTrainer`. O pacote contém apenas ficheiros novos/alterados desta parte; não substitui o projeto completo.

```bash
cd ~/AlphaTrainer || exit 1
unzip -o ~/storage/downloads/AlphaTrainer-Fase7-Parte1.zip -d .
python -m py_compile multi_ai/*.py core/alpha_core.py tests/test_multi_ai.py
python -m unittest tests.test_multi_ai -v
```

Depois de os testes isolados passarem, executar a suite completa:

```bash
python -m unittest discover -q
```

A Parte 1 não conclui a Fase 7. A evolução do sistema de plugins e a orquestração avançada ficam para as próximas partes.
