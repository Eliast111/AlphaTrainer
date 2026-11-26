# Fase 7 — Multi-AI e Plugins

## Objetivo

Permitir gerir e coordenar varios modelos registados, e fornecer uma extensao local controlada por registo explicito e permissoes.

## Componentes

- `multi_ai/MultiAIManager`: executa uma operacao num modelo, executa a mesma operacao em varios modelos com resultados separados e coordena pipelines sequenciais.
- `plugins/PluginManager`: fachada de gestao de extensoes com ativacao explicita.
- `models/PluginRegistry`: catalogo em memoria com nome, versao, permissoes, estado de ativacao e construtor.
- `AlphaCore`: disponibiliza `multi_ai`, `plugins`, `run_multi_ai` e `run_multi_ai_pipeline`.

## Orquestracao

`execute_many` valida todos os nomes antes da primeira execucao e devolve um dicionario por modelo. `execute_pipeline` valida todos os passos antes de executar e passa o resultado de cada modelo como entrada do seguinte. A execucao e sequencial, determinista e fail-fast; nao existe combinacao automatica de saidas nem alteracao dos pesos dos modelos.

Cada passo de pipeline tem o formato:

```python
{"model": "nome", "operation": "predict", "kwargs": {}}
```

As operacoes suportadas sao `predict`, `generate` e `forward`, conforme as capacidades reais do modelo.

## Plugins e seguranca

- Os plugins sao builders callable fornecidos explicitamente pela aplicacao.
- Nao existe descoberta, importacao ou execucao automatica de ficheiros externos.
- A API `PluginManager` regista plugins desativados por defeito.
- A ativacao exige concessao explicita de todas as permissoes declaradas.
- `create` recusa plugins desativados ou sem permissoes.
- O registo legado usado pela `ModelFactory` continua compativel para builders internos ja registados pela aplicacao.
- O sistema nao e uma sandbox para codigo arbitrario: apenas registar builders que a aplicacao conhece e confia.

## Testes

Executar a partir da raiz:

```bash
python -m unittest tests.test_multi_ai tests.test_multi_ai_pipeline tests.test_plugins tests.test_phase7_integration -v
```

A conclusao da fase exige tambem executar a suite completa com `python -m unittest discover -s tests -t .`.
