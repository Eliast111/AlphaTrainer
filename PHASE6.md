# AlphaTrainer — Fase 6: AI Memory e Continuous Learning

## Componentes

- `memory/`: memoria JSON persistente, validacao, copias defensivas e escrita atomica.
- `knowledge/`: rececao, pesquisa, deduplicacao e remocao de conhecimento. Receber conhecimento nao inicia treino.
- `continuous_learning/`: cria candidatos independentes, treina apenas o candidato, avalia com dados de validacao e exige aprovacao manual.
- `continuous_learning/knowledge_bridge.py`: prepara apenas os IDs explicitamente selecionados. O conversor para exemplos de treino e sempre fornecido pela aplicacao, porque texto livre nao pode ser convertido em dados numericos de forma segura ou universal.
- `build_phase6_system()`: compoe os componentes com os motores reais de `AlphaCore`.

## Garantias e limites

1. O modelo de origem nao e treinado nem substituido por esta fase.
2. O treino ocorre numa copia criada por `ModelManager.duplicate()`.
3. A avaliacao e uma etapa obrigatoria antes da aprovacao.
4. A aprovacao e explicita; receber ou preparar conhecimento nunca aprova nem inicia treino.
5. A validacao deve usar exemplos separados dos dados de treino.
6. `accepted` significa que o candidato foi aprovado no fluxo; nao significa que substituiu automaticamente o modelo ativo. A promocao/substituicao deve ser uma operacao separada e deliberada.
7. A memoria de conhecimento e persistente. O estado temporario dos candidatos permanece em memoria durante a execucao atual.

## Instalacao no Termux

Na pasta `~/AlphaTrainer`, extrair o ZIP da Fase 6 sobre o projeto existente. O pacote contem apenas os ficheiros da Fase 6 e testes; nao substitui o restante projeto.

```bash
cd ~/AlphaTrainer || exit 1
unzip -o ~/storage/downloads/AlphaTrainer-Fase6-COMPLETA.zip -d .
python -m py_compile memory/*.py knowledge/*.py continuous_learning/*.py tests/test_memory.py tests/test_knowledge.py tests/test_continuous_learning*.py tests/test_phase6_end_to_end.py
python -m unittest tests.test_memory tests.test_knowledge tests.test_continuous_learning tests.test_continuous_learning_integration tests.test_continuous_learning_knowledge tests.test_phase6_end_to_end -v
python -m unittest discover -q
```

A memoria por omissao e guardada em `memory/saved/knowledge.json`, que deve continuar excluida do Git se contiver conhecimento privado.
