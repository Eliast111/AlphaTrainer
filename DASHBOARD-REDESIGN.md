# AlphaTrainer — atualização do dashboard

A página Cloud foi reorganizada num dashboard responsivo para desktop e Android.

## Alterações
- Navegação lateral com atalhos para as áreas da plataforma.
- Cabeçalho e apresentação principal AlphaTrainer.
- Indicadores dinâmicos alimentados pela API: quantidade de modelos, tarefas em fila/em execução e tarefas concluídas.
- Lista de modelos recentes baseada na lista real devolvida pela API.
- Áreas organizadas para criação, seleção, treino, avaliação, previsão, tarefas cloud e importação/exportação AMF.
- Mantidos os IDs e controlos usados pela autenticação Firebase e pelo cliente `AlphaTrainerCloud`.
- Layout responsivo com navegação horizontal em ecrãs pequenos.

## Limites mantidos
- A interface não inventa métricas de treino nem resultados de avaliação.
- Comparação avançada, gestão persistente de datasets e relatórios detalhados só devem ser ativados quando existirem endpoints correspondentes na API.
- A autenticação continua a usar Firebase; nenhum token é escrito no HTML ou guardado pelo cliente.

## Verificação
- `node --check web/cloud_dashboard.js`
- `python -m unittest discover -q` — 691 testes, 34 ignorados, sem falhas.
