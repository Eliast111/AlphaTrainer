# AlphaTrainer — Fase 10: Learning API e Cloud

## Objetivo
Permitir que aplicações externas submetam treinos ao AlphaTrainer Cloud e acompanhem os resultados sem manter o pedido HTTP aberto durante todo o treino.

## Implementação inicial
- `cloud/jobs.py`: fila persistente de tarefas baseada em SQLite, sem dependências adicionais.
- Estados: `queued`, `running`, `completed`, `failed`, `cancelled`.
- Payloads apenas JSON; sem execução de código, callbacks, caminhos locais ou tokens enviados para a fila.
- Limites de 1000 tarefas ativas no servidor e 20 por utilizador.
- Histórico terminal com retenção de 30 dias; base de dados privada com modo `0600`.
- Reserva transacional de tarefas para evitar que dois workers assumam a mesma tarefa.
- Nesta versão, executar a API com um único processo WSGI por diretório de dados: os pesos dos modelos permanecem em memória no processo.
- Um bloqueio de treino serializa treino síncrono e assíncrono no mesmo processo.
- A tarefa só pode ser consultada/cancelada pelo UID Firebase proprietário.
- Cancelamento apenas enquanto `queued`; tarefas `running` não são interrompidas a meio de uma atualização de pesos.
- `serve_cloud.py` inicia o worker no arranque e processa tarefas `queued` que ficaram persistidas.
- No arranque, tarefas `running` do processo anterior são marcadas como falhadas: os pesos em memória não permitem retoma segura.
- No encerramento normal, o servidor pede cancelamento cooperativo e aguarda até 30 segundos pelo treino em curso.

## Endpoints
| Método | Endpoint | Resultado |
|---|---|---|
| POST | `/api/v1/models/<name>/train-jobs` | Submete treino e responde `202` com `job.id` |
| GET | `/api/v1/jobs` | Lista tarefas do utilizador autenticado |
| GET | `/api/v1/jobs/<job_id>` | Estado, timestamps, resultado ou erro genérico |
| DELETE | `/api/v1/jobs/<job_id>` | Cancela uma tarefa ainda na fila |

## Validação
- Reutiliza os limites da API cloud: 128 amostras, 100 épocas, batch até 128, vetores até 4096 e otimizadores SGD/Momentum/Adam.
- Mantém o limite de cinco pedidos de treino por hora.
- Resultados passam por validação JSON sem NaN/Infinity.
- Não expõe exceções internas nem dados de outros utilizadores.

## Limitações desta etapa
- Fila SQLite local ao host; não é um sistema distribuído multi-região.
- Não executar vários processos WSGI a partilhar o mesmo diretório de dados nesta versão, porque cada processo mantém a sua própria cópia dos modelos em memória.
- O cancelamento de tarefas em execução é cooperativo e ocorre no callback de época; um encerramento forçado do sistema pode interromper o treino.
- A interface Web/Android ainda precisa de apresentar a lista de tarefas e atualização de estado.
- Produção continua a exigir HTTPS, WSGI e armazenamento persistente privado.

## Testes
- `tests/test_cloud_jobs.py`: persistência de resultados, limites, cancelamento, isolamento e erros genéricos.
- `tests/test_cloud_api_jobs.py`: ciclo HTTP assíncrono, isolamento Firebase e payload inválido (requer Flask).
