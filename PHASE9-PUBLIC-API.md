# AlphaTrainer — API Pública Fase 9

## Interface Web
- `GET /` serve o dashboard AlphaTrainer Cloud na mesma origem da API.
- `GET /assets/alpha_cloud.js` e `/assets/cloud_dashboard.js` servem os clientes da interface.
- `GET /api/v1/public-config` devolve apenas a configuração pública do Firebase Web (`apiKey`, `authDomain`, `projectId`, `appId`); exige as variáveis de ambiente correspondentes.
- O dashboard usa Firebase Authentication no browser e envia Firebase ID tokens em `Authorization: Bearer`.

## Autenticação
- Firebase ID token enviado em `Authorization: Bearer <token>`.
- O servidor valida o token com Firebase Identity Toolkit REST `accounts:lookup` e compara `auth_time` com `validSince`.
- O UID vem exclusivamente do token verificado. O corpo nunca define a identidade.
- Não existem endpoints administrativos públicos.

## Endpoints
| Método | Endpoint | Finalidade |
|---|---|---|
| GET | `/api/v1/health` | Saúde do serviço (sem autenticação) |\n| GET | `/api/v1/public-config` | Configuração pública Firebase Web |
| GET | `/api/v1/models` | Listar modelos do utilizador |
| POST | `/api/v1/models` | Criar modelo |
| POST | `/api/v1/models/<name>/predict` | Previsão |
| POST | `/api/v1/models/<name>/train` | Treino Dense supervisionado síncrono |
| POST | `/api/v1/models/<name>/train-jobs` | Enviar treino para a fila cloud (202) |
| GET | `/api/v1/jobs` | Listar tarefas do utilizador autenticado |
| GET | `/api/v1/jobs/<job_id>` | Consultar estado e resultado de uma tarefa própria |
| DELETE | `/api/v1/jobs/<job_id>` | Cancelar tarefa ainda na fila |
| POST | `/api/v1/models/<name>/evaluate` | Avaliação numérica |
| GET | `/api/v1/models/<name>/export` | Exportar AMF |
| POST | `/api/v1/models/<name>/import` | Importar AMF via multipart `file` |
| DELETE | `/api/v1/models/<name>` | Eliminar modelo próprio |

### Treino
JSON: `{"dataset":[[[0,1],[1]],[[1,0],[0]]],"epochs":10,"batch_size":1,"optimizer":{"type":"adam","learning_rate":0.001},"loss":"mse","shuffle":true,"seed":42}`.
Otimizadores permitidos: `sgd`, `momentum`, `adam`. Não são aceites callbacks, caminhos de ficheiro, código Python, checkpoints remotos ou parâmetros arbitrários. Limites: 128 amostras, 100 épocas, batch size 128, vetores 4096, até 50.000 parâmetros por modelo, máximo de 50 modelos por utilizador, 5 treinos por hora e corpo HTTP 1 MiB.

### Avaliação
JSON: `{"dataset":[[[0,1],[1]],[[1,0],[0]]]}`. Apenas dados numéricos finitos, até 128 amostras.

### AMF
- Importar: multipart/form-data, campo `file`, ficheiro `.amf`.
- Exportar: resposta binária `application/vnd.alphatrainer.amf`.
- A API cloud limita tamanho comprimido e descomprimido a 1 MiB para limitar consumo de memória e ZIP bombs. O AMF local conserva o limite de formato de 128 MiB.
- O servidor cria e elimina ficheiros temporários fora da pasta pública.

## Segurança e operação
- Permissões deny-by-default; revogar todas as permissões deixa um registo vazio (tombstone) para impedir reatribuição automática no login seguinte.
- Ficheiros de permissões, proprietários, API keys e auditoria usam bloqueio interprocessos em Linux/Android e gravação atómica onde aplicável.
- Rate limiting partilhado entre processos no mesmo host através de SQLite. Para várias máquinas, usar um backend partilhado; não colocar SQLite em filesystem de rede.
- Diretório de dados com permissões `0700`; ficheiros de estado com `0600`.
- Executar `serve_cloud.py` atrás de proxy HTTPS. Não expor o servidor de desenvolvimento Flask. Para chamadas browser cross-origin, configurar `ALPHATRAINER_ALLOWED_ORIGINS` com uma lista separada por vírgulas de origens exatas (esquema + host + porta); não usar `*`.
- O dashboard local `webapp.py` continua local-only. A interface cloud ligada à API está em `web/cloud_dashboard.html` e usa `web/alpha_cloud.js` + `web/cloud_dashboard.js`.

## Tarefas de treino assíncronas (Fase 10)

`POST /api/v1/models/<name>/train-jobs` aceita o mesmo JSON validado do endpoint síncrono `/train` e responde `202` com um identificador. O cliente consulta `GET /api/v1/jobs/<job_id>` até o estado ser `completed` ou `failed`; `GET /api/v1/jobs` lista apenas tarefas do UID autenticado. `DELETE /api/v1/jobs/<job_id>` cancela apenas tarefas que ainda estejam `queued` (tarefas já iniciadas respondem `409`).

Estados: `queued`, `running`, `completed`, `failed`, `cancelled`. Resultados numéricos ficam disponíveis no campo `result`; erros não incluem detalhes internos. A fila é persistida em SQLite no diretório privado cloud, limitada a 1000 tarefas ativas no servidor e 20 por utilizador. Histórico terminal com mais de 30 dias é removido quando entra uma nova tarefa. Um worker por processo executa tarefas; a reserva da próxima tarefa é transacional em SQLite. Use armazenamento local do host, não filesystem de rede.
