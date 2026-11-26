# AlphaTrainer 1.3.0 — plataforma multimodelo de IA

O **AlphaTrainer** é um projeto educacional e experimental da Alpha Technologies para criar, treinar, executar, avaliar e comparar modelos de inteligência artificial. Inclui redes neuronais densas e um Transformer de linguagem, além de ferramentas de gestão e motores universais.

O AlphaTrainer é um produto independente da aplicação Alpha.

## Requisitos

- Python **3.14.x** (requisito declarado em `pyproject.toml`).
- Flet **1.1.2** para a aplicação Flet.
- NumPy, SciPy e Matplotlib podem ser utilizados como acelerações ou ferramentas opcionais, conforme o ambiente. Não são dependências obrigatórias declaradas em `pyproject.toml`.

A disponibilidade de interfaces e dependências pode variar conforme a plataforma. A configuração Android e a aplicação Web têm instruções próprias nos respetivos documentos.

## Início rápido

A partir da pasta do projeto:

```bash
python main.py
python main.py demo xor
python main.py demo seno
```

O menu interativo e os comandos disponíveis dependem da versão atual do ponto de entrada `main.py`.

## Funcionalidades principais

- **Redes neuronais densas:** camadas, funções de ativação, propagação direta e retropropagação.
- **Aprendizagem:** funções de perda, gradientes e otimizadores SGD, Momentum e Adam.
- **Treino:** mini-batches, validação, early stopping, clipping de gradientes e callbacks, conforme o treinador utilizado.
- **Transformer de linguagem:** tokenização, vocabulário, embeddings, codificação posicional, atenção causal, camadas Transformer e geração de texto.
- **Dados:** datasets, leitura CSV, validação e divisão de dados.
- **Avaliação:** métricas numéricas, classificação, relatórios e avaliação de modelos de linguagem.
- **Checkpoints e persistência:** mecanismos para guardar e recuperar modelos e dados suportados pelos módulos existentes.
- **Gestão multimodelo:** fábrica, contratos de capacidades, adaptadores, gestor de modelos e runtime universal.
- **Multi-AI:** execução de modelos em separado e pipelines sequenciais através das capacidades registadas.
- **Plugins locais:** registo explícito, versões, ativação controlada e permissões declaradas.

## Motores universais

| Motor | Módulo | Função |
|---|---|---|
| Treino universal | `training/universal.py` | Encaminha o treino para o treinador adequado à arquitetura. |
| Avaliação universal | `evaluation/universal.py` | Avalia modelos e organiza métricas e detalhes. |
| Benchmark universal | `evaluation/benchmark.py` | Compara pelo menos dois modelos através de uma métrica comum. |
| Otimização universal | `optimization/universal.py` | Experimenta configurações de treino e compara resultados. |
| Runtime de IA | `ai_runtime/runtime.py` | Encaminha previsão, geração e operações `forward`. |

A palavra «universal» descreve a camada de encaminhamento e integração. Não significa que todas as arquiteturas ou operações de IA sejam suportadas. As capacidades dependem dos adaptadores e dos métodos realmente implementados por cada modelo.

## Interfaces

- **CLI:** ponto de entrada `main.py`.
- **Aplicação Flet:** `flet_app.py`, configurada em `pyproject.toml`.
- **Aplicação Web:** `webapp.py`; consultar [WEB.md](WEB.md).
- **Projeto Android:** pasta `android_app/`; consultar [ANDROID.md](ANDROID.md).

Para detalhes da estrutura interna, consultar [ARCHITECTURE.md](ARCHITECTURE.md). Para instruções específicas do Termux, consultar [TERMUX.md](TERMUX.md), se aplicável à tua instalação.

## Testes

Executar a partir da raiz do projeto:

```bash
python -m unittest discover -s tests -t .
```

A validação final deve ser executada no ambiente Termux/Android de destino com `python -m unittest discover -s tests -t .`.

## Limitações atuais

- O projeto é educativo e experimental; não deve ser considerado equivalente, em desempenho, escala ou maturidade, a frameworks como PyTorch ou TensorFlow.
- As arquiteturas suportadas dependem dos motores e adaptadores implementados e testados.
- O Transformer atual tem limitações arquiteturais; não deve ser apresentado como um modelo de linguagem de grande escala ou como um assistente conversacional pronto para produção.
- A aprovação dos testes não substitui testes de desempenho, segurança, compatibilidade entre dispositivos ou validação de aplicações distribuídas.

## Fase 6 — AI Memory e Continuous Learning

A plataforma inclui memória persistente local, gestão e pesquisa de conhecimento, candidatos de aprendizagem incremental e avaliação antes da aceitação manual de atualizações. A entrada de conhecimento não inicia treino automaticamente. Consultar [PHASE6.md](PHASE6.md).

## Fase 7 — Multi-AI e Plugins

O AlphaCore integra execução multi-modelo, pipelines sequenciais e gestão local de plugins com ativação explícita e permissões. Consultar [PHASE7.md](PHASE7.md).

## Estado da Fase 4

A persistência versionada integra checkpoints Dense e Transformer, metadados de ciclo de vida, manifesto V2, escrita atómica e leitura compatível com manifestos V1.

## Fase 5 — Local Learning

A base local inclui treino e avaliação universais, gestão de datasets, retoma de sessões com estado dos otimizadores SGD, Momentum e Adam, SDK Python local e adaptadores explícitos para modelos personalizados. A persistência personalizada utiliza estados JSON fornecidos por adaptadores confiáveis registados pela aplicação; não utiliza `pickle` nem importa código a partir de checkpoints.

A implementação local inclui gestão de modelos e treino controlado no dispositivo. A validação deve ser executada no ambiente Termux/Android de destino. O SDK implementado nesta fase é Python; outras linguagens pertencem a etapas futuras do roteiro.

## Fase 8 — Learning SDKU

A API publica `DeveloperSDK` / `AlphaTrainerSDK` estende o SDK local existente, oferece treino e avaliacao numa chamada, utilitarios de datasets, cartoes de metadados, execucao Multi-AI e integracao com outras IAs atraves de callbacks explicitos. Inclui exemplos executaveis e documentacao em `PHASE8.md` e `sdk/README.md`. As integracoes externas nao fazem pedidos de rede nem importam codigo automaticamente.


## API Cloud (Fase 9)

A API protegida está em `cloud_api.py` e o arranque WSGI em `serve_cloud.py`. Instala as dependências opcionais do servidor com `pip install -r requirements-cloud.txt`. A API valida Firebase ID tokens através do endpoint REST `accounts:lookup`; não necessita do pacote `firebase-admin`. Configura no servidor `ALPHATRAINER_FIREBASE_API_KEY`, `ALPHATRAINER_DATA_DIR` e, se o browser estiver noutro domínio, `ALPHATRAINER_ALLOWED_ORIGINS` com origens exatas. `ALPHATRAINER_API_KEY_PEPPER` só é necessário se utilizares também a gestão administrativa de API Keys. Mantém credenciais fora do APK e do repositório.

Endpoints autenticados: `GET /api/v1/models`, `POST /api/v1/models`, `POST /api/v1/models/<name>/predict`, `POST /api/v1/models/<name>/train`, `POST /api/v1/models/<name>/evaluate`, `GET /api/v1/models/<name>/export`, `POST /api/v1/models/<name>/import` (multipart `file`) e `DELETE /api/v1/models/<name>`. A API cloud limita pedidos a 1 MiB, treino a 128 amostras e 100 épocas, e AMF cloud a 1 MiB comprimido e descomprimido; o formato AMF local mantém os seus limites próprios.

O rate limiter da API usa SQLite partilhado entre processos no mesmo host. Permissões, proprietários, API keys e auditoria usam bloqueios de ficheiro interprocessos em Linux/Android. Para várias máquinas, substitui o SQLite local por um serviço partilhado apropriado. O cliente Android encontra-se em `android_app/src/cloud/alpha_api.py`; a UI Android inclui gestão cloud básica. `web/alpha_cloud.js` fornece o cliente browser, recebendo o token Firebase do chamador sem o guardar. O dashboard `webapp.py` continua local-only e não deve ser publicado diretamente.
