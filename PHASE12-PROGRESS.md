# AlphaTrainer — Fase 12: Avaliação e Evolução

## Estado desta entrega: Parte 1 — histórico de versões

A base já existente inclui:
- métricas numéricas e avaliação universal;
- comparação e ranking de modelos;
- checkpoints de modelos Dense e Transformer;
- checkpoints de sessão de treino com estado do otimizador, histórico, ordem aleatória e retoma validada;
- persistência versionada com manifesto V2 e escrita atómica.

Esta entrega liga o fim de um treino bem-sucedido ao versionamento dos metadados:
- cada treino concluído com métricas incrementa `ModelMetadata.version`;
- cria uma entrada em `version_history` com número da versão, evento, métricas e data;
- avaliações isoladas continuam a guardar métricas sem criar uma nova versão do modelo;
- métricas inválidas ou não finitas são rejeitadas antes de alterar os metadados;
- o histórico é exportado/restaurado com os metadados e continua compatível com registos antigos sem `version_history`.

## Ainda por concluir na Fase 12
- associar referências de checkpoints aos registos de versão;
- permitir consultar e recuperar uma versão anterior do estado real do modelo;
- validar o fluxo completo de treino, checkpoint, reinício e recuperação numa integração única.

## Validação desta entrega
- `py_compile` dos ficheiros alterados: aprovado.
- Testes focados de ModelManager e persistência: 37 aprovados.
- Suite completa: 665 testes aprovados, 34 ignorados, 0 falhas.

Os testes foram executados numa cópia de verificação, não no dispositivo Termux. A Fase 12 permanece em desenvolvimento até validação no dispositivo e conclusão dos itens restantes.
