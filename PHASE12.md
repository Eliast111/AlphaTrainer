# AlphaTrainer — Fase 12: Versionamento e recuperação

## Objetivo
Manter snapshots seguros dos modelos ao longo do treino, permitir ativar versões anteriores e preservar o histórico após reiniciar o AlphaTrainer.

## Implementação
- Cada modelo nativo Dense ou Transformer guarda um checkpoint inicial (versão 1).
- Cada treino concluído com métricas cria uma versão seguinte com snapshot JSON do estado do modelo.
- O histórico mantém métricas, data, número da versão e checkpoint correspondente.
- `active_version` indica a versão atualmente carregada; `version` continua a representar a versão mais recente já criada.
- `ModelManager.restore_version(name, version)` e `AlphaCore.restore_model_version(name, version)` restauram versões guardadas.
- A persistência V2 existente grava os metadados e snapshots no manifesto, permitindo recuperar versões após reinício.
- Adaptadores personalizados só podem guardar/restaurar snapshots se fornecerem explicitamente `export_state` e `restore_state` confiáveis.
- Modelos sem formato de checkpoint suportado continuam funcionais, mas não prometem recuperação de versões.

## Segurança e integridade
- Snapshots usam JSON validado, sem NaN/Infinity ou objetos Python executáveis.
- O carregamento continua a passar pelos validadores nativos ou pelo adaptador explicitamente registado.
- Restaurar uma versão antiga não apaga versões posteriores nem reduz o contador de versões.

## Testes
- Versão inicial e versões treinadas podem ser restauradas.
- Snapshots sobrevivem a save/restart/load.
- Ciclo real de treino, persistência, reinício e recuperação validado.
- Versões inexistentes e tipos inválidos são rejeitados.
