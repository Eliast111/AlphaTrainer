# AlphaTrainer — Fase 13: Hybrid Learning

## Objetivo
Coordenar aprendizagem local e cloud, monitorizar o estado dos treinos e escolher o destino com base nos recursos disponíveis.

## Componentes
- `hybrid/resources.py`: monitorização leve por `/proc`, `os.getloadavg` e `shutil`, sem dependências adicionais; compatível com Termux.
- `hybrid/policy.py`: política configurável para limites de memória, carga por núcleo e espaço livre; modos `auto`, `local` e `cloud`.
- `hybrid/coordinator.py`: submissão local assíncrona ou cloud, estado/progresso, consulta por proprietário, histórico limitado e pedido de cancelamento local.
- `core/alpha_core.py`: API pública para configurar o coordenador, submeter/consultar/listar/cancelar treinos e obter recursos.

## Segurança e limites
- O modo automático prefere local quando os limites são respeitados e usa cloud quando os recursos locais excedem os limites e existe executor cloud.
- O modo local forçado não ignora os limites de segurança de recursos.
- O coordenador não transmite tokens nem aceita código/callbacks dentro do payload.
- O isolamento por proprietário é aplicado nas consultas locais do coordenador; a integração cloud deve receber identidade já autenticada pelo chamador.
- O cancelamento local é cooperativo: o executor pode receber callback de progresso e `threading.Event`.
- A monitorização é pontual e não recolhe dados em segundo plano.
- A fila cloud existente mantém as suas próprias regras e persistência; o coordenador aceita adaptadores para `CloudJobManager.submit/get`.

## Integração CloudJobManager
Exemplo de adaptadores:

```python
cloud_submitter = lambda owner, model, payload: jobs.submit(owner, model, payload)
cloud_getter = lambda owner, job_id: jobs.get(owner, job_id)
```

## Validação
Testes cobrem decisão de destino, limites de recursos, fallback, submissão local/cloud, consulta, isolamento por proprietário, falhas e cancelamento cooperativo.
