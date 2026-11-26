# Revisão técnica — AlphaTrainer Fase 9

## Problemas identificados e tratados
- Revogação total de permissões podia ser desfeita pelo `ensure_grant` no próximo pedido autenticado. Agora é persistido um registo vazio (tombstone), impedindo reatribuição automática.
- Estado de permissões, proprietários, API keys e auditoria podia ficar desatualizado em workers distintos. Agora há refresh sob bloqueio interprocessos em Linux/Android.
- Rate limiter era apenas por processo. Agora usa SQLite partilhado entre workers no mesmo host.
- API não expunha treino, avaliação e transporte AMF. Foram adicionados endpoints autenticados e limites de entrada.
- Upload AMF comprimido podia conter conteúdo descomprimido muito maior. A API cloud valida o tamanho comprimido e descomprimido antes de importar.
- Clientes Python/Android incluem métodos de treino, avaliação, previsão e transporte AMF.
- A interface Android usa a API cloud para listar/criar/treinar/avaliar/prever/eliminar e inclui seletores Android para importar/exportar AMF.
- Foi criada uma interface Web cloud com Firebase Authentication, listagem/criação/eliminação, previsão, treino, avaliação e importação/exportação AMF.
- A API serve o dashboard e os assets na mesma origem e disponibiliza apenas configuração pública Firebase Web em `/api/v1/public-config`.

## Limites deliberados
- Limite HTTP global de 1 MiB; o transporte AMF cloud fica limitado a 1 MiB comprimido e descomprimido, apesar de o AMF local suportar ficheiros maiores.
- Treino cloud nesta API é numérico/supervisionado; só permite SGD, Momentum e Adam e não aceita callbacks, caminhos ou código fornecido pelo cliente.
- SQLite partilha limites entre processos no mesmo host. Para várias máquinas, é necessário backend centralizado (por exemplo, Redis ou serviço equivalente).
- `webapp.py` permanece dashboard local-only; o browser helper foi entregue, mas o Firebase Auth SDK e os ecrãs da Web ainda precisam de integração.
- API HTTP e Android não foram executados neste ambiente, porque Flask/Kivy não estão instalados.

## Testes desta entrega integrada
- Suite: 632 executados, OK; 30 ignorados neste ambiente por dependências opcionais/Flask ausente.
- Os 2 novos testes estáticos de integração Web/Android passaram.
- Os 4 testes HTTP novos são ativados quando Flask está instalado.
- Segurança/AMF e Firebase REST verifier mantêm os testes existentes.
- Compilação Python e validação sintática JavaScript: OK.
