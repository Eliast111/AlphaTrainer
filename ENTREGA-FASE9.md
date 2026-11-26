# Entrega de implementação — AlphaTrainer Fase 9

Esta versão foi construída a partir do ZIP de auditoria enviado pelo utilizador. O projeto original do Termux não foi alterado.

## Implementado nesta entrega
- API autenticada por Firebase REST (`accounts:lookup`), com UID exclusivamente derivado do token verificado.
- Endpoints de criação, listagem, previsão, treino, avaliação, eliminação, importação e exportação AMF.
- Treino API com lista permitida de otimizadores (`sgd`, `momentum`, `adam`), validação numérica e limites de amostras/épocas/batch.
- AMF cloud com limite de 1 MiB comprimido e descomprimido para reduzir risco de ZIP bomb; AMF local mantém o limite próprio do formato.
- Cliente cloud Python partilhado entre Web/Android, com treino, avaliação, importação e exportação.
- UI Android com gestão cloud assíncrona: listar, criar, treinar, avaliar, prever, eliminar e selecionar documentos Android para importar/exportar AMF.
- Interface Web cloud completa em `web/cloud_dashboard.html` e `web/cloud_dashboard.js`: registo/login/recuperação/logout Firebase, modelos, previsão, treino, avaliação e import/export AMF.
- Cliente JavaScript em `web/alpha_cloud.js`, que recebe o token Firebase por callback e não o guarda em `localStorage` nem `sessionStorage`.
- A API serve a interface na mesma origem e disponibiliza configuração pública Firebase Web em `/api/v1/public-config`.
- Guia de configuração e deployment em `web/DEPLOYMENT.md`.
- Permissões, proprietários, API keys e auditoria sincronizados entre processos no mesmo host com `fcntl`/bloqueios de ficheiro.
- Rate limiting geral partilhado via SQLite e quota de cinco treinos por hora por utilizador; limites de 50 modelos por utilizador, 50.000 parâmetros, 128 amostras e 100 épocas.
- Revogação total de permissões persistida como tombstone, impedindo que o login seguinte volte a conceder todos os scopes automaticamente.
- Diretório de dados protegido com modo `0700`; ficheiros de estado continuam com modo `0600`.
- Flask e Waitress movidos para dependências cloud opcionais; `firebase-admin` removido porque a verificação usa REST.

## Validação efetuada neste ambiente
- `python -m unittest discover -s tests -q`: **632 testes executados, OK; 30 ignorados** neste ambiente por dependências opcionais/Flask ausente.
- Os testes estáticos novos de interface Web e Android passaram.
- Foram adicionados 4 testes HTTP para dashboard, configuração pública e ciclo API (criar/prever/treinar/avaliar/AMF/eliminar); ficam ativos com Flask instalado.
- `py_compile` dos módulos alterados: aprovado.
- `node --check` dos dois ficheiros JavaScript: aprovado.
- Cópias `android_app/main.py` e `android_app/src/main.py` idênticas.
- Este ambiente não tem Flask nem Kivy; por isso a API HTTP e a UI Android ainda não foram executadas num servidor/dispositivo.

## Ainda exige validação no Termux/servidor
1. Executar a suite completa no Termux Python 3.14 com Flask instalado (`pip install -r requirements-cloud.txt`).
2. Executar os testes da API Flask, que foram ignorados neste ambiente sem Flask.
3. Testar treino/avaliação e import/export AMF com Firebase real e um modelo real. A validação real do Firebase já foi feita anteriormente pelo utilizador; não é necessário repetir a configuração, apenas confirmar que continua funcional após colocar este código.
4. Configurar um servidor real atrás de HTTPS e testar Waitress + proxy, backups e monitorização.
5. Definir no servidor as variáveis públicas Firebase Web (`ALPHATRAINER_FIREBASE_PROJECT_ID`, `ALPHATRAINER_FIREBASE_AUTH_DOMAIN`, `ALPHATRAINER_FIREBASE_APP_ID`) e validar login no browser.
6. Executar os 4 testes HTTP novos com Flask instalado e fazer smoke tests com Firebase real, incluindo treino/avaliação e import/export AMF.
7. Configurar o servidor real atrás de HTTPS, validar proxy/Waitress, CORS se aplicável, backups e monitorização.
8. Compilar e testar o APK Android num dispositivo; validar seleção e escrita de documentos AMF.
9. Validar fluxo completo Web e Android contra o mesmo servidor e confirmar isolamento entre duas contas Firebase.

**Estado:** implementação Web/Android e testes de código concluídos nesta entrega; validação real de browser/dispositivo, servidor HTTPS e smoke tests ainda pendentes. Não declarar produção concluída antes desses testes.
