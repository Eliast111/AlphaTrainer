# AlphaTrainer — Integração das Fases 9 e 10

## Resultado

As alterações da pasta de integração foram incorporadas sobre a base do projeto original `AlphaTrainer`.
O pacote contém uma única pasta de projeto (`AlphaTrainer/`), sem manter uma segunda cópia `AlphaTrainer-INTEGRACAO-FASE9/`.

## Fase 9 — Public API e Cloud

Inclui API cloud autenticada com Firebase ID tokens, isolamento por utilizador, limites de pedidos,
auditoria, permissões, gestão de modelos, importação/exportação AMF e clientes Web/Android.

## Fase 10 — Learning API e Cloud

Inclui fila persistente de tarefas de treino, estados e progresso, consulta de resultados,
cancelamento cooperativo, isolamento de tarefas por utilizador, recuperação e ciclo de vida do worker.

## Validação executada neste pacote integrado

- `python -m unittest discover -q`: 654 testes executados, OK; 34 ignorados (skipped).
- Compilação sintática de 256 ficheiros Python: OK.
- Verificação de sintaxe de 5 ficheiros JavaScript com `node --check`: OK.
- `android_app/main.py` e `android_app/src/main.py`: idênticos.
- Configurações de exemplo mantidas; ficheiros de credenciais locais e segredos privados não incluídos no ZIP.

As mensagens `Erro:` impressas durante alguns testes são saídas esperadas de testes de validação negativa;
o resultado final da suite foi `OK`.

## Configuração necessária para utilização real da Cloud

A integração do código não configura automaticamente um projeto Firebase nem publica o servidor.
Antes de utilizar a API num ambiente real, configurar no servidor as variáveis documentadas em `README.md`
e `PHASE10.md`, incluindo `ALPHATRAINER_FIREBASE_API_KEY`, o diretório de dados e origens Web permitidas.
Não colocar chaves privadas, tokens de serviço ou segredos no APK, no ZIP ou no repositório.

O servidor WSGI está preparado em `serve_cloud.py`; exige `requirements-cloud.txt` e deve ser colocado
atrás de um proxy HTTPS. Esta validação do pacote não substitui um teste de deployment com credenciais
Firebase reais e infraestrutura HTTPS.

## Instalação no Termux

1. Fazer uma cópia de segurança da pasta atual `~/AlphaTrainer`.
2. Extrair a pasta `AlphaTrainer/` deste ZIP para `~/`.
3. Executar `python -m unittest discover -q` dentro de `~/AlphaTrainer`.
4. Só depois de confirmar `OK`, continuar o desenvolvimento.

O ZIP não altera automaticamente os ficheiros existentes no dispositivo.
