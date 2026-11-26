# AlphaTrainer — entrega integrada da Fase 9

Esta versão parte do ZIP de integração enviado pelo utilizador e acrescenta os fluxos Web e Android em falta. O projeto original `~/AlphaTrainer` não foi alterado.

## O que foi integrado

### API
- Dashboard Web servido na raiz `/`.
- Assets JavaScript servidos por `/assets/`.
- Endpoint `/api/v1/public-config` para configuração pública Firebase Web.
- CORS por lista de origens exatas, já suportado pela API.

### Web
- Login, registo, recuperação de palavra-passe e logout com Firebase Authentication.
- Listar, criar, prever, treinar, avaliar e eliminar modelos.
- Importar e exportar modelos Alpha Model Format (AMF).
- O token Firebase é pedido ao SDK para cada operação; o cliente AlphaTrainer não o guarda em `localStorage` ou `sessionStorage`.
- A interface usa a mesma origem da API por defeito. Para frontend separado, configurar a meta tag `alpha-api-base` e CORS.

### Android
- Gestão cloud de modelos: listar, criar, treinar, avaliar, prever e eliminar.
- Importação AMF com seletor de documentos Android.
- Exportação AMF com seletor de destino Android.
- `android_app/main.py` e `android_app/src/main.py` mantidos idênticos.

### Documentação e testes
- Configuração e deployment em `web/DEPLOYMENT.md`.
- Instruções Web e Android atualizadas.
- Adicionados testes para a interface e para o ciclo HTTP completo.

## Validação nesta entrega

- Suite: **632 testes executados, OK**.
- **30 testes ignorados** neste ambiente porque Flask e algumas dependências opcionais não estão instalados.
- Os 2 testes estáticos novos da interface Web/Android passaram.
- Os 4 testes HTTP novos serão executados quando `requirements-cloud.txt` estiver instalado.
- Sintaxe Python compilada com sucesso.
- `node --check` passou nos dois ficheiros JavaScript.
- A interface Kivy/Android não foi executada num dispositivo e o APK não foi compilado neste ambiente.

## Configuração necessária

- Preservar os teus ficheiros locais `android_app/firebase_config.py` e `android_app/src/firebase_config.py`; não são incluídos neste ZIP.
- Configurar `android_app/src/cloud_config.py` com o URL HTTPS da API, usando o exemplo fornecido.
- Configurar no servidor as variáveis Firebase indicadas em `web/DEPLOYMENT.md`.
- Instalar `requirements-cloud.txt` para executar a camada Flask.

## Integração segura

Extrair este ZIP primeiro numa pasta de teste, por exemplo `~/AlphaTrainer-INTEGRACAO-FASE9`. O arquivo não inclui `.git`, configurações locais Firebase, ambientes virtuais, ficheiros de modelos guardados ou caches. A extração por cima da pasta de teste preserva esses ficheiros que já existam.

Não substituir o projeto original nem declarar produção concluída antes dos testes HTTP com Flask, validação no browser, teste Android e deployment HTTPS.
