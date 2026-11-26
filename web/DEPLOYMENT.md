# AlphaTrainer Cloud — Web, Android e servidor

## 1. Configuração do servidor

Instalar as dependências opcionais:

```bash
python -m pip install -r requirements-cloud.txt
```

Definir no ambiente do servidor:

```bash
export ALPHATRAINER_FIREBASE_API_KEY="CHAVE_PUBLICA_FIREBASE"
export ALPHATRAINER_FIREBASE_PROJECT_ID="ID_DO_PROJETO"
export ALPHATRAINER_FIREBASE_AUTH_DOMAIN="ID_DO_PROJETO.firebaseapp.com"
export ALPHATRAINER_FIREBASE_APP_ID="APP_ID_WEB_FIREBASE"
export ALPHATRAINER_DATA_DIR="$HOME/.alphatrainer"
```

`API_KEY`, `PROJECT_ID`, `AUTH_DOMAIN` e `APP_ID` são configuração pública do cliente Firebase Web. Não colocar service-account JSON, chaves privadas ou credenciais administrativas no cliente.

Para um teste local:

```bash
python serve_cloud.py
```

O Waitress escuta apenas em `127.0.0.1:8766`. A interface Web fica em `/` e a API em `/api/v1/`. Para produção, colocar Waitress atrás de um proxy HTTPS (por exemplo, Caddy ou Nginx), com certificado válido. Não expor o Flask de desenvolvimento nem o Waitress diretamente à Internet. O comando `python serve_cloud.py` inicia também o worker persistente de tarefas; usa apenas um processo WSGI por diretório de dados. No encerramento normal, o worker pede cancelamento cooperativo ao treino ativo.

Por defeito, a interface é servida pela própria API e não precisa de CORS. Se a interface for alojada separadamente, definir `ALPHATRAINER_ALLOWED_ORIGINS` com a origem exata do frontend e preencher o atributo `content` da meta tag `alpha-api-base` em `cloud_dashboard.html` com a origem HTTPS da API:

```bash
export ALPHATRAINER_ALLOWED_ORIGINS="https://app.exemplo.pt"
```

Não usar `*`. A origem deve incluir esquema e, se necessário, porta.

## 2. Interface Web

Abrir a raiz do servidor HTTPS. A interface usa Firebase Authentication (SDK compatível carregado do CDN oficial) e obtém o ID token da sessão ativa para cada pedido. O módulo cliente não persiste tokens em `localStorage` nem `sessionStorage`.

A interface permite:
- registo, login, recuperação de palavra-passe e logout;
- listar, criar e eliminar modelos;
- previsão, treino e avaliação;
- importar e exportar modelos AMF.

A configuração pública Firebase é disponibilizada em `/api/v1/public-config`. Se faltar alguma variável, o servidor responde `503` com indicação de configuração incompleta.

## 3. Aplicação Android

O APK usa `android_app/src` como `source.dir`. Configurar os ficheiros locais, que não devem ser enviados para repositórios públicos:

1. Copiar `android_app/src/firebase_config.example.py` para `android_app/src/firebase_config.py` e preencher `FIREBASE_API_KEY`.
2. Copiar `android_app/src/cloud_config.example.py` para `android_app/src/cloud_config.py` e definir `ALPHATRAINER_API_URL` com o endereço HTTPS real da API.

A aplicação Android já inclui autenticação Firebase. Depois de iniciar sessão e abrir **Gerir modelos na Cloud**, pode listar, criar, treinar, avaliar, prever, eliminar e importar/exportar AMF. Os seletores Android nativos são usados para escolher o ficheiro de importação e o destino de exportação.

A API cloud limita o AMF a 1 MiB comprimido e descomprimido. O limite é deliberado e não altera o limite do formato AMF local.

## 4. Limites e operação

- Até 50 modelos por utilizador.
- Até 50.000 parâmetros por modelo.
- Treino: 128 amostras, 100 épocas, batch size 128.
- 5 operações de treino por hora e 60 pedidos por minuto por utilizador.
- SQLite partilha limites entre processos no mesmo host. Para várias instâncias, substituir por rate limiter centralizado.
- Guardar o diretório de dados em armazenamento persistente, com permissões restritas e backups regulares.
- Monitorizar logs, erros 5xx, espaço em disco e validade do certificado HTTPS.
- Antes de produção, executar a suite com Flask instalado e fazer smoke tests com uma conta Firebase de teste.

## 5. Testes da API

```bash
python -m pip install -r requirements-cloud.txt
python -m unittest tests.test_cloud_api tests.test_cloud_web_integration -v
python -m unittest discover -s tests -q
```
