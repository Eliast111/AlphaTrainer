# AlphaTrainer — Worker auxiliar Cloudflare

## Âmbito real

Este Worker é um serviço auxiliar para fotografias de perfil. Ele:

- valida tokens Firebase Authentication;
- guarda e consulta fotografias no bucket R2 `alphatrainer-photos`;
- aceita JPEG, PNG e WebP, até 5 MB;
- restringe a consulta da fotografia ao UID autenticado.

**Este Worker não é a API principal do AlphaTrainer.** Não executa o motor Python, não serve `cloud_api.py`, não processa treino, avaliação, previsão, tarefas SQLite ou importação/exportação AMF.

## API principal

A API principal permanece em Python/Flask/Waitress (`cloud_api.py` e `serve_cloud.py`). Usa SQLite, armazenamento local persistente e um worker de tarefas em segundo plano. Deve ser alojada num ambiente compatível com processos persistentes e sistema de ficheiros persistente, atrás de um proxy HTTPS. Não expor o servidor Flask de desenvolvimento nem o Waitress diretamente à Internet.

O Worker Cloudflare de fotografias pode continuar separado, sem substituir nem alterar a API principal.

## Configuração do Worker auxiliar

1. Criar um bucket R2 chamado `alphatrainer-photos`.
2. Configurar o binding `PHOTOS` conforme `wrangler.toml`.
3. Configurar `FIREBASE_WEB_API_KEY` como secret no ambiente Wrangler.
4. Publicar o Worker a partir de um ambiente com suporte oficial ao Wrangler.

Não colocar chaves privadas, credenciais administrativas ou segredos no código cliente ou no repositório. A chave Web Firebase é usada para a validação de identidade do Worker; não equivale a uma service account.

## Observação de implantação

A publicação do Worker de fotografias não publica automaticamente a API Python. São implantações distintas e devem ser configuradas e testadas separadamente.
