# AlphaTrainer — distribuição completa e configurações locais

Este arquivo acompanha o pacote completo do projeto. Não contém credenciais.

## O que está incluído
- Código-fonte e módulos do AlphaTrainer
- Testes automatizados
- Dashboard Web e recursos estáticos
- API Flask/Waitress e módulos Cloud
- Worker Cloudflare, configuração Wrangler e políticas Supabase
- Código Android existente (fonte, não APK)
- Documentação das fases e modelos/checkpoints que já estavam no ZIP enviado

## O que permanece apenas no Termux
Ficheiros privados e credenciais não são copiados para esta distribuição. Mantém os ficheiros locais existentes, sem os apagar ou substituir, incluindo quando existirem:
- `.env` e ficheiros de ambiente locais
- `android_app/firebase_config.py`
- `android_app/cloud_config.py`
- `android_app/src/firebase_config.py`
- `android_app/src/cloud_config.py`
- diretórios `secrets/`, `private/`, `credentials/` e `backups/`
- chaves e segredos configurados diretamente no painel do fornecedor

Os ficheiros `*.example.py` são modelos de configuração e não substituem os ficheiros privados locais.

## Ligações e variáveis de configuração
A aplicação deve continuar a obter valores privados do ambiente/configuração local, não de valores gravados no código nem deste ZIP.

Variáveis usadas/documentadas pelo projeto incluem:
- `ALPHATRAINER_FIREBASE_API_KEY`
- `ALPHATRAINER_FIREBASE_PROJECT_ID`
- `ALPHATRAINER_FIREBASE_AUTH_DOMAIN`
- `ALPHATRAINER_FIREBASE_APP_ID`
- `ALPHATRAINER_DATA_DIR`
- `ALPHATRAINER_ALLOWED_ORIGINS`
- `ALPHATRAINER_API_KEY_PEPPER`
- `ALPHATRAINER_SUPABASE_URL`
- `ALPHATRAINER_SUPABASE_PUBLISHABLE_KEY`
- `ALPHATRAINER_API_URL`

O Worker Cloudflare lê `FIREBASE_WEB_API_KEY` como secret do ambiente Wrangler e usa o binding R2 `PHOTOS`, definido em `cloudflare/wrangler.toml`.

Não renomeies as variáveis nem substituas os ficheiros locais sem verificar os respetivos módulos consumidores. A configuração privada deve continuar fora do ZIP e ser ligada através das variáveis de ambiente/segredos do serviço.

## Segurança e limites desta distribuição
- O ZIP exclui ficheiros privados por nome/extensão e diretórios locais de segredo/backup.
- Os modelos `alnova ia.json` e `saved_models/Meu.json` foram mantidos porque são checkpoints de modelo, não ficheiros de credenciais.
- A auditoria automática não prova que nenhum segredo desconhecido exista; revoga/roda qualquer credencial que tenha sido exposta anteriormente.
- Não contém APK nem tenta converter o projeto numa aplicação Android.
- O ZIP preserva a estrutura dos módulos para não quebrar imports e integrações.

## Validação já executada no Termux
No projeto de origem, o utilizador reportou:
- 691 testes Python aprovados
- `node --check` aprovado para os dois ficheiros JavaScript verificados
- construção do Wheel aprovada
- instalação isolada aprovada
- auditoria básica e auditoria do ZIP aprovadas

A validação de implantação real no navegador e de rotas da API/Cloudflare continua a ser um teste separado.
