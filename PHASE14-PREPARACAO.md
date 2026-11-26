# Fase 14 — Preparação para lançamento do framework

## Estado da validação desta distribuição

A Fase 14 consolida o AlphaTrainer como framework independente. Esta entrega não converte o projeto numa aplicação Web/Android, não gera APK e não substitui o motor Python.

Validações executadas nesta cópia do pacote:

- `python -m unittest discover -q`: **691 testes executados; execução concluída com `OK` (71,977 s)**.
- `python -m compileall -q .`: aprovado.
- `node --check web/alpha_cloud.js`: aprovado.
- `node --check web/cloud_dashboard.js`: aprovado.
- `python tools/security_audit.py`: aprovado, 0 ocorrências para revisão.
- Integridade do ZIP de origem: CRC aprovado.

O registo de execução usado nesta entrega apresentou `Ran 691 tests in 71.977s` e `OK`, sem discriminar uma contagem de testes ignorados. A auditoria automática é heurística e não garante ausência absoluta de segredos.

## O que foi consolidado

- Código-fonte, módulos, testes e documentação existentes.
- Fases 9 e 10: API autenticada, isolamento, persistência, tarefas de treino e ciclo de vida do worker.
- Fases 12 e 13: contratos, versionamento, recuperação e aprendizagem híbrida.
- Dashboard Web, cliente cloud e endpoints AMF.
- Worker Cloudflare auxiliar para fotografias de perfil em R2.
- Configuração de distribuição que mantém ficheiros privados fora do ZIP.

## Limites ainda importantes antes de produção pública

- A API principal continua a ser Flask/Waitress com SQLite, ficheiros locais e worker em segundo plano. Deve correr num servidor compatível com processos persistentes e armazenamento persistente, atrás de HTTPS.
- O Worker Cloudflare incluído é apenas auxiliar para fotografias de perfil; **não hospeda nem substitui** `cloud_api.py`, o motor Python, a fila SQLite ou os endpoints de treino/avaliação/AMF.
- A implantação pública real (domínio HTTPS, variáveis/segredos do ambiente de produção, persistência, backups e smoke tests com uma conta de teste) não é declarada concluída por estes testes locais.
- Não executar múltiplos processos WSGI sobre o mesmo diretório de dados com o worker SQLite atual; a documentação de deployment descreve esta limitação.

## Comandos de validação

```bash
cd ~/AlphaTrainer
python -m unittest discover -q
python -m compileall -q .
node --check web/alpha_cloud.js
node --check web/cloud_dashboard.js
python tools/security_audit.py
```

## Segurança e preservação

Antes de substituir uma instalação local, criar backup. O pacote não deve substituir nem apagar configurações privadas, credenciais, bases de dados ou backups existentes no Termux. Consultar `DISTRIBUICAO-E-CONFIGURACOES-LOCAIS.md`.
