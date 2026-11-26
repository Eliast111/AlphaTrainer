# AlphaTrainer — Patch integrado Fase 12 + Fase 13

## Conteúdo
Este ZIP combina os ficheiros da entrega da Fase 12 guardada na Biblioteca com
os componentes da entrega da Fase 13. Não é uma cópia integral do repositório
AlphaTrainer: é um patch integrado para aplicar sobre a raiz do projeto completo.

## Integração efetuada
- Mantidos os ficheiros `models/contracts.py` e `models/manager.py` da Fase 12.
- Mantidos os testes `tests/test_model_manager.py` e
  `tests/test_phase12_version_recovery.py`.
- Mantido `PHASE12.md`.
- Integrado `hybrid/` com monitorização de recursos, política local/cloud e
  coordenador de tarefas.
- Atualizado `core/alpha_core.py` com a API de aprendizagem híbrida.
  A comparação entre o AlphaCore da Fase 12 e o AlphaCore da Fase 13 mostrou
  que as diferenças são aditivas: importação, inicialização e métodos da Fase 13.

## Validação realizada nesta entrega
- `python -m unittest tests.test_hybrid_learning -v`: 18 testes aprovados.
- Compilação sintática dos módulos Python incluídos: verificada.
- Integridade do arquivo ZIP: verificada.

## Validação ainda necessária no projeto completo
Os ZIPs de origem não contêm o repositório completo nem todos os módulos
necessários para executar a suite total. Por isso, esta entrega não afirma
que os 691 testes da versão completa passaram. Depois de aplicar o patch numa
cópia de segurança do projeto completo, executar:
`python -m unittest discover -v`

## Aplicação
1. Fazer backup da pasta `~/AlphaTrainer`.
2. Extrair o conteúdo deste ZIP para a raiz de `~/AlphaTrainer`, preservando
   as pastas e permitindo substituir `core/alpha_core.py`.
3. Executar `python -m unittest tests.test_hybrid_learning -v`.
4. Executar `python -m unittest discover -v`.
5. Confirmar que o resultado completo é `OK` antes de marcar a Fase 13 como concluída.

## Nota sobre execução cloud
O coordenador aceita adaptadores cloud e executor local por injeção. Este patch
não cria um serviço cloud nem configura credenciais automaticamente.
