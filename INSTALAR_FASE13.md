# AlphaTrainer — Integração da Fase 13 sobre a Fase 12

Este ZIP reúne os ficheiros da Fase 12 guardados na Biblioteca e os componentes da Fase 13 Hybrid Learning. Não contém o projeto AlphaTrainer inteiro: é um pacote de integração para aplicar sobre a cópia completa do projeto.

## Conteúdo
- Ficheiros da Fase 12: `models/contracts.py`, `models/manager.py`, `tests/test_model_manager.py`, `tests/test_phase12_version_recovery.py`, `PHASE12.md`.
- Fase 13: `hybrid/` (coordenador, política, recursos), `tests/test_hybrid_learning.py`, `PHASE13.md`.
- `core/alpha_core.py`: versão com os métodos da Fase 13 acrescentados à base da Fase 12.

## Aplicação segura
1. Faz backup de `~/AlphaTrainer` antes de extrair.
2. Extrai este ZIP para a raiz da cópia de trabalho do projeto, mantendo as pastas.
3. Confirma que os ficheiros da Fase 12 correspondem à versão que já tens; não substituas ficheiros mais recentes sem comparar.
4. Executa `python -m unittest tests.test_hybrid_learning -v`.
5. Executa `python -m unittest discover -v`.

## Limites
- O executor local e os adaptadores cloud são injetados pela aplicação através de `configure_hybrid_learning`; não são criados automaticamente.
- A ligação cloud deve reutilizar a autenticação e o gestor cloud já existentes.
- Os 18 testes específicos da Fase 13 foram aprovados no pacote original. A suite completa sobre a tua cópia integral ainda tem de ser executada em Termux.
