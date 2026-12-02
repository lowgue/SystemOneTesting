# ADR 0001 — Arquitetura em Camadas DDD em `vision_bench`

- **Status**: Aceito
- **Data**: 2026-12-02

## Contexto

Os módulos iniciais de `vision_bench` (`core.py`, `runner.py`, `cli.py`, `clef.py`) misturavam regras puras de contrato/normalização com I/O de arquivo, gerenciamento de processos, variáveis de ambiente e utilitários duplicados em `scripts/`.

## Decisão

Organizar `vision_bench` em quatro camadas DDD explícitas sem módulos duplicados de reexportação:
1. `vision_bench/domain/`: regras puras (contratos, planos, normalização, validação estrutural de manifestos, fingerprint).
2. `vision_bench/application/`: casos de uso (`benchmark`, `dataset_bundle`, `comparison`).
3. `vision_bench/infrastructure/`: I/O (`storage`, `env`), hardware/GPU/processos (`runtime`, `gpu`, `process`, `clef`) e `adapters/`.
4. `vision_bench/presentation/`: `cli` e `reporting/`.

## Consequências

- Scripts em `scripts/` tornam-se orquestradores finos que consomem `vision_bench`.
- Regras de domínio são testáveis sem rede, disco ou GPU.
- Alterações de caminho exigem atualização direta de callers e testes (sem shims de compatibilidade).
