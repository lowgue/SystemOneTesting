# Spec 004 — Simplificação dos Scripts e Separação por Testes

- **Status**: `implemented`
- **Objetivo**: Tornar todos os scripts em `scripts/` curtos, funcionais, sem duplicação de utilitários já existentes em `vision_bench`, integrados ao `.env` e cobertos por módulos de teste dedicados.

## Regras para `scripts/`

1. **Zero reimplementação**:
   - Reutilizar `ROOT`, `sha256`, `load_json`, `write_json` de `vision_bench.infrastructure.storage`.
   - Reutilizar `load_dotenv` de `vision_bench.infrastructure.env`.
   - Reutilizar gerenciamento de servidor vLLM, portas, monitor GPU e encerramento de árvore de processos de `vision_bench.infrastructure.process`.
   - Reutilizar comparação de runs smoke de `vision_bench.application.comparison`.
2. **Importação limpa (sem efeitos colaterais no import)**:
   - Nenhum script deve executar downloads, I/O de rede ou carga de modelo no nível de módulo; toda execução fica dentro de `main()` protegida por `if __name__ == "__main__":`.
   - Dependências opcionais pesadas (`huggingface_hub`, `pyarrow`, `ultralytics`, `torch`) devem ser importadas dentro das funções que as utilizam para permitir validação e testes unitários sem GPU.
3. **Scripts Shell**:
   - Compartilhar `scripts/_common.sh` para resolver a raiz do repositório e carregar `.env` sem sobrescrever variáveis já exportadas.

## Mapa de testes por script

| Script(s) | Arquivo de teste dedicado |
|---|---|
| `vision_bench/infrastructure/env.py` + `.env` no CLI | `tests/test_env_config.py` |
| `scripts/test_all.py` + `vision_bench/infrastructure/process.py` | `tests/test_vllm_process_cleanup.py` e `tests/test_script_test_all.py` |
| `scripts/setup_benchmark.py` e `scripts/download_models.py` | `tests/test_script_setup_and_download.py` |
| `scripts/report_runs.py` | `tests/test_script_report_runs.py` |
| `scripts/smoke_compare.py` + `vision_bench/application/comparison.py` | `tests/test_smoke_compare.py` |
| `scripts/prepare_historical_datasets.py` e `scripts/datasets/*` | `tests/test_script_datasets.py` |

## Critérios de aceitação

- Todos os scripts respondem a `--help` (quando aplicável) ou importam sem erro no `.venv` padrão.
- Toda a suíte (`python -m unittest discover -s tests -v`) executa offline, sem baixar pesos nem exigir GPU.
