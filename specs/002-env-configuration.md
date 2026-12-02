# Spec 002 — Configuração via `.env`

- **Status**: `implemented`
- **Objetivo**: Permitir configurar URLs, tokens, caminhos de cache e parâmetros operacionais em um arquivo `.env` na raiz do repositório sem exigir `export` manual em toda sessão, preservando a prioridade do shell e sem adicionar dependências externas.

## Regras funcionais

1. **Módulo único**: `vision_bench.infrastructure.env.load_dotenv(dotenv_path: Path | None = None, *, override: bool = False) -> dict[str, str]`.
2. **Localização padrão**: `ROOT / ".env"` quando `dotenv_path` for `None`. Se o arquivo não existir, retornar `{}` silenciosamente.
3. **Formato suportado**:
   - Ignorar linhas vazias e comentários iniciados por `#`.
   - Aceitar prefixo opcional `export `.
   - Dividir na primeira ocorrência de `=`. Ignorar linhas sem `=` ou com chave vazia.
   - Remover aspas simples ou duplas envolvendo o valor inteiro; em valores sem aspas, remover comentários inline precedidos por espaço (` # ...`).
4. **Precedência**: com `override=False` (padrão), usar `os.environ.setdefault` para que variáveis já exportadas no shell ou passadas inline sempre vençam o `.env`.
5. **Segurança**: `.env` e `.env.local` permanecem no `.gitignore`. Apenas `.env.example` é versionado com valores de exemplo e chaves vazias para segredos.
6. **Pontos de entrada**:
   - `vision_bench.presentation.cli.main()` chama `load_dotenv()` antes de processar comandos.
   - Scripts Python operacionais (`scripts/test_all.py`, `scripts/download_models.py`, `scripts/report_runs.py`, `scripts/smoke_compare.py`, `scripts/setup_benchmark.py`, `scripts/datasets/extract_real_cars.py`) chamam `load_dotenv()`.
   - Scripts shell (`scripts/*.sh` e `run_clef_local.sh`) carregam `.env` via `scripts/_common.sh` quando o arquivo existe, preservando variáveis já definidas no ambiente.

## Variáveis documentadas em `.env.example`

- `CLEF_LOCAL_SYSTEMONE_URL`, `CLEF_SERVER_METADATA`, `LLAMA_SERVER`
- `VLLM_SYSTEMONE_URL`, `VLLM_CHAT_COMPLETIONS_URL`, `VLLM_MODEL`, `VLLM_ENV`
- `HF_HOME`, `HF_TOKEN`, `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `PIP_CACHE_DIR`
- `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`

## Critérios de aceitação

- Teste dedicado (`tests/test_env_config.py`) valida parsing (`export`, aspas, comentários), não sobrescrita de variáveis existentes no shell (`override=False`), criação de arquivo ausente silenciosa e carregamento automático pelo CLI.
