# Spec 003 — Motor de Benchmark, Contratos e Relatórios

- **Status**: `implemented`
- **Escopo**: Requisitos funcionais do motor `vision_bench` para validação, execução reproduzível, pré-processamento de imagens, comparação smoke e geração de relatórios.

## Requisitos do domínio

1. **Contratos e planos de perguntas**:
   - Contratos em `benchmarks/contracts/*.json` definem `domains.<nome>.questions`, `prompts`, `absence` e `aliases`.
   - Planos de complexidade (`--questions-per-request` em `{2, 4, 8, 16}`) são declarados em `question_plans` no contrato e validados antes da inferência.
   - `item_contract` estreita o contrato por item respeitando `question_plan`, `task_fields`, `task_field` ou o domínio completo.
2. **Normalização e regra de ausência**:
   - `normalize_text` mapeia respostas livres para chaves válidas da taxonomia ou `"parse_error"`.
   - `finalize` aplica a regra de ausência quando `presence == "no"` e mantém `before_absence_gate`, `predicted`, `valid`, `description` e `facts`.
3. **Configuração de modelos e segurança**:
   - Credenciais literais (`token`, `api_key`, `password`, `authorization`) são rejeitadas; usar `token_env`.
   - Endpoints HTTP devem usar HTTP/HTTPS sem credenciais embutidas, query ou fragment.
   - Adapters locais Hugging Face (`blip`, `laya`, `d1_omni`) exigem `revision` com SHA-1 completo (40 hex).

## Requisitos de execução (`application/benchmark.py`)

1. **Pré-processamento de imagens**:
   - Converter toda imagem para `RGB`.
   - `--image-size LxA`: redimensiona exatamente para `(L, A)` com `Image.Resampling.LANCZOS`.
   - Sem `--image-size`: reduz proporcionalmente respeitando `--max-edge` (padrão `1024`).
   - `--image-quality 1..95`: codifica imagens HTTP como JPEG (`data:image/jpeg;base64,...` ou bytes JPEG quando `image_encoding == "base64"`); padrão `None` usa PNG sem perda.
2. **Reprodutibilidade e retomada (`--resume`)**:
   - `frozen_config.json` congela modelos, contrato, manifesto, itens, repetições, `questions_per_request`, concorrência, threads, device, `max_edge`, `image_size`, `image_quality`, seed, `machine_id`, ambiente e hashes do código em `vision_bench/`.
   - `--resume` rejeita qualquer alteração de `fingerprint(frozen_config)`.
   - `--dry-run` valida sem criar diretório de saída nem instanciar adapters.
3. **Concorrência e recursos**:
   - `--concurrency > 1` exige apenas adapters HTTP (`systemone_http`, `vllm_openai`).
   - `resolve_concurrency("auto")` usa `server_max_num_seqs`, métricas Prometheus `/metrics` do vLLM e VRAM livre via `nvidia-smi`, com fallback seguro `4`.
   - `Resources` amostra CPU/RSS (e GPU quando disponível) por request ou por lote compartilhado.

## Requisitos de relatórios (`presentation/reporting/`)

1. Nunca agrupar máquinas, contratos, datasets, `questions_per_request` ou perfis de imagem distintos no conjunto agregado `"Todos os modelos · mesmo hardware"`.
2. Exibir no cabeçalho de cada run o perfil de imagem efetivo (`100x100, JPEG q50` ou `max_edge=1024, PNG`).
3. Gerar `README.md`, `metrics.csv`, `metrics.json` e gráficos PNG/PDF/SVG.
