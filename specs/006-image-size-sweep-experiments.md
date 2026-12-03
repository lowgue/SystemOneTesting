# Spec 006 — Experimentos de Varredura de Tamanho de Imagem (serial e batch)

- **Status**: `implemented`
- **Objetivo**: padronizar os scripts de varredura de tamanho de imagem para que todos (a) enviem requisições ao endpoint System One, (b) opcionalmente enviem lotes de requisições concorrentes, (c) registrem cada medição em CSV e (d) amostrem CPU/RSS do cliente e GPU do servidor.

## Escopo

| Script | Passo padrão de tamanho | Batch padrão |
|---|---|---|
| `scripts/image_size_expansion.py` | 100 px (100..1000) | 1 (serial) |
| `scripts/concentrated_image_size_expansion.py` | 10 px (100..1000) | 1 (serial) |
| `scripts/image_size_expansion_batch.py` (novo) | 100 px (100..1000) | 8 |

Todos são wrappers finos sobre `vision_bench.application.image_size_sweep`.

## Contrato de execução

1. **Entrada**: caminho da imagem; opções `--url`, `--model`, `--rounds`, `--warmup`, `--min-size`, `--max-size`, `--step`, `--quality`, `--batch-size`, `--timeout`, `--output`, `--server-pid`, `--no-gpu-sample`, `--state`.
2. **Configuração**: `.env` é carregado via `load_dotenv()`; variáveis exportadas no shell têm precedência.
   - URL padrão: `VLLM_SYSTEMONE_URL` ou `http://127.0.0.1:8000/v1/systemone`.
   - Modelo padrão: `VLLM_MODEL` ou `Cloudflare/clef-flash`.
3. **Pré-processamento**: imagem convertida para `RGB` e redimensionada para `(size, size)` com `Image.Resampling.LANCZOS`; codificação JPEG com `--quality` (padrão 50) e data URI base64.
4. **Warm-up**: `--warmup` requisições (padrão 3) no menor tamanho, sempre seriais; falha de conexão no warm-up aborta com mensagem apontando `scripts/start_vllm_clef.sh` e `--url`/`VLLM_SYSTEMONE_URL`.
5. **Medição**: `--rounds` rodadas; em cada rodada, cada tamanho é medido com um lote de `--batch-size` requisições concorrentes do mesmo tamanho (ThreadPoolExecutor). `--batch-size 1` executa uma requisição por vez.
6. **Batch** significa **requisições HTTP concorrentes independentes**; o servidor vLLM pode agrupá-las internamente. Não se envia mais de uma imagem no mesmo payload.

## Métricas

- Por requisição: `latency_ms`, `preproc_ms`, `choice`, `logprob`, `truncated`, `error`.
- Por lote: `batch_id`, `batch_size`, `batch_elapsed_ms`, `throughput_img_s = batch_size / (batch_elapsed_ms / 1000)`.
- Recursos via `vision_bench.infrastructure.gpu.Resources`:
  - Lote serial: amostragem por requisição, `resource_scope=client`.
  - Lote concorrente: amostragem compartilhada do lote, `resource_scope=client_batch_shared`.
  - Campos: `cpu_pct_mean`, `cpu_pct_peak`, `cpu_s`, `rss_peak_mib`, `resource_samples`, `gpu_util_mean`, `gpu_util_peak`, `gpu_mem_peak_mib`.
  - A varredura usa `Resources(..., system_wide=True)` para medir CPU e RAM do sistema inteiro (além da GPU via `nvidia-smi`).

## CSV

- Um arquivo por execução, escrito incrementalmente (cabeçalho + flush por linha), permitindo baixar resultados parciais.
- Destino padrão: `charts/reports/image-size-expansion/<script>-<AAAAMMDD-HHMMSS>.csv` (diretório já ignorado pelo Git).
- `--output` sobrescreve o caminho.
- Colunas: `started_utc`, `run_id`, `phase`, `mode`, `image`, `image_sha256`, `model`, `url`, `round`, `size_px`, `quality`, `batch_id`, `batch_size`, `request_index`, `preproc_ms`, `latency_ms`, `batch_elapsed_ms`, `throughput_img_s`, `choice`, `logprob`, `truncated`, `cpu_pct_mean`, `cpu_pct_peak`, `cpu_s`, `rss_peak_mib`, `resource_samples`, `gpu_util_mean`, `gpu_util_peak`, `gpu_mem_peak_mib`, `resource_scope`, `error`.
- Warm-up também é registrado (`phase=warmup`, `round=0`) para auditoria, mas pode ser filtrado no CSV.

## Erros

- Erro de rede no warm-up: aborta a execução com `RuntimeError` explicando como subir o servidor.
- Erro em uma requisição medida: a linha é gravada com `error` preenchido; a varredura continua.

## Critérios de aceitação

1. Os três scripts importam sem efeitos colaterais e expõem `main()`.
2. `--help` funciona nos três scripts.
3. O CSV contém todas as colunas acima, com uma linha por requisição (warm-up incluído).
4. Em modo batch, as requisições de um mesmo tamanho são concorrentes e compartilham `batch_id`/`batch_elapsed_ms`.
5. CPU/RSS e GPU (quando `nvidia-smi` existe) são registrados; ausência de GPU não quebra a execução.
6. Testes em `tests/test_image_size_sweep.py` cobrem payload, serial, batch, erro de warm-up, erro medido e defaults dos scripts.
7. `python -m unittest discover -s tests -v` passa offline, sem GPU e sem rede.

## Agregação e gráfico de recursos por tamanho

- **Entrada**: CSV gerado pelos scripts de varredura (`phase=measure` sem `error`; linhas de `warmup` e com `error` são ignoradas).
- **Agregação por `size_px`**: calcula média e desvio-padrão populacional/amostral (0 quando `n == 1`) para:
  - **VRAM (GPU MEM)** (`gpu_mem_peak_mib`, MiB) — métrica principal, destacada no topo.
  - **GPU** (`gpu_util_mean`, %).
  - **CPU** (`cpu_pct_mean`, %).
  - **RAM** (`rss_peak_mib`, MiB).
- **Visualização** (`vision_bench.presentation.reporting.charts.image_size_resources` + `scripts/plot_image_size_resources.py`):
  - Mantém o eixo X `Resolução da imagem (largura × altura)` com os tamanhos ordenados (`size_px`).
  - Substitui latência por painéis de **VRAM (GPU MEM)**, **GPU**, **CPU** e **RAM**, exibindo média e faixa `± 1 desvio-padrão`.
  - Destino padrão da imagem: mesmo diretório/nome do CSV com sufixo `-resources.png` (sobrescrevível via `--output`).
