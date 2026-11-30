# System One — Comparação portátil de modelos visuais

CLI para comparar modelos visuais (BLIP VQA, Laya Vision, d1-omni-600M e modelos servidos por System One ou vLLM) e gerar relatórios com gráficos salvos. Sem interface web.

## Instalar

Python 3.12.

```bash
git clone --recurse-submodules https://github.com/lowgue/SystemOneTesting.git
cd SystemOneTesting
python3.12 scripts/setup_benchmark.py --backend cpu   # ou --backend http (somente Clef/HTTP)
```

Rápido em Linux/macOS: `./scripts/setup_quick.sh` (instala e baixa os modelos por padrão). Windows: `./scripts/setup_quick.ps1`. Veja [QUICK_START_MODELS.md](docs/QUICK_START_MODELS.md).

## Testar e gerar gráficos

Depois de clonar o repositório, rode um comando para criar `.venv`, instalar as dependências leves dos testes, executar a suíte inteira e gerar relatórios para todas as execuções completas encontradas em `.artifacts/runs/`:

```bash
python3 scripts/test_all.py
```

No Windows, use `py -3.12 scripts/test_all.py`. Os relatórios e gráficos científicos de acurácia, latência, RAM e GPU ficam em `charts/reports/AAAAmmdd-HHMMSS/`, com os dados CSV/JSON correspondentes. O script não baixa pesos nem executa inferência. Para gerar gráficos a partir de execuções específicas:

```bash
.venv/bin/python scripts/report_runs.py .artifacts/runs/minha-execucao
```

Se as dependências já estiverem instaladas em `.venv`, use `python3 scripts/test_all.py --no-install`.

### Computador com GPU NVIDIA (ex.: RTX 3090)

Com driver NVIDIA instalado e `nvidia-smi` funcionando, rode:

```bash
python3 scripts/test_all.py --gpu
```

No Linux, use `python3.12 scripts/test_all.py --gpu`. Esse fluxo executa a suíte e mede os quatro modelos de `benchmarks/configs/vllm-models.json` pelo vLLM, um por vez. No fluxo gerenciado, `--concurrency auto` calcula o maior batch seguro a partir da VRAM livre, com teto de 64. Para Clef, o fluxo recomendado é manter um servidor aquecido com `scripts/start_vllm_clef.sh` e rodar `python3.12 scripts/test_all.py --gpu --external-model clef-flash-vllm --external-url http://127.0.0.1:8000/v1/systemone`: o auto passa a usar `--max-num-seqs 32` e as métricas reais de KV cache do vLLM, sem pagar startup por repetição. Use `--concurrency 8` ou `--max-concurrency` para ajustar. Instale o vLLM 0.34 com CUDA 13.0 em `/models/venvs/systemone-vllm-cu130` (driver Linux `>= 580.65.06`) conforme `docs/GUIA_TESTES_SERVIDOR.md`. O script salva resultados em `.artifacts/runs/` e `charts/reports/`, incluindo gráficos agregados dos modelos comparáveis e colunas de CPU/GPU por lote. O servidor vLLM requer Linux. Para acrescentar um baseline serial de BLIP/Laya/D1 em processo, use `--include-local-benchmarks`. Para medir o custo do prompt por número de perguntas, use `--questions-per-request 2|4|8|16` ou `scripts/run_question_complexity.sh`.

## Uso

```bash
.venv/bin/python -m vision_bench doctor            # valida ambiente, sem carregar pesos nem inferir
.venv/bin/python -m vision_bench run --dry-run --output .artifacts/runs/validacao

.venv/bin/python -m vision_bench run \
  --config benchmarks/configs/local.json \
  --models blip-vqa laya-vision-head512 \
  --repetitions 5 --output .artifacts/runs/meu-run

.venv/bin/python -m vision_bench report .artifacts/runs/meu-run --output .artifacts/reports/meu-relatorio
```

O `report` gera `README.md`, `metrics.csv`, `metrics.json` e gráficos PNG (300 dpi)/SVG/PDF.

## Comandos

| Comando | Função |
|---|---|
| `doctor` | Valida arquivos, dependências e ambiente, sem carregar pesos nem enviar inferência |
| `run` | Executa os modelos em sequência com configuração congelada; `--resume` retoma |
| `report` | Gera relatório e gráficos de uma ou mais execuções, sem misturar máquinas |
| `pack-data` / `unpack-data` | Exporta/importa datasets verificados (ZIP com hashes, sem pesos) |
| `clef-server` | Baixa os pesos do Clef e inicia um `llama-server` compatível |

## Estrutura

```text
vision_bench/   Motor de benchmarks (CLI, execução, adapters e protocolos)
  reporting/    Relatórios e métricas
    charts/     Gráficos científicos de acurácia, latência, RAM e GPU
benchmarks/     Configurações, tarefas, datasets e resultados
  configs/      Configuração de modelos e endpoints
  contracts/    Tipos de request, prompts e critérios de resposta
  datasets/     Dados e imagens agrupados por domínio/tipo
  tasks/        Execução e relatórios dos benchmarks históricos
  results/      Resultados e evidências por execução
models/        Experimentos e bibliotecas organizados por modelo
  laya/laya_vision/  Submódulo do código Laya Vision
charts/       Gráficos científicos de acurácia, latência, RAM e GPU
scripts/        Instalação, download de modelos e preparação de datasets
requirements/   Dependências Python por backend
docs/           Guias de comparação e metodologia
tests/          Testes do motor e dos benchmarks
```

## Documentação

- [Setup do servidor GPU e passo a passo de cada teste](docs/GUIA_TESTES_SERVIDOR.md)
- [Comparações reproduzíveis](docs/COMPARISON_SETUP.md)
- [Resultados da varredura de complexidade](docs/RESULTADOS_COMPLEXIDADE.md)
- [Datasets e métricas](docs/DATASETS.md)
- [Metodologia das comparações](docs/PROMPT_COMPARISONS.md)
- [Modelos e início rápido](docs/QUICK_START_MODELS.md)

Os gabaritos existentes são exploratórios; o benchmark separa execuções e computadores. Recursos do cliente HTTP não medem o consumo de GPU do servidor vLLM ou de outro serviço externo.
