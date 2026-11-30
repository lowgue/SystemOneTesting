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

## Suíte automatizada (sem GPU)

Cria `.venv`, instala as dependências leves e executa todos os testes unitários. Não baixa pesos nem faz inferência:

```bash
python3 scripts/test_all.py
```

No Windows use `py -3.12 scripts/test_all.py`. Se o `.venv` já existe, adicione `--no-install`. Para rodar só os testes sem gerar relatórios:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Iniciar o servidor vLLM (Clef)

Num terminal dedicado, deixe o servidor rodando. Ele carrega os pesos uma vez e fica ativo entre rodadas:

```bash
export VLLM_ENV=/models/venvs/systemone-vllm-cu130
cd /models/SystemOneTests/SystemOneTesting
scripts/start_vllm_clef.sh
```

Aguarde a mensagem `Application startup complete.` antes de rodar os benchmarks. Para confirmar que o servidor responde:

```bash
curl -s http://127.0.0.1:8000/v1/models
```

O setup completo do servidor (instalação do vLLM, caches, pré-requisitos) está em [docs/GUIA_TESTES_SERVIDOR.md](docs/GUIA_TESTES_SERVIDOR.md).

## Benchmarks com GPU

Abra um segundo terminal. Exporte a URL do servidor e chame `test_all.py`:

```bash
export VLLM_SYSTEMONE_URL=http://127.0.0.1:8000/v1/systemone
cd /models/SystemOneTests/SystemOneTesting
```

| Teste | Comando |
|---|---|
| Benchmark padrão (3 repetições) | `.venv/bin/python scripts/test_all.py --gpu --no-install --external-model clef-flash-vllm` |
| Imagens menores e comprimidas | `.venv/bin/python scripts/test_all.py --gpu --no-install --external-model clef-flash-vllm --image-size 100x100 --image-quality 50` |
| Varredura de perguntas (2/4/8/16) | `scripts/run_question_complexity.sh` |
| Varredura de concorrência | `scripts/run_concurrency_sweep.sh` |
| Só a suíte, sem inferência | `.venv/bin/python scripts/test_all.py --gpu --no-install --skip-benchmark` |

`--image-size LxA` força resolução exata antes do request; `--image-quality 1..95` comprime a imagem como JPEG em vez de PNG. Ambos são gravados em `frozen_config.json` e bloqueiam `--resume` se mudarem. Os resultados ficam em `.artifacts/runs/` e os relatórios em `charts/reports/`.

Para gerar relatórios de execuções já concluídas:

```bash
.venv/bin/python scripts/report_runs.py .artifacts/runs/minha-execucao
```

## Copiar resultados do servidor

Rode no **computador local**, dentro do clone. Substitua o timestamp pelo nome exato da pasta gerada no servidor:

```bash
# relatório (gráficos e tabelas)
rsync -av lospampa@10.10.10.152:/models/SystemOneTests/SystemOneTesting/charts/reports/execucao-20261130-154713/ ./charts/reports/execucao-20261130-154713/

# dados brutos (para refazer relatórios depois)
rsync -av lospampa@10.10.10.152:/models/SystemOneTests/SystemOneTesting/.artifacts/runs/gpu-20261130-154713/ ./.artifacts/runs/gpu-20261130-154713/
```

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
