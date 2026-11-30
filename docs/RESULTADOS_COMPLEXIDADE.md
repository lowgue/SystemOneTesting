# Resultados da varredura de complexidade do prompt

Medição realizada em 30/11/2026 no servidor `lospampa-Super-Server`, com o Clef/System One em um servidor vLLM aquecido (`BF16` + `KV FP8`, `max-model-len 4096`, `max-num-seqs 32`, prefix caching ligado). Cada plano usou as mesmas **22 imagens**, **3 repetições** (66 requests) e a mesma concorrência automática derivada das métricas reais de KV cache do vLLM. O contrato foi `benchmarks/contracts/description_ollama_complexity_v1.json` (`1d40eae3c94f`), que declara os quatro planos.

Os relatórios completos ficam em `/models/SystemOneTests/SystemOneTesting/charts/reports/execucao-20261130-*`. No workspace local há cópia dos planos 16 (`execucao-20261130-133155`) e 4 (`execucao-20261130-134221`); os planos 2 e 8 foram coletados por resumo via SSH.

## Curva medida

| Perguntas/request | Latência média | p50 | p95 | Vazão | s/imagem | GPU média | VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2,365 s | — | 4,110 s | 5,262 req/s | 0,570 | 84,0% | ~20,9 GiB |
| 4 | 3,848 s | 3,653 s | 6,878 s | 3,159 req/s | 0,950 | 93,5% | ~20,9 GiB |
| 8 | 5,474 s | 5,292 s | 9,997 s | 2,177 req/s | 1,378 | 98,1% | ~20,9 GiB |
| 16 | 8,537 s | 8,449 s | 15,649 s | 1,391 req/s | 2,156 | 95,9% | ~20,9 GiB |

A **latência média é por request**, e cada request contém **1 imagem + 4 perguntas**. Ela não é o tempo para processar as 22 imagens. A coluna `s/imagem` é `measured_s / 22`, isto é, o tempo de parede por imagem **considerando as 3 repetições**. Como a vazão é 3,159 req/s, uma passada única pelas 22 imagens (22 requests) leva ~6,97 s; as 66 requests medidas levaram 20,89 s. A concorrência efetiva foi de ~12,2 requests simultâneos, então o tempo de parede por request foi ~0,317 s.

O p50 do plano 2 não foi incluído no resumo coletado; as demais métricas vieram diretamente de `metrics.json`.

## Custos marginais

| Intervalo | Latência | Custo por pergunta extra | p95 | Vazão |
|---|---:|---:|---:|---:|
| 2 → 4 | +62,7% | 0,742 s | +67,4% | -40,0% |
| 4 → 8 | +42,3% | 0,406 s | +45,3% | -31,1% |
| 8 → 16 | +56,0% | 0,383 s | +56,5% | -36,1% |

Ajuste linear dos quatro pontos:

```text
latência ≈ 1,872 s + 0,425 s × perguntas     (R² = 0,9875)
```

- **Overhead fixo:** ~1,87 s por request (imagem, payload e decisão inicial do servidor).
- **Custo por pergunta:** ~0,425 s em média, caindo de 0,742 s (2 → 4) para 0,383 s (8 → 16). A leve sublinearidade é consistente com amortização de prefill/prefix caching.
- **Cauda:** o p95 acompanha a média; não houve explosão de latência extrema.
- **Gargalo:** a GPU sobe de 84% para 93–98% e a VRAM permanece em ~20,9 GiB. O limite é compute/processamento das perguntas, não KV cache nem concorrência.
- **Vazão:** cai praticamente de forma recíproca à latência: 5,26 → 3,16 → 2,18 → 1,39 req/s.

## Interpretação para produção

| Objetivo | Plano recomendado | Por quê |
|---|---|---|
| Máxima vazão, sem exigir os 4 atributos | **2** | 5,26 req/s e 0,57 s/imagem, com menor uso de GPU. |
| Manter os 4 atributos originais e o gabarito completo | **4** | 3,16 req/s, 0,95 s/imagem e acurácia comparável à rodada padrão. |
| Medir estresse/custo do prompt | **8 ou 16** | Úteis para caracterizar a curva, sem gabarito completo. |

Apenas o plano 4 possui gabarito completo para as 22 imagens. Os planos 2, 8 e 16 medem latência, vazão, GPU e validade de esquema; **não devem ser comparados por acurácia**. Planos diferentes também não devem ser agrupados em um mesmo relatório agregado, pois o contrato e o hash são distintos.

## Como reproduzir

```bash
cd /models/SystemOneTests/SystemOneTesting
git pull
export PYTHON312="$(uv python find 3.12)"
scripts/run_question_complexity.sh
```

Ou, para um único plano com o servidor já aquecido:

```bash
"$PYTHON312" scripts/test_all.py --gpu --no-install --repetitions 3 \
  --external-model clef-flash-vllm \
  --external-url http://127.0.0.1:8000/v1/systemone \
  --questions-per-request 4
```
