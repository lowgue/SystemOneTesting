# Spec 001 — Arquitetura Domain-Driven Design (DDD)

- **Status**: `implemented`
- **Contextos delimitados (Bounded Contexts)**:
  - **Benchmarking** (`vision_bench`): contratos visuais, validação de manifestos, execução reprodutível, adapters de modelos e medição de recursos.
  - **Reporting** (`vision_bench/presentation/reporting`): agregação estatística, métricas de dataset, relatórios Markdown e gráficos científicos.
  - **Operations** (`scripts/`): automação fina de linha de comando que orquestra setup, download, preparação de datasets, comparação smoke e varreduras GPU.

## Estrutura de camadas em `vision_bench/`

```text
vision_bench/
├── domain/           # Regras puras de negócio (zero I/O, zero subprocess/HTTP/CLI)
│   ├── contracts.py      # Validação de config de modelos, planos de perguntas e prompts
│   ├── manifest.py       # Validação estrutural de itens/anotações/gabarito
│   ├── models.py         # Fingerprint determinístico e utilitários de domínio
│   └── normalization.py  # Normalização de respostas e regra de ausência (finalize)
├── application/      # Casos de uso (orquestra domain + portas/infrastructure)
│   ├── benchmark.py      # doctor, preflight, run, warmup, frozen_config e resume
│   ├── comparison.py     # Comparação pareada de respostas e logprobs (smoke compare)
│   └── dataset_bundle.py # Validação com filesystem, pack-data e unpack-data
├── infrastructure/   # I/O, .env, processos, GPU, hardware e adapters externos
│   ├── env.py            # Carregador stdlib de .env (sem sobrescrever shell)
│   ├── storage.py        # ROOT, DEFAULT_CONTRACT, sha256, load_json, write_json, resolve_image
│   ├── runtime.py        # Resolução de device/threads, Torch seed, snapshot de ambiente
│   ├── gpu.py            # Sondagem nvidia-smi, métricas vLLM (/metrics), resolve_concurrency, Resources
│   ├── process.py        # Portas livres, árvore de processos, monitor GPU, servidor vLLM
│   ├── clef.py           # Gerenciamento do llama-server local para Clef GGUF
│   └── adapters/         # HTTP System One, vLLM OpenAI, BLIP, Laya, d1-omni, Mock, image_encoding
└── presentation/     # Entrada CLI e geração de relatórios/gráficos
    ├── cli.py            # Parser e despacho de subcomandos
    └── reporting/        # Relatórios Markdown, CSV/JSON, dataset_metrics e charts/
```

## Regras de dependência

1. **`domain/` não importa `application/`, `infrastructure/` nem `presentation/`** (nem `subprocess`, `urllib`, `os.environ`, `PIL.Image.open` de disco).
2. **`application/` depende de `domain/` e `infrastructure/`**, nunca de `presentation/cli.py`.
3. **`infrastructure/` pode depender de `domain/`** (ex.: normalização e contratos nos adapters), nunca de `application/` ou `presentation/`.
4. **`presentation/` chama `application/` e `infrastructure/env.py`**, nunca reimplementa regras de domínio.
5. **Implementação única**: não manter módulos de compatibilidade que apenas reexportam outro módulo. Toda alteração de caminho deve atualizar todos os callers e testes.

## Critérios de aceitação

- Todos os importadores internos (`vision_bench`), scripts (`scripts/`), runtime legado (`models/common/motor.py`) e testes (`tests/`) usam os caminhos canônicos das 4 camadas.
- `vision_bench.domain` pode ser importado sem acesso a disco, rede ou variáveis de ambiente.
