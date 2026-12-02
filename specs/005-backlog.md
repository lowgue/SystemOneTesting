# Spec 005 — Backlog e Evoluções Pendentes

- **Status**: `proposed`
- **Objetivo**: Registrar funcionalidades e refatorações futuras desejadas que **ainda não devem ser assumidas como implementadas**. Qualquer item abaixo deve ganhar uma spec própria (ou ter sua seção detalhada e aprovada) antes da implementação.

## Itens planejados

1. **Visualizador local ao vivo de predições (`live_preview`)**
   - Página web local leve (lendo `predictions.jsonl` + imagens via túnel SSH ou local) para inspecionar imagem e resposta JSON lado a lado em tempo real.
   - Motivação: atualmente o repositório é exclusivamente CLI e o acompanhamento ao vivo é feito via `tail -f` em `predictions.jsonl`.
2. **Consolidação dos scripts legados em `benchmarks/tasks/`**
   - Os arquivos `benchmarks/tasks/run_test_*` e `generate_test_*` preservam fluxos históricos; avaliar migração gradual para `vision_bench` apenas quando houver demanda explícita de manutenção.
