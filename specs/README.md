# Especificações do Projeto (`specs/`)

Este diretório é a fonte canônica de requisitos, arquitetura, decisões e contratos do **SystemOneTesting** (**Spec-Driven Development**).

## Regra fundamental

Nenhuma funcionalidade, correção de bug ou refatoração deve ser implementada sem que exista antes uma especificação atualizada em `specs/` descrevendo o comportamento esperado, os contratos envolvidos e os critérios de aceitação.

## Índice de especificações

| ID | Título | Status | Escopo |
|---|---|---|---|
| [001-ddd-architecture](001-ddd-architecture.md) | Arquitetura DDD em 4 camadas | `implemented` | Limites entre `domain`, `application`, `infrastructure` e `presentation` |
| [002-env-configuration](002-env-configuration.md) | Configuração via `.env` | `implemented` | Carregamento de `.env`, precedência de ambiente e variáveis suportadas |
| [003-benchmark-engine](003-benchmark-engine.md) | Motor de benchmark, contratos e relatórios | `implemented` | Contratos, normalização, pré-processamento de imagem, retomada e métricas |
| [004-scripts-and-tests](004-scripts-and-tests.md) | Simplificação dos scripts e cobertura de testes | `implemented` | Scripts Python/Shell enxutos reutilizando `vision_bench` e testados isoladamente |
| [005-backlog](005-backlog.md) | Backlog e evoluções pendentes | `proposed` | Itens planejados que ainda não devem ser assumidos como implementados |
| [006-image-size-sweep-experiments](006-image-size-sweep-experiments.md) | Varredura de tamanho de imagem (serial e batch) | `implemented` | Scripts de experimento com CSV incremental e amostragem de CPU/GPU |

## Ciclo de trabalho (Spec-Driven)

1. **Especificar**: criar ou atualizar o documento em `specs/` antes de alterar código.
2. **Testar**: escrever ou atualizar o teste unitário que verifica o critério de aceitação da spec.
3. **Implementar**: escrever a menor alteração que satisfaz a spec e os limites DDD.
4. **Verificar**: executar a suíte completa (`.venv/bin/python -m unittest discover -s tests -v`) e atualizar o status da spec.
