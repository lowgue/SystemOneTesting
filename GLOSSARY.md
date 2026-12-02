# Glossário do Domínio (Ubiquitous Language)

Termos canônicos do domínio **SystemOneTesting** utilizados nas especificações, módulos Python, contratos e testes.

| Termo | Definição |
|---|---|
| **Domain (Domínio visual)** | Categoria de alvo avaliada na imagem (atualmente `vehicle` ou `person`), com conjunto próprio de perguntas, prompts e regra de ausência. |
| **Contract (Contrato)** | Documento JSON em `benchmarks/contracts/` que define taxonomia de respostas (`criteria`), prompts, regra de ausência (`absence`), aliases e `question_plans` opcionais. |
| **Question Plan (Plano de perguntas)** | Subconjunto ordenado de campos (`2`, `4`, `8` ou `16`) declarado no contrato para medir latência × complexidade sem alterar o restante da execução. |
| **Manifest (Manifesto)** | Arquivo JSON que lista os itens (`items`) de um dataset com `id`, `domain`, `rel_path`, `sha256` e rótulos opcionais (`expected` ou `annotations`). |
| **Item / Event (Evento)** | Uma unidade de imagem avaliada no manifesto, identificada por `id` único e verificada por hash SHA-256. |
| **Adapter (Adaptador)** | Componente de infraestrutura que traduz `(Image, domain, contract)` para o protocolo específico de um modelo (`systemone_http`, `vllm_openai`, `blip`, `laya`, `d1_omni`, `mock`). |
| **Frozen Configuration (`frozen_config.json`)** | Snapshot imutável de modelos, contrato, manifesto, parâmetros de execução (incluindo `max_edge`, `image_size`, `image_quality`), hardware e hashes do código usado para impedir retomadas inconsistentes. |
| **Run (Execução)** | Diretório de saída gerado por `vision_bench run` contendo `frozen_config.json`, `run.json`, `predictions.jsonl` e `status.json`. |
| **Block (Bloco)** | Uma passada completa sobre todos os itens selecionados do manifesto (`0 .. repetitions - 1`), com rotação de ordem de modelos para reduzir viés. |
| **Batch (Lote)** | Grupo de requisições HTTP executadas em paralelo (`--concurrency > 1`), compartilhando amostragem de recursos (`client_batch_shared`). |
| **Finalize / Absence Gate** | Etapa pura de domínio (`finalize`) que valida escolhas contra o contrato e força atributos secundários para o valor de ausência (`unknown`/`not_visible`) quando `presence == "no"`. |
| **Exploratory Label (Rótulo exploratório)** | Gabarito não adjudicado (`expected` ou `annotations`) usado para métricas exploratórias sem substituir validação humana final. |
| **Protocol Metrics** | Telemetria específica do protocolo retornada pelo adapter (`inference_calls`, `attribute_ms`, `logprobs`). |
