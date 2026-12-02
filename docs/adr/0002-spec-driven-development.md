# ADR 0002 — Spec-Driven Development como Regra de Trabalho

- **Status**: Aceito
- **Data**: 2026-12-02

## Contexto

Mudanças feitas diretamente no código sem especificação prévia dificultam a continuidade entre sessões de IA, aumentam retrabalho e criam divergências entre scripts, documentação e testes.

## Decisão

Adotar `specs/` como fonte de verdade obrigatória antes de qualquer implementação ou correção de bug, aplicando a regra diretamente em `AGENTS.md`.

## Consequências

- Toda alteração deve iniciar criando ou atualizando a spec correspondente em `specs/`.
- O fluxo padrão passa a ser: **Spec -> Teste -> Implementação -> Verificação**.
- Itens ainda não implementados ficam explicitamente marcados como `proposed` em `specs/005-backlog.md`.
