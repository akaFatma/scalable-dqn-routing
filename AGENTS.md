# Instructions for coding agents

## Project mission

This final-year Computer Engineering research project studies how DQN designs scale as the number of routers grows. The selected topic is computer-network packet routing, not vehicle routing or TSP. A planned Gymnasium environment represents routers and weighted communication links as a connected NetworkX graph. Packets are forwarded one hop at a time using local observations. The project will compare standard MLP DQN and Dueling DQN, each with and without action masking, at 10, 20, and 50 nodes. Expected outputs are documented source code, reproducible experiments, report-ready summaries and figures, and an academic report. The repository currently contains a scaffold only; do not describe planned functionality as implemented.

## Required reading

Before changing implementation, read `README.md`, `docs/project_specification.md`, `docs/architecture.md`, `docs/experiment_protocol.md`, `docs/references.md`, the relevant configurations, existing tests, and relevant source. These are the shared project context and constraints.

## Architectural rules

- Keep one shared DQN training implementation with configurable model and masking options.
- Keep the environment separate from the learning algorithm; neural architectures separate from agent logic; training separate from evaluation.
- Read experiment settings from configuration rather than embedding experimental values in code.
- Keep components modular, testable, CPU-capable, and free of circular dependencies.
- Avoid unnecessary abstractions and dependencies. Do not silently change shared interfaces or overwrite unrelated contributor changes.
- The planned package areas are `envs`, `agents`, `models`, `training`, `evaluation`, `visualization`, and `utils`; create modules as their work begins rather than adding empty placeholders.

## Reinforcement learning correctness

When masking is enabled, apply the mask during random exploration, greedy action selection, and next-state Bellman maximization. Handle states with no valid next actions explicitly. Never compute negative infinity multiplied by zero in a masked target. Terminal transitions must not bootstrap. Respect Gymnasium's distinction between termination and truncation. Keep the baseline free of Double DQN, Dueling DQN, prioritized replay, and masking unless a variant explicitly selects them. Make each improvement independently configurable and testable.

## Scientific integrity

Never fabricate results or claim improvements without evidence. Train comparison variants independently from scratch, use comparable interaction budgets and identical evaluation scenarios, and use multiple random seeds. Report uncertainty and limitations. Record resolved configurations and software versions. Document changes to assumptions; do not selectively remove unfavorable results or give one algorithm a different reward/environment. Treat optional extensions as separate experiments.

## Code quality

Use clear English identifiers, useful type annotations, and meaningful public docstrings. Explain non-obvious mathematical decisions, not obvious syntax. Follow PEP 8 and Ruff configuration. Add tests for new behavior and keep functions focused.

## Workflow

Before implementation: inspect the repository and read required documentation; identify interfaces and constraints; form a concise implementation plan; identify relevant research sources. After implementation: run relevant tests and Ruff checks, update docs, summarize changed files and test results, and state remaining limits. Do not automatically commit, push, merge, rewrite history, or change remote settings.

## References

Use `docs/references.md` as the annotated bibliography. When implementing a paper's method, name the relevant method/equation/architecture in documentation. Treat external repositories as references, not code to copy blindly. Respect licenses and attribution. If a paper cannot be accessed, say so rather than inventing details.

## Writing

Write documentation, comments, commit suggestions, and technical descriptions in professional, concise English. Do not use emojis.
