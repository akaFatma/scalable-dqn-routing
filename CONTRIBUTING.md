# Contributing

## Workflow

Use GitHub Flow. Keep `main` stable and make changes on short-lived branches, for example:

```text
feat/routing-environment
feat/dqn-baseline
feat/action-masking
feat/dueling-network
feat/evaluation
fix/reward-calculation
docs/methodology
```

Create one branch per task, make focused commits, and open a pull request for review. Conventional Commit prefixes are recommended:

```text
feat: implement routing environment
fix: exclude invalid actions from Bellman targets
test: add action masking unit tests
docs: document experimental protocol
refactor: separate Q-network from agent logic
chore: initialize project repository
```

Do not commit or push on another contributor's behalf without explicit coordination. Remote branch protection and repository settings are maintained by project owners.

## Before implementation

Read `AGENTS.md`, the relevant specification and architecture documents, configurations, tests, and source. For dependent components, first agree on shared interfaces and data semantics with their contributors. In particular, environment observations, action IDs/masks, termination flags, replay transitions, and configuration precedence affect several components. Record important lasting decisions in an ADR.

## Changes and review

Keep pull requests focused. Add relevant tests and update documentation/configuration when behavior or experiment assumptions change. Run `make check` (or equivalent Python commands) before requesting review. Changes to reward, data generation, metrics, seeds, or evaluation scenarios must explain their scientific implications. Never invent results or suppress unfavorable outcomes.

The project has not selected a software license. Do not add license headers or claim a license until the group decides.
