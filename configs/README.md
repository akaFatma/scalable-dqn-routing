# Configuration files

This directory holds proposed experiment settings. `default.yaml` defines shared defaults; `agents/` and `topologies/` contain small overrides. Current values are starting points only and have not been validated experimentally.

The intended merge precedence is defaults, then topology override, then agent override, then explicit command-line override. A future CLI must save the fully resolved configuration with every run. No configuration loader or CLI exists yet, and contributors should keep this structure simple until implementation begins.
