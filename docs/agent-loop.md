# Agent Loop

Two agents exist:

- `KernelAgent` (`agents/base.py`): the original minimal loop. `run_once` records an observation-oriented step into memory.
- `AdaptiveAgent` (`agents/adaptive.py`): the full loop, Observe → Represent → Reason → Predict → Plan → Act → Learn. See [phase7-agency.md](phase7-agency.md).

Neither connects to live external systems. Every action of `AdaptiveAgent` passes a validator, and an irreversible one also needs an approver.
