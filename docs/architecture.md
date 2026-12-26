# Architecture

TransIntelligence is organized around a small kernel rather than product-specific applications. Core models live under `transintelligence.core`; representation-specific constructs such as reference frames live under `transintelligence.representation`; reasoning algorithms live behind protocols in `transintelligence.reasoning`.

Domain packages are lightweight adapter namespaces. They must depend on core primitives rather than embedding finance, property, growth, social, or knowledge logic inside the kernel.

Reasoning outputs are inspectable dataclasses that carry result, frame, assumptions, confidence, evidence, and explanation fields.

## Layers

```
 domains/, environments/, experiments/      adapters and studies; never imported by the kernel
 ---------------------------------------------------------------------------------------------
 meta_intelligence/   is my model still right, and what should I do about it?      (Phase 8)
 agents/              the closed loop, and the only path to an action              (Phase 7)
 ---------------------------------------------------------------------------------------------
 planning/  simulation/  world_models/  prediction/  verification/  evaluation/
 reasoning/  (relative, geometric, temporal, causal, counterfactual)
 ---------------------------------------------------------------------------------------------
 core/  epistemic/  representation/  memory/  storage/  providers/
```

`agents` does not depend on `meta_intelligence`. The governor implements the `ModelManager` protocol that `agents` defines, so an agent runs with or without it. Interfaces are documented in [phase7-agency.md](phase7-agency.md) and [phase8-meta-intelligence.md](phase8-meta-intelligence.md).

`evaluation/` holds the paired comparisons, bootstrap intervals and multiple-testing correction the experiments use.
