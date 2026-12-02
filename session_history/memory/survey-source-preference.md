---
name: survey-source-preference
description: "When surveying training methods, user wants big-lab technical reports / large-model papers, not small-model (8B–70B) experiments"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 7ff825ed-7412-4692-ae2d-70d204f2ad2f
  modified: 2026-11-27T04:34:04.397Z
---

For training-method surveys (CPT, SFT, RL), cite technical reports from large companies or papers that train large models (frontier, MoE with hundreds of billions of params). Skip papers whose experiments are only on 8B/32B/35B/70B models.

**Why:** user considers small-model experiment results not meaningful for their decisions.
**How to apply:** filter sources by lab and model scale; mention a small-scale result only when a big lab used it as a proxy. Own-paper experiments (log CPT, see [[log-cpt-paper]]) may still use 8B for comparability with RedSage/MiST.
