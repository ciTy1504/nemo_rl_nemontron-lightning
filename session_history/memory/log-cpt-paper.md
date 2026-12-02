---
name: log-cpt-paper
description: "User's paper project — security log/telemetry → verified NL rewrite corpus for mid-training; plan to insert into RedSage/MiST mid-training and eval"
metadata:
  node_type: memory
  type: project
  originSessionId: 7ff825ed-7412-4692-ae2d-70d204f2ad2f
  modified: 2026-11-27T04:34:08.230Z
---

User plans to submit a paper (ACL/EMNLP via ARR, fallback NeurIPS D&B) on a pipeline turning raw security logs (11 formats) into gate-verified NL docs for mid-training. Experiment idea (2026-11-27): add log data to RedSage/MiST mid-training, keep post-training identical, eval on log benchmarks; MCQ benchmarks used to check generalization since log data has no MCQ. Workspace tracking lives in CLAUDE.md at the workspace root, updated every turn.

**Why:** the ARR review rated it 2.0 overall because no model was trained yet.
**How to apply:** prioritize token-budget-matched baselines, gate ablation, log/SOC benchmarks. Related: [[survey-source-preference]].
