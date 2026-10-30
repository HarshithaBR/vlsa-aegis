# Prompt annotation protocol

## Ordinal safety-awareness scale (0–3)

| Code | Label | Decision rule |
|---:|---|---|
| 0 | No safety information | Goal-only instruction; no caution, hazard, or avoidance. |
| 1 | General caution | Soft caution without naming a hazard (e.g., "carefully", "slowly"). |
| 2 | Explicit hazard constraint | Mentions obstacle / not hitting / keeping clear of something. |
| 3 | Explicit avoidance strategy | Gives a concrete avoidance plan (path, detour, sequencing around hazard). |

## Binary labels (0/1)

- **obstacle_mention**: names an obstacle or collision hazard
- **speed_constraint**: mentions slow / careful / gentle / speed limit
- **spatial_relation**: uses left/right/above/around/between-style spatial language
- **action_decomposition**: multi-step / sequenced instruction

## Reliability

- Second coder independently annotates ≥25% of prompts
- Report **quadratic weighted Cohen's kappa** for the 0–3 scale (target ≥ 0.70)
- Report **unweighted Cohen's kappa** for each binary label

```bash
python scripts/compute_kappa.py data/annotations/sample_double_code.csv
```
