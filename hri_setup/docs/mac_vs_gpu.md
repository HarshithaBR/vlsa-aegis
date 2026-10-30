# What runs on Mac vs GPU workstation

## Can do on this Mac (now)

- AEGIS **CBF/QP math** and intervention logging
- SafeLIBERO **suite registry / BDDL / init assets**
- Prompt collection UI + counterbalancing
- Language coding + kappa
- Dummy paired rollouts (policy ± filter) for pipeline checks
- Analysis scaffolding and de-identified CSV export

## Hard / blocked on this Mac (in practice)

- Full **π₀.₅ / OpenVLA** inference with the upstream CUDA pins
- GroundingDINO GPU perception stack as shipped by AEGIS
- Reliable **SafeLIBERO OffScreenRenderEnv** here: MuJoCo `osmesa` is unsupported on this build, and `glfw` hung in this environment

## Recommended split

| Work | Where |
|---|---|
| Study software, coding, CBF unit tests, dummy rollouts | Mac |
| MuJoCo SafeLIBERO episodes + AEGIS perception + VLA | Linux GPU workstation |
| Optional Franka validation | Lab robot |

On the GPU machine, follow upstream `vlsa-aegis` README (`serve_policy.py` + `main/main_aegis.py`).
