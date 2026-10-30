# HRI study bootstrap (AEGIS + SafeLIBERO)

Root: `/Users/rajaprakadmin/Documents/GLAMOR/vlsa-aegis`

## Activate

```bash
cd /Users/rajaprakadmin/Documents/GLAMOR/vlsa-aegis
source .aegis_venv/bin/activate
export PYTHONPATH=$PWD/safelibero:$PWD/hri_setup/src:$PYTHONPATH
```

## Immediate Mac checks

```bash
python hri_setup/scripts/test_cbf_qp.py
python hri_setup/scripts/verify_safelibero.py
python hri_setup/scripts/run_dummy_rollouts.py
python hri_setup/scripts/compute_kappa.py hri_setup/data/annotations/sample_double_code.csv
python hri_setup/scripts/make_annotation_template.py
```

## Prompt UI

```bash
python hri_setup/study_ui/app.py
# open http://127.0.0.1:7633
```

## Layout

- `config/` scene + study design
- `src/hri_vla_safety/` CBF filter wrapper, coding, metrics, counterbalance
- `study_ui/` local elicitation interface
- `scripts/` verification + export
- `docs/mac_vs_gpu.md` capability split
- `docs/annotation_protocol.md` coding scheme

See also `docs/mac_vs_gpu.md`.
