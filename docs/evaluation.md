# Evaluation

Research scripts remain at the repository root to preserve existing commands. Common output is written to `results/`; Ultralytics may create visualizations under `runs/`. Dataset paths use `datasets/samples/`.

Examples (run from the repository root):

```powershell
python eval_map.py
python eval_ocr_gemini.py
python summarize_e2e.py
```

Some scripts require optional packages, credentials, network access, or explicitly supplied input paths. Check each script's command-line help and source before running it. Keep the dataset source, exact command, model version, and environment with any reported metric.
