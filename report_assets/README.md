# report_assets/

Small, committed copies of evaluation results so the team can build final tables and figures across laptops. Full traces and models stay in the gitignored `results/` and `runs/` folders on each owner's machine.

Layout (mirrors `results/`, so `eval.harness` functions work with `results_root=report_assets/methods`):

```
methods/<short_name>/day_metrics.csv        one row per evaluated day; the method column equals <short_name>
methods/<short_name>/episodes.csv           one row per day
methods/<short_name>/run_info.yaml          optional provenance (source folder, run dir, flags, git commit)
methods/<short_name>/traces/adult#001_seed1001.csv
methods/<short_name>/traces/child#008_seed1001.csv
figures/<owner>/*.png|*.gif                 figures for slides and the report
tables/*.csv                                final assembled tables (built by scripts/assemble_report.py)
```

Export with `scripts/export_report_assets.py --method <results folder> --name <short_name>`. Short names are listed in `CLAUDE.md`. Never put eval-seed-trained models, raw datasets, or full trace folders here.
