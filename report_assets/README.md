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

Export with `scripts/export_report_assets.py --method <results folder> --name <short_name> --run <runs/... dir>`. Never put eval-seed-trained models, raw datasets, or full trace folders here.

## Method short names

| Group | Short names |
|---|---|
| Baselines | `basal_bolus`, `pid` |
| Q1 reward study | `ppo_in_range_s0..s2`, `ppo_risk_s0..s2`, `ppo_asymmetric_s0..s2`, `ppo_risk_1m_s0` |
| Q2 safety, in-range reward | `ppo_fp05_s0`, `ppo_fp2_s0..s2`, `ppo_fp10_s0`, `ppo_lag12_s0..s2`, `ppo_lag19_s0` |
| Q2 safety, risk reward | `ppo_risk_fp02_s0..s2`, `ppo_risk_lag12_s0` |
| Q3 behavior policies | `capped_basal_bolus`, `pid_noki` |
| Q3 offline | `bc_pid`, `bc_pid_s1..s4`, `td3bc_pid`, `bc_capped_bb`, `td3bc_capped_bb`, `bc_pid_noki`, `bc_pid_noise`, `td3bc_pid_noise`, `cql_pid_noise` |

`fp` = fixed penalty with weight lambda (`05` means 0.5, `02` means 0.2); `lag` = Lagrangian with daily cost limit d; `_sN` = training seed N.
