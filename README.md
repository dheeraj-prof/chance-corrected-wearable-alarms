# Chance-corrected evaluation of smartwatch infection alarms

Code for the paper "Chance-Corrected External Evaluation of Resting Heart-Rate Anomaly Detectors for Pre-Symptomatic Infection Alerting on Consumer Wearables" (D. Kumar).

It contains:
- faithful Python ports of the CuSum detector (Mishra et al., 2020) and the NightSignal rule (Alavi et al., 2022), written from the authors' public code;
- the paired chance-level evaluation, alarm-budget curves, window and device analyses;
- the personal heart-rate model checks;
- scripts that rebuild every figure and table of the paper.

## Data (not redistributed)
Download into `02_Data/raw/` (created on first run, or create it yourself), unchanged:
1. Phase 1 wearables: https://storage.googleapis.com/gbsc-gcp-project-ipop_public/COVID-19/COVID-19-Wearables.zip
2. Phase 2 wearables: https://storage.googleapis.com/gbsc-gcp-project-ipop_public/COVID-19-Phase2/COVID-19-Phase2-Wearables.zip
3. Phase 1 labels, Supplementary Data 1 of Mishra et al. 2020 (doi 10.1038/s41551-020-00640-6): `41551_2020_640_MOESM3_ESM.xlsx`
4. Phase 2 labels, Source Data Fig. 4 of Alavi et al. 2022 (doi 10.1038/s41591-021-01593-2): `41591_2021_1593_MOESM3_ESM.xlsx`

## Environment
Python 3.10 with the packages in `requirements.txt`. No GPU. Raw archives are read file by file, so 4 GB of RAM is enough.

## Run order (from `03_Code/`)
Long steps are resumable: run them again until they report nothing remaining.

| Step | Script | Output |
|---|---|---|
| 1 | `step0_inventory.py` | data inventory |
| 2 | `step1a_quality.py`, `step1b_hourly_phase1.py` | Phase 1 quality and hourly tables |
| 3 | `step2_labels_phase1.py`, `step2b_labels_phase2.py` | label tables |
| 4 | `step3_cusum_phase1.py`, `step4_eval_cusum_phase1.py` | CuSum on Phase 1, fidelity check |
| 5 | `step5_pdt_phase1.py`, `step5b_signal_check.py`, `step5c_signal_variants.py`, `step5d_fusion_check.py` | personal model analyses (Table IV) |
| 6 | `step6_phase2_pass.py` | Phase 2 hourly tables and CuSum alarms |
| 7 | `step7_eval_cusum_both.py`, `step7b_paired_chance.py` | CuSum vs. chance |
| 8 | `step8_nightly_pass.py 1`, `step8_nightly_pass.py 2` | nightly values for NightSignal |
| 9 | `step9_validate_nightsignal.py`, `step9b_validate_ns_cluster.py` | NightSignal agreement with published alert days |
| 10 | `step10_nightsignal_eval.py` | NightSignal thresholds vs. chance (Fig. 4) |
| 11 | `step11_device_mechanism.py` | device analysis (Fig. 5) |
| 12 | `step12_window_robustness.py` | detection-window analysis |
| 13 | `verify_headline.py` | independent re-computation of headline numbers |
| 14 | `make_tables.py`, `make_figures.py` | paper tables (`04_Results/tables/`) and figures (`04_Results/figures/`) |

Shared modules: `baseline_cusum.py`, `baseline_nightsignal.py`, `evaluate.py`, `pdt.py`, `paths.py` (creates the data and result folders).

`04_Results/tables/` holds the result tables reported in the paper, for checking without re-running.

## Licence
MIT (see `LICENSE`). The original detector logic belongs to its authors; please also cite Mishra et al. (2020) and Alavi et al. (2022).
