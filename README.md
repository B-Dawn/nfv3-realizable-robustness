# Unstable Robustness Verdicts for NetFlow Intrusion Detectors under Realizable Evasion

This repository holds the code and results for the paper
*Unstable Robustness Verdicts for NetFlow Intrusion Detectors under Realizable Evasion: Operating Points, Retraining and Sender-Controlled Fields*
by Nanlei Chen, Xiaoyu Ke, Yifan Hui, Huangze Fang, Xuyan Lu and Qiulong Lin (under submission).

The study trains Random Forest, XGBoost and MLP detectors on three NetFlow v3 datasets. It then attacks them with a score-based attacker that may only use actions a sender can carry out (padding, slowing down and, in the LOOSE setting, TTL, client window and client flags), and measures how much the realizable-evasion verdict changes with:

- the operating point;
- retraining on a fresh sample;
- the attack run;
- the attacker's assumed capabilities.

## Data

The datasets are **not** redistributed here. Download the NetFlow v3 versions of NF-UNSW-NB15-v3, NF-CSE-CIC-IDS2018-v3 and NF-ToN-IoT-v3 from the University of Queensland (Luay et al., arXiv:2503.04404). Place the original zip files in `01_数据/raw/`.

## Important: bidirectional TTL on NF-UNSW-NB15-v3

On NF-UNSW-NB15-v3, `MIN_TTL`/`MAX_TTL` cover both directions of a flow. On the other two datasets they cover the client direction only. The projection operator handles this when the environment variable `NFV3_BIDIR_TTL=1` is set. **All UNSW results in the paper were produced with `NFV3_BIDIR_TTL=1`.** Leave the variable unset for CIC and ToN; it has no effect there.

```bash
export NFV3_BIDIR_TTL=1   # Linux/macOS, for UNSW runs
set NFV3_BIDIR_TTL=1      # Windows cmd
```

## Pipeline

Run every script from the repository root. Each script's header documents its arguments, inputs and outputs.

| Step | Script | Purpose | Paper |
|---|---|---|---|
| 1 | `01_check_constraints.py` | Verify the 13 protocol constraints on all flows | Sec. 3, Table S7 |
| 2 | `03_prepare_data.py` | Sample flows per dataset, drop identifiers | Sec. 4 |
| 3 | `12_formal_train.py <ds> --seed s [--variant RAW\|noTTL]` | Train RF / XGBoost / MLP (seeds 0–9) | Table 4 |
| 4 | `08_projection_check.py` | Unit tests of the projection operator | Sec. 3 |
| 5 | `11_adaptive_search.py <ds> --seed s --variant RAW` | Main attack, four operating points | RQ1, Table 5 |
| 6 | `29_realistic_search.py <ds> --seed s` | Conservative settings STRICT_R / LOOSE_R | Table 6 |
| 7 | `09_constrained_attack.py`, `30_iter_constrained_pgd.py` | Unconstrained, attack-then-repair, iterative constrained PGD | RQ2, Fig. 2 |
| 8 | `10_ablation.py actions <ds> --seed s` | Action ablation (TTL / window / flags) | Table 7 |
| 9 | `14_adv_training.py`, `32_defense_heldout.py` | Defenses D0–D3, held-out actions | RQ3, Table 9 |
| 10 | `25_retrain_pool.py` → `26_pool_attack.py` → `27_aggregate_pool.py` (driver `28_run_pool_all.py`) | Retraining pools, selection and averaging | RQ4, Table 10 |
| 11 | `31_rq4_controls.py` | RQ4 controls (initialization only; attack seeds) | RQ4 |
| 12 | `18_ack_sensitivity.py`, `19_aggregate_ack.py` | Sensitivity to server acknowledgments | Sec. 6 |
| 12b | `40_looseR_decomp.py <ds> --seed s` | Decomposition of LOOSE_R into its restrictions | Table S24 |
| 13 | `35_strong_verify.py` | Much larger query budgets for near-zero results | Table S17 |
| 14 | `37_end_to_end.py` | Packet-level realization with scapy + NFStream re-export | Tables S19–S20 |
| 15 | `38_perflow.py`, `39_bootstrap_ci.py` | Per-flow results; two-level bootstrap CIs | Tables S21–S22 |
| 16 | `13_aggregate.py`, `15_aggregate_at.py`, `33_aggregate_revision.py`, `36_supp_update.py`, `16_supplementary_tables.py` | Aggregation and supplementary tables | — |
| 17 | `17_figures.py`, `41_fig_tradeoff_attained.py` (Fig. 3), `paper_helpers/fig3.py`, `paper_helpers/fig5.py` | Figures | Figs. 2–3, S1 |

`04_代码/paper_helpers/` contains the scripts that compute the numbers quoted in the text from `03_结果/`. These include `rq4stats.py`, `rq4tab.py`, `uctrl.py`, `rq3stats.py` and `flips.py`; `flips.py` produces `verdict_flips.csv` and Table 3. The folder also has the shell drivers used for the corrected UNSW reruns (`runB.sh`–`runE.sh`).

Shared modules:

- `nfv3_constraints.py`: constraint checks and splits.
- `nfv3_projection.py`: attacker actions and the projection operator.

Scripts `20_`–`24_` belong to a separate companion study on tabular foundation models and are not used in this paper.

## Pre-specified analysis plan (RQ4)

`analysis_plan_RQ4.md` is an English translation of the plan for the retraining experiment, and `增量实验方案_重训多样性.md` is the Chinese original. The plan's three decision rules were written before the RQ4 experiments were run. The plan was not registered with a third party, so its timing can only be checked against the file history.

## Results

`03_结果/` contains the per-seed, per-flow and aggregated CSV files behind every table and figure. File prefixes:

| Prefix | Contents |
|---|---|
| `L_formal` | Main attack |
| `R_real` | Conservative settings |
| `P_methods`, `C_iterpgd` | Method comparison |
| `I_ablation` | Ablation |
| `V_def`, `N_at` | Defenses |
| `T_pool`, `U_ctrl` | RQ4 retraining pools and controls |
| `Q_ack` | Acknowledgment sensitivity |
| `Y_strong` | Strong attack |
| `X_realized_fpr` | Attained false-positive rates |
| `Z_e2e` | End-to-end check |
| `F_perflow` | Per-flow results |
| `G_ci` | Bootstrap confidence intervals |
| `S_decomp` | Decomposition of LOOSE_R |
| `verdict_flips.csv`, `verdict_flips_mindiff0.1.csv` | Verdict categories per configuration |

## Environment

CPU only; see `requirements.txt` for package versions.

## License

MIT (code). The datasets remain under their original licenses.
