# Analysis plan for RQ4: robustness verdicts under retraining diversity

This is an English translation of the plan `增量实验方案_重训多样性.md` (draft v1, 2026-12-19). The plan was written before scripts 25–28 were run. The Chinese file is the original; this translation adds nothing to it. The original refers to an earlier version of the manuscript and to an internal reviewer's comments.

## 0. A premise to correct first

The earlier manuscript claimed that changing only the training seed flips the verdict. It cited three retrainings of one XGBoost configuration giving 0.09 / 0.27 / 0.84. In the code, however, `--seed` controls five things at once:

1. the data split;
2. the training subsample;
3. the model initialization;
4. the sampling of the 200 attacked flows;
5. the randomness of the attack search.

In addition, the attacked flows are those that the model still detects at its strictest threshold. So each seed's model faces a different set of attack flows. The differences could therefore come from the split and the sample rather than from retraining itself, and the claim "training seed alone" is not supported. The five sources must be separated; the design below does this.

## 1. Research questions

RQ4: on the same data, a model is retrained K times, changing only the model initialization. The resulting models have the same detection performance but may differ in robustness. We ask:

- (a) How large are the robustness differences?
- (b) If a model is selected by robustness measured on validation flows, is it still more robust on independent test flows?
- (c) Is the average of the K retrained models more robust against an adaptive attacker, and is its verdict more stable?
- (d) How does the range of verdicts narrow as K grows, and how many models are needed?

## 2. Design (all sources of variation separated)

| Factor | Values | Notes |
|---|---|---|
| Split seed | 0, 1, 2 | each split stands for an independent deployment |
| Model seed (retraining) | 0…9 (K = 10) | split and training sample fixed |
| Attack-flow pool | fixed per split | test attack flows divided into a selection half and an evaluation half, 200 flows each; all models attack the same flows (paired) |
| Attack randomness | fixed attack seed; sensitivity check with 3 attack seeds | separates the noise of the attack search |
| Dataset × model | 3 × {RF, XGB, MLP}, plus UNSW noTTL | as in the main experiments |
| Operating point | FPR 0.1%, 1%, 5%, and 0.5 | thresholds calibrated on validation benign flows |
| Attacker | STRICT / LOOSE, score-based, same query budget | the averaged model is attacked directly (adaptive) |

Rates are computed on the fixed attack-flow pool, so all models share the same denominator.

## 3. Deployment options compared

1. A single model picked at random: report the distribution of the K evasion rates.
2. Selection by validation robustness: the model with the lowest evasion on the selection half is evaluated on the evaluation half. It is compared with the oracle (best on the evaluation half) and with a random pick, using the selection regret.
3. Score averaging over K models: thresholds recalibrated, and the averaged model attacked with the same budget.
4. Reference: the best defense from the main experiments (D2, random realizable augmentation), trained once per split.

## 4. Decision rules fixed before running

- **Selection is effective** if the selected model's evaluation-half evasion is at least 0.05 below the expected evasion of a random pick, in at least two thirds of the dataset × model combinations. Otherwise it is reported as not transferable.
- **The averaged model is more robust** if, at 1% FPR and cost cap ≤1×, its evasion is below the median single model and its detection rate drops by at most 0.01.
- **The verdict is reversed by retraining** only if, with the split and attack-flow pool fixed, the evasion rates of the K models span a range of at least 0.3. Otherwise the earlier claim is rewritten.

## 5–7. Compute estimate, scripts and related work

The original gives a compute estimate (about 360 trainings, several hours of attacks). It names the scripts to be written (`25_retrain_pool.py`, `26_pool_attack.py`, `27_aggregate_pool.py`) and lists related work to add (D'Amour et al.; Bouthillier et al.; an IDS seed study; elShehaby & Matrawy; Han et al.; Hsu et al.).
