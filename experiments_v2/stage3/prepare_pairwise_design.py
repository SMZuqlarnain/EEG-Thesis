"""Pre-fit pair inventory and frozen Stage 3 analysis design."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports_v2" / "stage3"
sys.path.insert(0, str(ROOT))
from models.data import read_tables

SEED = 20261213
MIN_TRAIN = 150
MIN_TEST_PER_WORD = 50
FREQ_RATIO_MAX = 1.5
MAX_LENGTH_DIFFERENCE = 1
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]
N_PERMUTATIONS = 200
N_BOOTSTRAP = 10000
VERIFIED = {"YAC", "YSL", "YTL", "YDR"}


def main():
    tables = read_tables()
    manifest = json.loads((ROOT / "experiments_v2" / "phase3" / "folds" / "manifest.json").read_text(encoding="utf-8"))
    splits = []
    all_pairs = []
    all_subjects = set()
    for fold in manifest["folds"]:
        name = fold["split_name"]
        cfg = json.loads((ROOT / "experiments_v2" / "phase3" / "folds" / name / "config.json").read_text(encoding="utf-8"))
        part = cfg["subject_partitions"]
        all_subjects.update(part["test"])
        train_mask = np.isin(tables["subject"], part["train"]) & np.asarray([bool(w) for w in tables["word"]])
        val_mask = np.isin(tables["subject"], part["validation"]) & np.asarray([bool(w) for w in tables["word"]])
        test_mask = np.isin(tables["subject"], part["test"]) & np.asarray([bool(w) for w in tables["word"]])
        train_counts = Counter(tables["word"][train_mask].tolist())
        val_counts = Counter(tables["word"][val_mask].tolist())
        test_counts = Counter(tables["word"][test_mask].tolist())
        candidates = sorted(w for w, n in train_counts.items() if n >= MIN_TRAIN)
        freq_pairs = [(a, b) for a, b in combinations(candidates, 2)
                      if max(train_counts[a], train_counts[b]) / min(train_counts[a], train_counts[b]) < FREQ_RATIO_MAX]
        length_pairs = [(a, b) for a, b in freq_pairs if abs(len(a) - len(b)) <= MAX_LENGTH_DIFFERENCE]
        kept = []
        excluded_test = 0
        excluded_validation = 0
        for a, b in length_pairs:
            pair_test_a, pair_test_b = int(test_counts[a]), int(test_counts[b])
            if pair_test_a < MIN_TEST_PER_WORD or pair_test_b < MIN_TEST_PER_WORD:
                excluded_test += 1
                continue
            if val_counts[a] == 0 or val_counts[b] == 0:
                excluded_validation += 1
                continue
            by_test_subject = {
                sid: {
                    a: int(np.sum((tables["subject"] == sid) & (tables["word"] == a))),
                    b: int(np.sum((tables["subject"] == sid) & (tables["word"] == b))),
                }
                for sid in part["test"]
            }
            rec = {"fold": name, "words": [a, b], "train_counts": [int(train_counts[a]), int(train_counts[b])],
                   "validation_counts": [int(val_counts[a]), int(val_counts[b])],
                   "test_counts": [pair_test_a, pair_test_b], "test_counts_by_subject": by_test_subject,
                   "frequency_ratio": float(max(train_counts[a], train_counts[b]) / min(train_counts[a], train_counts[b])),
                   "word_length_difference": int(abs(len(a) - len(b))),
                   "content_pair": None}
            kept.append(rec)
            all_pairs.append(rec)
        splits.append({"fold": name, "partitions": part, "n_train_candidates_ge150": len(candidates),
                       "n_frequency_matched_pairs": len(freq_pairs), "n_word_length_matched_pairs": len(length_pairs),
                       "n_pairs_dropped_test_lt50": excluded_test, "n_pairs_dropped_no_validation_class": excluded_validation,
                       "n_pairs_retained": len(kept), "pairs": kept})

    # The prior null is deliberately conservative: it is the subject-level spread
    # from four small, one-pair Stage 2 pilot nulls, before averaging many pairs.
    old = json.loads((OUT.parent / "stage2" / "band_features_probe" / "metrics.json").read_text(encoding="utf-8"))
    pilot_null = []
    for s in sorted(VERIFIED):
        pilot_null.extend(old["subjects"][s]["features"]["all_eight"]["matched_frequency_pair"]["permutation_null"]["null_values"])
    sigma_pilot = float(np.std(pilot_null, ddof=1))
    mde_single = (1.959964 + 0.841621) * sigma_pilot / math.sqrt(len(all_subjects))
    mean_pairs_per_subject = len(all_pairs) / len(all_subjects)
    mde_pair_averaged_projection = mde_single / math.sqrt(mean_pairs_per_subject)
    cfg = {"seed": SEED, "permutations": N_PERMUTATIONS, "bootstrap_replicates": N_BOOTSTRAP,
           "fold_source": "experiments_v2/phase3/folds/manifest.json",
           "training_vocabulary_rule": f"fold-training participants only; count >= {MIN_TRAIN}; use repository read_tables normalized word labels",
           "pair_rule": f"all distinct fold-training vocabulary pairs with frequency ratio < {FREQ_RATIO_MAX} and character-length difference <= {MAX_LENGTH_DIFFERENCE}",
           "minimum_test_trials_per_word_per_fold": MIN_TEST_PER_WORD,
           "models": ["linear ridge regression on {-1,+1} labels with zero threshold (balanced-accuracy selection/scoring); no sample weighting"], "alphas": ALPHAS,
           "feature_sets": ["summary_plus_10_windows_nonpadded", "same_plus_L", "L_only"],
           "primary_permutation_feature_set": "summary_plus_10_windows_nonpadded",
           "permutation_scope": "for every pair/fold, shuffle binary labels separately within each training participant and each validation participant; preserve each participant's word counts; rerun alpha selection and fitting on the shuffled train/validation labels; score the untouched test labels only once per permutation",
           "z_scoring": "per participant feature z-score using that participant's unlabeled candidate-word EEG feature distribution; for held-out participants this is transductive and not training-only; this was required by the six-fold subject-disjoint split and is a stated deviation from a strict own-training-EEG scaler",
           "padding_lengths": "exact first-segment lengths for four source-verified subjects; for the other 14 only cache-observed last-nonzero length capped at 250 is available (censored proxy, not true L); report all-18 and four-verified analyses separately",
           "pairwise_counts_by_fold": [{k: v for k, v in x.items() if k != "pairs"} for x in splits],
           "n_pair_fold_evaluations": len(all_pairs), "n_heldout_subjects": len(all_subjects),
           "pilot_null_subject_level_sd": sigma_pilot,
           "power_calculation": {"formula": "MDE=(z0.975+z0.80)*SD_null/sqrt(n_subjects)",
               "pilot_conservative_single_pair_MDE_BA_points": 100*mde_single,
               "pair_count_per_subject_mean": mean_pairs_per_subject,
               "projected_MDE_if_pair_scores_independent_BA_points": 100*mde_pair_averaged_projection,
               "caveat": "Both are planning approximations; replace with the actual 200-draw aggregate permutation SD after the primary analysis. The independent-pair projection is optimistic because word pairs overlap."},
           "interpretation_rule": "If primary result is within the permutation null and realized MDE is small, report no recoverable word-identity information detected by this design. If above null, report the effect and test whether L-only explains it; an E1 check is allowed only then and would use validation-only selection.",
           "folds": splits}
    (OUT / "pairwise_design.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    lines = ["# Stage 3 Part B — Pairwise design (frozen before model fitting)", "",
        "This file was generated by `prepare_pairwise_design.py` before fitting any pair classifier. No test metric was inspected during pair selection.", "",
        "## Split, vocabulary, and candidates", "",
        "Use the existing six Phase 3 folds from `experiments_v2/phase3/folds/manifest.json`: 13 training participants, 2 validation participants, 3 held-out test participants per fold; each of the 18 participants is tested once. Normalize labels with the existing `read_tables()` vocabulary normalization, and compute counts from training participants only. For each fold, retain training words with count ≥150 and form all distinct pairs with count ratio <1.5 and character-length difference ≤1. Require ≥50 held-out test rows for each word across the three test participants and at least one validation example of each word. Pairs failing test support are omitted from that fold; no training/validation/test participant is changed.", "",
        "| Fold | Train vocabulary ≥150 | Freq-ratio pairs | Also length matched | Dropped: test <50/word | Dropped: missing validation class | Retained pair-folds |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for x in splits:
        lines.append(f"| {x['fold']} | {x['n_train_candidates_ge150']} | {x['n_frequency_matched_pairs']} | {x['n_word_length_matched_pairs']} | {x['n_pairs_dropped_test_lt50']} | {x['n_pairs_dropped_no_validation_class']} | {x['n_pairs_retained']} |")
    lines += ["", f"Total: **{len(all_pairs)} retained pair-folds** ({len(all_subjects)} unique held-out participants). Each retained word has at least 50 total test trials in its fold; subject-specific counts are stored in `pairwise_design.json`. This is a set of fold-specific comparisons, so a word can appear in more than one pair; participants, not pairs, are the independent unit.", "",
        "## Features, model, and selection", "",
        "Use linear ridge regression on binary {-1,+1} labels, threshold the decision at zero, and select alpha from [0.01, 0.1, 1, 10, 100] by validation balanced accuracy only. Do not use class weights: every candidate pair has training frequency ratio <1.5, and the primary metric is balanced accuracy. Fit only on training participants after selection; score held-out participants once. Feature set (i) is per-channel mean, variance, four normalized-DFT interval powers, and ten equal-window per-channel means, all computed using the non-padded samples. (ii) adds segment length as a covariate. (iii) uses length alone. The DFT intervals are normalized mathematical intervals, not physiological bands. Z-score features participant-wise without labels. For test participants, this entails unsupervised/transductive feature scaling from that participant's available EEG; it does not expose labels, and must be disclosed as a limitation.", "",
        "Exact source segment lengths are available only for YAC, YSL, YTL, and YDR. For the other 14, including YMS, the cache only provides a last-nonzero sample length capped at 250; it is censored and cannot be called true L. Therefore report the base non-padded feature set on all 18 (conditional on uniform cache construction), the L-added/L-only variants with the censored proxy on all 18, and a separate four-verified-subject comparison using source L. No physical millisecond covariate is used.", "",
        "The ridge solution is evaluated with a spectral implementation that factors each pair/fold's train Gram matrix once; for each permutation it uses the permuted train/validation labels to solve every alpha and select by validation BA. This is algebraically the same centered ridge least-squares objective, and avoids refitting an iterative optimizer thousands of times.", "",
        "## Primary statistic, permutation, and power", "",
        "Primary feature set: (i). Compute BA per pair and held-out participant, average pairs within each participant, then average the 18 participant means. Report the four verified participants separately. Use 200 fixed-seed full-pipeline permutations: independently shuffle the two labels within each training participant and within each validation participant, preserving that participant's class counts; repeat validation-only alpha selection and ridge fitting; leave test labels untouched for scoring. This keeps test labels from influencing model selection while testing the complete fitting/selection pipeline. Report the permutation mean, 2.5th–97.5th percentiles, real-result percentile/p-value, and participant bootstrap 95% interval. L-added and L-only are diagnostic baselines without permutations.", "",
        f"Planning power uses the saved Stage 2 matched-pair subject-level permutation nulls from four participants (one pair each): pooled SD = **{sigma_pilot:.3f} BA**. With n=18 and two-sided α=.05, 80% power gives conservative one-pair MDE = **{100*mde_single:.1f} BA points** by `(1.96+0.84)×SD/√18`. Averaging {mean_pairs_per_subject:.1f} pair scores per participant would project to **{100*mde_pair_averaged_projection:.1f} points** if pair errors were independent; pair overlap makes this optimistic. Recalculate the primary MDE using the actual Stage 3 permutation spread.", "",
        "## Secondary analyses and controls", "",
        "Exploratory per-pair, both-content-word, high- versus lower-training-frequency, and per-subject results; Holm correct within this secondary family. Noise controls: channel-marginal Gaussian noise, per-epoch temporal shuffle, and per-epoch channel shuffle, evaluated through the same feature/model/validation-selection pipeline and compared to BA=.5. Do not run E1 unless the primary pairwise result is above its permutation null and L-only does not explain it.", "",
        "## Interpretation rule", "",
        "If primary performance is within the permutation null and the realized MDE is small, report: **no recoverable word-identity information detected by this design**. If above the null, report the effect and compare it with L-only; only then may one small E1 validation-selected check be considered. All-18 results remain conditional on uniform cache construction for the 14 unverified subjects.", ""]
    (OUT / "pairwise_design.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"n_pair_fold_evaluations": len(all_pairs), "n_test_subjects": len(all_subjects),
                      "pilot_null_sd": sigma_pilot, "planning_mde_pp": 100*mde_single}, indent=2))


if __name__ == "__main__":
    main()
