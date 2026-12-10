"""S5: within-reader logistic retrieval with random and sentence-held-out splits."""
from __future__ import annotations

import numpy as np

from common import classification_metrics, load_context, majority_metrics, open_cache, partition_indices, seed_all, write_result
from s4_simple_baselines import logistic_fit, make_features, standardize


def run_one(ctx, cache, subject, split_kind, seed, features, labels, sentences):
    rng = np.random.default_rng(seed)
    if split_kind == "random_trial_80_20":
        order = rng.permutation(len(labels))
        cut = max(1, int(0.8 * len(order)))
        train_pos, test_pos = order[:cut], order[cut:]
    else:
        sentence_ids = np.unique(sentences)
        shuffled = rng.permutation(sentence_ids)
        n_test_sentences = max(1, int(round(0.2 * len(shuffled))))
        test_sentences = set(shuffled[:n_test_sentences].tolist())
        is_test = np.asarray([int(x) in test_sentences for x in sentences])
        train_pos, test_pos = np.flatnonzero(~is_test), np.flatnonzero(is_test)

    y_train_global = labels[train_pos]
    known = np.unique(y_train_global)
    is_known = np.isin(labels[test_pos], known)
    eval_pos = test_pos[is_known]
    train_x, eval_x = features[train_pos], features[eval_pos]
    train_global, eval_global = labels[train_pos], labels[eval_pos]
    local_train = np.searchsorted(known, train_global)
    local_eval = np.searchsorted(known, eval_global)
    x_train, x_eval, _ = standardize(train_x, eval_x)
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    metrics, history = logistic_fit(
        x_train, local_train.astype(np.int64), x_eval, local_eval.astype(np.int64),
        len(known), __import__("torch").device(device), seed=seed, epochs=8, batch_size=256,
    )
    majority = majority_metrics(local_train, local_eval, len(known))
    return {
        "subject": subject,
        "split": split_kind,
        "n_trials": int(len(labels)),
        "n_train": int(len(train_pos)),
        "n_eval_rows_before_unseen_word_filter": int(len(test_pos)),
        "n_eval_rows_scored": int(len(eval_pos)),
        "unseen_word_rows_excluded": int(len(test_pos) - len(eval_pos)),
        "unseen_sentence_count": int(len(set(sentences[test_pos].tolist()) - set(sentences[train_pos].tolist()))),
        "candidate_words_seen_in_training": int(len(known)),
        "metrics": metrics,
        "majority_baseline": majority,
        "training_curve": history,
    }


def main():
    seed_all(42)
    ctx = load_context()
    train_idx, train_y = partition_indices(ctx, "train")
    cache = open_cache(ctx)
    tables = ctx["tables"]
    chosen_subjects = list(ctx["split"]["train"][:4])
    reports = []
    for subject_i, subject in enumerate(chosen_subjects):
        row_mask = tables["subject"][train_idx] == subject
        indices = train_idx[row_mask]
        labels = train_y[row_mask]
        sentences = tables["sentence_id"][indices]
        summary, _ = make_features(cache, indices)
        for split_i, split_kind in enumerate(("random_trial_80_20", "sentence_disjoint_80_20")):
            seed = 42 + subject_i * 10 + split_i
            result = run_one(ctx, cache, subject, split_kind, seed, summary, labels, sentences)
            reports.append(result)
            print(f"{subject} {split_kind}: n={result['n_eval_rows_scored']} top1={result['metrics']['top1']:.4f} majority={result['majority_baseline']['top1']:.4f} top5={result['metrics']['top5']:.4f}", flush=True)
    write_result("S5_within_subject", {
        "check": "S5",
        "model": "multinomial logistic regression on per-channel mean, variance, and four normalized-DFT interval powers",
        "subjects": chosen_subjects,
        "all_subjects_are_in_global_training_partition": True,
        "scaler_fit_scope": "training rows of each within-subject split only",
        "unseen_sentence_rule": "20% of each participant's unique sentence IDs are held out; test words not present in within-subject training are excluded and counted",
        "runs": reports,
    })


if __name__ == "__main__":
    main()
