"""Freeze Stage 4 band-pairwise analysis using the saved Stage 3 pair inventory."""
import json, sys
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.data import read_tables
src=ROOT/"reports_v2/stage3/pairwise_design.json"
d=json.loads(src.read_text(encoding="utf-8"))
assert d["n_pair_fold_evaluations"]==243
tables=read_tables(); recomputed=[]; checks=[]
for f in d["folds"]:
    part=f["partitions"]
    tr=np.isin(tables["subject"],part["train"]) & np.asarray([bool(w) for w in tables["word"]])
    va=np.isin(tables["subject"],part["validation"]); te=np.isin(tables["subject"],part["test"])
    tc=Counter(tables["word"][tr].tolist()); vc=Counter(tables["word"][va].tolist()); ec=Counter(tables["word"][te].tolist())
    words=sorted(w for w,n in tc.items() if n>=150)
    candidates=[(a,b) for a,b in combinations(words,2) if max(tc[a],tc[b])/min(tc[a],tc[b])<1.5 and abs(len(a)-len(b))<=1]
    kept=[(a,b) for a,b in candidates if ec[a]>=50 and ec[b]>=50 and vc[a]>0 and vc[b]>0]
    saved=[tuple(p["words"]) for p in f["pairs"]]
    checks.append({"fold":f["fold"],"saved":len(saved),"recomputed":len(kept),"identical_ordered_pairs":saved==kept})
    recomputed.extend((f["fold"],a,b) for a,b in kept)
if not all(x["identical_ordered_pairs"] and x["saved"]==x["recomputed"] for x in checks):
    raise RuntimeError("recomputed Stage 3 pair inventory differs; see Stage 4 pair identity verification")
feature_sets={"primary_all_eight":["FFD_t1","FFD_t2","FFD_a1","FFD_a2","FFD_b1","FFD_b2","FFD_g1","FFD_g2"],
"individual_bands":[[f"FFD_{x}"] for x in ["t1","t2","a1","a2","b1","b2","g1","g2"]],
"groups":{"theta":["FFD_t1","FFD_t2"],"alpha":["FFD_a1","FFD_a2"],"beta":["FFD_b1","FFD_b2"],"gamma":["FFD_g1","FFD_g2"]},
"cache_nonpadded_summary_plus_10_windows":[],"L_only":[],"all_eight_plus_L":[]}
cfg={"frozen_before_fit":True,"seed":20261213,"source_design":"reports_v2/stage3/pairwise_design.json",
"pair_rule_reused_exactly":True,"expected_pair_fold_count":243,"fold_source":d["fold_source"],"folds":d["folds"],
"feature_sets":feature_sets,"primary":"primary_all_eight","fixation_measure":"FFD; first rawEEG segment matched to cache; official direct FFD band vectors are first-fixation word features",
"missingness":"drop words with absent/empty/non-finite required feature vectors; report per-subject and pair-fold support lost",
"model":"ridge regression on binary +/-1 labels, zero threshold, validation BA selects alpha",
"alphas":[0.01,0.1,1.0,10.0,100.0],"permutations":200,"pilot":{"subjects":["YAC","YSL","YTL"],"permutations":10},
"scaling_primary":"feature-wise mean and standard deviation fit on training participants only; apply unchanged to validation and test",
"scaling_sensitivity":"unlabeled participant-wise scaling over that participant's epochs; transductive sensitivity only",
"controls":["iid Gaussian feature inputs with train-only feature scaling to unit location/variance","band identity shuffled across the eight band blocks within each electrode","channel order shuffled within each band","cache-derived time-shuffled and channel-shuffled temporal feature inputs"],
"time_shuffle":"not defined for static word-level band vectors; report not applicable",
"permutation":"shuffle binary labels separately within each training participant and each validation participant; rerun validation-based alpha selection and fitting using only shuffled train/validation labels; keep test labels untouched and score them once",
"aggregation":"mean pair BA within each participant, then participant mean; bootstrap participants",
"primary_comparison":"all-eight observed vs full-pipeline train-label permutation null and L-only baseline",
"secondary_families":{"feature_set_ablation":"participant-level two-sided sign-flip tests vs BA=.5; Holm across 15 requested nonprimary feature sets (8 individual bands, 4 groups, cache features, L-only, all-eight+L); cache+L is scaling sensitivity","controls":"participant-level sign-flip vs chance and Holm across the six input-control variants"},
"power":"realized MDE=(1.959964+0.841621)*SD(permutation participant-aggregate); the permutation statistic is already averaged over 18 independent test participants, so do not divide by sqrt(18) again; disclose pair overlap and limited null draws",
"interpretation_rule":"Evidence requires primary all-eight to exceed its permutation null and L-only. Within null or <= L-only means no detectable band-specific word information. Do not run E1 unless both conditions favor bands.",
"execution":"run a 3-subject/10-permutation schema pilot first; fix any bug before opening full analysis; full run once"}
out=ROOT/"reports_v2/stage4"; out.mkdir(parents=True,exist_ok=True)
(out/"pair_identity_verification.json").write_text(json.dumps({"identical":True,"n_pairs":len(recomputed),"folds":checks},indent=2),encoding="utf-8")
(out/"band_pairwise_design.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
lines=["# Stage 4 band-feature pairwise design (frozen before fitting)","",
"This design inherits all six Stage 3 leave-subject-group-out folds and the exact 243 saved matched-frequency, length-matched pair-folds. The exact vocabulary and trial-support rules are defined by `reports_v2/stage3/pairwise_design.json`; this file was frozen before any Stage 4 band-feature fitting.","",
"## Pair and model protocol","","Use only the official FFD direct band fields because the source/cache cross-match shows the cache selects the first rawEEG fixation segment and FFD fields describe the first fixation. Use eight 105-electrode fields: FFD_t1/t2/a1/a2/b1/b2/g1/g2. Drop and count rows with empty or non-finite required vectors. No frequency ranges are assumed here; see the cited Stage 4 timing/source documentation only if boundaries are documented there.","",
"Reuse the saved six folds, training-only vocabulary, pair eligibility and validation-only alpha selection (ridge on ±1 labels, zero threshold; alpha grid [0.01,0.1,1,10,100]). A feature set/fold drops a pair if missing vectors leave fewer than 50 test examples per word or either validation class is absent. Report actual support and confirm pair identity against the 243-record Stage 3 inventory.","",
"Primary scaling uses feature means/SDs fitted on training-participant rows only, then applies those statistics to validation and test. A participant-wise unlabeled scaling run is a labeled transductive sensitivity. Aggregate BA over pair-folds within participant; participants are the bootstrap unit. At least 200 full-pipeline permutations shuffle labels separately within each training and validation participant, redo validation-selected alpha/fitting, and leave test labels untouched.","",
"## Feature sets and controls","","Primary: all eight bands. Secondary: each band individually; four two-band groups (theta, alpha, beta, gamma); cache-derived non-padded summary plus ten windows; L-only; all-eight plus L. Use subject-level two-sided sign-flip tests versus BA=.5 and Holm correction across these 15 secondary feature sets; cache+L is the separate Stage 3 sensitivity. Gaussian control inputs are iid normal and pass through the same train-only feature scaling (unit location/variance); band-shuffling permutes band identity across band blocks within electrode, and channel-shuffling permutes electrode order. Time shuffling is not defined for static word-level band vectors; it is applied to cache epochs as a temporal control. Holm-correct the six control variants as their own exploratory family.","",
"## Power and interpretation","","The pilot uses three held-out subjects and ten permutations solely to expose schema/aggregation defects. After it passes, the full analysis runs once with 200 permutations. Realized MDE is `(1.959964 + 0.841621) × SD(null participant-aggregate BA)`, reported in percentage points. The null statistic is already averaged over the 18 independent held-out participants; do not divide by √18 a second time. Pair overlap and 200-draw tail resolution remain limitations. Evidence requires all-eight above the full-pipeline permutation null and above L-only. Within-null or at/below L-only means no detectable band-specific word information. E1 is permitted only if both comparisons favor all-eight.","",
"The Stage 3 primary pair inventory contains 243 pair-folds; the run must programmatically assert exact pair identities before fitting. No test scores may inform any selection."]
(out/"band_pairwise_design.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print(json.dumps({"pair_fold_count":len([p for f in d["folds"] for p in f["pairs"]]),"frozen":True}))
