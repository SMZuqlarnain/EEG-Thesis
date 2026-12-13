"""Post-fit aggregation only; no models are refit and no test predictions are recomputed."""
import json, itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
M=json.loads((ROOT/"reports_v2/stage4/band_pairwise_metrics.json").read_text(encoding="utf-8"))
D=json.loads((ROOT/"reports_v2/stage3/pairwise_design.json").read_text(encoding="utf-8"))
S=json.loads((ROOT/"reports_v2/stopwords_english.txt").read_text(encoding="utf-8")) if (ROOT/"reports_v2/stopwords_english.txt").suffix==".json" else set((ROOT/"reports_v2/stopwords_english.txt").read_text(encoding="utf-8").lower().split())
SEED=20261213

def boot_ci(x,seed=SEED,n=20000):
    x=np.asarray(x,float); rng=np.random.default_rng(seed)
    a=x[rng.integers(0,len(x),(n,len(x)))].mean(axis=1)
    return [float(np.quantile(a,.025)),float(np.quantile(a,.975))]

def signflip0(x):
    x=np.asarray(x,float); n=len(x)
    if n<=18:
        signs=np.asarray([[1 if (m>>j)&1 else -1 for j in range(n)] for m in range(1<<n)],float)
        null=np.mean(signs*x[None,:],axis=1)
        return float(np.mean(np.abs(null)>=abs(np.mean(x))-1e-15))
    rng=np.random.default_rng(SEED); null=np.mean(rng.choice([-1,1],(20000,n))*x,axis=1)
    return float((1+np.sum(np.abs(null)>=abs(np.mean(x))))/20001)

def holm(p):
    order=sorted(range(len(p)),key=lambda i:p[i]); out=[0.]*len(p); running=0.
    for rank,i in enumerate(order): running=max(running,(len(p)-rank)*p[i]); out[i]=min(1.,running)
    return out

def paired_diff(a,b,name):
    sa=a["subject_balanced_accuracy"]; sb=b["subject_balanced_accuracy"]
    ids=sorted(set(sa)&set(sb)); diff=np.asarray([sa[s]-sb[s] for s in ids])
    return {"comparison":name,"n_subjects":len(ids),"mean_difference_ba_points":float(diff.mean()*100),
            "bootstrap_95ci_ba_points":[float(v*100) for v in boot_ci(diff,SEED+len(name))],
            "two_sided_signflip_p":signflip0(diff)}

summary=M["summary"]
paired=[
    paired_diff(summary["all_eight_bands"],summary["L_only"],"all_eight_bands_minus_L_only"),
    paired_diff(summary["cache_nonpadded_summary_plus_10_windows"],summary["L_only"],"cache_EEG_minus_L_only"),
    paired_diff(summary["cache_nonpadded_summary_plus_10_windows_plus_L"],summary["L_only"],"cache_EEG_plus_L_minus_L_only")]

design={(f["fold"],tuple(p["words"])):p for f in D["folds"] for p in f["pairs"]}
stop=set(S)
pair_records=[]
for r in M["pair_results"]:
    words=tuple(r["words"]); rec=design[(r["fold"],words)]
    scores=r["features"].get("all_eight_bands",{}).get("subject_test_ba",{})
    obs=float(np.mean(list(scores.values()))) if scores else None
    null=np.asarray(r.get("all_eight_bands_permutation_draws",[]),float)
    p=float((1+np.sum(null>=obs))/(len(null)+1)) if obs is not None and len(null) else 1.0
    freq=float(np.sqrt(rec["train_counts"][0]*rec["train_counts"][1]))
    pair_records.append({"fold":r["fold"],"words":list(words),"observed_mean_ba":obs,"null_mean":float(null.mean()) if len(null) else None,
       "p_upper_plus1":p,"geomean_train_frequency":freq,"both_content_words":words[0] not in stop and words[1] not in stop,
       "subject_ba":scores,"L_only_subject_ba":r["features"].get("L_only",{}).get("subject_test_ba",{}),
       "all_eight_plus_L_subject_ba":r["features"].get("all_eight_plus_L",{}).get("subject_test_ba",{}),"null_draws":null.tolist()})
p_adj=holm([x["p_upper_plus1"] for x in pair_records])
for x,pa in zip(pair_records,p_adj): x["holm_p_243_pair_family"]=pa

group_results={}
for name,keep in {
    "both_content_words":lambda x:x["both_content_words"],
    "higher_frequency_pairs":lambda x:x["geomean_train_frequency"]>=float(np.median([q["geomean_train_frequency"] for q in pair_records])),
    "lower_frequency_pairs":lambda x:x["geomean_train_frequency"]<float(np.median([q["geomean_train_frequency"] for q in pair_records]))}.items():
    selected=[x for x in pair_records if keep(x)]
    subs=sorted({s for x in selected for s in x["subject_ba"]})
    real_by={s:float(np.mean([x["subject_ba"][s] for x in selected if s in x["subject_ba"]])) for s in subs}
    vals=np.asarray(list(real_by.values()),float)
    nulls=np.asarray([np.mean([x["null_draws"][j] for x in selected if len(x["null_draws"])>j]) for j in range(200)],float)
    obs=float(vals.mean()) if len(vals) else None
    pv=float((1+np.sum(nulls>=obs))/(len(nulls)+1)) if len(nulls) and obs is not None else None
    group_results[name]={"n_pair_folds":len(selected),"n_subjects":len(subs),"subject_balanced_accuracy":real_by,
        "mean_ba":obs,"subject_bootstrap_95ci":boot_ci(vals,SEED+len(name)) if len(vals) else None,
        "null_mean":float(nulls.mean()) if len(nulls) else None,"null_95_range":[float(np.quantile(nulls,.025)),float(np.quantile(nulls,.975))] if len(nulls) else None,
        "real_percentile":float(100*np.mean(nulls<=obs)) if len(nulls) and obs is not None else None,"p_upper_plus1":pv}
    group_features={}
    for fname,key in [("all_eight_bands","subject_ba"),("L_only","L_only_subject_ba"),("all_eight_plus_L","all_eight_plus_L_subject_ba")]:
        ids=sorted({s for q in selected for s in q[key]})
        bys={s:float(np.mean([q[key][s] for q in selected if s in q[key]])) for s in ids}
        arr=np.asarray(list(bys.values()),float)
        group_features[fname]={"n_subjects":len(ids),"subject_balanced_accuracy":bys,"mean_ba":float(arr.mean()) if len(arr) else None,
            "subject_bootstrap_95ci":boot_ci(arr,SEED+len(name)+len(fname)) if len(arr) else None}
    overlap=sorted(set(group_features["all_eight_bands"]["subject_balanced_accuracy"]) & set(group_features["L_only"]["subject_balanced_accuracy"]))
    dif=np.asarray([group_features["all_eight_bands"]["subject_balanced_accuracy"][s]-group_features["L_only"]["subject_balanced_accuracy"][s] for s in overlap])
    group_results[name]["feature_baselines"]=group_features
    group_results[name]["paired_all_eight_minus_L_only"]={"n_subjects":len(overlap),"mean_difference_ba_points":float(dif.mean()*100) if len(dif) else None,
        "bootstrap_95ci_ba_points":[float(v*100) for v in boot_ci(dif,SEED+55+len(name))] if len(dif) else None,
        "two_sided_signflip_p":signflip0(dif) if len(dif) else None}
group_p=[group_results[n]["p_upper_plus1"] or 1.0 for n in group_results]
for n,p in zip(group_results,holm(group_p)):group_results[n]["holm_p_secondary_group_family"]=p

result={"source":"band_pairwise_metrics.json; post-fit aggregation only", "pair_family_holm":True,
 "primary_band_minus_L_paired":paired[0],"cache_sensitivity_minus_L_paired":paired[1],"cache_EEG_plus_L_minus_L_paired":paired[2],
 "secondary_groups":group_results,"per_pair_n":len(pair_records),"n_pair_holm_survive_0_05":int(sum(x["holm_p_243_pair_family"]<.05 for x in pair_records)),
 "per_pair_results":pair_records}
out=ROOT/"reports_v2/stage4/derived_pairwise_summaries.json"
out.write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k!="per_pair_results"},indent=2))
