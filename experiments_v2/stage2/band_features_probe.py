"""Exploratory sentence-disjoint feasibility probe for official ZuCo bands."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, r2_score

from stage2_lib import ROOT, SOURCE_DIR, SENTENCE_SEED, load_cache_subject, load_source, sentence_partitions

SEED = 20261213
ALPHAS = [0.1, 1, 10, 100, 1000, 10000, 100000, 1000000]
BANDS = ["t1", "t2", "a1", "a2", "b1", "b2", "g1", "g2"]
N_PERM = 200


def norm(x):
    return str(x).strip().lower().strip(".,;:!?\"'()[]{}")


def prep(train, val, test):
    med = np.nanmedian(train, axis=0)
    med[~np.isfinite(med)] = 0.0
    arrays=[]
    for a in (train,val,test):
        a=np.asarray(a,dtype=float).copy()
        bad=~np.isfinite(a); a[bad]=np.take(med,np.where(bad)[1])
        arrays.append(a)
    mu=arrays[0].mean(axis=0); sd=arrays[0].std(axis=0); sd[sd<1e-8]=1.0
    return [(a-mu)/sd for a in arrays]


def model_score(x, y, part, task):
    tr,va,te=[np.asarray(part[p],dtype=int) for p in ("train","validation","test")]
    xtr,xva,xte=prep(x[tr],x[va],x[te]); ytr,yva,yte=y[tr],y[va],y[te]
    best_alpha=None; best_val=-np.inf
    for alpha in ALPHAS:
        if task=="length":
            model=Ridge(alpha=alpha).fit(xtr,ytr)
            pred=model.predict(xva); score=r2_score(yva,pred)
        else:
            model=RidgeClassifier(alpha=alpha,class_weight="balanced").fit(xtr,ytr)
            pred=model.predict(xva); score=balanced_accuracy_score(yva,pred)
        if score>best_val:
            best_val=score; best_alpha=alpha
    if task=="length":
        model=Ridge(alpha=best_alpha).fit(xtr,ytr); pred=model.predict(xte)
        baseline=np.repeat(np.mean(ytr),len(yte))
        return {"alpha":best_alpha,"validation_r2":best_val,"test_r2":float(r2_score(yte,pred)),
                "train_mean_baseline_r2":float(r2_score(yte,baseline)),"n_test":len(yte)}
    model=RidgeClassifier(alpha=best_alpha,class_weight="balanced").fit(xtr,ytr)
    pred=model.predict(xte)
    return {"alpha":best_alpha,"validation_balanced_accuracy":best_val,
            "test_balanced_accuracy":float(balanced_accuracy_score(yte,pred)),"chance":0.5,"n_test":len(yte)}


def paired_permutation(x,y,groups,part,rng):
    tr,va,te=[np.asarray(part[p],dtype=int) for p in ("train","validation","test")]
    yp=y.copy()
    for ix in (tr,va,te):
        # Shuffle within each already-disjoint partition, preserving its total
        # class balance while breaking word-label associations with sentence
        # identity (sentence-stratified shuffles can be degenerate for pairs
        # that occur only once per sentence).
        yp[ix]=rng.permutation(yp[ix])
    return model_score(x,yp,part,"pair")


def main():
    stop=set((ROOT/"reports_v2/stopwords_english.txt").read_text(encoding="utf-8").lower().split())
    subjects={}; band_schema={}; perm_rng=np.random.default_rng(SEED)
    for subject in ("YAC","YSL","YTL","YDR"):
        _,source,inv=load_source(SOURCE_DIR/f"results{subject}_NR.mat",read_raw=False,read_bands=True)
        cache=load_cache_subject(subject,read_eeg=False)
        cache_keys={(r["sentence_id"],r["word_id"]):r for r in cache}
        sentence_len=Counter(k[0] for k in source)
        rows=[]
        for key,rec in source.items():
            if key not in cache_keys:
                continue
            feats={}
            for band in BANDS:
                name=f"FFD_{band}"
                a=rec["band_features"].get(name)
                if a is not None and len(a)==105:
                    feats[band]=np.asarray(a,dtype=float)
            w=norm(rec["word"])
            rows.append({"key":key,"word":w,"length":float(len(rec["word"])),
                "first":int(key[1]==0),"content":int(w not in stop),
                "relative_position":float(key[1]/max(1,sentence_len[key[0]]-1)),
                "features":feats})
        band_schema[subject]={"n_fields":len(inv["band_feature_fields"]),
            "fields":inv["band_feature_fields"],"first_nonmissing":inv["band_field_first_nonmissing_shape_dtype"]}
        sids=[r["key"][0] for r in rows]; parts_sent=sentence_partitions(sids)
        part={k:np.asarray([i for i,r in enumerate(rows) if r["key"][0] in set(v)],dtype=int)
              for k,v in parts_sent.items()}
        names=BANDS+["all_eight"]
        outcomes={}
        for feature_name in names:
            use_bands=BANDS if feature_name=="all_eight" else [feature_name]
            keep=[i for i,r in enumerate(rows) if all(b in r["features"] for b in use_bands)]
            x=np.stack([np.concatenate([rows[i]["features"][b] for b in use_bands]) for i in keep])
            row_keep=[rows[i] for i in keep]; sset={r["key"][0] for r in row_keep}
            part_feat={k:np.asarray([j for j,r in enumerate(row_keep) if r["key"][0] in set(sentids)],dtype=int)
                       for k,sentids in parts_sent.items()}
            if not all(len(part_feat[k]) for k in ("train","validation","test")):
                outcomes[feature_name]={"status":"insufficient rows in one split","n":len(keep)};continue
            ylen=np.asarray([r["length"] for r in row_keep],float)
            yfirst=np.asarray([r["first"] for r in row_keep],int)
            ycontent=np.asarray([r["content"] for r in row_keep],int)
            pair_counts=Counter(r["word"] for j,r in enumerate(row_keep) if j in set(part_feat["train"]))
            candidates=[]
            words=sorted(pair_counts)
            for ii,a in enumerate(words):
                for b in words[ii+1:]:
                    ca,cb=pair_counts[a],pair_counts[b]
                    ratio=max(ca,cb)/min(ca,cb)
                    if min(ca,cb)>=5 and ratio<=1.25:
                        candidates.append((abs(np.log(ca/cb)),-(ca+cb),a,b))
            if candidates:
                _,_,wa,wb=sorted(candidates)[0]
                pair_idx=[i for i,r in enumerate(row_keep) if r["word"] in (wa,wb)]
                # Rebuild split indices after restricting to the chosen fixed pair.
                prow=[row_keep[i] for i in pair_idx]
                ppart={k:np.asarray([j for j,r in enumerate(prow) if r["key"][0] in set(sentids)],dtype=int)
                       for k,sentids in parts_sent.items()}
                py=np.asarray([int(r["word"]==wb) for r in prow],int)
                px=x[pair_idx]
                outcomes[feature_name]={
                    "n_rows":len(keep),
                    "word_length":model_score(x,ylen,part_feat,"length"),
                    "first_word":model_score(x,yfirst,part_feat,"class"),
                    "content_vs_function":model_score(x,ycontent,part_feat,"class"),
                    "matched_frequency_pair":{"words":[wa,wb],"train_counts":[pair_counts[wa],pair_counts[wb]],
                        "frequency_ratio":max(pair_counts[wa],pair_counts[wb])/min(pair_counts[wa],pair_counts[wb]),
                        "per_split_n":{"train":len(ppart["train"]),"validation":len(ppart["validation"]),"test":len(ppart["test"])},
                        "result":model_score(px,py,ppart,"pair")}}
            else:
                outcomes[feature_name]={"n_rows":len(keep),"status":"no training-only matched-frequency pair met >=5 examples/class and <=1.25 frequency ratio",
                    "word_length":model_score(x,ylen,part_feat,"length"),
                    "first_word":model_score(x,yfirst,part_feat,"class"),
                    "content_vs_function":model_score(x,ycontent,part_feat,"class")}
        # Full pipeline label permutation for the training-selected pair on all-eight features.
        all_res=outcomes.get("all_eight",{}).get("matched_frequency_pair")
        if all_res:
            chosen=all_res["words"]
            rows8=[r for r in rows if all(b in r["features"] for b in BANDS)]
            x8=np.stack([np.concatenate([r["features"][b] for b in BANDS]) for r in rows8])
            keep_idx=[i for i,r in enumerate(rows) if all(b in r["features"] for b in BANDS)]
            part8={k:np.asarray([j for j,i in enumerate(keep_idx) if rows[i]["key"][0] in set(sentids)],dtype=int)
                   for k,sentids in parts_sent.items()}
            prow=[r for r in rows8 if r["word"] in chosen]
            pidx=[i for i,r in enumerate(rows8) if r["word"] in chosen]
            px=x8[pidx]; py=np.asarray([int(r["word"]==chosen[1]) for r in prow],int)
            groups=np.asarray([r["key"][0] for r in prow],int)
            ppart={k:np.asarray([j for j,r in enumerate(prow) if r["key"][0] in set(sentids)],dtype=int)
                   for k,sentids in parts_sent.items()}
            null=[]
            for _ in range(N_PERM):
                null.append(paired_permutation(px,py,groups,ppart,perm_rng)["test_balanced_accuracy"])
            all_res["permutation_null"]={"n":N_PERM,"mean":float(np.mean(null)),
                "q025":float(np.quantile(null,.025)),"q975":float(np.quantile(null,.975)),
                "percentile_real":float(100*np.mean(np.asarray(null)<=all_res["result"]["test_balanced_accuracy"])),
                "p_upper_plus1":float((1+np.sum(np.asarray(null)>=all_res["result"]["test_balanced_accuracy"]-1e-12))/(N_PERM+1)),
                "null_values":list(map(float,null)),
                "pipeline":"each split's labels globally permuted within that split (partition class counts preserved; sentence counts not preserved); train fit, validation alpha selection, class-balance handling, and test scoring all use permuted labels"}
        subjects[subject]={"sentence_split_seed":SENTENCE_SEED,"n_cache_rows":len(cache),
            "n_aligned_band_rows":len(rows),"n_sentences":len(set(sids)),"features":outcomes}
        print(subject,"band rows",len(rows),flush=True)
    config={"seed":SEED,"sentence_split_seed":SENTENCE_SEED,"subjects":["YAC","YSL","YTL","YDR"],
        "alphas":ALPHAS,"band_names":BANDS,"feature_variants":BANDS+["all_eight"],"permutations":N_PERM,
        "targets":["word_length","first_word","content_vs_function","matched_frequency_pair"],
        "model":"Ridge regression/classification with train-only feature imputation and z-scoring; validation-only alpha selection"}
    out=ROOT/"reports_v2/stage2/band_features_probe";out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    metrics={"config":config,"band_schema_by_subject":band_schema,"subjects":subjects}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(out,flush=True)


if __name__=="__main__": main()
