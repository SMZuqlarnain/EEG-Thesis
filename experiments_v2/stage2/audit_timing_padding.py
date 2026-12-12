"""Timing, segment-selection, source cross-match and nonpadding EEG controls."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, r2_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage2_lib import (CACHE_PATH, SOURCE_DIR, crop_pad, load_cache_subject, load_source,
                        mean_channel_corr, norm_word, sentence_partitions)

SEED = 20261212
ALPHAS = (1e-1, 1, 10, 100, 1e3, 1e4, 1e5, 1e6)
REGIONS = (0.0, .125, .25, .375, .5)


def quantiles(x):
    a = np.asarray(x, dtype=float); a = a[np.isfinite(a)]
    return {str(q): float(np.quantile(a, q)) for q in [0, .05, .25, .5, .75, .95, 1]} if len(a) else {}


def boot_ci_mean(x, seed=SEED, n=10000):
    a = np.asarray(x, dtype=float); a = a[np.isfinite(a)]
    if not len(a): return [None, None]
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(a), (n, len(a)))
    means = np.mean(a[ix], axis=1)
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def normalized_segments(src_segments):
    return [seg for seg in src_segments if seg.ndim == 2 and seg.shape[1] == 105 and seg.shape[0] > 1]


def concatenate_segments(segs):
    valid = normalized_segments(segs)
    return np.concatenate(valid, axis=0) if valid else None


def source_rules(words, cache_keys):
    selected = {
        "nFixations_gt0": {k for k, w in words.items() if w["nFixations"] > 0},
        "FFD_gt0": {k for k, w in words.items() if np.isfinite(w["measures"]["FFD"]) and w["measures"]["FFD"] > 0},
        "GD_gt0": {k for k, w in words.items() if np.isfinite(w["measures"]["GD"]) and w["measures"]["GD"] > 0},
        "rawEEG_present": {k for k, w in words.items() if w["raw_segments"]},
    }
    return {name: {"source_count": len(keys), "cache_intersection": len(keys & cache_keys),
                   "cache_outside_rule": len(cache_keys - keys), "source_keys_missing_from_cache": len(keys - cache_keys),
                   "missing_keys": [list(k) for k in sorted(keys-cache_keys)]}
            for name, keys in selected.items()}


def row_rule_match(cache_rows, words):
    result = {k: [] for k in ["first", "last", "concatenated"]}
    result_multi = {k: [] for k in ["first", "last", "concatenated"]}
    for row in cache_rows:
        key = (row["sentence_id"], row["word_id"]); src = words.get(key)
        if src is None or row["eeg"] is None: continue
        segs = normalized_segments(src["raw_segments"])
        if not segs: continue
        targets = {"first": segs[0], "last": segs[-1], "concatenated": np.concatenate(segs, axis=0)}
        for rule, a in targets.items():
            r = mean_channel_corr(row["eeg"], crop_pad(a))
            result[rule].append(r)
            if len(segs) > 1: result_multi[rule].append(r)
    out = {}
    for group, mapping in [("all_rows", result), ("multiple_fixation_rows", result_multi)]:
        out[group] = {}
        for rule, vals in mapping.items():
            x = np.asarray(vals, dtype=float); x=x[np.isfinite(x)]
            out[group][rule] = {"n": int(len(x)), "mean_r": float(x.mean()) if len(x) else None,
                "median_r": float(np.median(x)) if len(x) else None,
                "min_r": float(x.min()) if len(x) else None,
                "fraction_r_ge_0_99": float(np.mean(x >= .99)) if len(x) else None}
    return out


def crossmatch(cache_rows, words, seed=SEED, null_draws=1000):
    rng = np.random.default_rng(seed)
    keyed = [(r, words.get((r["sentence_id"], r["word_id"]))) for r in cache_rows]
    keyed = [(r,w) for r,w in keyed if w is not None]
    mismatches = [{"sentence_id":r["sentence_id"],"word_id":r["word_id"],"cache_word":r["word"],"source_word":w["word"]}
                  for r,w in keyed if r["norm"] != w["norm"]]
    offset_scores = {k: [] for k in [-2,-1,0,1,2]}
    best_offsets = []; details=[]
    for r,w in keyed:
        per={}
        for k in [-2,-1,0,1,2]:
            target=words.get((r["sentence_id"],r["word_id"]+k))
            if target is None: continue
            vals=[]
            for seg in normalized_segments(target["raw_segments"]):
                vals.append(mean_channel_corr(r["eeg"],crop_pad(seg)))
            if vals:
                per[k]=float(np.nanmax(vals)); offset_scores[k].append(per[k])
        if per:
            maximum=max(per.values())
            tied=[k for k,v in per.items() if np.isclose(v,maximum,rtol=0.0,atol=1e-12)]
            # Prefer the labeled key (k=0) when identical source segments
            # make neighboring offsets exactly tied.
            best=0 if 0 in tied else min(tied,key=lambda k:(abs(k),k))
            best_offsets.append(best)
            details.append({"sentence_id":r["sentence_id"],"word_id":r["word_id"],"best_offset":best,"best_r":per[best],"offset_r":{str(k):v for k,v in per.items()}})
    # Equal, independently sampled source nulls from another word in-sentence and another sentence.
    source_segments=[(key[0],key[1],a) for key,w in words.items() for a in normalized_segments(w["raw_segments"])]
    valid_cache=[r for r,w in keyed if r["eeg"] is not None]
    nulls={"other_word_same_sentence":[],"other_sentence_same_subject":[]}
    for group in nulls:
        for _ in range(null_draws):
            r=valid_cache[int(rng.integers(len(valid_cache)))]
            if group=="other_word_same_sentence": pool=[x for x in source_segments if x[0]==r["sentence_id"] and x[1]!=r["word_id"]]
            else: pool=[x for x in source_segments if x[0]!=r["sentence_id"]]
            if not pool: continue
            _,_,seg=pool[int(rng.integers(len(pool)))]
            nulls[group].append(mean_channel_corr(r["eeg"],crop_pad(seg)))
    pooled=np.asarray([v for vals in nulls.values() for v in vals],dtype=float)
    null99=float(np.quantile(pooled,.99)) if len(pooled) else None
    above=sum(d["best_r"]>null99 for d in details) if null99 is not None else 0
    offsets={str(k):{"n":len(v),"mean_r":float(np.mean(v)) if v else None,
                     "95_epoch_bootstrap_ci_mean_r":boot_ci_mean(v,seed+int(k*10+50)) if v else [None,None]}
             for k,v in offset_scores.items()}
    null_summary={g:{"n":len(v),"mean_r":float(np.mean(v)) if v else None,
                     "95_range":[float(np.quantile(v,.025)),float(np.quantile(v,.975))] if v else None,
                     "99th_percentile":float(np.quantile(v,.99)) if v else None} for g,v in nulls.items()}
    return {"n_cache_rows":len(cache_rows),"n_keys_matched":len(keyed),"n_word_string_mismatches":len(mismatches),
            "word_string_mismatches":mismatches,"offset_mean_correlations":offsets,
            "best_offset_counts":{str(k):int(Counter(best_offsets).get(k,0)) for k in [-2,-1,0,1,2]},
            "n_best_matches":len(details),"best_match_correlation_quantiles":quantiles([x["best_r"] for x in details]),
            "nulls":null_summary,"pooled_null_99th_percentile":null99,
            "match_rate_above_null_99th":above/len(details) if details and null99 is not None else None,
            "best_offset_details":details}


def duration_ratio_metrics(words):
    pairs=[]; failures=Counter()
    trt_pairs=[]; gd_single_pairs=[]; trt_failures=Counter()
    for key,w in words.items():
        ffd=w["measures"]["FFD"]
        segs=normalized_segments(w["raw_segments"])
        trt=w["measures"]["TRT"]; gd=w["measures"]["GD"]
        nfix=int(round(w["nFixations"])) if np.isfinite(w["nFixations"]) else 0
        if np.isfinite(trt) and trt>0 and segs and len(segs)==nfix:
            total_len=sum(x.shape[0] for x in segs)
            trt_pairs.append({"key":list(key),"TRT_ms":float(trt),"fixation_segments":len(segs),
                              "all_segment_samples":int(total_len),"samples_per_ms":total_len/float(trt),
                              "delta_samples_minus_ms":total_len-float(trt)})
        elif np.isfinite(trt) and trt>0:
            trt_failures["nFixations_and_valid_rawEEG_segment_count_do_not_match"]+=1
        if nfix==1 and np.isfinite(gd) and gd>0 and segs:
            gd_single_pairs.append({"key":list(key),"GD_ms":float(gd),"first_segment_samples":int(segs[0].shape[0]),
                                    "samples_per_ms":segs[0].shape[0]/float(gd)})
        if not np.isfinite(ffd) or ffd<=0: failures["FFD_missing_or_nonpositive"]+=1; continue
        if not segs: failures["first_rawEEG_segment_missing"]+=1; continue
        # Pair the word's First Fixation Duration with the first rawEEG segment.
        L=int(segs[0].shape[0]); pairs.append({"key":list(key),"FFD_ms":float(ffd),"first_segment_samples":L,"samples_per_ms":L/float(ffd),"delta_samples_minus_ms":L-float(ffd)})
    ratio=np.asarray([p["samples_per_ms"] for p in pairs]); durations=np.asarray([p["FFD_ms"] for p in pairs]); lengths=np.asarray([p["first_segment_samples"] for p in pairs])
    slope=stats.linregress(durations,lengths) if len(pairs)>2 else None
    trt_ratio=np.asarray([p["samples_per_ms"] for p in trt_pairs]); trt_dur=np.asarray([p["TRT_ms"] for p in trt_pairs]); trt_len=np.asarray([p["all_segment_samples"] for p in trt_pairs])
    trt_fit=stats.linregress(trt_dur,trt_len) if len(trt_pairs)>2 else None
    gd_ratio=np.asarray([p["samples_per_ms"] for p in gd_single_pairs])
    return {"pairing_rule":"FFD (first fixation duration, ms) paired with the first rawEEG fixation segment; TRT (total reading time, ms) paired with the sum of all rawEEG fixation-segment lengths when the segment count equals word-level nFixations; GD paired to the first segment only for single-fixation words. The first-segment rule is tested against the cached rows.",
            "n_pairs":len(pairs),"n_failures_by_reason":dict(failures),"ratio_samples_per_ms_quantiles":quantiles(ratio),
            "median_samples_per_ms":float(np.median(ratio)) if len(ratio) else None,
            "fraction_within_5pct_of_median":float(np.mean(np.abs(ratio/np.median(ratio)-1)<=.05)) if len(ratio) else None,
            "samples_vs_FFD_linear_fit":{"slope_samples_per_ms":float(slope.slope),"intercept_samples":float(slope.intercept),
               "r":float(slope.rvalue),"r2":float(slope.rvalue**2),"slope_stderr":float(slope.stderr)} if slope else None,
            "implied_sampling_rate_hz_estimate_from_linear_slope":float(slope.slope*1000) if slope else None,
            "FFD_paired_words":pairs,
            "TRT_pairing":{"n_pairs":len(trt_pairs),"n_failures_by_reason":dict(trt_failures),"samples_per_ms_quantiles":quantiles(trt_ratio),
                "median_samples_per_ms":float(np.median(trt_ratio)) if len(trt_ratio) else None,
                "samples_vs_TRT_linear_fit":{"slope_samples_per_ms":float(trt_fit.slope),"intercept_samples":float(trt_fit.intercept),
                    "r":float(trt_fit.rvalue),"r2":float(trt_fit.rvalue**2),"slope_stderr":float(trt_fit.stderr)} if trt_fit else None,
                "implied_sampling_rate_hz_estimate":float(trt_fit.slope*1000) if trt_fit else None,"paired_words":trt_pairs},
            "GD_single_fixation_pairing":{"n_pairs":len(gd_single_pairs),"samples_per_ms_quantiles":quantiles(gd_ratio),
                "median_samples_per_ms":float(np.median(gd_ratio)) if len(gd_ratio) else None,"paired_words":gd_single_pairs,
                "failure_note":"For multi-fixation words, the source does not flag which rawEEG segments belong to first-pass gaze duration, so GD was not paired to an arbitrary subset."}}


def subject_correlations(cache_rows, words, training_counts, stopwords):
    vals=[]
    for row in cache_rows:
        w=words.get((row["sentence_id"],row["word_id"]))
        segs=normalized_segments(w["raw_segments"]) if w else []
        if not segs: continue
        L=segs[0].shape[0]
        label=row["norm"]
        vals.append((L,len(label),np.log1p(training_counts.get(label,0)),int(label not in stopwords)))
    arr=np.asarray(vals,float)
    output={"n_rows":len(arr)}
    for name,ix in [("word_length_chars",1),("log1p_train_frequency",2),("content_word_indicator",3)]:
        if len(arr)>2 and np.std(arr[:,ix])>0:
            if ix==3: r,p=stats.pointbiserialr(arr[:,ix],arr[:,0])
            else: r,p=stats.spearmanr(arr[:,0],arr[:,ix])
            output[name]={"correlation_type":"point-biserial" if ix==3 else "Spearman",
                          "r":float(r),"p_unadjusted_descriptive":float(p)}
        else: output[name]={"correlation_type":"not estimable","r":None,"p_unadjusted_descriptive":None}
    return output


def normalize_loader(x):
    z=np.asarray(x,dtype=np.float32).copy()
    z-=z.mean(axis=1,keepdims=True)
    z/=np.maximum(z.std(axis=1,keepdims=True),1e-3)
    return np.clip(z,-8,8)


def feature_set(x, lengths, valid_only=False):
    """Stage1 feature families; valid_only uses only each row's true samples."""
    n=len(x); ch=x.shape[1]
    summary=np.zeros((n,ch*6),np.float32); windows=np.zeros((n,10*ch),np.float32); down=np.zeros((n,25*ch),np.float32)
    edges=(0,.125,.25,.375,.5)
    for i in range(n):
        L=int(np.clip(lengths[i],1,250)) if valid_only else 250
        a=np.asarray(x[i,:,:L],dtype=np.float32).copy()
        if valid_only:
            a-=a.mean(axis=1,keepdims=True); a/=np.maximum(a.std(axis=1,keepdims=True),1e-3); np.clip(a,-8,8,out=a)
        else:
            a=normalize_loader(a)
        mean=a.mean(axis=1); var=a.var(axis=1)
        freq=np.fft.rfftfreq(a.shape[1],d=1.0); power=np.abs(np.fft.rfft(a,axis=1))**2
        bands=[np.log1p(power[:,(freq>lo)&(freq<=hi)].mean(axis=1)) if np.any((freq>lo)&(freq<=hi)) else np.zeros(ch) for lo,hi in zip(edges[:-1],edges[1:])]
        summary[i]=np.concatenate([mean,var,*bands])
        if valid_only:
            split=np.array_split(np.arange(a.shape[1]),10)
            windows[i]=np.concatenate([a[:,q].mean(axis=1) if len(q) else np.zeros(ch) for q in split])
            ix=np.linspace(0,a.shape[1]-1,25).round().astype(int); down[i]=a[:,ix].T.reshape(-1)
        else:
            windows[i]=a.reshape(ch,10,25).mean(axis=2).T.reshape(-1)
            down[i]=a[:,::10].T.reshape(-1)
    return {"summary":summary,"summary_plus_10_windows":np.concatenate([summary,windows],axis=1),
            "summary_plus_every_10th":np.concatenate([summary,down],axis=1)}


def zscore(train, other):
    mu=train.mean(axis=0); sd=train.std(axis=0); sd[sd<1e-6]=1
    return (train-mu)/sd,(other-mu)/sd


def run_padding_controls(cache_rows, words, sentence_ids):
    # Rows without a source match cannot contribute verified length-aware features.
    keep=[]; lengths=[]
    for i,r in enumerate(cache_rows):
        w=words.get((r["sentence_id"],r["word_id"]))
        segs=normalized_segments(w["raw_segments"]) if w else []
        if not segs: continue
        keep.append(i); lengths.append(int(segs[0].shape[0]))
    rows=[cache_rows[i] for i in keep]; lengths=np.asarray(lengths)
    X=np.stack([r["eeg"] for r in rows])
    targets={"word_length":np.asarray([len(r["norm"]) for r in rows],float),
             "first_word":np.asarray([r["word_id"]==0 for r in rows],int)}
    split=sentence_partitions(sentence_ids)
    mask={part:np.asarray([r["sentence_id"] in set(split[part]) for r in rows]) for part in split}
    output={"sentence_split_seed":20261211,"n_rows":len(rows),"features":{}}
    for valid_only in [False,True]:
        fam=feature_set(X,lengths,valid_only=valid_only)
        for f_name,feats in fam.items():
            for add_length in [False,True]:
                variant=("nonpadded" if valid_only else "full_250")+ ("_plus_logL" if add_length else "")
                x=feats
                if add_length:
                    x=np.column_stack([x,np.log1p(lengths)])
                name=f"{f_name}|{variant}"; result={}
                for target,y in targets.items():
                    tr=mask["train"]; va=mask["validation"]; te=mask["test"]
                    if target=="word_length":
                        xtr,xv=zscore(x[tr],x[va]); _,xe=zscore(x[tr],x[te]); best=None; val_scores=[]
                        for alpha in ALPHAS:
                            model=Ridge(alpha=alpha,solver="lsqr",tol=1e-3,max_iter=500).fit(xtr,y[tr])
                            score=r2_score(y[va],model.predict(xv)); val_scores.append({"alpha":alpha,"validation_r2":float(score)})
                            if best is None or score>best[0]:best=(score,alpha)
                        model=Ridge(alpha=best[1],solver="lsqr",tol=1e-3,max_iter=500).fit(xtr,y[tr]); pred=model.predict(xe)
                        value={"selected_alpha":float(best[1]),"validation_alpha_scores":val_scores,
                            "test_r2":float(r2_score(y[te],pred)),"train_mean_baseline_r2":float(r2_score(y[te],np.full(te.sum(),y[tr].mean())))}
                    else:
                        y=y.astype(int); xtr,xv=zscore(x[tr],x[va]); _,xe=zscore(x[tr],x[te]);
                        counts=np.bincount(y[tr],minlength=2); sw=1/np.maximum(counts,1)[y[tr]]; best=None; val_scores=[]
                        for alpha in ALPHAS:
                            model=RidgeClassifier(alpha=alpha,solver="lsqr",tol=1e-3).fit(xtr,y[tr],sample_weight=sw)
                            pred=model.predict(xv); score=balanced_accuracy_score(y[va],pred); val_scores.append({"alpha":alpha,"validation_balanced_accuracy":float(score)})
                            if best is None or score>best[0]:best=(score,alpha)
                        model=RidgeClassifier(alpha=best[1],solver="lsqr",tol=1e-3).fit(xtr,y[tr],sample_weight=sw); pred=model.predict(xe)
                        value={"selected_alpha":float(best[1]),"validation_alpha_scores":val_scores,
                            "test_balanced_accuracy":float(balanced_accuracy_score(y[te],pred)),"chance":.5}
                    result[target]=value
                output["features"][name]=result
    return output


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--subjects",nargs="+",default=["YAC"])
    ap.add_argument("--null-draws",type=int,default=1000)
    ap.add_argument("--output",type=Path,default=ROOT/"reports_v2/stage2")
    args=ap.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    global_sids=None
    with h5py.File(CACHE_PATH,"r") as h5: global_sids=np.asarray(h5["sentence_id"][:],dtype=int)
    stopwords=set((ROOT/"reports_v2/stopwords_english.txt").read_text(encoding="utf-8").split())
    split=json.loads((ROOT/"results/subject_split.json").read_text(encoding="utf-8"))
    all_words=[]
    with h5py.File(CACHE_PATH,"r") as h5:
        all_subs=np.asarray([x.decode(errors="replace") if isinstance(x,bytes) else str(x) for x in h5["subject"][:]])
        all_text=np.asarray([norm_word(x) for x in h5["word"][:]])
        training_counts=Counter(all_text[np.isin(np.char.strip(all_subs.astype(str)),split["train"])].tolist())
    subject_metrics={}; timing=[]
    for subject in args.subjects:
        path=SOURCE_DIR/f"results{subject}_NR.mat"
        if not path.exists():
            print(f"SKIP {subject}: source file missing",flush=True); continue
        subject,words,inv=load_source(path,read_raw=True,read_bands=True)
        cache_rows=load_cache_subject(subject,read_eeg=True)
        cache_keys={(r["sentence_id"],r["word_id"]) for r in cache_rows}
        dmetrics=duration_ratio_metrics(words)
        cmatch=crossmatch(cache_rows,words,SEED,args.null_draws)
        sel=row_rule_match(cache_rows,words)
        rules=source_rules(words,cache_keys)
        correlated=subject_correlations(cache_rows,words,training_counts,stopwords)
        pads=[]; Ls=[]; norms=[]; valid_durations=[]
        missing=[]
        for r in cache_rows:
            w=words.get((r["sentence_id"],r["word_id"]))
            segs=normalized_segments(w["raw_segments"]) if w else []
            if not segs:
                missing.append([r["sentence_id"],r["word_id"]]); continue
            L=int(segs[0].shape[0]); Ls.append(L); pads.append(max(250-L,0)/250)
            valid_durations.append(w["measures"]["FFD"])
            norms.append(r)
        Ls=np.asarray(Ls,int); padded=np.asarray(pads,float)
        rate=dmetrics["implied_sampling_rate_hz_estimate_from_linear_slope"]
        cache_len={"n_rows_with_source_segment":len(Ls),"missing_source_segments_for_cached_keys":missing,
            "true_first_segment_length_samples":quantiles(Ls),
            "n_zero_padded":int(np.sum(Ls<250)),"fraction_zero_padded":float(np.mean(Ls<250)) if len(Ls) else None,
            "n_truncated":int(np.sum(Ls>250)),"fraction_truncated":float(np.mean(Ls>250)) if len(Ls) else None,
            "n_exact_250":int(np.sum(Ls==250)),"mean_zero_padded_fraction_of_250":float(np.mean(padded)) if len(padded) else None,
            "mean_truncated_samples_when_truncated":float(np.mean(Ls[Ls>250]-250)) if np.any(Ls>250) else 0.0,
            "mean_zero_padding_ms_estimate":float(np.mean(padded*250/rate*1000)) if rate else None,
            "mean_true_segment_duration_ms_estimate":float(np.mean(Ls/rate*1000)) if rate else None}
        # Empirical normalization audit of raw 250-point HDF5 epochs.
        amp=[]; pad_after=[]
        for r,L in zip(norms,Ls):
            if L>=250: continue
            x=np.asarray(r["eeg"],dtype=np.float32)
            raw_valid=x[:,:L]
            d=x-x.mean(axis=1,keepdims=True)
            scale=np.maximum(d.std(axis=1,keepdims=True),1e-3)
            z=np.clip(d/scale,-8,8)
            vstd=raw_valid.std(axis=1)
            ratio=vstd/np.maximum(d.std(axis=1),1e-3)
            amp.extend(ratio[np.isfinite(ratio)].tolist())
            pad_after.extend(z[:,L:].mean(axis=1).tolist())
        norm_audit={"method":"models.data.ensure_eeg_cache subtracts each channel's mean over all 250 samples; materialize divides by that same full-row std (floor 1e-3) and clips to [-8,8]",
            "n_padded_rows_checked":int(np.sum(Ls<250)),"mean_valid_raw_sd_over_fullrow_sd":float(np.mean(amp)) if amp else None,
            "median_valid_raw_sd_over_fullrow_sd":float(np.median(amp)) if amp else None,
            "mean_normalized_padded_tail_amplitude":float(np.mean(np.abs(pad_after))) if pad_after else None,
            "interpretation":"padded zeros are included in the mean and standard deviation: after demeaning, zero tails become -row-mean; if segment mean is near zero, the full-row SD is reduced and valid samples are amplified by approximately sqrt(250/L). This is a duration-dependent amplitude transform."}
        # Summarize sources and preserve the within-subject C2/C3b re-run.
        controls=run_padding_controls(cache_rows,words,global_sids)
        config={"python_version":sys.version,"subject":subject,"source_file":str(path.relative_to(ROOT)),
            "analysis_seed":SEED,"sentence_split_seed":20261211,"alpha_grid":list(ALPHAS),"null_draws_per_group":args.null_draws,
            "channel_order":"identity/source order only","normalization":"feature scaling fit on each subject's training-sentence rows only",
            "nonpadded_feature_definition":"slice to first L samples, demean/scale using only L samples, calculate summary/DFT/window/equally-spaced features from those samples",
            "added_duration_covariate":"standardized only with training-sentence feature scaler after log1p(L)"}
        metrics={"inventory":inv,"duration_ratio":dmetrics,"segment_selection_rule":sel,"key_selection_rules":rules,
            "crossmatch":cmatch,"cache_segment_length_padding":cache_len,"padding_correlations":correlated,
            "loader_padding_normalization_audit":norm_audit,"padding_aware_controls":controls}
        sdir=args.output/"subjects"/subject; sdir.mkdir(parents=True,exist_ok=True)
        (sdir/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
        (sdir/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding="utf-8")
        subject_metrics[subject]=metrics
        timing.append({"subject":subject,"estimate_hz":rate,"ratio_median":dmetrics["median_samples_per_ms"],"n_pairs":dmetrics["n_pairs"],
            "r0":cmatch["offset_mean_correlations"].get("0",{}).get("mean_r"),"match_rate":cmatch["match_rate_above_null_99th"],
            "best_offsets":cmatch["best_offset_counts"],"padded":cache_len["fraction_zero_padded"],"truncated":cache_len["fraction_truncated"]})
        print(json.dumps(timing[-1]),flush=True)
        del words,cache_rows
    summary={"subjects":subject_metrics,"subject_summary":timing,"created_at_seed":SEED}
    (args.output/"alignment_padding_metrics.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    manifest={"subjects_requested":args.subjects,"subjects_processed":list(subject_metrics),"cache_path":str(CACHE_PATH.relative_to(ROOT)),
        "null_draws_per_group":args.null_draws,"interpreter":sys.executable,"python_version":sys.version}
    (args.output/"alignment_padding_config.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__": main()
