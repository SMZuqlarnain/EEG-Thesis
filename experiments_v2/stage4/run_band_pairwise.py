"""Frozen Stage 4 official-band pairwise analysis; sources are read-only."""
from __future__ import annotations
import argparse,json,sys,time
from collections import defaultdict
from pathlib import Path
import h5py,numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/"experiments_v2/stage2"),str(ROOT/"experiments_v2/stage3")]
from models.data import read_tables
from stage2_lib import load_source,SOURCE_DIR,CACHE_PATH
from run_pairwise import RidgeSpectrum,feature_matrices,bootstrap_ci,score_ba,ALPHAS
BANDS=["t1","t2","a1","a2","b1","b2","g1","g2"]
GROUPS={"theta":[0,1],"alpha":[2,3],"beta":[4,5],"gamma":[6,7]}
SEED=20261213

def load_feature_arrays(tables,candidate):
    rows=np.flatnonzero(np.isin(tables["word"],candidate)); row_index={int(r):j for j,r in enumerate(rows)}
    n=len(rows); band=np.full((n,840),np.nan,np.float32); valid_fields=np.zeros((n,8),bool); lengths={}; inventories={}
    key_to_row={(str(tables["subject"][r]),int(tables["sentence_id"][r]),int(tables["word_id"][r])):int(r) for r in rows}
    for subject in sorted(set(tables["subject"][rows].astype(str))):
        _,source,inv=load_source(SOURCE_DIR/f"results{subject}_NR.mat",read_raw=False,read_bands=True)
        inventories[subject]={"fields":inv["band_feature_fields"],"n_source_words":inv["n_source_words"],
            "n_unfixated_source_words":sum(int(r["nFixations"] or 0)==0 for r in source.values()),"n_candidate_rows":0,"missing_FFD_vectors":{b:0 for b in BANDS}}
        for (sid,wid),rec in source.items():
            row=key_to_row.get((subject,int(sid),int(wid)))
            if row is None: continue
            inventories[subject]["n_candidate_rows"]+=1
            j=row_index[row]
            segs=rec["raw_segments"]
            lengths[row]=max(1,int(segs[0].shape[0])) if segs else 1
            for bi,b in enumerate(BANDS):
                x=rec["band_features"].get("FFD_"+b)
                if x is not None and len(x)==105:
                    band[j,bi*105:(bi+1)*105]=np.asarray(x,dtype=np.float32); valid_fields[j,bi]=True
                else: inventories[subject]["missing_FFD_vectors"][b]+=1
    if len(lengths)!=len(rows): raise RuntimeError(f"source/cache key mismatch: {len(lengths)} of {len(rows)} candidate rows have source words")
    with h5py.File(CACHE_PATH,"r") as h5: raw=np.asarray(h5["eeg"][rows],dtype=np.float32)
    subjects=tables["subject"][rows].astype(str)
    sums=defaultdict(lambda:np.zeros(105,np.float64)); sums2=defaultdict(lambda:np.zeros(105,np.float64)); counts=defaultdict(int)
    for j,row in enumerate(rows):
        valid=min(lengths[int(row)],250); x=raw[j,:,:valid].astype(np.float64)
        sums[subjects[j]]+=x.sum(axis=1); sums2[subjects[j]]+=(x*x).sum(axis=1); counts[subjects[j]]+=valid
    stats={s:(sums[s]/counts[s],np.sqrt(np.maximum(sums2[s]/counts[s]-(sums[s]/counts[s])**2,1e-8))) for s in counts}
    eeg_features,log_lengths=feature_matrices(rows,tables,lengths,raw,stats,"real")
    return rows,subjects,band,log_lengths,eeg_features,inventories,raw,stats,lengths,valid_fields

def scale_pair(x,tr,va,te):
    a=np.asarray(x[tr],float); med=np.nanmedian(a,axis=0); med[~np.isfinite(med)]=0.0
    result=[]
    for ix in (tr,va,te):
        z=np.asarray(x[ix],float).copy(); bad=~np.isfinite(z)
        if bad.any(): z[bad]=np.take(med,np.where(bad)[1])
        result.append(z)
    mu=result[0].mean(axis=0); sd=result[0].std(axis=0); sd[sd<1e-8]=1.0
    return [(z-mu)/sd for z in result]

def scale_pair_by_participant(x,tr,va,te,subs):
    """Unlabeled participant-wise scaling sensitivity (transductive on held-out epochs)."""
    union=np.concatenate([tr,va,te]); z=np.asarray(x[union],float).copy(); ss=subs[union]
    med=np.nanmedian(z,axis=0); med[~np.isfinite(med)]=0; bad=~np.isfinite(z)
    if bad.any(): z[bad]=np.take(med,np.where(bad)[1])
    out=np.empty_like(z)
    for s in np.unique(ss):
        ix=np.flatnonzero(ss==s); mu=z[ix].mean(axis=0); sd=z[ix].std(axis=0); sd[sd<1e-8]=1
        out[ix]=(z[ix]-mu)/sd
    ntr=len(tr); nva=len(va)
    return out[:ntr],out[ntr:ntr+nva],out[ntr+nva:]

def permuted_labels(y,subs,idx,nperm,rng):
    out=np.repeat(np.asarray(y[idx],np.int8)[:,None],nperm,axis=1)
    for s in np.unique(subs[idx]):
        loc=np.flatnonzero(subs[idx]==s); orig=np.asarray(y[idx[loc]],np.int8)
        for j in range(nperm): out[loc,j]=rng.permutation(orig)
    return out

def signflip_p(values,seed):
    x=np.asarray(values,float)-.5; n=len(x)
    if n==0:return None
    if n<=18:
        signs=np.asarray([[1 if (mask>>j)&1 else -1 for j in range(n)] for mask in range(1<<n)],float)
        null=np.mean(signs*x[None,:],axis=1); obs=float(np.mean(x))
        return float(np.mean(np.abs(null)>=abs(obs)-1e-15))
    rng=np.random.default_rng(seed); null=np.mean(rng.choice([-1,1],size=(20000,n))*x[None,:],axis=1)
    return float((1+np.sum(np.abs(null)>=abs(np.mean(x))))/20001)

def holm_adjust(pvals):
    good=[(i,p) for i,p in enumerate(pvals) if p is not None]; order=sorted(good,key=lambda q:q[1]); out=[None]*len(pvals); run=0
    for rank,(i,p) in enumerate(order): run=max(run,(len(order)-rank)*p); out[i]=min(1.,run)
    return out

def main(pilot,full,pilot_attempt1=False):
    frozen=json.loads((ROOT/"reports_v2/stage4/band_pairwise_design.json").read_text(encoding="utf-8"))
    design=json.loads((ROOT/"reports_v2/stage3/pairwise_design.json").read_text(encoding="utf-8"))
    assert sum(len(f["pairs"]) for f in design["folds"])==frozen["expected_pair_fold_count"]==243
    tables=read_tables(); candidate=sorted({w for f in design["folds"] for p in f["pairs"] for w in p["words"]})
    rows,subs,band,ll,eeg,inventory,raw,channel_stats,lengths,valid_fields=load_feature_arrays(tables,candidate)
    X={"all_eight_bands":band}
    for i,b in enumerate(BANDS): X["band_"+b]=band[:,105*i:105*(i+1)]
    for name,ii in GROUPS.items(): X["group_"+name]=np.concatenate([band[:,105*i:105*(i+1)] for i in ii],axis=1)
    X["cache_nonpadded_summary_plus_10_windows"]=eeg
    X["cache_nonpadded_summary_plus_10_windows_plus_L"]=np.concatenate([eeg,ll[:,None]],axis=1)
    X["L_only"]=ll[:,None]
    X["all_eight_plus_L"]=np.concatenate([band,ll[:,None]],axis=1)
    # Temporal shuffles are meaningful only for cache-derived epochs, which retain a time axis.
    cache_gaussian,_=feature_matrices(rows,tables,lengths,raw,channel_stats,"gaussian")
    cache_time,_=feature_matrices(rows,tables,lengths,raw,channel_stats,"time_shuffle")
    cache_channel,_=feature_matrices(rows,tables,lengths,raw,channel_stats,"channel_shuffle")
    X["cache_matched_gaussian_control"]=cache_gaussian
    X["cache_time_shuffled_control"]=cache_time
    X["cache_channel_shuffled_control"]=cache_channel
    # Label-free structural controls. Static word-level band vectors have no time axis.
    crng=np.random.default_rng(SEED+1701)
    band_shuffled=np.empty_like(band); channel_shuffled=np.empty_like(band)
    for ri in range(len(rows)):
        blocks=[band[ri,105*i:105*(i+1)] for i in range(8)]
        bp=crng.permutation(8); cp=crng.permutation(105)
        band_shuffled[ri]=np.concatenate([blocks[i] for i in bp])
        channel_shuffled[ri]=np.concatenate([z[cp] for z in blocks])
    # iid standard Gaussian is then train-only standardized by scale_pair, matching
    # the fitted per-feature location and variance without using held-out values.
    gaussian=crng.normal(0,1,size=band.shape).astype(np.float32)
    X["matched_gaussian_control"]=gaussian
    X["band_identity_shuffled_control"]=band_shuffled
    X["channel_shuffled_control"]=channel_shuffled
    if pilot_attempt1:
        # Preserve the originally observed scope bug for exact reproduction only.
        test_group={"YAC","YSL","YTL"}; nperm=10; label="band_pairwise_pilot_attempt1"
        pairs=[]
        for fold in design["folds"]:
            if test_group.intersection(fold["partitions"]["test"]): pairs.extend([(fold,p) for p in fold["pairs"][:2]])
    elif pilot:
        # Three distinct held-out participants from the first three fold groups.
        test_group={fold["partitions"]["test"][0] for fold in design["folds"][:3]}; nperm=10; label="band_pairwise_pilot_attempt2"
        pairs=[]
        for fold in design["folds"]:
            if test_group.intersection(fold["partitions"]["test"]): pairs.extend([(fold,p) for p in fold["pairs"][:2]])
    else:
        test_group=set(subs); nperm=200; label="band_pairwise"
        pairs=[(fold,p) for fold in design["folds"] for p in fold["pairs"]]
    out=ROOT/"reports_v2/stage4"; rng=np.random.default_rng(SEED+910)
    missingness={b:{"rows_with_entire_vector_missing":int(np.sum(np.all(np.isnan(band[:,i*105:(i+1)*105]),axis=1))),
                    "nonfinite_scalar_fraction":float(np.mean(~np.isfinite(band[:,i*105:(i+1)*105])))} for i,b in enumerate(BANDS)}
    config={"frozen_design":"band_pairwise_design.json","pilot":pilot,"pilot_test_subjects":sorted(test_group) if pilot else None,
       "permutations":nperm,"seed":SEED,"rows":len(rows),"pair_fold_count":len(pairs),"features":list(X),"band_inventory":inventory,
       "official_band_missingness":missingness,
       "scaling":"training-pair rows only; train median imputation, mean and SD, then apply unchanged to validation/test",
       "missingness":"drop rows missing any required complete band vector for a feature set; count per-subject missing FFD vectors in config; impute isolated non-finite scalar electrode values from training median; drop pair-fold if removal erases a train/validation class",
       "model":"centered linear ridge +/-1 labels with alpha validation BA selection, zero threshold", "alphas":list(ALPHAS),"status":"running"}
    cp=out/f"{label}_config.json"; mp=out/f"{label}_metrics.json"
    cp.write_text(json.dumps(config,indent=2),encoding="utf-8")
    metrics={"config":config,"pair_results":[],"status":"running"}; mp.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    scores=defaultdict(lambda:defaultdict(list)); sens_scores=defaultdict(lambda:defaultdict(list)); null_by_subject=defaultdict(lambda:defaultdict(list)); start=time.time()
    with threadpool_limits(limits=1):
      for pi,(fold,rec) in enumerate(pairs):
        part=fold["partitions"]; train=set(part["train"]); val=set(part["validation"]); test=set(part["test"])
        if pilot and not pilot_attempt1: test &= test_group
        a,b=rec["words"]
        mask=np.isin(tables["word"][rows],[a,b]); y=(tables["word"][rows]==b).astype(np.int8)
        tr=np.flatnonzero(mask & np.isin(subs,list(train))); va=np.flatnonzero(mask & np.isin(subs,list(val))); te=np.flatnonzero(mask & np.isin(subs,list(test)))
        if len(np.unique(y[tr]))<2 or len(np.unique(y[va]))<2: raise RuntimeError(f"missing class: {fold['fold']} {a}/{b}")
        result={"fold":fold["fold"],"words":[a,b],"available_support":{"train":len(tr),"validation":len(va),"test":len(te)},"features":{},"test_by_subject":{}}
        primary={}
        for fname,x in X.items():
            use=np.ones(len(rows),dtype=bool)
            if fname in ("all_eight_bands","all_eight_plus_L","matched_gaussian_control","band_identity_shuffled_control","channel_shuffled_control"):
                use=np.all(valid_fields,axis=1)
            elif fname.startswith("band_"):
                use=valid_fields[:,BANDS.index(fname[5:])]
            elif fname.startswith("group_"):
                use=np.all(valid_fields[:,GROUPS[fname[6:]]],axis=1)
            trf=tr[use[tr]]; vaf=va[use[va]]; tef=te[use[te]]
            if len(np.unique(y[trf]))<2 or len(np.unique(y[vaf]))<2:
                result["features"][fname]={"status":"dropped: missing feature rows removed a train or validation class",
                    "support":{"train":len(trf),"validation":len(vaf),"test":len(tef)}}
                continue
            xt,xv,xe=scale_pair(x,trf,vaf,tef); spectrum=RidgeSpectrum(xt,xv,xe)
            alpha,vscore,pred=spectrum.evaluate(y[trf],y[vaf]); pred=pred[:,0].astype(np.int8)
            subject_res={}
            for s in test:
                local=subs[tef]==s
                if local.sum() and len(np.unique(y[tef][local]))==2:
                    ba=score_ba(y[tef][local],pred[local]); subject_res[s]=ba; scores[s][fname].append(ba)
            result["features"][fname]={"selected_alpha":float(alpha[0]),"validation_ba":float(vscore[0]),"subject_test_ba":subject_res,
                "support":{"train":len(trf),"validation":len(vaf),"test":len(tef)}}
            if fname in ("all_eight_bands","cache_nonpadded_summary_plus_10_windows"): primary[fname]=(spectrum,trf,vaf,tef)
        for fname in ("all_eight_bands","L_only","cache_nonpadded_summary_plus_10_windows","cache_nonpadded_summary_plus_10_windows_plus_L"):
            x=X[fname]; use=np.all(valid_fields,axis=1) if fname=="all_eight_bands" else np.ones(len(rows),bool)
            trf=tr[use[tr]]; vaf=va[use[va]]; tef=te[use[te]]
            xt,xv,xe=scale_pair_by_participant(x,trf,vaf,tef,subs); spec=RidgeSpectrum(xt,xv,xe)
            al,_,pr=spec.evaluate(y[trf],y[vaf]); pr=pr[:,0].astype(np.int8)
            for s in test:
                local=subs[tef]==s
                if local.sum() and len(np.unique(y[tef][local]))==2:
                    sens_scores[s][fname].append(score_ba(y[tef][local],pr[local]))
        for pname,(spectrum,trp,vap,tep) in primary.items():
            ytp=permuted_labels(y,subs,trp,nperm,rng); yvp=permuted_labels(y,subs,vap,nperm,rng)
            _,_,predp=spectrum.evaluate(ytp,yvp)
            draw_subject=[]
            for s in sorted(test):
                local=subs[tep]==s
                if local.sum() and len(np.unique(y[tep][local]))==2:
                    yt=y[tep][local]; pp=predp[local,:].astype(bool)
                    ba=.5*(pp[yt==1].mean(axis=0)+(~pp[yt==0]).mean(axis=0))
                    null_by_subject[pname][s].append(ba.tolist()); draw_subject.append(ba)
            result[pname+"_permutation_draws"]=np.mean(np.stack(draw_subject),axis=0).tolist() if draw_subject else []
        metrics["pair_results"].append(result)
        if (pi+1)%5==0 or pi+1==len(pairs):
            mp.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
            print(f"{label}: {pi+1}/{len(pairs)} pair-folds, {time.time()-start:.1f}s",flush=True)
    summary={}
    for fname in X:
        bys={s:float(np.mean(scores[s][fname])) for s in sorted(scores) if scores[s][fname]}
        vals=np.asarray(list(bys.values()),float)
        summary[fname]={"n_subjects":len(bys),"subject_balanced_accuracy":bys,"mean_balanced_accuracy":float(vals.mean()) if len(vals) else None,
          "subject_bootstrap_95ci":bootstrap_ci(vals,SEED+len(fname)) if len(vals) else None}
    secondary_family=[f"band_{b}" for b in BANDS]+[f"group_{g}" for g in GROUPS]+[
        "cache_nonpadded_summary_plus_10_windows","L_only","all_eight_plus_L"]
    pvals=[signflip_p(list(summary[n]["subject_balanced_accuracy"].values()),SEED+i) for i,n in enumerate(secondary_family)]
    adjusted=holm_adjust(pvals)
    for name,p,pa in zip(secondary_family,pvals,adjusted):
        summary[name]["signflip_p_vs_chance"] = p; summary[name]["holm_p_secondary_family"] = pa
    control_family=["matched_gaussian_control","band_identity_shuffled_control","channel_shuffled_control",
      "cache_matched_gaussian_control","cache_time_shuffled_control","cache_channel_shuffled_control"]
    c_p=[signflip_p(list(summary[n]["subject_balanced_accuracy"].values()),SEED+500+i) for i,n in enumerate(control_family)]
    c_adj=holm_adjust(c_p)
    for name,p,pa in zip(control_family,c_p,c_adj):
        summary[name]["signflip_p_vs_chance"] = p; summary[name]["holm_p_control_family"] = pa
    sensitivity={}
    for fname in ("all_eight_bands","L_only","cache_nonpadded_summary_plus_10_windows","cache_nonpadded_summary_plus_10_windows_plus_L"):
        bys={s:float(np.mean(sens_scores[s][fname])) for s in sorted(sens_scores) if sens_scores[s][fname]}
        arr=np.asarray(list(bys.values()),float)
        sensitivity[fname]={"n_subjects":len(bys),"subject_balanced_accuracy":bys,"mean_balanced_accuracy":float(arr.mean()) if len(arr) else None,
            "subject_bootstrap_95ci":bootstrap_ci(arr,SEED+1000+len(fname)) if len(arr) else None}
    summary["participant_unlabeled_scaling_sensitivity"]={"uses_all_unlabeled_pair_epochs_including_heldout_test_subjects":True,"features":sensitivity}
    for pname,submap in null_by_subject.items():
        for s,arr in list(submap.items()): submap[s]=np.mean(np.asarray(arr,float),axis=0).tolist()
        aggregate=np.mean(np.stack(list(submap.values())),axis=0) if submap else np.asarray([])
        real=summary[pname]["mean_balanced_accuracy"]
        summary[pname+"_permutation"]={"n":nperm,"null_mean":float(aggregate.mean()) if len(aggregate) else None,
           "null_95_range":[float(np.quantile(aggregate,.025)),float(np.quantile(aggregate,.975))] if len(aggregate) else None,
           "real_percentile":float(100*np.mean(aggregate<=real)) if len(aggregate) and real is not None else None,
           "p_upper_plus1":float((1+np.sum(aggregate>=real))/(len(aggregate)+1)) if len(aggregate) and real is not None else None,
           "null_sd":float(aggregate.std(ddof=1)) if len(aggregate)>1 else None,
           "mde_80pct_alpha05_BA_points":float(100*2.801585*aggregate.std(ddof=1)) if len(aggregate)>1 else None,"null_values":aggregate.tolist(),"subject_nulls":submap}
    elapsed=time.time()-start
    config["status"]="complete"; config["elapsed_seconds"]=elapsed
    cp.write_text(json.dumps(config,indent=2),encoding="utf-8")
    metrics["config"]=config; metrics["summary"]=summary; metrics["status"]="complete"; metrics["elapsed_seconds"]=elapsed
    mp.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps({"run":label,"pair_folds":len(pairs),"band_primary":summary.get("all_eight_bands_permutation"),"cache_primary":summary.get("cache_nonpadded_summary_plus_10_windows_permutation")},indent=2),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); g=ap.add_mutually_exclusive_group(required=True); g.add_argument("--pilot",action="store_true"); g.add_argument("--full",action="store_true"); g.add_argument("--pilot-attempt1",action="store_true",help="reproduce the logged overbroad pilot-scope bug"); z=ap.parse_args(); main(z.pilot or z.pilot_attempt1,z.full,z.pilot_attempt1)
