"""Cross-subject duration-only controls from cache-visible zero padding."""
from __future__ import annotations

import json
import string
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, r2_score

from stage2_lib import ROOT, SOURCE_DIR, load_source, norm_word, sentence_partitions

ALPHAS=[0.1,1,10,100,1000,10000,100000,1000000]
SEED=20261213


def rank_metrics(scores, ytrue, classes, freq_order=None):
    order=np.argsort(-scores,axis=1)
    labels=np.asarray(classes,dtype=object)[order]
    out=[]
    for true,pred in zip(ytrue,labels):
        ix=np.flatnonzero(pred==true)
        out.append(1.0/(int(ix[0])+1) if len(ix) else 0.0)
    return {"top1":float(np.mean([true==pred[0] for true,pred in zip(ytrue,labels)])),
            "top5":float(np.mean([true in pred[:5] for true,pred in zip(ytrue,labels)])),
            "mrr":float(np.mean(out)),"n":len(ytrue)}


def main():
    # The cache contains zeros after the pre-padding segment. Counting the
    # last nonzero sample gives L for short rows and a right-censored value 250
    # for rows that were truncated or filled to the window.
    rows=[]
    with h5py.File(ROOT/"data/zuco_eeg_dataset.h5","r") as h5:
        eeg=h5["eeg"]; n=len(eeg)
        subs=[x.decode(errors="replace").strip() if isinstance(x,bytes) else str(x).strip() for x in h5["subject"][:]]
        sids=np.asarray(h5["sentence_id"][:],dtype=int); wids=np.asarray(h5["word_id"][:],dtype=int)
        words=[x.decode(errors="replace") if isinstance(x,bytes) else str(x) for x in h5["word"][:]]
        lens=np.zeros(n,dtype=np.int16)
        block=256
        for st in range(0,n,block):
            arr=np.asarray(eeg[st:min(st+block,n)])
            valid=np.any(arr!=0,axis=1)
            for j,mask in enumerate(valid):
                ix=np.flatnonzero(mask)
                lens[st+j]=int(ix[-1]+1) if len(ix) else 0
        for i in range(n):
            word=norm_word(words[i])
            rows.append({"subject":subs[i],"sentence_id":int(sids[i]),"word_id":int(wids[i]),
                "word":word,"length":len(words[i]),"first":int(wids[i]==0),
                "L_visible":int(lens[i])})
    split=json.loads((ROOT/"results/subject_split.json").read_text(encoding="utf-8"))
    train=np.asarray([i for i,r in enumerate(rows) if r["subject"] in split["train"]])
    val=np.asarray([i for i,r in enumerate(rows) if r["subject"] in split["validation"]])
    test=np.asarray([i for i,r in enumerate(rows) if r["subject"] in split["test"]])
    x=np.asarray([[r["L_visible"]] for r in rows],dtype=float)
    yl=np.asarray([r["length"] for r in rows],float); yf=np.asarray([r["first"] for r in rows],int)
    # Validation-only alpha selection for the two scalar prediction tasks.
    best_reg=max(ALPHAS,key=lambda a:r2_score(yl[val],Ridge(alpha=a).fit(x[train],yl[train]).predict(x[val])))
    reg=Ridge(alpha=best_reg).fit(x[train],yl[train]); pred=reg.predict(x[test])
    best_cls=max(ALPHAS,key=lambda a:balanced_accuracy_score(yf[val],RidgeClassifier(alpha=a,class_weight="balanced").fit(x[train],yf[train]).predict(x[val])))
    cls=RidgeClassifier(alpha=best_cls,class_weight="balanced").fit(x[train],yf[train]); pred_first=cls.predict(x[test])
    # Word-identity ranking among words present in training; unknown test words
    # are excluded and counted explicitly.
    counts=Counter(rows[i]["word"] for i in train); classes=sorted(counts)
    cls2=np.asarray(classes,dtype=object)
    itrain=np.asarray([i for i in train if rows[i]["word"] in counts])
    ival=np.asarray([i for i in val if rows[i]["word"] in counts])
    itest=np.asarray([i for i in test if rows[i]["word"] in counts])
    yword=np.asarray([r["word"] for r in rows],dtype=object)
    best_id=None; best_mrr=-1
    for a in ALPHAS:
        m=RidgeClassifier(alpha=a).fit(x[itrain],yword[itrain]); dec=m.decision_function(x[ival])
        if dec.ndim==1: dec=np.column_stack([-dec,dec])
        score=rank_metrics(dec,yword[ival],m.classes_)["mrr"]
        if score>best_mrr:best_mrr=score;best_id=a
    idm=RidgeClassifier(alpha=best_id).fit(x[itrain],yword[itrain]); dtest=idm.decision_function(x[itest])
    if dtest.ndim==1:dtest=np.column_stack([-dtest,dtest])
    identity=rank_metrics(dtest,yword[itest],idm.classes_)
    prior_order=[w for w,_ in counts.most_common()]
    prior_pos={w:i for i,w in enumerate(prior_order)}
    prior={"top1":float(np.mean([prior_pos[w]<1 for w in yword[itest]])),
        "top5":float(np.mean([prior_pos[w]<5 for w in yword[itest]])),
        "mrr":float(np.mean([1/(prior_pos[w]+1) for w in yword[itest]])),"n":len(itest)}
    # Within-subject duration-only comparators for the band feasibility probe.
    stop=set((ROOT/"reports_v2/stopwords_english.txt").read_text(encoding="utf-8").lower().split())
    within={}
    for subject in ("YAC","YSL","YTL","YDR"):
        ix=[i for i,r in enumerate(rows) if r["subject"]==subject]
        rr=[rows[i] for i in ix]; part_s=sentence_partitions([r["sentence_id"] for r in rr])
        part={k:np.asarray([j for j,r in enumerate(rr) if r["sentence_id"] in set(v)],dtype=int) for k,v in part_s.items()}
        xx=np.asarray([[r["L_visible"]] for r in rr],float)
        ll=np.asarray([r["length"] for r in rr],float); first=np.asarray([r["first"] for r in rr],int)
        cont=np.asarray([int(r["word"] not in stop) for r in rr],int)
        tr,va,te=[part[k] for k in ("train","validation","test")]
        a_len=max(ALPHAS,key=lambda a:r2_score(ll[va],Ridge(alpha=a).fit(xx[tr],ll[tr]).predict(xx[va])))
        ml=Ridge(alpha=a_len).fit(xx[tr],ll[tr]); lp=ml.predict(xx[te])
        task_out={"n":len(rr),"word_length":{"selected_alpha":a_len,"test_r2":float(r2_score(ll[te],lp)),
            "train_mean_baseline_r2":float(r2_score(ll[te],np.repeat(ll[tr].mean(),len(te))))}}
        for name,yy in (("first_word",first),("content_vs_function",cont)):
            aa=max(ALPHAS,key=lambda a:balanced_accuracy_score(yy[va],RidgeClassifier(alpha=a,class_weight="balanced").fit(xx[tr],yy[tr]).predict(xx[va])))
            mm=RidgeClassifier(alpha=aa,class_weight="balanced").fit(xx[tr],yy[tr]); pp=mm.predict(xx[te])
            task_out[name]={"selected_alpha":aa,"test_balanced_accuracy":float(balanced_accuracy_score(yy[te],pp)),"chance":0.5}
        counts_s=Counter(rr[int(j)]["word"] for j in tr)
        cands=[]; ws=sorted(counts_s)
        for ii,a in enumerate(ws):
            for b in ws[ii+1:]:
                ca,cb=counts_s[a],counts_s[b]; ratio=max(ca,cb)/min(ca,cb)
                if min(ca,cb)>=5 and ratio<=1.25:cands.append((abs(np.log(ca/cb)),-(ca+cb),a,b))
        if cands:
            _,_,wa,wb=sorted(cands)[0]
            pidx=np.asarray([j for j,r in enumerate(rr) if r["word"] in (wa,wb)])
            pr=[rr[j] for j in pidx]; px=xx[pidx]; py=np.asarray([int(r["word"]==wb) for r in pr],int)
            ppart={k:np.asarray([j for j,r in enumerate(pr) if r["sentence_id"] in set(v)],dtype=int) for k,v in part_s.items()}
            pt, pv, pe=[ppart[k] for k in ("train","validation","test")]
            ap=max(ALPHAS,key=lambda a:balanced_accuracy_score(py[pv],RidgeClassifier(alpha=a,class_weight="balanced").fit(px[pt],py[pt]).predict(px[pv])))
            pm=RidgeClassifier(alpha=ap,class_weight="balanced").fit(px[pt],py[pt]); pp=pm.predict(px[pe])
            task_out["matched_frequency_pair"]={"words":[wa,wb],"train_counts":[counts_s[wa],counts_s[wb]],
                "test_balanced_accuracy":float(balanced_accuracy_score(py[pe],pp)),"prior_balanced_accuracy":0.5,
                "n_test":len(pe),"selected_alpha":ap}
        within[subject]=task_out
    # Verify visible length proxy against source segments for available subjects.
    proxy_checks={}
    for subject in ("YAC","YSL","YTL","YDR"):
        _,source,_=load_source(SOURCE_DIR/f"results{subject}_NR.mat",read_raw=True,read_bands=False)
        cached=[r for r in rows if r["subject"]==subject]
        source_l={k:(len(w["raw_segments"][0]) if w["raw_segments"] else None) for k,w in source.items()}
        pairs=[(r["L_visible"],source_l.get((r["sentence_id"],r["word_id"]))) for r in cached]
        valid=[(a,b) for a,b in pairs if b is not None]
        proxy_checks[subject]={"n":len(valid),"exact_after_censoring_at_250":float(np.mean([a==min(b,250) for a,b in valid])),
            "uncensored_rows_le_250":int(sum(b is not None and b<=250 for _,b in valid)),
            "uncensored_exact_rate":float(np.mean([a==b for a,b in valid if b is not None and b<=250]))}
    config={"seed":SEED,"split_file":"results/subject_split.json","features":["L_visible=last time sample with any nonzero cache EEG; right-censored at 250"],
        "alphas":ALPHAS,"note":"Training/validation/test use participant-disjoint v2 split. Proxy is validated against source for four available subjects; other subjects' durations are not source-verified."}
    metrics={"config":config,"split":split,"n_rows":len(rows),"visible_length_quantiles":{str(q):float(np.quantile(lens,q)) for q in [0,.05,.25,.5,.75,.95,1]},
        "proxy_checks":proxy_checks,"within_subject_duration_only":within,
        "test":{"subjects":split["test"],"n_rows":len(test),
            "word_length":{"selected_alpha":best_reg,"r2":float(r2_score(yl[test],pred)),"train_mean_baseline_r2":float(r2_score(yl[test],np.repeat(yl[train].mean(),len(test))))},
            "first_word":{"selected_alpha":best_cls,"balanced_accuracy":float(balanced_accuracy_score(yf[test],pred_first)),"chance":0.5},
            "word_identity":{"selected_alpha":best_id,"ridge_duration_only":identity,"training_frequency_prior":prior,
                "candidate_vocabulary_size":len(classes),"n_test_unknown_to_train":int(len(test)-len(itest))}}}
    out=ROOT/"reports_v2/stage2/duration_only";out.mkdir(parents=True,exist_ok=True)
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics["test"],indent=2),flush=True)


if __name__=="__main__":main()
