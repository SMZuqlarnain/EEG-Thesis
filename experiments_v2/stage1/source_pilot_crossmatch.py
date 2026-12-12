"""Inspect one ZuCo 2.0 v7.3 MAT file and cross-match it to cached epochs.

Read-only for inputs. Writes a reproducible config/metrics bundle under
reports_v2/stage1/pilot/<subject>/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import scipy
from scipy.signal import resample

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "data/source_pilot/resultsYAC_NR.mat"
DEFAULT_CACHE = ROOT / "data/zuco_eeg_dataset.h5"
OUT_ROOT = ROOT / "reports_v2/stage1/pilot"
SEED = 20261212


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def matlab_fields(obj) -> list[str]:
    raw = obj.attrs.get("MATLAB_fields")
    if raw is None:
        return []
    out = []
    for row in raw:
        if isinstance(row, (bytes, np.bytes_)):
            out.append(bytes(row).decode(errors="replace").rstrip("\x00"))
        else:
            out.append(b"".join(np.asarray(row).astype("S").tolist()).decode(errors="replace").rstrip("\x00"))
    return out


def deref(h5: h5py.File, ref):
    return h5[ref] if ref else None


def decode_matlab_char(h5: h5py.File, ref) -> str:
    obj = deref(h5, ref)
    if obj is None:
        return ""
    arr = np.asarray(obj)
    if arr.dtype.kind in "ui":
        return "".join(chr(int(c)) for c in arr.ravel(order="F") if int(c) != 0)
    if arr.dtype.kind in "SU":
        return "".join(x.decode(errors="replace") if isinstance(x, bytes) else str(x) for x in arr.ravel()).rstrip("\x00")
    return str(arr.squeeze())


def cell_refs(dataset) -> list:
    return [x for x in np.asarray(dataset).ravel(order="F")]


def cell_values(h5: h5py.File, dataset) -> list:
    vals = []
    for ref in cell_refs(dataset):
        obj = deref(h5, ref)
        vals.append(np.asarray(obj) if obj is not None else None)
    return vals


def scalar(h5: h5py.File, dataset, i: int, default=np.nan) -> float:
    refs = cell_refs(dataset)
    if i >= len(refs) or not refs[i]:
        return default
    obj = deref(h5, refs[i])
    try:
        return float(np.asarray(obj).squeeze())
    except (TypeError, ValueError):
        return default


def raw_segments(h5: h5py.File, dataset, i: int) -> list[np.ndarray]:
    refs = cell_refs(dataset)
    if i >= len(refs) or not refs[i]:
        return []
    outer = deref(h5, refs[i])
    if not isinstance(outer, h5py.Dataset):
        return []
    segments = []
    for ref in cell_refs(outer):
        if not ref:
            continue
        obj = deref(h5, ref)
        if isinstance(obj, h5py.Dataset) and obj.dtype != h5py.ref_dtype:
            a = np.asarray(obj, dtype=np.float32)
            if a.ndim == 2 and a.size:
                segments.append(a)
    return segments


def norm_word(s: str) -> str:
    s = s.strip().lower().replace("’", "'").replace("‘", "'")
    return s.strip(string.punctuation + '"`')


def source_inventory(path: Path, eeg_sentences: set[int] | None = None):
    subject = path.stem.replace("results", "").replace("_NR", "")
    sentences: dict[int, list[dict]] = {}
    sentence_text: dict[int, str] = {}
    sentence_fixations: dict[int, int] = {}
    metadata_terms = []
    raw_container_n = 0
    raw_words_n = 0
    word_fixation_sum = 0.0
    raw_segment_shapes = Counter()
    with h5py.File(path, "r") as h5:
        sd = h5["sentenceData"]
        sd_fields = matlab_fields(sd)
        n_sent = sd["content"].shape[0]
        allfix_first = deref(h5, sd["allFixations"][0, 0])
        fixation_fields = list(allfix_first.keys()) if isinstance(allfix_first, h5py.Group) else []
        for i in range(n_sent):
            if i % 25 == 0:
                print(f"Source metadata: sentence {i}/{n_sent}", flush=True)
            sentence_text[i] = decode_matlab_char(h5, sd["content"][i, 0])
            fx = deref(h5, sd["allFixations"][i, 0])
            sentence_fixations[i] = int(fx["duration"].size) if isinstance(fx, h5py.Group) and "duration" in fx else 0
            wg = deref(h5, sd["word"][i, 0])
            if not isinstance(wg, h5py.Group):
                sentences[i] = []
                continue
            content = wg["content"]
            entries = []
            for wi, ref in enumerate(cell_refs(content)):
                word = decode_matlab_char(h5, ref)
                raw_ref = cell_refs(wg["rawEEG"])[wi]
                if raw_ref:
                    raw_outer = deref(h5, raw_ref)
                    raw_refs = cell_refs(raw_outer) if isinstance(raw_outer, h5py.Dataset) else []
                    raw_container_n += sum(bool(x) for x in raw_refs)
                    raw_words_n += int(any(bool(x) for x in raw_refs))
                else:
                    raw_refs = []
                raw_present = any(bool(x) for x in raw_refs)
                eegs = raw_segments(h5, wg["rawEEG"], wi) if eeg_sentences is None or i in eeg_sentences else []
                for seg in eegs:
                    raw_segment_shapes[str(tuple(seg.shape))] += 1
                nfix = scalar(h5, wg["nFixations"], wi, 0.0)
                word_fixation_sum += nfix
                positions = scalar(h5, wg["fixPositions"], wi, np.nan)
                fields = {}
                for f in ("FFD", "SFD", "TRT", "GD", "GPT"):
                    fields[f] = scalar(h5, wg[f], wi, np.nan) if f in wg else np.nan
                entries.append({"word_id": wi, "word": word, "norm": norm_word(word),
                                "n_fixations": nfix, "fix_position": positions,
                                "raw_present": raw_present, "raw_segments": eegs, "measure": fields})
            sentences[i] = entries
        # Search explicit metadata only in named root/struct attributes and fields.
        tokens = re.compile(r"sample.?rate|sampling|\bsfreq\b|\bfs\b|filter|unit|channel", re.I)
        for name, obj in h5.items():
            if name == "#refs#":
                continue
            for attr, value in obj.attrs.items():
                if tokens.search(str(attr)):
                    metadata_terms.append({"where": name, "attribute": str(attr), "value": str(value)})
        word_group = deref(h5, sd["word"][0, 0])
        word_fields = matlab_fields(word_group) if isinstance(word_group, h5py.Group) else []
        first_raw = sentences.get(0, [{}])[0].get("raw_segments", [])
        first_raw_shape = list(first_raw[0].shape) if first_raw else None
        first_raw_dtype = str(first_raw[0].dtype) if first_raw else None
        raw_data_obj = deref(h5, sd["rawData"][0, 0])
        raw_data_shape = list(raw_data_obj.shape) if isinstance(raw_data_obj, h5py.Dataset) else None
        root_keys = list(h5.keys())
    inventory = {
        "subject": subject, "root_keys": root_keys, "top_level_fields": sd_fields,
        "word_level_fields": word_fields, "n_sentences": n_sent,
        "n_source_words": sum(map(len, sentences.values())),
        "n_fixations_from_allFixations": int(sum(sentence_fixations.values())),
        "sum_word_level_nFixations": int(word_fixation_sum),
        "n_words_nfix_gt0": int(sum(w["n_fixations"] > 0 for ws in sentences.values() for w in ws)),
        "n_words_rawEEG_present": int(raw_words_n),
        "n_rawEEG_segments": int(raw_container_n), "rawEEG_segment_shapes_in_cached_sentences": dict(raw_segment_shapes),
        "rawEEG_first_word_segment_shape_samples_by_channels": first_raw_shape,
        "rawEEG_first_word_dtype": first_raw_dtype, "sentence_rawData_first_shape": raw_data_shape,
        "allFixations_fields": fixation_fields, "sampling_rate_units_filter_metadata_hits": metadata_terms,
        "sampling_rate": "unverified: no explicit sampling-rate field found in top-level metadata or struct attributes",
        "channel_count": first_raw_shape[1] if first_raw_shape else None,
    }
    segment_lengths=[]
    for shape,count in raw_segment_shapes.items():
        dims=tuple(int(x.strip()) for x in shape.strip("()").split(","))
        if len(dims)==2 and dims[1]==105 and dims[0]>1:
            segment_lengths.extend([dims[0]]*count)
    inventory["rawEEG_valid_segment_count_in_cached_sentences"]=len(segment_lengths)
    inventory["rawEEG_segment_length_samples_summary_in_cached_sentences"]={
        "min":int(np.min(segment_lengths)) if segment_lengths else None,
        "median":float(np.median(segment_lengths)) if segment_lengths else None,
        "max":int(np.max(segment_lengths)) if segment_lengths else None,
        "n_shorter_than_250":int(np.sum(np.asarray(segment_lengths)<250)),
        "n_at_least_250":int(np.sum(np.asarray(segment_lengths)>=250)),
    }
    return subject, sentences, sentence_text, sentence_fixations, inventory


def load_cache(path: Path, subject: str):
    with h5py.File(path, "r") as f:
        subs = np.asarray([x.decode(errors="replace") if isinstance(x, bytes) else str(x) for x in f["subject"][:]]).astype(str)
        idx = np.flatnonzero(np.char.strip(subs) == subject)
        records = []
        # Read EEG in one contiguous slice to avoid decompressing the same
        # HDF5 chunks thousands of times via single-row reads.
        eeg_block = np.asarray(f["eeg"][int(idx[0]):int(idx[-1])+1], dtype=np.float32) if len(idx) else np.empty((0,105,250),np.float32)
        for offset, i in enumerate(idx):
            word = f["word"][i]
            if isinstance(word, bytes): word = word.decode(errors="replace")
            records.append({"row": int(i), "sentence_id": int(f["sentence_id"][i]), "word_id": int(f["word_id"][i]),
                            "word": str(word), "norm": norm_word(str(word)),
                            "eeg": eeg_block[offset]})
    return records


def transform(src_samples_channels: np.ndarray, mode: str) -> np.ndarray:
    a = np.asarray(src_samples_channels, dtype=np.float32).T
    if mode == "resample":
        out = resample(a, 250, axis=1).astype(np.float32)
    elif mode == "crop_start":
        if a.shape[1] < 250: return np.pad(a, ((0, 0), (0, 250-a.shape[1])), mode="constant")
        out = a[:, :250]
    elif mode == "crop_center":
        if a.shape[1] < 250:
            pad = 250-a.shape[1]
            out = np.pad(a, ((0,0),(pad//2,pad-pad//2)), mode="constant")
        else:
            j=(a.shape[1]-250)//2; out=a[:,j:j+250]
    else:
        raise ValueError(mode)
    out -= out.mean(axis=1, keepdims=True)
    return out


def channel_corr(a: np.ndarray, b: np.ndarray) -> float:
    # Both arrays are channel x time. Cache loader removes each channel's time mean.
    if a.shape != b.shape:
        return np.nan
    a = a - a.mean(axis=1, keepdims=True); b=b-b.mean(axis=1,keepdims=True)
    am=a.std(axis=1); bm=b.std(axis=1)
    ok=(am>1e-8)&(bm>1e-8)
    if not np.any(ok): return np.nan
    ac=a[ok]/am[ok,None]; bc=b[ok]/bm[ok,None]
    return float(np.clip(np.mean(np.sum(ac*bc,axis=1)/a.shape[1]),-1.0,1.0))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,default=DEFAULT_SOURCE)
    ap.add_argument("--cache",type=Path,default=DEFAULT_CACHE)
    ap.add_argument("--null-draws",type=int,default=1000)
    ap.add_argument("--seed",type=int,default=SEED)
    args=ap.parse_args(); rng=np.random.default_rng(args.seed)
    subject=args.source.stem.replace("results", "").replace("_NR", "")
    cache=load_cache(args.cache,subject)
    needed_sentences={r["sentence_id"] for r in cache}
    subject, source, sentence_text, sentence_fix, inv=source_inventory(args.source,needed_sentences)
    out=OUT_ROOT/subject; out.mkdir(parents=True,exist_ok=True)
    source_keys={(sid,w["word_id"]):w for sid,words in source.items() for w in words}
    cache_keys={(r["sentence_id"],r["word_id"]):r for r in cache}
    cache_sents=set(r["sentence_id"] for r in cache); src_sents=set(source)
    matched=[]; string_matches=0; string_mismatches=[]; row_missing=[]
    for key,r in cache_keys.items():
        w=source_keys.get(key)
        if w is None:
            row_missing.append({"sentence_id":key[0],"word_id":key[1],"cache_word":r["word"]}); continue
        same=r["norm"]==w["norm"]
        string_matches+=int(same)
        if not same: string_mismatches.append({"sentence_id":key[0],"word_id":key[1],"cache_word":r["word"],"source_word":w["word"]})
        matched.append((key,r,w,same))
    keyed_with_eeg=[x for x in matched if x[2]["raw_segments"]]
    segs=[(sid,wi,j,a) for sid,words in source.items() for wi,w in enumerate(words) for j,a in enumerate(w["raw_segments"])]
    sent_count_src=Counter(sid for sid,ws in source.items() if ws)
    sent_count_cache=Counter(r["sentence_id"] for r in cache)
    sentence_table=[{"sentence_id":i,"source_words":len(source.get(i,[])),"source_fixations":sentence_fix.get(i,0),"cached_rows":sent_count_cache.get(i,0)} for i in sorted(src_sents|cache_sents)]
    measures={"any_fixation":sum(w["n_fixations"]>0 for ws in source.values() for w in ws),
              "FFD_gt0":sum(w["measure"]["FFD"]>0 for ws in source.values() for w in ws),
              "GD_gt0":sum(w["measure"]["GD"]>0 for ws in source.values() for w in ws),
              "rawEEG_present":inv["n_words_rawEEG_present"]}
    measures["cache_rows"]=len(cache)
    # For each justified transformation, compare the best source fixation segment
    # at each word offset for every keyed cache epoch.
    modes=["resample","crop_start","crop_center"]
    evals={}; mode_rows={}
    for mode in modes:
        offset_rows={k:[] for k in [-2,-1,0,1,2]}; offset_lengths={k:[] for k in [-2,-1,0,1,2]}; best_offsets=[]; tested=0
        for key,cr,w,_ in keyed_with_eeg:
            target=cr["eeg"]
            if target.shape!=(105,250): continue
            row_scores={}
            for k in [-2,-1,0,1,2]:
                cand=source_keys.get((key[0],key[1]+k))
                if not cand or not cand["raw_segments"]: continue
                rs=[]
                for seg in cand["raw_segments"]:
                    if seg.shape[1]!=target.shape[0]: continue
                    try: z=transform(seg,mode)
                    except Exception: continue
                    corr=channel_corr(target,z)
                    if np.isfinite(corr): rs.append((corr,int(seg.shape[0])))
                if rs:
                    winning_corr,winning_length=max(rs,key=lambda x:x[0])
                    row_scores[k]=winning_corr
                    offset_rows[k].append(winning_corr)
                    offset_lengths[k].append(winning_length)
            if row_scores:
                tested+=1; best_offsets.append(max(row_scores,key=row_scores.get))
        mode_rows[mode]=offset_rows
        offset_summary={}
        for k,values in offset_rows.items():
            if values:
                v=np.asarray(values); boot=np.mean(v[rng.integers(0,len(v),(2000,len(v)))],axis=1)
                offset_summary[str(k)]={"n_epochs":len(v),"mean_r":float(v.mean()),
                    "median_r":float(np.median(v)),"95_bootstrap_ci_mean_r":[float(np.quantile(boot,.025)),float(np.quantile(boot,.975))],
                    "quantiles_r":{str(q):float(np.quantile(v,q)) for q in [0,.05,.25,.5,.75,.95,1]},
                    "winning_source_segment_samples":{"min":int(np.min(offset_lengths[k])),"median":float(np.median(offset_lengths[k])),
                        "max":int(np.max(offset_lengths[k])),"n_shorter_than_250":int(np.sum(np.asarray(offset_lengths[k])<250)),
                        "n_at_least_250":int(np.sum(np.asarray(offset_lengths[k])>=250))}}
            else: offset_summary[str(k)]={"n_epochs":0,"mean_r":None}
        evals[mode]={"per_offset_best_segment_per_epoch":offset_summary,
                     "best_offset_counts":{str(k):int(Counter(best_offsets).get(k,0)) for k in [-2,-1,0,1,2]},
                     "n_cached_epochs_with_any_candidate":tested,
                     "k0_mean_r":offset_summary["0"]["mean_r"]}
    best_mode=max(modes,key=lambda m:evals[m]["k0_mean_r"] if evals[m]["k0_mean_r"] is not None else -999)
    # Separate source nulls: another word within-sentence and another sentence.
    null_by_group={"other_word_same_sentence":[],"other_sentence_same_subject":[]}
    valid_cache=[(key,cr) for key,cr,w,_ in keyed_with_eeg if cr["eeg"].shape==(105,250)]
    for draw in range(args.null_draws):
        if not valid_cache or not segs: break
        key,cr=valid_cache[int(rng.integers(len(valid_cache)))]
        for group in null_by_group:
            if group=="other_word_same_sentence": pool=[s for s in segs if s[0]==key[0] and s[1]!=key[1] and s[3].shape[1]==105]
            else: pool=[s for s in segs if s[0]!=key[0] and s[3].shape[1]==105]
            if not pool: continue
            sid,wi,j,a=pool[int(rng.integers(len(pool))) ]
            if a.shape[1]!=105: continue
            corr=channel_corr(cr["eeg"],transform(a,best_mode))
            if np.isfinite(corr): null_by_group[group].append(corr)
    all_null=[x for vs in null_by_group.values() for x in vs]
    null99=float(np.quantile(all_null,.99)) if all_null else None
    # Match rate based on max correlation among same sentence offsets, evaluated at chosen mode.
    chosen=[]; per_offset_selected=mode_rows[best_mode]
    for key,cr,w,_ in keyed_with_eeg:
        rs=[]
        for k in [-2,-1,0,1,2]:
            cand=source_keys.get((key[0],key[1]+k))
            if not cand:continue
            for a in cand["raw_segments"]:
                if a.shape[1]==105:
                    q=channel_corr(cr["eeg"],transform(a,best_mode))
                    if np.isfinite(q):rs.append((q,k))
        if rs:
            q,k=max(rs,key=lambda x:x[0]); chosen.append({"key":list(key),"corr":q,"offset":k,"above_null99":q>null99 if null99 is not None else None})
    match_rate=float(np.mean([x["above_null99"] for x in chosen])) if chosen and null99 is not None else None
    offset_counts={str(k):sum(x["offset"]==k for x in chosen) for k in [-2,-1,0,1,2]}
    case1=(match_rate is not None and match_rate>=0.95 and len(chosen)>0 and
           offset_counts["0"]==len(chosen) and evals[best_mode]["per_offset_best_segment_per_epoch"]["0"]["mean_r"]>null99)
    # Row counts by possible source selection rules.
    selection_keys={
        "source_all_words":{(sid,w["word_id"]) for sid,ws in source.items() for w in ws},
        "source_nFixations_gt0":{(sid,w["word_id"]) for sid,ws in source.items() for w in ws if w["n_fixations"]>0},
        "source_FFD_gt0":{(sid,w["word_id"]) for sid,ws in source.items() for w in ws if w["measure"]["FFD"]>0},
        "source_GD_gt0":{(sid,w["word_id"]) for sid,ws in source.items() for w in ws if w["measure"]["GD"]>0},
        "source_rawEEG_present":{(sid,w["word_id"]) for sid,ws in source.items() for w in ws if w["raw_present"]},
    }
    count_rules={name:{"n_source_keys":len(keys),"n_cache_keys_intersection":len(keys&set(cache_keys)),
                       "cache_keys_not_in_rule":len(set(cache_keys)-keys),"rule_keys_missing_from_cache":len(keys-set(cache_keys))}
                 for name,keys in selection_keys.items()}
    for name,keys in selection_keys.items():
        count_rules[name]["missing_source_keys_first_20"]=[list(k) for k in sorted(keys-set(cache_keys))[:20]]
    count_rules["cache_rows"]={"n":len(cache)}
    config={"python_version":sys.version,"h5py_version":h5py.__version__,"numpy_version":np.__version__,"scipy_version":scipy.__version__,
            "source_path":str(args.source.relative_to(ROOT)),"osf_project":"https://osf.io/2urht/",
            "osf_file_id":"6g23c","osf_node_file_id":"5dd7ee02fbde36000c8f5645",
            "osf_listed_size_bytes":1340390157,"source_sha256":sha256(args.source),"cache_path":str(args.cache.relative_to(ROOT)),
            "subject":subject,"seed":args.seed,"null_draws_requested":args.null_draws,
            "word_normalization":"lowercase, normalize curly apostrophe, strip leading/trailing ASCII punctuation",
            "source_candidate_transforms":{"resample":"Fourier resample each channel to 250 points",
                "crop_start":"take first 250 time samples or zero-pad at end",
                "crop_center":"center crop to 250 or symmetric zero-pad"},
            "correlation":"mean Pearson correlation across 105 corresponding channels after per-channel temporal demeaning",
            "offsets_words":[-2,-1,0,1,2],"channel_order":"stored order; no blind channel permutation search"}
    metrics={"inventory":inv,"counts":count_rules,"n_cached_rows_for_subject":len(cache),
        "n_cache_sentence_ids":len(cache_sents),"n_source_sentence_ids":len(src_sents),
        "cache_sentence_ids_missing_from_source":sorted(cache_sents-src_sents),
        "source_sentence_ids_without_cache":sorted(src_sents-cache_sents),"sentence_counts":sentence_table,
        "n_cached_keys_with_source_word_key":len(matched),"n_word_string_equal_normalized":string_matches,
        "word_string_match_fraction":string_matches/len(matched) if matched else None,
        "word_string_mismatches":string_mismatches,"cache_keys_missing_in_source":row_missing,
        "selection_rule_counts":count_rules,"transform_results":evals,"selected_transform_by_k0_mean":"exploratory only; max per-epoch k=0 correlation",
        "best_transform":best_mode,"null_source_segments":{group:{"n":len(v),"mean":float(np.mean(v)) if v else None,
            "95_range":[float(np.quantile(v,.025)),float(np.quantile(v,.975))] if v else None,
            "99th_percentile":float(np.quantile(v,.99)) if v else None} for group,v in null_by_group.items()},
        "pooled_source_null_99th_percentile":null99,
        "null_limitation":"one source participant only; source segments from other subjects are unavailable",
        "best_candidate_offset_counts":offset_counts,"n_best_match_tested":len(chosen),"match_rate_above_null99":match_rate,
        "alignment_verdict":{"case":"Case 1" if case1 else "No Case 1; inspect evidence before assigning another case",
            "scope":subject,"criterion":"at least 95% of candidate epochs above pooled source-null 99th percentile, every best offset k=0, and mean k=0 correlation above that threshold",
            "physical_sampling_rate":"unverified","physical_epoch_duration":"unverified"},
        "best_candidate_details":chosen,"channel_order_test":"No alternate channel map tested; no verified channel labels/order mapping in input",
        "estimated_fs_window":"not estimated unless match is near-exact; see report verdict"}
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding="utf-8")
    report={"subject":subject,"inventory":inv,"metrics":metrics,"config":config}
    print(json.dumps({"subject":subject,"inventory_counts":{k:inv[k] for k in ["n_sentences","n_source_words","n_fixations_from_allFixations","n_words_nfix_gt0","n_words_rawEEG_present","n_rawEEG_segments","channel_count","rawEEG_first_word_segment_shape_samples_by_channels"]},
       "cache_rows":len(cache),"word_match_fraction":metrics["word_string_match_fraction"],"n_matched":len(matched),"transform_results":evals,"best_mode":best_mode,"null99":null99,"match_rate":match_rate,"offset_counts":offset_counts},indent=2),flush=True)


if __name__=="__main__": main()
