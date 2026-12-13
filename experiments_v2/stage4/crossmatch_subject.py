"""Stage 4 per-subject source/cache verification; reads source and cache only."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments_v2/stage2"))
from stage2_lib import load_source, load_cache_subject, crop_pad, mean_channel_corr, norm_word
from audit_timing_padding import crossmatch, row_rule_match, source_rules, normalized_segments

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("subject")
    ap.add_argument("--null-draws",type=int,default=1000)
    ap.add_argument("--seed",type=int,default=20261213)
    args=ap.parse_args()
    src=ROOT/"data/source_pilot"/f"results{args.subject}_NR.mat"
    if not src.exists(): raise FileNotFoundError(src)
    subject,words,inventory=load_source(src,read_raw=True,read_bands=False)
    rows=load_cache_subject(subject,read_eeg=True)
    keys={(r["sentence_id"],r["word_id"]) for r in rows}
    keyed=[(r,words.get((r["sentence_id"],r["word_id"]))) for r in rows]
    mismatches=[{"sentence_id":r["sentence_id"],"word_id":r["word_id"],"cache":r["word"],"source":w["word"]}
                for r,w in keyed if w is not None and norm_word(r["word"])!=w["norm"]]
    cm=crossmatch(rows,words,args.seed,args.null_draws)
    selection=row_rule_match(rows,words)
    rules=source_rules(words,keys)
    # Sentence IDs whose key sets disagree, retained explicitly for auditing.
    src_by={}; cache_by={}
    for s,w in words: src_by.setdefault(s,set()).add(w)
    for s,w in keys: cache_by.setdefault(s,set()).add(w)
    sentence_table=[{"sentence_id":s,"source_words":len(src_by.get(s,set())),"cache_rows":len(cache_by.get(s,set())),
                     "missing_cache_word_ids":sorted(src_by.get(s,set())-cache_by.get(s,set())),
                     "missing_source_word_ids":sorted(cache_by.get(s,set())-src_by.get(s,set()))}
                    for s in sorted(set(src_by)|set(cache_by)) if src_by.get(s,set())!=cache_by.get(s,set())]
    metrics={"subject":subject,"source_file":src.name,"source_bytes":src.stat().st_size,
             "inventory":inventory,"cache_rows":len(rows),"source_words":len(words),
             "source_keys":len(keys & set(words)),"cache_keys_without_source":len(keys-set(words)),
             "source_keys_without_cache":len(set(words)-keys),"sentence_key_mismatches":sentence_table,
             "word_string_mismatches":mismatches,"source_selection_rules":rules,
             "fixation_selection_correlations":selection,"crossmatch":cm,
             "verdict":"Case 1" if cm["match_rate_above_null_99th"]==1.0 and cm["best_offset_counts"].get("0")==len(rows) and not mismatches else "Case 4/3; inspect details"}
    out=ROOT/"reports_v2/stage4/crossmatch"/subject; out.mkdir(parents=True,exist_ok=True)
    config={"seed":args.seed,"null_draws_per_group":args.null_draws,"offsets":[-2,-1,0,1,2],"tie_rule":"prefer k=0 on correlations equal within 1e-12",
            "normalization":"per-channel temporal demeaning before Pearson correlation","source_loader":"stage2_lib.load_source(read_raw=True,read_bands=False)"}
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False),encoding="utf-8")
    (out/"report.md").write_text(f"# {subject} source/cache verification\n\nVerdict: **{metrics['verdict']}**.\n\nRows: {len(rows)}; source words: {len(words)}; matched keys: {cm['n_keys_matched']}; word-string mismatches: {len(mismatches)}.\n\nMean same-key correlation: {cm['offset_mean_correlations'].get('0',{}).get('mean_r')}; match rate above pooled null 99th percentile: {cm['match_rate_above_null_99th']}; best-offset counts: `{cm['best_offset_counts']}`.\n\nThe raw fixation-selection comparison is in `metrics.json`.\n",encoding="utf-8")
    print(json.dumps({"subject":subject,"rows":len(rows),"mean_samekey_r":cm["offset_mean_correlations"].get("0",{}).get("mean_r"),"match_rate":cm["match_rate_above_null_99th"],"best_offsets":cm["best_offset_counts"],"verdict":metrics["verdict"]}),flush=True)
if __name__=="__main__": main()
