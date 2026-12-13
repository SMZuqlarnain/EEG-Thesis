"""Combine Stage 2 verified and Stage 4 new per-subject cross-match metrics."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
subs=["YAC","YSL","YTL","YDR","YAG","YAK","YDG","YFR","YFS","YHS","YIS","YLS","YMD","YMS","YRH","YRK","YRP","YSD"]
rows=[]; verified=[]; missing=[]
for s in subs:
    p4=ROOT/"reports_v2/stage4/crossmatch"/s/"metrics.json"
    p2=ROOT/"reports_v2/stage2/subjects"/s/"metrics.json"
    p=p4 if p4.exists() else p2 if p2.exists() else None
    if p is None:
        missing.append(s); continue
    d=json.loads(p.read_text(encoding="utf-8-sig")); c=d.get("crossmatch",{})
    n=int(d.get("cache_rows",c.get("n_cache_rows",0)))
    k=int(d.get("source_keys",c.get("n_keys_matched",0)))
    mism=int(d.get("n_word_string_mismatches",len(d.get("word_string_mismatches",c.get("word_string_mismatches",[])))))
    same=c.get("offset_mean_correlations",{}).get("0",{}).get("mean_r")
    offsets=c.get("best_offset_counts",{})
    rate=c.get("match_rate_above_null_99th")
    verdict=d.get("verdict") or ("Case 1" if k==n and mism==0 and rate==1.0 and int(offsets.get("0",0))==n else "Case 4/3")
    if verdict=="Case 1": verified.append(s)
    rows.append((s,n,k,mism,same,rate,offsets,verdict,p.relative_to(ROOT).as_posix()))
lines=["# Stage 4 all-subject alignment verification","",
"Source/cache cross-match metrics combine the four Stage 2 reports and new Stage 4 per-subject reports. Correlation uses per-channel temporal demeaning and Pearson correlation; offsets −2…+2; exact ties prefer k=0. Nulls use 1,000 draws per group and the subject-specific protocol in each metrics JSON.","",
"| Subject | Cache rows | Matched source keys | Word mismatches | Same-key mean r | Match rate above null 99th | Best offset counts (−2,−1,0,+1,+2) | Verdict | Metrics source |","|---|---:|---:|---:|---:|---:|---|---|---|"]
for s,n,k,m,r,rate,off,v,p in rows:
    counts=tuple(int(off.get(str(i),0)) for i in [-2,-1,0,1,2])
    lines.append(f"| {s} | {n} | {k} | {m} | {r:.6f} | {rate:.3f} | {counts} | {v} | `{p}` |")
lines += ["",f"**Verified Case 1: {len(verified)}/18** ({', '.join(verified)}).", "",("Subjects still missing metrics: "+", ".join(missing)+".") if missing else "All 18 subjects have cross-match metrics.","",
"A Case 1 classification requires all cache keys to match source keys, no normalized word-string mismatch, same-key matching above the pooled null 99th percentile for all matched epochs, and k=0 preferred for all rows. Detailed sentence-key differences, word mismatches, null distributions, fixation-selection comparisons, and file checksums are retained in per-subject JSON and `download_manifest.md`."]
out=ROOT/"reports_v2/stage4/crossmatch_all.md"; out.write_text("\n".join(lines)+"\n",encoding="utf-8")
print(json.dumps({"verified":verified,"missing":missing,"n_metrics":len(rows)}))
