"""Inspect v7.3 MATLAB EEG band fields and their empty/missing encodings."""
import json,re
from collections import Counter,defaultdict
from pathlib import Path
import h5py,numpy as np
from stage2_lib import ROOT,SOURCE_DIR,deref,matlab_fields,refs,scalar_cell

SUBJECTS=["YAC","YSL","YTL","YDR"]
PAT=re.compile(r"(?:FFD|SFD|GD|GPT|TRT)_(?:t1|t2|a1|a2|b1|b2|g1|g2)(?:_diff)?$")

def main():
    result={}
    for subject in SUBJECTS:
        p=SOURCE_DIR/f"results{subject}_NR.mat"
        with h5py.File(p,"r") as h5:
            sd=h5["sentenceData"]; schema=None; totals=defaultdict(lambda:{"empty_fixed":0,"empty_unfixated":0,"numeric_fixed":0,"numeric_unfixated":0,"shapes":Counter(),"dtypes":Counter(),"nan_values":0,"zero_values":0,"total_values":0})
            n_sent=sd["word"].shape[0]; n_words=0; n_fix=0; n_unfix=0
            for si in range(n_sent):
                wg=deref(h5,sd["word"][si,0])
                if not isinstance(wg,h5py.Group):continue
                if schema is None: schema=[x for x in matlab_fields(wg) if PAT.fullmatch(x)]
                for name in schema:
                    if name not in wg: continue
                    ds=wg[name]
                    for wi,ref in enumerate(refs(ds)):
                        if not ref:continue
                        n_words+=int(name==schema[0])
                        nfix=scalar_cell(h5,wg["nFixations"],wi,0.0)>0
                        n_fix+=int(name==schema[0] and nfix);n_unfix+=int(name==schema[0] and not nfix)
                        obj=deref(h5,ref); q=totals[name]
                        if not isinstance(obj,h5py.Dataset):continue
                        if "MATLAB_empty" in obj.attrs:
                            q["empty_fixed" if nfix else "empty_unfixated"]+=1;continue
                        a=np.asarray(obj)
                        if a.dtype==h5py.ref_dtype:continue
                        q["numeric_fixed" if nfix else "numeric_unfixated"]+=1
                        q["shapes"][str(tuple(a.shape))]+=1;q["dtypes"][str(a.dtype)]+=1
                        q["nan_values"]+=int(np.isnan(a).sum()) if a.dtype.kind in "fc" else 0
                        q["zero_values"]+=int(np.sum(a==0));q["total_values"]+=int(a.size)
            result[subject]={"sentences":n_sent,"words":n_words,"fixated_words":n_fix,"unfixated_words":n_unfix,
                "field_names":schema,"fields":{k:{**v,"shapes":dict(v["shapes"]),"dtypes":dict(v["dtypes"]),
                    "zero_fraction_numeric_values":v["zero_values"]/v["total_values"] if v["total_values"] else None,
                    "nan_fraction_numeric_values":v["nan_values"]/v["total_values"] if v["total_values"] else None} for k,v in totals.items()}}
        print(subject,"fields",len(result[subject]["field_names"]),"words",result[subject]["words"],flush=True)
    out=ROOT/"reports_v2/stage2/band_inventory.json"
    out.write_text(json.dumps(result,indent=2),encoding="utf-8")
    cfg={"subjects":SUBJECTS,"source_folder":"data/source_pilot/","field_pattern":PAT.pattern,
         "missingness_rule":"MATLAB_empty attribute marks empty value; numeric arrays are separately counted for fixed/unfixated words",
         "interpreter":".research-venv311b/Scripts/python.exe; Python 3.11.9"}
    (ROOT/"reports_v2/stage2/band_inventory_config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    print(out)

if __name__=="__main__":main()
