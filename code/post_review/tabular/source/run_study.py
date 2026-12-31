"""Run the complete tabular supplement. Keep the exported archive private."""
import hashlib, json, sys, warnings, zipfile, platform, shutil, os
from pathlib import Path
from datetime import datetime, timezone
import importlib.metadata as md
from importlib import import_module

HERE=Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Assertions must be enabled")
def preflight():
    expected=json.loads((HERE/"versions.json").read_bytes())
    actual={k:md.version(k) for k in expected}
    assert actual==expected, (actual,expected)
    import torch, torch_geometric, pyg_lib, torch_scatter, torch_sparse
    import torch_geometric.typing as pyg
    assert pyg.WITH_PYG_LIB and pyg.WITH_TORCH_SPARSE and pyg.WITH_TORCH_SCATTER
    assert sys.version_info[:2]==(3,12) and torch.version.cuda is None
    torch.set_num_threads(2)
    import lightgbm, sklearn
    info=dict(python=sys.version,os=platform.platform(),pinned=actual,torch_threads=torch.get_num_threads(),
              packages=sorted(d.metadata["Name"]+"=="+d.version for d in md.distributions() if d.metadata.get("Name")))
    print("Preflight OK",actual,flush=True)
    return info

def main():
    info=preflight()
    import numpy as np
    import pandas as pd
    from ufe.prepare import prepare
    from ufe.data import sha256_file
    from ufe.splits import RESPLIT_SEEDS, COHORTS
    from ufe.fit import run_model, save_once
    from ufe.models import FROZEN_MODEL_CONFIGS
    graph,output=map(Path,sys.argv[1:3])
    models=sys.argv[3:]
    assert len(models) in (1,3) and len(set(models))==len(models)
    assert set(models)<=set(FROZEN_MODEL_CONFIGS)
    assert RESPLIT_SEEDS==list(range(2001,2021)) and len(COHORTS)==2
    root=HERE.parent/"results"
    root.mkdir(exist_ok=False)
    save_once(root/"environment.json",info)
    paths=sorted(f for f in HERE.rglob("*") if f.is_file() and f.suffix in {".py",".txt",".json"})
    code={f.relative_to(HERE).as_posix():sha256_file(f) for f in paths}
    source_hash=save_once(root/"code_hashes.json",code)
    for f in paths:
        dest=root/"source"/f.relative_to(HERE)
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(f,dest)
    manifest=prepare(graph,root/"materialized_cache")
    assert len(manifest["splits"])==40
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="X does not have valid feature names, but LGBMClassifier.*")
        # In this pinned version each fit otherwise repeats two deprecations 1,800 times.
        # Retain the reviewed model, and keep all convergence or numerical warnings visible.
        if "lr" in models:
            print("LR uses C=10 and liblinear as in the frozen setup. Both are deprecated in sklearn 1.10.")
        warnings.filterwarnings("ignore",message=r"('C' was deprecated|The solver 'liblinear' was deprecated).*",
                                category=FutureWarning,module=r"sklearn\.linear_model\._logistic")
        summaries=[run_model(m,root,manifest,source_hash) for m in models]
    assert all(row["fit_count"]==1800 for row in summaries)
    for name in ("variant_summary","contrasts_summary"):
        df=pd.concat([pd.read_csv(root/m/(name+".csv")) for m in models],ignore_index=True)
        assert len(df)==len(models)*(18 if name=="variant_summary" else 24)
        df.to_csv(root/(name+".csv"),index=False)
    # Recheck score vectors against labels, thresholds and recorded Macro-F1 before packaging.
    for m in models:
        per=pd.read_csv(root/m/"per_split_metrics.csv").set_index(["cohort","split_seed","variant"]).sort_index()
        with np.load(root/m/"score_cubes.npz",allow_pickle=False) as scores:
            assert len(scores.files)==440
            for rec in manifest["splits"]:
                c,s=rec["cohort"],rec["split_seed"]
                prefix=f"{c}__{s}__"
                with np.load(root/"materialized_cache"/rec["file"],allow_pickle=False) as mat:
                    y=mat["test_labels"]
                    assert np.array_equal(y,scores[prefix+"labels"])
                    assert np.array_equal(mat["test_ids"],scores[prefix+"test_ids"])
                assert (root/m/"locks"/f"{c}_{s}.json").is_file()
                for v in per.loc[(c,s),:].index:
                    p=scores[prefix+v]
                    assert p.shape==(5,len(y)) and np.isfinite(p).all()
                    pred=p>=.5
                    tp=(pred & (y==1)).sum(axis=1)
                    tn=((~pred) & (y==0)).sum(axis=1)
                    errors=len(y)-tp-tn
                    f1=(tp/(2*tp+errors)+tn/(2*tn+errors)).mean()
                    assert abs(f1-per.loc[(c,s,v),"macro_f1"])<1e-12
    save_once(root/"complete.json",dict(study="AMI197_HEIG_Phish_tabular_v1",models=models,
              features_sha256=manifest["features_sha256"],code_sha256=source_hash,
              full=True,summary=summaries,fit_count=sum(q["fit_count"] for q in summaries),
              produced_utc=datetime.now(timezone.utc).isoformat()))
    listing={p.relative_to(root).as_posix():sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}
    (root/"MANIFEST.sha256").write_bytes("".join(f"{h}  {k}\n" for k,h in listing.items()).encode())
    path=output/("ufe197_"+("_".join(models))+"_"+datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")+".zip")
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for k in list(listing)+["MANIFEST.sha256"]:
            z.write(root/k,k)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for k,h in listing.items():
            assert hashlib.sha256(z.read(k)).hexdigest()==h
    print("COMPLETE",path,"sha256",sha256_file(path),flush=True)
    print(df[(df.rhs=="base14") & df.lhs.isin(["sampled_full_ufe","exact_full_ufe"])][
         ["model","cohort","lhs","mean_rhs_pct","mean_lhs_pct","delta_pp","wins"]].round(4).to_string(index=False))

if __name__=="__main__":
    main()
