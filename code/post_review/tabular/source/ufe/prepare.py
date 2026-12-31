"""Create a fresh set of training, validation and test matrices. No predictions are read."""
import gc, json, hashlib
import numpy as np
import torch
from torch_geometric.sampler import NeighborSampler
from torch_geometric.sampler.base import SubgraphType
from .data import (
    SOURCE_DATA_SHA256, FROZEN_EXACT_IDS_SHA256, FROZEN_EXACT_LABELS_SHA256,
    FROZEN_EXACT_FEATURES_SHA256, sha256_array, sha256_file, load_heig_phish
)
from .features import exact_sums, materialize_sampled_subset, align_exact_to_ids
from .splits import (
    RESPLIT_SEEDS, COHORTS, sampler_seeds_for_split, make_stratified_split,
    split_to_masks, apply_cohort
)

REFERENCE = {
  "pre_log_float64": "13e80bcd667687d5e88cb56cc1e7a7e86c6c205a839fbe696dde0a0144398355",
  "base14": "b536c92c53c17c0325373dbac93d97e2debc00a362fe90256e6e6368d3f27a79",
  "quantized_log": "a21515d94ee41ee406e1f630deeae9aacdd3a70fd31ca8983188427498bfba28"
}

def prepare(graph, folder):
    # A run always starts with an empty directory. No reuse of old output is allowed.
    folder.mkdir(parents=True,exist_ok=False)
    data,ids,y,source_hash=load_heig_phish(graph)
    assert source_hash==SOURCE_DATA_SHA256
    assert sha256_array(ids)==FROZEN_EXACT_IDS_SHA256
    assert sha256_array(y)==FROZEN_EXACT_LABELS_SHA256
    x=data["EOA"].x[torch.from_numpy(ids)].cpu().numpy().astype(np.float64,copy=True)
    assert sha256_array(x)==REFERENCE["base14"]
    print("Graph and all 2,763 targets verified. Computing full-edge UFE.",flush=True)
    raw=exact_sums(data,ids)
    assert sha256_array(raw.numpy())==REFERENCE["pre_log_float64"], "Full-edge sums differ"
    exact=torch.log1p(raw).numpy()
    feat_hash=sha256_array(np.column_stack((x,exact)))
    # A different CPU math library can give a different last bit of log1p.
    # Check exact pre-log sums AND the rounded digest. Never round data used for training.
    rounded_hash=sha256_array(np.round(exact,9))
    assert rounded_hash==REFERENCE["quantized_log"],"Full-edge log values differ"
    byte_match=feat_hash==FROZEN_EXACT_FEATURES_SHA256
    print("Full-edge UFE matches pre-log sums. Exact post-log byte match:",byte_match,flush=True)
    np.savez_compressed(folder/"exact_all_2763.npz",node_ids=ids,labels=y,base14=x,exact_ufe12=exact)

    fanout={rel:[100,100] for rel in data.edge_types}
    sampler=NeighborSampler(data,num_neighbors=fanout,replace=False,subgraph_type=SubgraphType.directional)
    rows=[]
    for cohort in COHORTS:
        for seed in RESPLIT_SEEDS:
            split=apply_cohort(make_stratified_split(ids,y,seed),cohort)
            masks=split_to_masks(int(data["EOA"].num_nodes),split)
            inputs={}
            ss=sampler_seeds_for_split(seed)
            for role in ("train","validation","test"):
                target,base,sampled,labels=materialize_sampled_subset(
                    data,masks[role],ss[role],len(split[role]),shuffle=(role!="test"),
                    fanout=100,batch_size=512,neighbor_sampler=sampler
                )
                pos=np.searchsorted(ids,target)
                assert np.array_equal(np.sort(target),np.sort(split[role]))
                assert np.array_equal(x[pos],base) and np.array_equal(y[pos],labels)
                assert np.all(sampled>=0) and np.all(sampled[:,[0,2,4]]==0)
                for name,values in (("ids",target),("labels",labels),("base14",base),
                                    ("sampled_ufe12",sampled),("exact_ufe12",align_exact_to_ids(ids,exact,target))):
                    inputs[f"{role}_{name}"]=values
            file=folder/f"{cohort}_split_{seed}.npz"
            np.savez_compressed(file,**inputs)
            rows.append(dict(cohort=cohort,split_seed=seed,counts={k:len(v) for k,v in split.items()},
                        sampler_seeds=ss,file=file.name,sha256=sha256_file(file),
                        arrays={key:sha256_array(a) for key,a in inputs.items()}))
            print("Cached",cohort,seed,len(rows),"/",len(COHORTS)*len(RESPLIT_SEEDS),flush=True)
    # Hash arrays in a fixed order, independently of ZIP headers and serialization timestamps.
    key=hashlib.sha256(json.dumps([q["arrays"] for q in rows],sort_keys=True).encode()).hexdigest()
    manifest=dict(source_data_sha256=source_hash,exact_features_sha256=feat_hash,
                  exact_pre_log_sha256=REFERENCE["pre_log_float64"],exact_byte_match=byte_match,
                  exact_log_rounded9_sha256=rounded_hash,features_sha256=key,
                  excluded_ids_in_duplicate_cohort=[611,1206],splits=rows)
    (folder/"cache_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    del sampler,data,masks
    gc.collect()
    return manifest
