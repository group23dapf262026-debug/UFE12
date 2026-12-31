"""Frozen configurations. Fit and validate all 45 models in a partition before test scoring."""
import gc, hashlib, json, time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from .data import sha256_array, sha256_file, CONFLICTING_DUPLICATE_IDS
from .models import FROZEN_MODEL_CONFIGS, build_tabular_model, metric_bundle, predict_positive_proba
from .features import FEATURE_VARIANTS, build_feature_matrix
from .splits import COHORTS, RESPLIT_SEEDS, MODEL_SEEDS, shuffle_seeds_for_split
from .analysis import summarize, VARIANT_SPECS

def save_once(path, obj):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    return sha256_file(path)

def design(cache, role, variant, seed):
    kind,mode=VARIANT_SPECS[variant]
    ufe=cache[f"{role}_{kind or 'sampled'}_ufe12"]
    return build_feature_matrix(cache[role+"_base14"],ufe,mode,
                                shuffle_seed=shuffle_seeds_for_split(seed)[role])

def check_probabilities(p,y):
    assert p.shape==y.shape and np.isfinite(p).all() and p.min()>=0 and p.max()<=1

def paired_partition(model_key,record,root,protocol_digest,folder):
    cohort=record["cohort"]
    split=record["split_seed"]
    path=root/"materialized_cache"/record["file"]
    assert sha256_file(path)==record["sha256"]
    k=f"{cohort}__{split}__"
    validation=[]
    models={}
    # Inputs were materialized once. Only train and validation arrays are read for fitting.
    with np.load(path,allow_pickle=False) as z:
        train={key:z[key] for key in z.files if key.startswith(("train_","validation_"))}
    y=train["train_labels"]
    vy=train["validation_labels"]
    for variant in FEATURE_VARIANTS:
        X=design(train,"train",variant,split)
        V=design(train,"validation",variant,split)
        for seed in MODEL_SEEDS:
            clf=build_tabular_model(model_key,seed)
            clf.fit(X,y)
            val=predict_positive_proba(clf,V)
            check_probabilities(val,vy)
            validation.append(dict(variant=variant,seed=seed,
                         macro_f1=metric_bundle(vy,val,threshold=0.5)["macro_f1"],
                         validation_score_sha256=sha256_array(val)))
            models[variant,seed]=clf
    assert len(models)==len(MODEL_SEEDS)*len(FEATURE_VARIANTS)==45
    lock_path=folder/"locks"/f"{cohort}_{split}.json"
    lock_hash=save_once(lock_path,dict(
        model=model_key,cohort=cohort,split=split,protocol_sha256=protocol_digest,
        matrix_file_sha256=record["sha256"],validation=validation,
        train_ids_sha256=record["arrays"]["train_ids"],validation_ids_sha256=record["arrays"]["validation_ids"],
        threshold=0.5,validation_used_to_select=False,all_models_fitted=True,
        test_features_precomputed=True,test_predictions_before_lock=False,
        time_utc=datetime.now(timezone.utc).isoformat()))
    assert sha256_file(folder/"protocol.json")==protocol_digest
    assert sha256_file(lock_path)==lock_hash and sha256_file(path)==record["sha256"]

    # No fit calls, selection, threshold changes or early stopping in the test phase.
    with np.load(path,allow_pickle=False) as z:
        test={key:z[key] for key in z.files if key.startswith("test_")}
    ty=test["test_labels"]
    cube={k+"test_ids":test["test_ids"],k+"labels":ty}
    rows=[]
    singles=[]
    for variant in FEATURE_VARIANTS:
        T=design(test,"test",variant,split)
        probs=[]
        metrics=[]
        for seed in MODEL_SEEDS:
            pred=predict_positive_proba(models[variant,seed],T)
            check_probabilities(pred,ty)
            stats=metric_bundle(ty,pred,threshold=0.5)
            probs.append(pred)
            metrics.append(stats)
            singles.append(dict(model=model_key,cohort=cohort,split_seed=split,variant=variant,
                                model_seed=seed,lock_sha256=lock_hash,**stats))
        cube[k+variant]=np.stack(probs)
        rows.append(dict(model=model_key,cohort=cohort,split_seed=split,variant=variant,
                     n_train=len(y),n_test=len(ty),test_train_ratio=len(ty)/len(y),
                     unique_score_vectors=len({v.tobytes() for v in probs}),
                     **{key:float(np.mean([x[key] for x in metrics])) for key in metrics[0]}))
    return rows,singles,cube

def run_model(model_key,root,manifest,code_sha256):
    start=time.perf_counter()
    folder=root/model_key
    (folder/"locks").mkdir(parents=True,exist_ok=False)
    protocol=dict(protocol_id=f"ufe197-kaggle-supplementary-{model_key}-v1",
        model_key=model_key,frozen_model_config=FROZEN_MODEL_CONFIGS[model_key],threshold=0.5,
        split_seeds=RESPLIT_SEEDS,model_seeds=MODEL_SEEDS,cohorts=list(COHORTS),variants=list(FEATURE_VARIANTS),
        excluded_node_ids_in_sensitivity_cohort=list(CONFLICTING_DUPLICATE_IDS),
        source_data_sha256=manifest["source_data_sha256"],exact_features_sha256=manifest["exact_features_sha256"],
        features_sha256=manifest["features_sha256"],code_sha256=code_sha256,
        shuffle_seed_scheme={"train":"s*1000+17","validation":"s*1000+29","test":"s*1000+43"},
        procedure="Use frozen classifiers. Validation recorded only. Lock all variants in each partition before test.",
        statistics="Holm-4 within model, cohort and UFE mode. TOST control at 0.5 pp. No pooling of seeds as partitions.",
        sensitivity="Use sampled_full_ufe vs base14 after filtering for Holm-6 when all three GNN results arrive.")
    lock=save_once(folder/"protocol.json",protocol)
    aggregate,individual,scores=[],[],{}
    for i,record in enumerate(manifest["splits"],1):
        rows,singles,cube=paired_partition(model_key,record,root,lock,folder)
        aggregate.extend(rows)
        individual.extend(singles)
        scores.update(cube)
        print(f"{model_key} | {i}/{len(manifest['splits'])} partitions | {len(individual)} fitted | "
              f"{time.perf_counter()-start:.0f}s",flush=True)
        gc.collect()
    num=len(RESPLIT_SEEDS)*len(COHORTS)
    assert len(scores)==num*11 and len(aggregate)==num*9 and len(individual)==num*45
    assert sha256_file(folder/"protocol.json")==lock
    pd.DataFrame(individual).to_csv(folder/"per_seed_metrics.csv",index=False)
    data=pd.DataFrame(aggregate)
    data.to_csv(folder/"per_split_metrics.csv",index=False)
    np.savez_compressed(folder/"score_cubes.npz",**scores)
    summarize(model_key,folder,data)
    summary=dict(model_key=model_key,fit_count=len(individual),partitions=num,
                 elapsed_seconds=round(time.perf_counter()-start,2),protocol_sha256=lock,
                 features_sha256=manifest["features_sha256"],all_partitions_finished=True)
    for f in ["score_cubes.npz","per_seed_metrics.csv","per_split_metrics.csv","variant_summary.csv","contrasts_summary.csv"]:
        summary[Path(f).stem+"_sha256"]=sha256_file(folder/f)
    save_once(folder/"run_summary.json",summary)
    return summary
