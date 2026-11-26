import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
import hashlib
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SOURCE=ROOT/'results/c_prime_i_five_seeds'
SOURCE_SCRIPT=ROOT/'experiments/matched_comparisons/c_prime_i_five_seeds/run_experiment.py'
TEST=ROOT/'analysis/c_prime_i_final_test'
C=ROOT/'results/image_resolution_ablation/C_full_image_384/best_matched_image_only.pt'
SEEDS=[42,123,2024,3407,9999]
NAMES=['healthy','drought','weed']

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    if (OUT/'permutation_metrics.csv').exists():
        raise FileExistsError('Existing outputs will not be overwritten')
    spec=importlib.util.spec_from_file_location('existing_model',SOURCE_SCRIPT)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.seed(42)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths=[C,SOURCE_SCRIPT,SOURCE/'run_config.json',TEST/'image_features_test.npz',TEST/'sequences_test.npz',TEST/'audit.json',TEST/'image_extraction_audit.json']
    paths += [SOURCE/f'I_seed_{seed}/best.pt' for seed in SEEDS]
    paths += [TEST/f'I_seed_{seed}/test_predictions.csv' for seed in SEEDS]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    cache=np.load(TEST/'image_features_test.npz',allow_pickle=False)
    weather=np.load(TEST/'sequences_test.npz',allow_pickle=False)
    names=cache['filename'].astype(str)
    assert len(names)==2017 and len(set(names))==len(names)
    assert (cache['split']=='test').all()
    assert np.array_equal(names,weather['filename'])
    seq=weather['sequences']
    assert seq.shape==(len(names),30,2) and np.isfinite(seq).all()
    y=np.array([NAMES.index(c) for c in cache['target_class']])
    yt=torch.tensor(y)
    head=nn.Sequential(nn.Linear(2048,512),nn.ReLU(),nn.Dropout(.3),nn.Linear(512,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,3))
    head.load_state_dict(torch.load(C,map_location='cpu',weights_only=True)['model_state_dict'],strict=True)
    head.requires_grad_(False).eval()
    with torch.no_grad():
        x=head[:-1](torch.tensor(cache['features'],dtype=torch.float32)).detach()
    config=json.loads((SOURCE/'run_config.json').read_text())
    def scores(prob):
        pred=prob.argmax(1)
        m,cm,_=mod.metrics(y,pred)
        pr,re,f1,_=precision_recall_fscore_support(y!=0,pred!=0,labels=[False,True],zero_division=0)
        for label,j in [('binary_healthy',0),('damaged',1)]:
            for k,v in [('precision',pr),('recall',re),('f1',f1)]:
                m[label+'_'+k]=float(v[j])
        m['weed_to_healthy']=int(cm[2,0])
        m['weed_to_drought']=int(cm[2,1])
        return m,cm
    real_rows=[]
    perm_rows=[]
    differences=[]
    sensitivity=[]
    transitions=[]
    per_sample_summary=[]
    maps={}
    audits=[]
    for seed in SEEDS:
        mod.seed(seed)
        ck=torch.load(SOURCE/f'I_seed_{seed}/best.pt',map_location='cpu',weights_only=True)
        assert ck['config']['seed']==seed and not ck['zero_environment']
        assert ck['C_checkpoint_sha256']==digest(C)
        assert ck['scaler_mean']==config['scaler_mean'] and ck['scaler_std']==config['scaler_std']
        w=torch.tensor((seq-np.array(ck['scaler_mean']))/np.array(ck['scaler_std']),dtype=torch.float32)
        model=mod.Fusion(1)
        model.environment=mod.WeatherLSTM()
        model.load_state_dict(ck['model_state_dict'],strict=True)
        model.zero_environment=False
        model.requires_grad_(False).eval().to(device)
        state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        def evaluate(indices):
            loader=DataLoader(TensorDataset(x,w[indices],yt),batch_size=128,shuffle=False,num_workers=0,generator=torch.Generator().manual_seed(seed))
            return mod.evaluate(model,loader,device)[3]
        saved=pd.read_csv(TEST/f'I_seed_{seed}/test_predictions.csv').set_index('filename')
        assert saved.index.is_unique and set(saved.index)==set(names)
        saved=saved.loc[names]
        assert saved.split.eq('test').all() and np.array_equal(saved.true_label,y)
        assert np.array_equal(saved.farmer_unique_id,cache['farmer_unique_id'])
        real=saved[['probability_'+c for c in NAMES]].to_numpy()
        verify=evaluate(np.arange(len(names)))
        assert np.array_equal(real.argmax(1),verify.argmax(1))
        assert np.allclose(real,verify,atol=1e-6,rtol=1e-5)
        baseline,cm=scores(real)
        real_rows.append(dict(seed=seed,best_epoch=ck['best_epoch'],samples=len(y),**baseline))
        pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(OUT/f'I_real_seed_{seed}_confusion_matrix.csv')
        original_pred=real.argmax(1)
        flips=np.zeros(len(y))
        prob_changes=np.zeros((len(y),3))
        for rep in range(20):
            permutation_seed=int(np.random.SeedSequence([20261010,seed,rep]).generate_state(1)[0])
            indices=np.random.default_rng(permutation_seed).permutation(len(names))
            assert np.array_equal(np.sort(indices),np.arange(len(names)))
            maps[f'seed_{seed}_repeat_{rep+1}']=indices.astype(np.int32)
            prob=evaluate(indices)
            pred=prob.argmax(1)
            met,cm=scores(prob)
            perm_rows.append(dict(seed=seed,repeat=rep+1,permutation_seed=permutation_seed,best_epoch=ck['best_epoch'],**met))
            differences.append(dict(seed=seed,repeat=rep+1,**{k:baseline[k]-met[k] for k in baseline}))
            flip=pred!=original_pred
            dp=prob-real
            flips+=flip
            prob_changes+=np.abs(dp)
            for label,mask in [('all',np.ones(len(y),dtype=bool))]+[(c,y==i) for i,c in enumerate(NAMES)]+[('damaged',y!=0)]:
                r=dict(seed=seed,repeat=rep+1,true_group=label,n=int(mask.sum()),prediction_flips=int(flip[mask].sum()),flip_rate=float(flip[mask].mean()),real_correct_to_wrong=int((mask&(original_pred==y)&(pred!=y)).sum()),real_wrong_to_correct=int((mask&(original_pred!=y)&(pred==y)).sum()),mean_total_variation=float((np.abs(dp[mask]).sum(1)/2).mean()),probability_any_change_gt_1e_6=int((np.max(np.abs(dp[mask]),axis=1)>1e-6).sum()),binary_prediction_flips=int((mask&((pred!=0)!=(original_pred!=0))).sum()))
                for j,c in enumerate(NAMES):
                    r[c+'_probability_signed_change']=float(dp[mask,j].mean())
                    r[c+'_probability_absolute_change']=float(np.abs(dp[mask,j]).mean())
                sensitivity.append(r)
                for i,c1 in enumerate(NAMES):
                    for j,c2 in enumerate(NAMES):
                        transitions.append(dict(seed=seed,repeat=rep+1,true_group=label,real_prediction=c1,permuted_prediction=c2,count=int((mask&(original_pred==i)&(pred==j)).sum())))
            audits.append(dict(seed=seed,repeat=rep+1,permutation_seed=permutation_seed,fixed_points=int((indices==np.arange(len(y))).sum()),identical_weather_values=int(np.all(seq[indices]==seq,axis=(1,2)).sum()),same_farmer=int((cache['farmer_unique_id'][indices]==cache['farmer_unique_id']).sum()),mapping_sha256=hashlib.sha256(indices.astype(np.int32).tobytes()).hexdigest()))
        for label,mask in [('all',np.ones(len(y),dtype=bool))]+[(c,y==i) for i,c in enumerate(NAMES)]+[('damaged',y!=0)]:
            r=dict(seed=seed,true_group=label,n=int(mask.sum()),samples_ever_flipped=int((flips[mask]>0).sum()),samples_never_flipped=int((flips[mask]==0).sum()),mean_flip_fraction=float((flips[mask]/20).mean()),median_flip_fraction=float(np.median(flips[mask]/20)),p90_flip_fraction=float(np.quantile(flips[mask]/20,.9)),maximum_flip_fraction=float((flips[mask]/20).max()))
            for j,c in enumerate(NAMES):
                v=prob_changes[mask,j]/20
                r[c+'_mean_absolute_change']=float(v.mean())
                r[c+'_median_absolute_change']=float(np.median(v))
                r[c+'_p90_absolute_change']=float(np.quantile(v,.9))
            per_sample_summary.append(r)
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        assert all(torch.equal(state[k],v.detach().cpu()) for k,v in model.state_dict().items())
        print('Completed',seed,'real Macro F1',baseline['macro_f1'],'mean permutation Macro F1',np.mean([r['macro_f1'] for r in perm_rows if r['seed']==seed]),flush=True)
    real=pd.DataFrame(real_rows)
    perm=pd.DataFrame(perm_rows)
    diff=pd.DataFrame(differences)
    for filename,df in [('real_metrics',real),('permutation_metrics',perm),('real_minus_permuted',diff),('prediction_sensitivity',pd.DataFrame(sensitivity)),('prediction_transitions',pd.DataFrame(transitions)),('sample_sensitivity_distribution',pd.DataFrame(per_sample_summary)),('permutation_audit',pd.DataFrame(audits))]:
        df.to_csv(OUT/(filename+'.csv'),index=False)
    np.savez_compressed(OUT/'permutation_indices.npz',**maps)
    fields=list(baseline)
    rows=[]
    for seed in SEEDS:
        for f in fields:
            v=perm.loc[perm.seed==seed,f]
            d=diff.loc[diff.seed==seed,f]
            rows.append(dict(seed=seed,metric=f,real=float(real.loc[real.seed==seed,f].iloc[0]),permuted_mean=v.mean(),permuted_std=v.std(ddof=1),permuted_q025=v.quantile(.025),permuted_q975=v.quantile(.975),real_minus_permuted_mean=d.mean(),difference_std=d.std(ddof=1),difference_q025=d.quantile(.025),difference_q975=d.quantile(.975),real_better_count=int((d>0).sum()),ties=int((d==0).sum()),real_worse_count=int((d<0).sum())))
    pd.DataFrame(rows).to_csv(OUT/'per_seed_summary.csv',index=False)
    summary=[]
    rng=np.random.default_rng(42)
    seed_draw=rng.integers(0,5,(10000,5))
    repeat_draw=rng.integers(0,20,(10000,5,20))
    for f in fields:
        arr=perm.pivot(index='seed',columns='repeat',values=f).loc[SEEDS].to_numpy()
        rv=real.set_index('seed').loc[SEEDS,f].to_numpy()
        da=rv[:,None]-arr
        bootperm=arr[seed_draw[:,:,None],repeat_draw].mean(axis=(1,2))
        bootreal=rv[seed_draw].mean(axis=1)
        bd=bootreal-bootperm
        summary.append(dict(metric=f,real_mean=rv.mean(),real_seed_std=rv.std(ddof=1),real_bootstrap_low=np.quantile(bootreal,.025),real_bootstrap_high=np.quantile(bootreal,.975),permuted_mean=arr.mean(),permuted_all_runs_std=arr.std(ddof=1),permuted_seed_mean_std=arr.mean(1).std(ddof=1),permuted_bootstrap_low=np.quantile(bootperm,.025),permuted_bootstrap_high=np.quantile(bootperm,.975),difference_mean=da.mean(),difference_all_runs_std=da.std(ddof=1),difference_seed_mean_std=da.mean(1).std(ddof=1),difference_empirical_q025=np.quantile(da,.025),difference_empirical_q975=np.quantile(da,.975),difference_bootstrap_low=np.quantile(bd,.025),difference_bootstrap_high=np.quantile(bd,.975),seeds_real_higher=int((da.mean(1)>0).sum()),seeds_real_lower=int((da.mean(1)<0).sum()),permutations_real_higher=int((da>0).sum()),permutations_real_lower=int((da<0).sum())))
    pd.DataFrame(summary).to_csv(OUT/'overall_summary.csv',index=False)
    assert all(digest(ROOT/p)==v for p,v in hashes.items())
    (OUT/'audit.json').write_text(json.dumps(dict(source_hashes=hashes,seeds=SEEDS,repeats=20,samples=len(y),class_counts={c:int((y==i).sum()) for i,c in enumerate(NAMES)},sequence_shape=[30,2],sequence_order='day_30_to_day_1',device=str(device),torch_version=str(torch.__version__),numpy_version=np.__version__,normalization='Existing training scaler loaded unchanged from checkpoints',baseline='Saved real predictions reused after full deterministic reproduction check',mapping_order_sha256=hashlib.sha256('\n'.join(names).encode()).hexdigest(),permutation='Independent unrestricted NumPy permutations within fixed test sample list using SeedSequence 20261010 model seed repetition index',interval='Hierarchical bootstrap over five model seeds and twenty permutations 10000 replicates random seed 42 conditional on fixed test cohort not a population confidence interval',frozen_weights_unchanged=True,source_files_unchanged=True,no_training=True),indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).query("metric in ['macro_f1','accuracy','drought_recall','weed_recall','damaged_recall','damaged_f1']").to_string(index=False),flush=True)

if __name__=='__main__':
    main()
