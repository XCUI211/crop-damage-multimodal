import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json
import hashlib
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.exceptions import ConvergenceWarning
from scipy.special import softmax

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SOURCE=ROOT/'results/c_prime_i_five_seeds'
CACHE=ROOT/'results/image_resolution_ablation/C_full_image_384'
SEEDS=[42,123,2024,3407,9999]
NAMES=['healthy','drought','weed']
HASHES={}

def record(p):
    b=p.read_bytes();HASHES[str(p.relative_to(ROOT))]=hashlib.sha256(b).hexdigest();return b

def score_arrays(y,prob,mask,groups,weights):
    pred=prob.argmax(1); k=weights.shape[1]
    cm=np.zeros((k,3,3)); loss=np.zeros(k); n=np.zeros(k)
    for i in np.flatnonzero(mask):
        g=groups[i];cm[g,y[i],pred[i]]+=1
        loss[g]+=-np.log(np.clip(prob[i,y[i]],1e-15,1));n[g]+=1
    cms=np.einsum('bk,kij->bij',weights,cm)
    total=weights@n; good=total>0
    support=cms.sum(2); predicted=cms.sum(1);tp=np.diagonal(cms,axis1=1,axis2=2)
    recalls=np.divide(tp,support,out=np.zeros_like(tp),where=support>0)
    precision=np.divide(tp,predicted,out=np.zeros_like(tp),where=predicted>0)
    f1=np.divide(2*tp,support+predicted,out=np.zeros_like(tp),where=(support+predicted)>0)
    ans={'log_loss':np.divide(weights@loss,total,out=np.full(len(total),np.nan),where=good),'accuracy':np.divide(tp.sum(1),total,out=np.full(len(total),np.nan),where=good),'macro_f1':f1.mean(1),'healthy_to_drought':cms[:,0,1],'drought_to_healthy':cms[:,1,0]}
    for j,c in enumerate(NAMES):
        ans[c+'_recall']=np.where(support[:,j]>0,recalls[:,j],np.nan)
        ans[c+'_precision']=precision[:,j];ans[c+'_f1']=f1[:,j]
    return ans,cms

def main():
    assert not (OUT/'metrics_by_repeat.csv').exists()
    torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    predpath=SOURCE/'C_prime_seed_42/validation_predictions.csv';record(predpath)
    saved=pd.read_csv(predpath).set_index('filename')
    cachepath=CACHE/'image_features_val.npz';record(cachepath)
    c=np.load(cachepath,allow_pickle=False);names=c['filename'].astype(str)
    assert len(names)==2020 and len(set(names))==len(names) and (c['split']=='val').all()
    assert set(names)==set(saved.index);saved=saved.loc[names]
    y=np.array([NAMES.index(v) for v in c['target_class']])
    assert np.array_equal(y,saved.true_label) and np.array_equal(c['farmer_unique_id'],saved.farmer_unique_id)
    stages=[]
    for name,farmer,label in zip(names,c['farmer_unique_id'],y):
        p=ROOT/'raw/EotG_data_final.tar/EotG_data_final_no_git/labels'/(Path(name).stem+'.json')
        raw=json.loads(record(p));assert len(raw)==1;raw=raw[0]
        assert raw['filename']==name and raw['farmer_unique_id']==farmer and {'G':0,'DR':1,'WD':2}[raw['damage']]==label
        assert raw['growth_stage'] in ['S','V','F','M'];stages.append(raw['growth_stage'])
    stages=np.array(stages);is_m=stages=='M'
    head=nn.Sequential(nn.Linear(2048,512),nn.ReLU(),nn.Dropout(.3),nn.Linear(512,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,3))
    cp=CACHE/'best_matched_image_only.pt';record(cp)
    head.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)['model_state_dict']);head.requires_grad_(False).eval()
    ckpath=SOURCE/'C_prime_seed_42/best.pt';record(ckpath)
    ck=torch.load(ckpath,map_location='cpu',weights_only=True);assert ck['zero_environment'] and ck['config']['seed']==42
    classifier=nn.Sequential(nn.Linear(144,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,3))
    classifier.load_state_dict({k[len('classifier.'):]:v for k,v in ck['model_state_dict'].items() if k.startswith('classifier.')});classifier.requires_grad_(False).eval()
    zs=[]
    with torch.no_grad():
        for start in range(0,len(names),128):
            x=head[:-1](torch.tensor(c['features'][start:start+128],dtype=torch.float32))
            zs.append(classifier(torch.cat([x,x.new_zeros((len(x),16))],1)).numpy())
    z=np.concatenate(zs).astype(np.float64);base=softmax(z,axis=1)
    assert np.array_equal(base.argmax(1),saved.predicted_label)
    oldprob=saved[['probability_'+v for v in NAMES]].to_numpy()
    maxdiff=float(np.abs(base-oldprob).max());assert np.allclose(base,oldprob,atol=2e-6,rtol=1e-5)
    farmers=c['farmer_unique_id'].astype(str);unique,group=np.unique(farmers,return_inverse=True)
    cohort={'all':np.ones(len(y),bool),'M':is_m,'non_M':~is_m}
    counts=[]
    for scope,mask in cohort.items():
        for j,cls in enumerate(NAMES):counts.append(dict(scope=scope,true_class=cls,n=int((mask&(y==j)).sum()),farmers=len(set(farmers[mask&(y==j)]))))
    pd.DataFrame(counts).to_csv(OUT/'cohort_counts.csv',index=False)
    records=[];foldrecords=[];coef=[];predrows=[];foldrows=[];same_score=[];all_probs=[];models=[]
    for repeat in SEEDS:
        cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=repeat)
        pa=np.full_like(z,np.nan);pb=np.full_like(z,np.nan);fold_ids=np.full(len(y),-1)
        for fold,(train,test) in enumerate(cv.split(z,y*2+is_m.astype(int),farmers)):
            assert not set(farmers[train])&set(farmers[test])
            scaler=StandardScaler().fit(z[train]);xx=scaler.transform(z)
            fitted={}
            for model,idx in [('A',train),('B_M',train[is_m[train]]),('B_non_M',train[~is_m[train]])]:
                assert set(y[idx])=={0,1,2}
                lr=LogisticRegression(C=1.0,l1_ratio=0.0,solver='lbfgs',max_iter=3000,tol=1e-9,class_weight=None,random_state=42)
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning);lr.fit(xx[idx],y[idx])
                assert np.array_equal(lr.classes_,[0,1,2])
                fitted[model]=lr
                rawcoef=lr.coef_/scaler.scale_[None,:]
                intercept=lr.intercept_-rawcoef@scaler.mean_
                for j,cls in enumerate(NAMES):
                    coef.append(dict(repeat_seed=repeat,fold=fold,model=model,target_class=cls,intercept_raw=intercept[j],coef_logit_healthy=rawcoef[j,0],coef_logit_drought=rawcoef[j,1],coef_logit_weed=rawcoef[j,2],fit_n=len(idx)))
                models.append(dict(repeat_seed=repeat,fold=fold,model=model,scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),coef_standardized=lr.coef_.tolist(),intercept_standardized=lr.intercept_.tolist(),fit_samples=len(idx),iterations=int(lr.n_iter_.max())))
                for j,cls in enumerate(NAMES):foldrecords.append(dict(repeat_seed=repeat,fold=fold,model=model,role='fit',true_class=cls,n=int((y[idx]==j).sum()),farmers=len(set(farmers[idx[y[idx]==j]]))))
            pa[test]=fitted['A'].predict_proba(xx[test]);fold_ids[test]=fold
            for flag,key in [(True,'B_M'),(False,'B_non_M')]:
                ix=test[is_m[test]==flag]
                pb[ix]=fitted[key].predict_proba(xx[ix])
            alternate=fitted['B_M'].predict_proba(xx[test])-fitted['B_non_M'].predict_proba(xx[test])
            for scope,mask in cohort.items():
                part=mask[test]
                for j,cls in enumerate(NAMES):same_score.append(dict(repeat_seed=repeat,fold=fold,scope=scope,predicted_class=cls,n=int(part.sum()),mean_probability_M_minus_nonM=float(alternate[part,j].mean())))
            for i in test:foldrows.append(dict(repeat_seed=repeat,fold=fold,filename=names[i],farmer_unique_id=farmers[i]))
            for name,prob in [('A',pa),('B',pb)]:
                for scope,mask in cohort.items():
                    m=mask.copy();m[:]=False;m[test]=mask[test]
                    ss,_=score_arrays(y,np.nan_to_num(prob,nan=1/3),m,group,np.ones((1,len(unique))))
                    records.append(dict(level='fold',repeat_seed=repeat,fold=fold,model=name,scope=scope,**{k:float(v[0]) for k,v in ss.items()}))
        assert np.isfinite(pa).all() and np.isfinite(pb).all() and (fold_ids>=0).all()
        all_probs.append({'A':pa,'B':pb,'C_prime':base})
        for name,prob in [('A',pa),('B',pb),('C_prime',base)]:
            for scope,mask in cohort.items():
                ss,cm=score_arrays(y,prob,mask,group,np.ones((1,len(unique))))
                records.append(dict(level='repeat',repeat_seed=repeat,fold=-1,model=name,scope=scope,**{k:float(v[0]) for k,v in ss.items()}))
                pd.DataFrame(cm[0].astype(int),index=NAMES,columns=NAMES).to_csv(OUT/f'confusion_{name}_{scope}_repeat_{repeat}.csv')
            for i in range(len(y)):
                predrows.append(dict(repeat_seed=repeat,fold=int(fold_ids[i]),model=name,filename=names[i],farmer_unique_id=farmers[i],growth_stage=stages[i],true_label=int(y[i]),predicted_label=int(prob[i].argmax()),probability_healthy=prob[i,0],probability_drought=prob[i,1],probability_weed=prob[i,2]))
        print('Completed group CV repeat',repeat,flush=True)
    r=pd.DataFrame(records);r.to_csv(OUT/'metrics_by_repeat_and_fold.csv',index=False)
    r[r.level=='repeat'].to_csv(OUT/'metrics_by_repeat.csv',index=False)
    pd.DataFrame(predrows).to_csv(OUT/'cross_fitted_predictions.csv',index=False)
    pd.DataFrame(foldrows).to_csv(OUT/'fold_assignments.csv',index=False)
    pd.DataFrame(foldrecords).to_csv(OUT/'fold_fit_class_counts.csv',index=False)
    pd.DataFrame(coef).to_csv(OUT/'coefficients_raw_logit_scale.csv',index=False)
    pd.DataFrame(same_score).to_csv(OUT/'same_score_stage_probability_differences.csv',index=False)
    (OUT/'fold_calibrators.json').write_text(json.dumps(models,indent=2),encoding='utf-8')
    weights=np.random.default_rng(42).multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)
    bootrows=[];summ=[]
    for scope,mask in cohort.items():
        bymodel={}
        for name in ['A','B','C_prime']:
            runs=[score_arrays(y,p[name],mask,group,weights)[0] for p in all_probs]
            bymodel[name]={k:np.nanmean([v[k] for v in runs],axis=0) for k in runs[0]}
            actual=r[(r.level=='repeat')&(r.scope==scope)&(r.model==name)]
            for metric in runs[0]:
                dist=bymodel[name][metric]
                summ.append(dict(scope=scope,model=name,metric=metric,mean=actual[metric].mean(),repeat_sd=actual[metric].std(ddof=1),bootstrap_low=np.nanquantile(dist,.025),bootstrap_high=np.nanquantile(dist,.975)))
        for reference in ['A','C_prime']:
            for metric in bymodel['B']:
                dist=bymodel['B'][metric]-bymodel[reference][metric]
                left=r[(r.level=='repeat')&(r.scope==scope)&(r.model=='B')].set_index('repeat_seed')[metric]
                right=r[(r.level=='repeat')&(r.scope==scope)&(r.model==reference)].set_index('repeat_seed')[metric]
                delta=left-right
                bootrows.append(dict(scope=scope,comparison='B_minus_'+reference,metric=metric,mean_difference=delta.mean(),repeat_sd=delta.std(ddof=1),ci_low=np.nanquantile(dist,.025),ci_high=np.nanquantile(dist,.975),positive_repeats=int((delta>0).sum()),negative_repeats=int((delta<0).sum())))
    pd.DataFrame(summ).to_csv(OUT/'metric_summary.csv',index=False)
    pd.DataFrame(bootrows).to_csv(OUT/'paired_cluster_bootstrap.csv',index=False)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in HASHES.items())
    (OUT/'audit.json').write_text(json.dumps(dict(source_hashes=HASHES,samples=2020,farmers=len(unique),stages={s:int((stages==s).sum()) for s in ['S','V','F','M']},base_checkpoint_seed=42,base_checkpoint_epoch=ck['best_epoch'],max_baseline_probability_difference=maxdiff,cv_repeats=SEEDS,folds=5,C=1.0,penalty='L2',solver='lbfgs',class_weight=None,feature_scaling='Pooled calibration training fold scaler shared by A and both B stage models',bootstrap='2000 paired farmer resamples of fixed cross fitted predictions with repeat metrics averaged no calibrator refitting',base_selection_limitation='Original base checkpoint selected on this validation set so calibration cross fitting does not remove upstream selection exposure',no_test_access=True,image_weights_unchanged=True,source_files_unchanged=True,sklearn_version=sklearn.__version__),indent=2),encoding='utf-8')
    print(pd.DataFrame(bootrows).query("comparison == 'B_minus_A' and metric in ['log_loss','macro_f1','accuracy','healthy_recall','drought_recall','healthy_to_drought','drought_to_healthy']").to_string(index=False),flush=True)
if __name__=='__main__': main()
