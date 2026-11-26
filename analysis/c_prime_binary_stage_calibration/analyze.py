import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import json
import hashlib
import warnings
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.special import expit,softmax
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
import sklearn

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
OLD=ROOT/'analysis/c_prime_growth_stage_calibration'
SRC=ROOT/'results/c_prime_i_five_seeds'
CACHE=ROOT/'results/image_resolution_ablation/C_full_image_384'
SEEDS=[42,123,2024,3407,9999]
STAGES=['S','V','F','M']
HASHES={}

def record(p):
    b=p.read_bytes();HASHES[str(p.relative_to(ROOT))]=hashlib.sha256(b).hexdigest();return b

def summarize(y,p,mask,groups,w):
    k=w.shape[1];cm=np.zeros((k,2,2));n=np.zeros(k);loss=np.zeros(k)
    pred=(p>.5).astype(int)
    for i in np.flatnonzero(mask):
        g=groups[i];cm[g,y[i],pred[i]]+=1;n[g]+=1
        loss[g]-=np.log(np.clip(p[i] if y[i] else 1-p[i],1e-15,1))
    cms=np.einsum('bk,kij->bij',w,cm);total=w@n
    tp=np.diagonal(cms,axis1=1,axis2=2);support=cms.sum(2);pc=cms.sum(1)
    f1=np.divide(2*tp,support+pc,out=np.zeros_like(tp),where=(support+pc)>0)
    result=dict(log_loss=np.divide(w@loss,total,out=np.full(len(total),np.nan),where=total>0),accuracy=np.divide(tp.sum(1),total,out=np.full(len(total),np.nan),where=total>0),macro_f1=np.where(total>0,f1.mean(1),np.nan),healthy_to_drought=cms[:,0,1],drought_to_healthy=cms[:,1,0])
    for j,c in enumerate(['healthy','drought']):
        result[c+'_recall']=np.divide(tp[:,j],support[:,j],out=np.full(len(total),np.nan),where=support[:,j]>0)
        result[c+'_precision']=np.divide(tp[:,j],pc[:,j],out=np.zeros(len(total)),where=pc[:,j]>0)
        result[c+'_f1']=f1[:,j]
    return result,cms

def main():
    assert not (OUT/'metrics_by_repeat.csv').exists()
    torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    savedpath=SRC/'C_prime_seed_42/validation_predictions.csv';record(savedpath)
    saved=pd.read_csv(savedpath).set_index('filename')
    cachepath=CACHE/'image_features_val.npz';record(cachepath)
    cache=np.load(cachepath,allow_pickle=False)
    fullnames=cache['filename'].astype(str);saved=saved.loc[fullnames]
    keep=saved.true_label.isin([0,1]).to_numpy();names=fullnames[keep];saved=saved.loc[names]
    assert saved.split.eq('val').all() and len(names)==1256 and len(set(names))==1256
    y=saved.true_label.to_numpy().astype(int);farmer=saved.farmer_unique_id.to_numpy().astype(str)
    assert np.array_equal(cache['farmer_unique_id'][keep].astype(str),farmer)
    assert np.array_equal(cache['target_class'][keep],np.array(['healthy','drought'])[y])
    stages=[]
    for name,f,label in zip(names,farmer,y):
        p=ROOT/'raw/EotG_data_final.tar/EotG_data_final_no_git/labels'/(Path(name).stem+'.json')
        rr=json.loads(record(p));assert len(rr)==1;r=rr[0]
        assert r['filename']==name and r['farmer_unique_id']==f and {'G':0,'DR':1}[r['damage']]==label
        assert r['growth_stage'] in STAGES;stages.append(r['growth_stage'])
    stages=np.array(stages)
    h=nn.Sequential(nn.Linear(2048,512),nn.ReLU(),nn.Dropout(.3),nn.Linear(512,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,3))
    hp=CACHE/'best_matched_image_only.pt';record(hp)
    h.load_state_dict(torch.load(hp,map_location='cpu',weights_only=True)['model_state_dict']);h.requires_grad_(False).eval()
    cp=SRC/'C_prime_seed_42/best.pt';record(cp);ck=torch.load(cp,map_location='cpu',weights_only=True)
    assert ck['zero_environment'] and ck['config']['seed']==42
    clf=nn.Sequential(nn.Linear(144,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,3))
    clf.load_state_dict({k[11:]:v for k,v in ck['model_state_dict'].items() if k.startswith('classifier.')});clf.requires_grad_(False).eval()
    zs=[];features=cache['features'][keep]
    with torch.no_grad():
        for start in range(0,len(names),128):
            x=h[:-1](torch.tensor(features[start:start+128],dtype=torch.float32))
            zs.append(clf(torch.cat([x,x.new_zeros((len(x),16))],1)).numpy())
    z=np.concatenate(zs).astype(float);probs=softmax(z,axis=1)
    assert np.array_equal(probs.argmax(1),saved.predicted_label)
    assert np.allclose(probs,saved[['probability_healthy','probability_drought','probability_weed']].to_numpy(),atol=2e-6,rtol=1e-5)
    score=z[:,1]-z[:,0];baseline=expit(score);basepred=(baseline>.5).astype(int)
    orig=saved.predicted_label.to_numpy()
    m=stages=='M';uncertain=(baseline>=.25)&(baseline<=.75)
    pair_error=((y==0)&(orig==1))|((y==1)&(orig==0))
    scopes={'all':np.ones(len(y),bool),'M':m,'non_M':~m,**{v:stages==v for v in ['S','V','F']},'uncertain':uncertain,'M_uncertain':m&uncertain,'original_pair_errors':pair_error,'M_original_pair_errors':m&pair_error,'original_predicted_weed':orig==2}
    u,groups=np.unique(farmer,return_inverse=True);one=np.ones((1,len(u)))
    counts=[];original_cm=[]
    for scope,mask in scopes.items():
        counts.append(dict(scope=scope,n=int(mask.sum()),farmers=len(set(farmer[mask])),healthy=int((mask&(y==0)).sum()),drought=int((mask&(y==1)).sum()),drought_fraction=float(y[mask].mean()) if mask.any() else np.nan))
        for true in [0,1]:
            for pred in [0,1,2]:original_cm.append(dict(scope=scope,true_label=true,original_predicted_label=pred,n=int((mask&(y==true)&(orig==pred)).sum())))
    pd.DataFrame(counts).to_csv(OUT/'cohort_counts.csv',index=False)
    pd.DataFrame(original_cm).to_csv(OUT/'original_three_class_confusions.csv',index=False)
    fp=OLD/'fold_assignments.csv';record(fp);folds=pd.read_csv(fp)
    foldout=[];records=[];coeff=[];fits=[];counter=[];predrows=[];prob_runs=[];cmsrows=[];errors=[]
    for repeat in SEEDS:
        f=folds[folds.repeat_seed==repeat].set_index('filename').loc[names]
        assert np.array_equal(f.farmer_unique_id.astype(str),farmer)
        assert f.groupby('farmer_unique_id').fold.nunique().eq(1).all()
        pred={key:np.full(len(y),np.nan) for key in ['A','B','C']}
        for fold in range(5):
            tr=np.flatnonzero(f.fold.to_numpy()!=fold);te=np.flatnonzero(f.fold.to_numpy()==fold)
            assert not set(farmer[tr])&set(farmer[te])
            assert set(y[tr])=={0,1} and set(stages[tr])==set(STAGES)
            mean=score[tr].mean();std=score[tr].std(ddof=0);sc=(score-mean)/std
            dummy=np.column_stack([stages==st for st in ['S','F','M']]).astype(float)
            nonm_weights=np.array([(stages[tr]==st).sum() for st in ['S','V','F']],dtype=float);nonm_weights/=nonm_weights.sum()
            designs={'A':sc[:,None],'B':np.column_stack([sc,dummy]),'C':np.column_stack([sc,dummy,sc[:,None]*dummy])}
            for model in ['A','B','C']:
                lr=LogisticRegression(C=1.0,l1_ratio=0.0,solver='lbfgs',max_iter=3000,tol=1e-9,class_weight=None,random_state=42)
                with warnings.catch_warnings():
                    warnings.simplefilter('error',ConvergenceWarning);lr.fit(designs[model][tr],y[tr])
                pred[model][te]=lr.predict_proba(designs[model][te])[:,1]
                b=lr.coef_[0];intercept=lr.intercept_[0]
                fit=dict(repeat_seed=repeat,fold=fold,model=model,score_mean=mean,score_std=std,coefficients=b.tolist(),intercept=float(intercept),iterations=int(lr.n_iter_.max()),fit_n=len(tr),train_farmers=len(set(farmer[tr])),test_n=len(te),test_farmers=len(set(farmer[te])))
                fits.append(fit)
                stage_params={}
                for stage in STAGES:
                    j={'S':1,'F':2,'M':3}.get(stage)
                    offset=b[j] if j and model!='A' else 0
                    interaction=b[j+3] if j and model=='C' else 0
                    slope=(b[0]+interaction)/std;raw_intercept=intercept+offset-slope*mean
                    stage_params[stage]=(raw_intercept,slope)
                    nstage=int((stages[tr]==stage).sum());nd=int(((stages[tr]==stage)&(y[tr]==1)).sum())
                    coeff.append(dict(repeat_seed=repeat,fold=fold,model=model,stage=stage,intercept_at_equal_image_odds=raw_intercept,slope_raw_log_odds=slope,stage_intercept_difference_vs_V=offset-interaction*mean/std,stage_slope_difference_vs_V=interaction/std,train_n=nstage,train_drought=nd,smoothed_train_stage_log_odds=float(np.log((nd+.5)/(nstage-nd+.5)))))
                for value in [-2.,-1.,0.,1.,2.]:
                    ps={stage:float(expit(iv+sl*value)) for stage,(iv,sl) in stage_params.items()}
                    nonm=sum(nonm_weights[j]*ps[stage] for j,stage in enumerate(['S','V','F']))
                    counter.append(dict(repeat_seed=repeat,fold=fold,model=model,image_log_odds=value,prob_S=ps['S'],prob_V=ps['V'],prob_F=ps['F'],prob_M=ps['M'],prob_nonM_training_weighted=nonm,M_minus_nonM=ps['M']-nonm))
            for i in te:foldout.append(dict(repeat_seed=repeat,fold=fold,filename=names[i],farmer_unique_id=farmer[i]))
        pred['image_binary']=baseline
        assert all(np.isfinite(v).all() for v in pred.values());prob_runs.append(pred)
        for model,prob in pred.items():
            yp=(prob>.5).astype(int)
            for scope,mask in scopes.items():
                met,cm=summarize(y,prob,mask,groups,one)
                records.append(dict(repeat_seed=repeat,model=model,scope=scope,**{k:float(v[0]) for k,v in met.items()}))
                for i in [0,1]:
                    for j in [0,1]:cmsrows.append(dict(repeat_seed=repeat,model=model,scope=scope,true_label=i,predicted_label=j,n=int(cm[0,i,j])))
                errors.append(dict(repeat_seed=repeat,model=model,scope=scope,original_binary_wrong=int((mask&(basepred!=y)).sum()),binary_errors_corrected=int((mask&(basepred!=y)&(yp==y)).sum()),binary_correct_damaged=int((mask&(basepred==y)&(yp!=y)).sum()),original_pair_errors=int((mask&pair_error).sum()),original_pair_errors_corrected=int((mask&pair_error&(yp==y)).sum())))
            for i in range(len(y)):predrows.append(dict(repeat_seed=repeat,fold=int(f.iloc[i].fold),model=model,filename=names[i],farmer_unique_id=farmer[i],growth_stage=stages[i],true_label=int(y[i]),original_three_class_prediction=int(orig[i]),image_log_odds=score[i],predicted_label=int(yp[i]),probability_drought=prob[i]))
        print('Completed repeat',repeat,flush=True)
    rr=pd.DataFrame(records);rr.to_csv(OUT/'metrics_by_repeat.csv',index=False)
    for file,rows in [('fold_assignments',foldout),('stage_coefficients',coeff),('same_score_stage_probabilities',counter),('cross_fitted_predictions',predrows),('confusion_matrices',cmsrows),('error_correction',errors)]:pd.DataFrame(rows).to_csv(OUT/(file+'.csv'),index=False)
    (OUT/'fold_models.json').write_text(json.dumps(fits,indent=2),encoding='utf-8')
    weights=np.random.default_rng(42).multinomial(len(u),np.full(len(u),1/len(u)),size=2000)
    sums=[];diffs=[]
    for scope,mask in scopes.items():
        boots={}
        for model in ['A','B','C','image_binary']:
            results=[summarize(y,v[model],mask,groups,weights)[0] for v in prob_runs]
            boots[model]={k:np.mean([v[k] for v in results],axis=0) for k in results[0]}
            actual=rr[(rr.scope==scope)&(rr.model==model)]
            for metric,dist in boots[model].items():
                finite=dist[np.isfinite(dist)];ci=np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]
                sums.append(dict(scope=scope,model=model,metric=metric,mean=actual[metric].mean(),repeat_sd=actual[metric].std(ddof=1),ci_low=ci[0],ci_high=ci[1],bootstrap_valid=len(finite)))
        for left,right in [('B','A'),('C','A'),('C','B'),('B','image_binary'),('C','image_binary')]:
            for metric in boots[left]:
                dist=boots[left][metric]-boots[right][metric];finite=dist[np.isfinite(dist)];ci=np.quantile(finite,[.025,.975]) if len(finite) else [np.nan,np.nan]
                l=rr[(rr.scope==scope)&(rr.model==left)].set_index('repeat_seed')[metric];r=rr[(rr.scope==scope)&(rr.model==right)].set_index('repeat_seed')[metric];delta=l-r
                diffs.append(dict(scope=scope,comparison=left+'_minus_'+right,metric=metric,mean_difference=delta.mean(),repeat_sd=delta.std(ddof=1),ci_low=ci[0],ci_high=ci[1],positive_repeats=int((delta>0).sum()),negative_repeats=int((delta<0).sum()),bootstrap_valid=len(finite)))
    pd.DataFrame(sums).to_csv(OUT/'metric_summary.csv',index=False)
    pd.DataFrame(diffs).to_csv(OUT/'paired_cluster_bootstrap.csv',index=False)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in HASHES.items())
    (OUT/'audit.json').write_text(json.dumps(dict(source_hashes=HASHES,original_validation_n=2020,excluded_true_weed=764,retained=1256,farmers=len(u),repeats=SEEDS,folds_reused_exactly=True,base_model_seed=42,C=1.0,penalty='L2',stage_reference='V',score_scaling='Mean and population SD from calibration training fold only',uncertain='Conditional Drought probability in [0.25,0.75] before calibration',bootstrap='2000 paired farmer resamples of fixed OOF predictions averaged over five repeats no refitting',no_test_access=True,no_base_model_changes=True,no_dropped_missing=True,source_files_unchanged=True,sklearn_version=sklearn.__version__),indent=2),encoding='utf-8')
    print(pd.DataFrame(diffs).query("scope in ['all','M','uncertain','M_uncertain'] and comparison in ['B_minus_A','C_minus_B'] and metric in ['log_loss','macro_f1','healthy_recall','drought_recall']").to_string(index=False),flush=True)
if __name__=='__main__':main()
