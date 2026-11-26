import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json
import hashlib
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import precision_recall_fscore_support
ROOT=Path.cwd()
OUT=ROOT/'results'/'c_prime_l_das_five_seeds'; OUT.mkdir(parents=True,exist_ok=True)
OLD=ROOT/'results/c_prime_i_five_seeds'
OLD_SCRIPT=ROOT/'experiments/matched_comparisons/c_prime_i_five_seeds/run_experiment.py'
CACHE=ROOT/'results/image_resolution_ablation/C_full_image_384'
SEEDS=[42,123,2024,3407,9999]
CONFIG=dict(batch_size=128,learning_rate=.001,weight_decay=.0001,max_epochs=30,patience=5,optimizer='AdamW',loss='unweighted cross entropy',scheduler=None,environment='DAS Linear 1 to 16 ReLU',classifier='144 to 128 ReLU Dropout 0.3 to 3',image_embedding=128,environment_embedding=16)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf-8')

def main():
    assert not (OUT/'per_seed_results.csv').exists()
    spec=importlib.util.spec_from_file_location('previous',OLD_SCRIPT)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    torch.set_num_threads(4);mod.seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    meta=pd.read_csv(OUT/'das_metadata.csv').set_index('filename')
    assert meta.index.is_unique and set(meta.split)=={'train','val'}
    good=meta[(meta.split=='train')&(meta.status=='valid')].das_raw
    median=float(good.median())
    filled=meta.das_raw.where(meta.status=='valid',median)
    mean=float(filled[meta.split=='train'].mean()); std=float(filled[meta.split=='train'].std(ddof=0))
    assert np.isfinite(filled).all() and std>0
    paths=[CACHE/'best_matched_image_only.pt',OLD_SCRIPT,OLD/'per_seed_results.csv',OUT/'das_metadata.csv']
    paths += [CACHE/f'image_features_{s}.npz' for s in ['train','val']]
    paths += [OLD/f'C_prime_seed_{seed}'/f for seed in SEEDS for f in ['best.pt','training_history.csv','validation_predictions.csv']]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    head=nn.Sequential(nn.Linear(2048,512),nn.ReLU(),nn.Dropout(.3),nn.Linear(512,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,3))
    head.load_state_dict(torch.load(CACHE/'best_matched_image_only.pt',map_location='cpu',weights_only=True)['model_state_dict'])
    head.requires_grad_(False).eval()
    data={}
    for split in ['train','val']:
        c=np.load(CACHE/f'image_features_{split}.npz',allow_pickle=False)
        names=c['filename'].astype(str); m=meta.loc[names]
        assert m.split.eq(split).all() and (c['split']==split).all()
        assert np.array_equal(m.target_class,c['target_class']) and np.array_equal(m.farmer_unique_id.astype(str),c['farmer_unique_id'].astype(str))
        with torch.no_grad():x=head[:-1](torch.tensor(c['features'],dtype=torch.float32)).detach()
        data[split]=dict(names=names,farmer=c['farmer_unique_id'],x=x,w=torch.tensor(((filled.loc[names].to_numpy()-mean)/std)[:,None],dtype=torch.float32),y=torch.tensor([mod.NAMES.index(v) for v in c['target_class']]))
    assert len(data['train']['y'])==16120 and len(data['val']['y'])==2020
    assert not set(data['train']['farmer'])&set(data['val']['farmer'])
    save(OUT/'run_config.json',dict(**CONFIG,seeds=SEEDS,train_samples=16120,val_samples=2020,scaler_mean=mean,scaler_std=std,imputation_train_median=median,imputation_counts=meta[meta.status!='valid'].split.value_counts().to_dict(),device=str(device),torch_version=str(torch.__version__),source_hashes=hashes))
    def extra(y,prob):
        pred=prob.argmax(1); pr,re,f,_=precision_recall_fscore_support(y!=0,pred!=0,labels=[False,True],zero_division=0)
        return dict(damaged_precision=pr[1],damaged_recall=re[1],damaged_f1=f[1],weed_to_healthy=int(((y==2)&(pred==0)).sum()),weed_to_drought=int(((y==2)&(pred==1)).sum()))
    results=[]; audit=[]
    oldrows=pd.read_csv(OLD/'per_seed_results.csv').set_index(['model','seed'])
    for seed in SEEDS:
        run=OUT/f'L_seed_{seed}';run.mkdir(exist_ok=False)
        prior=pd.read_csv(OLD/f'C_prime_seed_{seed}/validation_predictions.csv').set_index('filename').loc[data['val']['names']]
        y=data['val']['y'].numpy()
        assert prior.split.eq('val').all() and np.array_equal(prior.true_label,y)
        probs=prior[['probability_'+c for c in mod.NAMES]].to_numpy()
        baseline,bcm,_=mod.metrics(y,probs.argmax(1))
        assert abs(baseline['macro_f1']-oldrows.loc[('C_prime',seed),'macro_f1'])<1e-12
        baseline.update(extra(y,probs))
        results.append(dict(model='C_prime',seed=seed,best_epoch=int(oldrows.loc[('C_prime',seed),'best_epoch']),**baseline))
        pd.DataFrame(bcm,index=mod.NAMES,columns=mod.NAMES).to_csv(OUT/f'C_prime_seed_{seed}_confusion_matrix.csv')
        mod.seed(seed)
        loaders={s:DataLoader(TensorDataset(d['x'],d['w'],d['y']),batch_size=128,shuffle=s=='train',num_workers=0,generator=torch.Generator().manual_seed(seed)) for s,d in data.items()}
        model=mod.Fusion(1).to(device);model.zero_environment=False
        init={k:v.detach().cpu().clone() for k,v in model.classifier.state_dict().items()}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            control=mod.Fusion(1)
        assert all(torch.equal(init[k],v.cpu()) for k,v in control.classifier.state_dict().items())
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        best=-1;stale=0;hist=[]
        previous_history=pd.read_csv(OLD/f'C_prime_seed_{seed}/training_history.csv')
        for epoch in range(1,31):
            model.train();total=0.;order=hashlib.sha256()
            for x,w,yb in loaders['train']:
                order.update(x.numpy().tobytes());optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.cross_entropy(model(x.to(device),w.to(device)),yb.to(device))
                assert torch.isfinite(loss)
                loss.backward();optimizer.step();total+=loss.item()*len(yb)
            m,_,_,_=mod.evaluate(model,loaders['val'],device)
            h=dict(epoch=epoch,batch_order_sha256=order.hexdigest(),train_loss=total/16120,validation_loss=m['loss'],validation_accuracy=m['accuracy'],validation_macro_f1=m['macro_f1'])
            hist.append(h)
            if epoch<=len(previous_history):assert h['batch_order_sha256']==previous_history.iloc[epoch-1].batch_order_sha256
            if m['macro_f1']>best:
                best=m['macro_f1'];best_epoch=epoch;stale=0
                torch.save(dict(model_state_dict=model.state_dict(),config=dict(CONFIG,seed=seed),best_epoch=epoch,scaler_mean=mean,scaler_std=std,imputation_train_median=median,C_checkpoint_sha256=digest(CACHE/'best_matched_image_only.pt'),zero_environment=False),run/'best.pt')
            else:stale+=1
            print('L',seed,epoch,'val MacroF1',round(m['macro_f1'],6),'best',best_epoch,flush=True)
            if stale>=5:break
        model.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True)['model_state_dict'])
        m,cm,report,prob=mod.evaluate(model,loaders['val'],device)
        assert abs(m['macro_f1']-best)<1e-12
        m.update(extra(y,prob))
        results.append(dict(model='L',seed=seed,best_epoch=best_epoch,**m))
        pd.DataFrame(hist).to_csv(run/'training_history.csv',index=False)
        pd.DataFrame(cm,index=mod.NAMES,columns=mod.NAMES).to_csv(run/'confusion_matrix.csv')
        save(run/'validation_metrics.json',dict(metrics=m,classification_report=report))
        pred=pd.DataFrame(dict(filename=data['val']['names'],farmer_unique_id=data['val']['farmer'],split='val',true_label=y,predicted_label=prob.argmax(1)))
        for j,c in enumerate(mod.NAMES):pred['probability_'+c]=prob[:,j]
        pred.to_csv(run/'validation_predictions.csv',index=False)
        audit.append(dict(seed=seed,classifier_initialization_matches_original_recipe=True,shared_epoch_batch_orders_match=True,classifier_parameters=sum(p.numel() for p in model.classifier.parameters()),das_encoder_parameters=sum(p.numel() for p in model.environment.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters())))
    table=pd.DataFrame(results);table.to_csv(OUT/'per_seed_results.csv',index=False)
    fields=['accuracy','macro_f1']+[c+'_'+m for c in mod.NAMES for m in ['precision','recall','f1']]+['drought_to_healthy','drought_to_weed','weed_to_healthy','weed_to_drought','damaged_precision','damaged_recall','damaged_f1']
    summaries=[]
    for model,g in table.groupby('model'):
        row={'model':model}
        for f in fields:row[f+'_mean']=g[f].mean();row[f+'_std']=g[f].std(ddof=1)
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(OUT/'summary_mean_std.csv',index=False)
    c=table[table.model=='C_prime'].set_index('seed');l=table[table.model=='L'].set_index('seed')
    delta=l[fields]-c[fields];delta.to_csv(OUT/'paired_seed_differences.csv')
    assert all(digest(ROOT/p)==v for p,v in hashes.items())
    save(OUT/'control_audit.json',dict(runs=audit,source_hashes_unchanged=True,no_test_access=True,frozen_image_model=True,C_prime_reused=True))
    print(table[['model','seed','best_epoch','macro_f1','drought_recall','weed_recall']].to_string(index=False),flush=True)
    print('Mean paired changes',delta.mean().to_dict(),flush=True)
if __name__=='__main__':main()
