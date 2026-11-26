import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import csv, json, hashlib, random, sys
sys.path.insert(0, str(Path.cwd()))
from src.preliminary_mlp import train_model, CONFIG as C_CONFIG
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

ROOT=Path.cwd()
OUT=ROOT/'results'/'c_d_five_seeds'; OUT.mkdir(parents=True,exist_ok=True)
SRC=ROOT/'results/image_resolution_ablation/C_full_image_384'
NAMES=['healthy','drought','weed']
FEATURES=['era5_dewpoint_mean_10d_c','era5_temperature_min_30d_c']
CONFIG=dict(seed=42,batch_size=128,learning_rate=.001,weight_decay=.0001,max_epochs=30,patience=5,loss='unweighted cross entropy',optimizer='AdamW',scheduler=None,image_embedding=128,environment_embedding=16,classifier='144 -> 128 ReLU Dropout 0.3 -> 3')

def seed(value=42):
    random.seed(value); np.random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value)
    torch.use_deterministic_algorithms(True)

def save(path,value):
    path.write_text(json.dumps(value,indent=2),encoding='utf-8')

def metrics(y,p):
    report=classification_report(y,p,labels=[0,1,2],target_names=NAMES,output_dict=True,zero_division=0)
    cm=confusion_matrix(y,p,labels=[0,1,2])
    result=dict(accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=[0,1,2],average='macro'),drought_to_healthy=int(cm[1,0]),drought_to_weed=int(cm[1,2]))
    for name in NAMES:
        for key in ['precision','recall','f1-score']:
            result[name+'_'+key.replace('-score','')]=report[name][key]
    return result,cm,report

class Fusion(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.environment=nn.Sequential(nn.Linear(n,16),nn.ReLU())
        self.classifier=nn.Sequential(nn.Linear(144,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,3))
    def forward(self,x,w):
        return self.classifier(torch.cat([x,self.environment(w)],dim=1))

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); ps=[]; ys=[]; loss=0
    for x,w,y in loader:
        z=model(x.to(device),w.to(device))
        loss+=nn.functional.cross_entropy(z,y.to(device),reduction='sum').item()
        ps.append(z.softmax(1).cpu().numpy()); ys.append(y.numpy())
    prob=np.concatenate(ps); y=np.concatenate(ys)
    result,cm,report=metrics(y,prob.argmax(1)); result['loss']=loss/len(y)
    return result,cm,report,prob

def main():
    assert not (OUT/'run_config.json').exists(), 'Refusing overwrite'
    torch.set_num_threads(4); seed()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths=[SRC/'best_matched_image_only.pt',SRC/'validation_predictions_matched_image_only.csv',SRC/'training_result.json']+[SRC/f'image_features_{s}.npz' for s in ['train','val']]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    ck=torch.load(paths[0],map_location='cpu',weights_only=True)
    assert ck['best_epoch']==3 and ck['label_mapping']==dict(zip(NAMES,range(3)))
    head=nn.Sequential(nn.Linear(2048,512),nn.ReLU(),nn.Dropout(.3),nn.Linear(512,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,3))
    head.load_state_dict(ck['model_state_dict'],strict=True); head.requires_grad_(False).eval()
    data={}
    for split in ['train','val']:
        cache=np.load(SRC/f'image_features_{split}.npz',allow_pickle=False)
        names=cache['filename'].astype(str)
        assert len(set(names))==len(names) and (cache['split']==split).all()
        x=torch.tensor(cache['features'],dtype=torch.float32)
        assert x.shape==(len(names),2048) and torch.isfinite(x).all()
        with torch.no_grad():
            embedding=head[:-1](x).detach()
            logits=head(x)
        data[split]=dict(names=names,farmer=cache['farmer_unique_id'].astype(str),labels=cache['target_class'].astype(str),x=embedding,raw=x.numpy(),logits=logits)
    assert not set(data['train']['farmer']) & set(data['val']['farmer'])
    envpath=ROOT/'analysis/era5_integration_statistics/outputs/era5_enriched_samples.csv'
    with envpath.open(encoding='utf-8-sig',newline='') as f:
        env=pd.DataFrame(r for r in csv.DictReader(f) if r['existing_split'] in ['train','val'])
    assert env.filename.is_unique
    env=env.set_index('filename')
    for split,d in data.items():
        rows=env.loc[d['names']]
        assert (rows.existing_split==split).all() and np.array_equal(rows.farmer_unique_id,d['farmer']) and np.array_equal(rows.target_class,d['labels'])
        d['weather']=rows[FEATURES].astype(float).to_numpy()
        assert np.isfinite(d['weather']).all()
        d['y']=torch.tensor([NAMES.index(c) for c in d['labels']])
    mean=data['train']['weather'].mean(0); std=data['train']['weather'].std(0)
    assert (std>0).all()
    for d in data.values(): d['weather']=torch.tensor((d['weather']-mean)/std,dtype=torch.float32)
    original=pd.read_csv(paths[1]).set_index('filename').loc[data['val']['names']]
    assert (original.split=='val').all() and np.array_equal(original.true_label,data['val']['y'].numpy())
    probs=data['val']['logits'].softmax(1).numpy()
    assert np.array_equal(probs.argmax(1),original.predicted_label)
    saved=original[[f'probability_{c}' for c in NAMES]].to_numpy()
    assert np.allclose(probs,saved,atol=1e-5)
    config=dict(CONFIG,device=str(device),torch_version=str(torch.__version__),scaler_mean=mean.tolist(),scaler_std=std.tolist(),features=FEATURES,source_hashes=hashes,train_samples=len(data['train']['names']),validation_samples=len(data['val']['names']),baseline_max_probability_difference=float(np.abs(probs-saved).max()),frozen_C_embedding='Frozen C head output before final Linear using original 384 ResNet cached features')
    save(OUT/'run_config.json',config)
    config.update(seeds=[42,123,2024,3407,9999],D_image_source='Same original seed 42 best C held fixed for all D seeds',scope='C head randomness and D fusion head randomness only')
    save(OUT/'run_config.json',config)
    results=[]
    for current_seed in [42,123,2024,3407,9999]:
        c_run=OUT/f'C_seed_{current_seed}'
        c_run.mkdir()
        c_config=dict(C_CONFIG,random_seed=current_seed)
        arrays={'image':{split:d['raw'] for split,d in data.items()}}
        rows={split:[dict(filename=n,farmer_unique_id=f,split=split,target_class=l) for n,f,l in zip(d['names'],d['farmer'],d['labels'])] for split,d in data.items()}
        cr=train_model('matched_image_only',arrays,rows,c_run,device,c_config)
        cp=pd.read_csv(c_run/'validation_predictions_matched_image_only.csv')
        cmets,_,_=metrics(cp.true_label,cp.predicted_label)
        cmets.update(model='C',seed=current_seed,best_epoch=cr['best_epoch'],epochs_run=cr['epochs_run'])
        results.append(cmets)
        if current_seed==42:
            assert np.array_equal(cp.predicted_label,original.predicted_label)
            assert cr['best_epoch']==3
        seed(current_seed)
        name='D'; indices=[0]; run=OUT/f'D_seed_{current_seed}'; run.mkdir()
        loaders={}
        for split,d in data.items():
            loaders[split]=DataLoader(TensorDataset(d['x'],d['weather'][:,indices],d['y']),batch_size=128,shuffle=split=='train',num_workers=0,generator=torch.Generator().manual_seed(current_seed))
        model=Fusion(1).to(device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        best=-1; stale=0; history=[]
        for epoch in range(1,31):
            model.train(); total=0
            for x,w,y in loaders['train']:
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.cross_entropy(model(x.to(device),w.to(device)),y.to(device))
                assert torch.isfinite(loss)
                loss.backward(); optimizer.step(); total+=loss.item()*len(y)
            m,_,_,_=evaluate(model,loaders['val'],device)
            history.append(dict(epoch=epoch,train_loss=total/len(data['train']['y']),validation_loss=m['loss'],validation_accuracy=m['accuracy'],validation_macro_f1=m['macro_f1']))
            if m['macro_f1']>best:
                best=m['macro_f1']; best_epoch=epoch; stale=0
                torch.save(dict(model_state_dict=model.state_dict(),best_epoch=epoch,features=[FEATURES[i] for i in indices],scaler_mean=mean[indices].tolist(),scaler_std=std[indices].tolist(),config=dict(CONFIG,seed=current_seed),C_checkpoint_sha256=hashes[str(paths[0].relative_to(ROOT))]),run/'best.pt')
            else: stale+=1
            print(name,current_seed,epoch,round(m['macro_f1'],6),'best',best_epoch,flush=True)
            if stale>=5: break
        model.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True)['model_state_dict'])
        m,cm,report,prob=evaluate(model,loaders['val'],device)
        assert abs(m['macro_f1']-best)<1e-12
        m.update(model=name,seed=current_seed,best_epoch=best_epoch,epochs_run=epoch)
        results.append(m)
        if current_seed==42:
            old=pd.read_csv(ROOT/'results/c_frozen_era5_mlp/D/validation_predictions.csv')
            assert np.array_equal(prob.argmax(1),old.predicted_label)
            assert best_epoch==5
        pd.DataFrame(history).to_csv(run/'training_history.csv',index=False)
        pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(run/'confusion_matrix.csv')
        save(run/'validation_metrics.json',dict(metrics=m,classification_report=report))
        pred=pd.DataFrame(dict(filename=data['val']['names'],farmer_unique_id=data['val']['farmer'],split='val',true_label=data['val']['y'].numpy(),predicted_label=prob.argmax(1)))
        for i,c in enumerate(NAMES): pred['probability_'+c]=prob[:,i]
        pred.to_csv(run/'validation_predictions.csv',index=False)
        pd.DataFrame(results).to_csv(OUT/'per_seed_results.csv',index=False)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in hashes.items())
    table=pd.DataFrame(results)
    fields=['macro_f1','accuracy','drought_recall','drought_f1','drought_precision','drought_to_healthy','drought_to_weed']
    summary=[]
    for model,group in table.groupby('model'):
        row={'model':model}
        for field in fields:
            row[field+'_mean']=group[field].mean()
            row[field+'_std']=group[field].std(ddof=1)
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT/'summary_mean_std.csv',index=False)
    c=table[table.model=='C'].set_index('seed')
    d=table[table.model=='D'].set_index('seed')
    differences=pd.DataFrame({'seed':c.index})
    for field in fields:
        differences['delta_'+field]=(d[field]-c[field]).to_numpy()
    differences.to_csv(OUT/'paired_seed_differences.csv',index=False)
    lines=['# C and D five seed validation comparison','','C repeats the original 2048 to 512 to 128 to 3 head on frozen 384 backbone features. D repeats the original fusion architecture on the fixed original best C 128 dimensional representation plus 10 day dewpoint. The original C checkpoint is fixed for every D seed rather than replaced by each newly trained C. This preserves the previous D experiment. Seed variability is conditional on that frozen representation. C and D have different classifier structures, so this is not an isolated causal test of dewpoint.','','Train 16120 validation 2020. Original splits preserved. No test caches or prediction files accessed. Mixed ERA5 table retained train and validation rows only before analysis. Scaling fitted on train only. Seed 42 predictions and best epochs reproduce both previous C and D. Source hashes unchanged. All seeds use the previous AdamW learning rate 0.001 weight decay 0.0001 batch 128 maximum 30 epochs patience 5. Checkpoint selection uses validation Macro F1.','','| Model | Macro F1 mean +- std | Accuracy mean +- std | Drought recall mean +- std | Drought F1 mean +- std | Drought to Healthy mean | Drought to Weed mean |','|---|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        cells=[r['model']]+[f"{r[f+'_mean']:.6f} +- {r[f+'_std']:.6f}" for f in fields[:4]]+[f"{r[f+'_mean']:.2f}" for f in fields[-2:]]
        lines.append('| '+' | '.join(cells)+' |')
    delta=differences.delta_macro_f1
    dr=differences.delta_drought_recall
    lines += ['',f'D wins Macro F1 on {int((delta>0).sum())}/5 seeds. Mean paired gain {delta.mean():.6f}; paired gain sample standard deviation {delta.std(ddof=1):.6f}.',f'Drought recall improves on {int((dr>0).sum())}/5 seeds. Mean change {dr.mean():.6f}.',f'Mean Drought precision change {differences.delta_drought_precision.mean():.6f}.', '', '| Seed | D minus C Macro F1 |','|---|---:|']
    for r in differences.itertuples(): lines.append(f'| {r.seed} | {r.delta_macro_f1:.6f} |')
    lines += ['', 'Five seeds on one repeatedly explored validation set do not provide independent sample replications or establish test generalization. Compare the paired mean gain with its standard deviation and individual outcomes rather than claiming significance from a positive mean alone. No additional environmental variables were screened. Full per class precision recall F1 are in per_seed_results.csv; each run contains predictions confusion matrix history and best checkpoint.']
    (OUT/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),flush=True)

if __name__=='__main__': main()
