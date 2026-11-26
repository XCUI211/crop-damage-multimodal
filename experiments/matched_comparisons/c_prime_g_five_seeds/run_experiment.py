import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import csv, json, hashlib, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

ROOT=Path.cwd()
OUT=ROOT/'results'/'c_prime_g_five_seeds'; OUT.mkdir(parents=True,exist_ok=True)
SRC=ROOT/'results/image_resolution_ablation/C_full_image_384'
NAMES=['healthy','drought','weed']
FEATURES=['era5_precipitation_sum_30d_mm','era5_temperature_min_30d_c','era5_dewpoint_mean_10d_c']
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
        environmental = x.new_zeros((len(x),16)) if self.zero_environment else self.environment(w)
        return self.classifier(torch.cat([x,environmental],dim=1))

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
        data[split]=dict(names=names,farmer=cache['farmer_unique_id'].astype(str),labels=cache['target_class'].astype(str),x=embedding,logits=logits)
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
    baseline,cm,report=metrics(original.true_label,original.predicted_label)
    baseline.update(model='C',best_epoch=3)
    results=[]
    initial_classifier=None
    audit={}
    print('AUDIT',json.dumps(config),flush=True)
    for current_seed,name in [(s,n) for s in [42,123,2024,3407,9999] for n in ['C_prime','G']]:
        indices=[0,1,2]
        if name=='C_prime': initial_classifier=None
        seed(current_seed); run=OUT/f'{name}_seed_{current_seed}'; run.mkdir()
        loaders={}
        for split,d in data.items():
            loaders[split]=DataLoader(TensorDataset(d['x'],d['weather'][:,indices],d['y']),batch_size=128,shuffle=split=='train',num_workers=0,generator=torch.Generator().manual_seed(current_seed))
        model=Fusion(1)
        with torch.random.fork_rng(devices=[]):
            model.environment=nn.Sequential(nn.Linear(3,16),nn.ReLU())
        model=model.to(device)
        model.zero_environment = name == 'C_prime'
        if model.zero_environment:
            model.environment.requires_grad_(False)
        state={k:v.detach().cpu().clone() for k,v in model.classifier.state_dict().items()}
        if initial_classifier is None:
            initial_classifier=state
        else:
            assert all(torch.equal(state[k],initial_classifier[k]) for k in state)
        audit[f'{name}_{current_seed}']=dict(classifier_parameters=sum(p.numel() for p in model.classifier.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),zero_environment=model.zero_environment)
        optimizer=torch.optim.AdamW(filter(lambda p:p.requires_grad, model.parameters()),lr=.001,weight_decay=.0001)
        best=-1; stale=0; history=[]
        for epoch in range(1,31):
            model.train(); total=0
            order_digest=hashlib.sha256()
            for x,w,y in loaders['train']:
                order_digest.update(x.numpy().tobytes())
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.cross_entropy(model(x.to(device),w.to(device)),y.to(device))
                assert torch.isfinite(loss)
                loss.backward(); optimizer.step(); total+=loss.item()*len(y)
            m,_,_,_=evaluate(model,loaders['val'],device)
            history.append(dict(epoch=epoch,batch_order_sha256=order_digest.hexdigest(),train_loss=total/len(data['train']['y']),validation_loss=m['loss'],validation_accuracy=m['accuracy'],validation_macro_f1=m['macro_f1']))
            if m['macro_f1']>best:
                best=m['macro_f1']; best_epoch=epoch; stale=0
                torch.save(dict(model_state_dict=model.state_dict(),best_epoch=epoch,features=[FEATURES[i] for i in indices],scaler_mean=mean[indices].tolist(),scaler_std=std[indices].tolist(),config=dict(CONFIG,seed=current_seed),zero_environment=model.zero_environment,C_checkpoint_sha256=hashes[str(paths[0].relative_to(ROOT))]),run/'best.pt')
            else: stale+=1
            print(name,current_seed,epoch,round(m['macro_f1'],6),'best',best_epoch,flush=True)
            if stale>=5: break
        model.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True)['model_state_dict'])
        m,cm,report,prob=evaluate(model,loaders['val'],device)
        assert abs(m['macro_f1']-best)<1e-12
        m.update(model=name,seed=current_seed,best_epoch=best_epoch,epochs_run=epoch,delta_macro_f1=m['macro_f1']-baseline['macro_f1'],delta_accuracy=m['accuracy']-baseline['accuracy'])
        m['damage_binary_recall']=float(cm[1:,1:].sum()/cm[1:,:].sum())
        m['damage_binary_precision']=float(cm[1:,1:].sum()/cm[:,1:].sum())
        results.append(m)
        pd.DataFrame(history).to_csv(run/'training_history.csv',index=False)
        pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(run/'confusion_matrix.csv')
        save(run/'validation_metrics.json',dict(metrics=m,classification_report=report))
        pred=pd.DataFrame(dict(filename=data['val']['names'],farmer_unique_id=data['val']['farmer'],split='val',true_label=data['val']['y'].numpy(),predicted_label=prob.argmax(1)))
        for i,c in enumerate(NAMES): pred['probability_'+c]=prob[:,i]
        pred.to_csv(run/'validation_predictions.csv',index=False)
        pd.DataFrame(results).to_csv(OUT/'per_seed_results.csv',index=False)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in hashes.items())
    save(OUT/'control_audit.json',dict(models=audit,identical_classifier_initial_weights=True,identical_image_embedding=True,identical_data_order_seed=True,frozen_image_model=True))
    for current_seed in [42,123,2024,3407,9999]:
        h0=pd.read_csv(OUT/f'C_prime_seed_{current_seed}/training_history.csv')
        h1=pd.read_csv(OUT/f'G_seed_{current_seed}/training_history.csv')
        overlap=min(len(h0),len(h1))
        assert h0.batch_order_sha256.iloc[:overlap].equals(h1.batch_order_sha256.iloc[:overlap])
    for name in ['C_prime','G']:
        old=pd.read_csv(ROOT/f'results/c_prime_g_controlled/{name}/validation_predictions.csv')
        new=pd.read_csv(OUT/f'{name}_seed_42/validation_predictions.csv')
        assert old.equals(new)
    table=pd.DataFrame(results)
    fields=['accuracy','macro_f1']+[c+'_'+m for c in NAMES for m in ['precision','recall','f1']]+['drought_to_healthy','drought_to_weed','damage_binary_recall','damage_binary_precision']
    summary=[]
    for name,group in table.groupby('model'):
        row={'model':name}
        for field in fields:
            row[field+'_mean']=group[field].mean()
            row[field+'_std']=group[field].std(ddof=1)
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT/'summary_mean_std.csv',index=False)
    c=table[table.model=='C_prime'].set_index('seed')
    g=table[table.model=='G'].set_index('seed')
    delta=pd.DataFrame({'seed':c.index})
    for field in fields: delta['delta_'+field]=(g[field]-c[field]).to_numpy()
    delta.to_csv(OUT/'paired_seed_differences.csv',index=False)
    config.update(seeds=[42,123,2024,3407,9999],seed42_predictions_reproduced=True,matched_batch_orders_verified=True)
    save(OUT/'run_config.json',config)
    lines=['# Matched C prime and G across five seeds','','The original C best checkpoint remains frozen and identical across all runs. Only the classifier and G weather encoder train. C prime has exact zero environmental input. The 128 dimensional image representation and classifier architecture 144 to 128 ReLU Dropout 0.3 to 3 are unchanged. Classifier initial tensors match bitwise within each seed and batch hashes match for shared epochs. The G encoder is 3 to 16 ReLU. Weather variables are only ERA5 30 day precipitation sum 30 day minimum temperature and 10 day mean dewpoint. Scaling uses training mean and population standard deviation. Seed 42 predictions reproduce both previous experiments exactly.','','Train 16120 and validation 2020 with unchanged splits and no farmer overlap. No test cache or prediction file used. Mixed source CSV rows are retained only for train and validation before numerical processing. AdamW learning rate 0.001 weight decay 0.0001 batch 128 maximum epochs 30 patience 5. Main validation Macro F1 selects checkpoints. Same configuration all runs. Original source hashes unchanged.','','Standard deviations are sample standard deviations across five seeds. Binary damage recall counts a true Drought or Weed sample as detected when predicted either Drought or Weed. It therefore counts Drought to Weed and Weed to Drought as successful damage detection and must not be confused with correct three class identification.','','| Metric | C prime mean +- std | G mean +- std |','|---|---:|---:|']
    for field in fields:
        lines.append(f"| {field} | {summary[0][field+'_mean']:.6f} +- {summary[0][field+'_std']:.6f} | {summary[1][field+'_mean']:.6f} +- {summary[1][field+'_std']:.6f} |")
    lines+=['','## Paired changes','']
    for field in ['macro_f1','drought_recall','drought_precision','drought_f1','weed_recall','weed_precision','weed_f1','damage_binary_recall','damage_binary_precision']:
        values=delta['delta_'+field]
        lines.append(f"- {field}: G higher on {int((values>0).sum())}/5 seeds and tied on {int((values==0).sum())}/5; mean change {values.mean()*100:.4f} percentage points; change standard deviation {values.std(ddof=1)*100:.4f} points")
    lines+=['', 'These repeats measure training randomness conditional on one frozen image checkpoint and one repeatedly explored validation set. They do not establish generalization or a causal contribution of weather. Precision recall tradeoffs should be judged jointly with Macro F1 and per class F1. No additional feature search was performed. Per seed predictions confusion matrices class metrics histories and checkpoints are retained.']
    (OUT/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),flush=True)

if __name__=='__main__': main()
