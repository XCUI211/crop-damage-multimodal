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
OUT=ROOT/'results'/'c_prime_i_five_seeds'; OUT.mkdir(parents=True,exist_ok=True)
PREVIOUS=ROOT/'results/c_prime_i_lstm_controlled'
SRC=ROOT/'results/image_resolution_ablation/C_full_image_384'
NAMES=['healthy','drought','weed']
FEATURES=['daily_mean_temperature_c','daily_derived_relative_humidity_pct']
CONFIG=dict(lstm_input_channels=2,lstm_hidden_size=32,lstm_layers=1,sequence_length=30,sequence_order='day_30_to_day_1',seed=42,batch_size=128,learning_rate=.001,weight_decay=.0001,max_epochs=30,patience=5,loss='unweighted cross entropy',optimizer='AdamW',scheduler=None,image_embedding=128,environment_embedding=16,classifier='144 -> 128 ReLU Dropout 0.3 -> 3')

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

class WeatherLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(input_size=2,hidden_size=32,num_layers=1,batch_first=True)
        self.projection=nn.Linear(32,16)
    def forward(self,weather):
        with torch.backends.cudnn.flags(enabled=False):
            _,(hidden,_)=self.lstm(weather)
        return self.projection(hidden[-1])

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
    assert json.loads((PREVIOUS/'data_audit.json').read_text())['missing_sample_variables']==0
    for split,d in data.items():
        cached=np.load(PREVIOUS/f'sequences_{split}.npz',allow_pickle=False)
        assert np.array_equal(cached['filename'],d['names'])
        d['weather']=cached['sequences']
        assert d['weather'].shape==(len(d['names']),30,2) and np.isfinite(d['weather']).all()
        d['y']=torch.tensor([NAMES.index(c) for c in d['labels']])
    mean=data['train']['weather'].astype(np.float64).mean(axis=(0,1))
    std=data['train']['weather'].astype(np.float64).std(axis=(0,1))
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
    for current_seed,name in [(s,n) for s in [42,123,2024,3407,9999] for n in ['C_prime','I']]:
        indices=[0,1]
        if name=='C_prime': initial_classifier=None
        seed(current_seed); run=OUT/f'{name}_seed_{current_seed}'; run.mkdir()
        loaders={}
        for split,d in data.items():
            loaders[split]=DataLoader(TensorDataset(d['x'],d['weather'],d['y']),batch_size=128,shuffle=split=='train',num_workers=0,generator=torch.Generator().manual_seed(current_seed))
        model=Fusion(1)
        with torch.random.fork_rng(devices=[]):
            model.environment=WeatherLSTM()
        model=model.to(device)
        model.zero_environment = name == 'C_prime'
        if model.zero_environment:
            model.environment.requires_grad_(False)
        state={k:v.detach().cpu().clone() for k,v in model.classifier.state_dict().items()}
        if initial_classifier is None:
            initial_classifier=state
        else:
            assert all(torch.equal(state[k],initial_classifier[k]) for k in state)
        audit[f'{name}_{current_seed}']=dict(lstm_parameters=sum(p.numel() for p in model.environment.lstm.parameters()),weather_projection_parameters=sum(p.numel() for p in model.environment.projection.parameters()),classifier_parameters=sum(p.numel() for p in model.classifier.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),zero_environment=model.zero_environment)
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
        a=pd.read_csv(OUT/f'C_prime_seed_{current_seed}/training_history.csv')
        b=pd.read_csv(OUT/f'I_seed_{current_seed}/training_history.csv')
        n=min(len(a),len(b))
        assert a.batch_order_sha256.iloc[:n].equals(b.batch_order_sha256.iloc[:n])
    for name in ['C_prime','I']:
        old=pd.read_csv(PREVIOUS/name/'validation_predictions.csv')
        new=pd.read_csv(OUT/f'{name}_seed_42/validation_predictions.csv')
        assert old.equals(new)
    table=pd.DataFrame(results)
    fields=['accuracy','macro_f1']+[c+'_'+m for c in NAMES for m in ['precision','recall','f1']]+['drought_to_healthy','drought_to_weed']
    summary=[]
    for name,group in table.groupby('model'):
        row={'model':name}
        for field in fields:
            row[field+'_mean']=group[field].mean()
            row[field+'_std']=group[field].std(ddof=1)
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT/'summary_mean_std.csv',index=False)
    c=table[table.model=='C_prime'].set_index('seed')
    i=table[table.model=='I'].set_index('seed')
    delta=pd.DataFrame({'seed':c.index})
    for field in fields: delta['delta_'+field]=(i[field]-c[field]).to_numpy()
    delta.to_csv(OUT/'paired_seed_differences.csv',index=False)
    config.update(seeds=[42,123,2024,3407,9999],seed42_predictions_reproduced=True,matched_batch_orders_verified=True)
    save(OUT/'run_config.json',config)
    lines=['# Matched C prime versus I across five seeds','','Same fixed frozen original C checkpoint and 128 dimensional image representations throughout. C prime appends 16 zeros; I uses only 30 daily mean temperature and derived RH pairs in chronological order. One layer LSTM hidden 32 plus Linear 32 to 16. Classifier 144 to 128 ReLU Dropout 0.3 to 3. Within each seed classifier initial tensors match and shared epoch image batch hashes match. C prime trainable parameters 18947; I 24083 including LSTM 4608 and projection 528.','','Training settings unchanged: AdamW learning rate 0.001 weight decay 0.0001 batch 128 maximum 30 epochs patience 5 unweighted cross entropy. Validation Macro F1 selects best epoch. Train 16120 validation 2020 and unchanged splits. No farmer overlap. Scaling uses training samples and timesteps only. Original sequences reused without regeneration. No test samples or files used. Seed 42 exactly reproduces saved C prime and I predictions. No hidden size changes or feature screening. Standard deviations use ddof 1.','','| Metric | C prime mean +- std | I mean +- std |','|---|---:|---:|']
    for f in fields: lines.append(f"| {f} | {summary[0][f+'_mean']:.6f} +- {summary[0][f+'_std']:.6f} | {summary[1][f+'_mean']:.6f} +- {summary[1][f+'_std']:.6f} |")
    lines+=['','## Paired differences','']
    for f in ['macro_f1','healthy_precision','healthy_recall','drought_precision','drought_recall','drought_f1','weed_precision','weed_recall','weed_f1']:
        v=delta['delta_'+f]
        lines.append(f"- {f}: mean change {v.mean()*100:.4f} percentage points; I higher on {int((v>0).sum())}/5 and tied on {int((v==0).sum())}/5 seeds")
    for cls in NAMES:
        pr=delta['delta_'+cls+'_precision']; re=delta['delta_'+cls+'_recall']
        lines.append(f"- {cls}: recall increased and precision decreased together on {int(((re>0)&(pr<0)).sum())}/5 seeds; precision increased and recall decreased together on {int(((pr>0)&(re<0)).sum())}/5")
    lines+=['','These repeats measure training randomness conditional on one frozen image checkpoint and one validation cohort already explored. They do not establish test generalization or causality. Full per seed metrics predictions confusion matrices best epochs histories and checkpoints are retained. Original sources remain unchanged.']
    (OUT/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),flush=True)

if __name__=='__main__': main()
