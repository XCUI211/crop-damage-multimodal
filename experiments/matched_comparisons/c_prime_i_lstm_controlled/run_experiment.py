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
OUT=ROOT/'results'/'c_prime_i_lstm_controlled'; OUT.mkdir(parents=True,exist_ok=True)
SRC=ROOT/'results/image_resolution_ablation/C_full_image_384'
NAMES=['healthy','drought','weed']
FEATURES=['daily_mean_temperature_c','daily_derived_relative_humidity_pct']
CONFIG=dict(lstm_input_channels=2,lstm_hidden_size=32,lstm_layers=1,sequence_length=30,sequence_order='day_30_to_day_1',seed=42,batch_size=128,learning_rate=.001,weight_decay=.0001,max_epochs=30,patience=5,loss='unweighted cross entropy',optimizer='AdamW',scheduler=None,image_embedding=128,environment_embedding=16,classifier='144 -> 128 ReLU Dropout 0.3 -> 3')

def seed():
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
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
    assert json.loads((OUT/'data_audit.json').read_text())['missing_sample_variables']==0
    for split,d in data.items():
        cached=np.load(OUT/f'sequences_{split}.npz',allow_pickle=False)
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
    for name,indices in [('C_prime',[0,1]),('I',[0,1])]:
        seed(); run=OUT/name; run.mkdir()
        loaders={}
        for split,d in data.items():
            loaders[split]=DataLoader(TensorDataset(d['x'],d['weather'],d['y']),batch_size=128,shuffle=split=='train',num_workers=0,generator=torch.Generator().manual_seed(42))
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
        audit[name]=dict(lstm_parameters=sum(p.numel() for p in model.environment.lstm.parameters()),weather_projection_parameters=sum(p.numel() for p in model.environment.projection.parameters()),classifier_parameters=sum(p.numel() for p in model.classifier.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),zero_environment=model.zero_environment)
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
                torch.save(dict(model_state_dict=model.state_dict(),best_epoch=epoch,features=[FEATURES[i] for i in indices],scaler_mean=mean[indices].tolist(),scaler_std=std[indices].tolist(),config=CONFIG,zero_environment=model.zero_environment,C_checkpoint_sha256=hashes[str(paths[0].relative_to(ROOT))]),run/'best.pt')
            else: stale+=1
            print(name,epoch,round(m['macro_f1'],6),'best',best_epoch,flush=True)
            if stale>=5: break
        model.load_state_dict(torch.load(run/'best.pt',map_location=device,weights_only=True)['model_state_dict'])
        m,cm,report,prob=evaluate(model,loaders['val'],device)
        assert abs(m['macro_f1']-best)<1e-12
        m.update(model=name,best_epoch=best_epoch,epochs_run=epoch,delta_macro_f1=m['macro_f1']-baseline['macro_f1'],delta_accuracy=m['accuracy']-baseline['accuracy'])
        results.append(m)
        pd.DataFrame(history).to_csv(run/'training_history.csv',index=False)
        pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(run/'confusion_matrix.csv')
        save(run/'validation_metrics.json',dict(metrics=m,classification_report=report))
        pred=pd.DataFrame(dict(filename=data['val']['names'],farmer_unique_id=data['val']['farmer'],split='val',true_label=data['val']['y'].numpy(),predicted_label=prob.argmax(1)))
        for i,c in enumerate(NAMES): pred['probability_'+c]=prob[:,i]
        pred.to_csv(run/'validation_predictions.csv',index=False)
        pd.DataFrame(results).to_csv(OUT/'comparison_results.csv',index=False)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in hashes.items())
    save(OUT/'control_audit.json',dict(models=audit,identical_classifier_initial_weights=True,identical_image_embedding=True,identical_data_order_seed=True,frozen_image_model=True))
    previous_control=pd.read_csv(ROOT/'results/c_prime_d_controlled/C_prime/validation_predictions.csv')
    current_control=pd.read_csv(OUT/'C_prime/validation_predictions.csv')
    assert previous_control.equals(current_control)
    h0=pd.read_csv(OUT/'C_prime/training_history.csv')
    h1=pd.read_csv(OUT/'I/training_history.csv')
    overlap=min(len(h0),len(h1))
    assert h0.batch_order_sha256.iloc[:overlap].equals(h1.batch_order_sha256.iloc[:overlap])
    difference={k:results[1][k]-results[0][k] for k in ['accuracy','macro_f1','drought_recall','drought_f1','drought_to_healthy','drought_to_weed','weed_recall','weed_f1','drought_precision','weed_precision']}
    save(OUT/'I_minus_C_prime.json',difference)
    lines=['# Matched C prime versus I temperature and derived RH LSTM', '', 'Seed 42. Frozen original C epoch 3 128 dimensional image representation from full image 384 caches. C prime concatenates 16 zeros. I consumes only chronological 30 by 2 daily mean temperature and derived RH. One layer LSTM hidden 32 then Linear 32 to 16. No rainfall wind pressure SAR inputs. Daily archive data processing and RH derivation are documented in data_rules.md.', '', 'Both final classifiers are 144 to 128 ReLU Dropout 0.3 to 3 with 18947 trainable parameters and bitwise identical initialization. Batch order hashes agree for shared epochs. C prime predictions reproduce the previous matched control exactly. LSTM uses native PyTorch recurrence with cuDNN disabled for that layer to support deterministic execution; no classifier setting changes. LSTM parameters 4608 and projection parameters 528 give 5136 additional trainable parameters in I, total 24083. C prime weather branch is frozen and bypassed.', '', 'AdamW learning rate 0.001 weight decay 0.0001 batch 128 maximum epochs 30 patience 5. Unweighted cross entropy. Validation Macro F1 selects best epoch only. No hyperparameter search. Train 16120 validation 2020 with fixed sample order and split. Scaling uses train channels over all timesteps. No test examples used in construction training or analysis. Original C checkpoint and feature caches remain unchanged.', '', '| Model | Accuracy | Macro F1 | Drought recall | Drought F1 | Drought to Healthy | Drought to Weed | Best epoch |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['model']} | {r['accuracy']:.6f} | {r['macro_f1']:.6f} | {r['drought_recall']:.6f} | {r['drought_f1']:.6f} | {r['drought_to_healthy']} | {r['drought_to_weed']} | {r['best_epoch']} |")
    delta={k:results[1][k]-results[0][k] for k in ['accuracy','macro_f1','drought_to_healthy','drought_to_weed']+[c+'_'+m for c in NAMES for m in ['precision','recall','f1']]}
    pd.DataFrame([delta]).to_csv(OUT/'I_minus_C_prime.csv',index=False)
    lines += ['', '## All class metrics', '', '| Model | Class | Precision | Recall | F1 |','|---|---|---:|---:|---:|']
    for r in results:
        for c in NAMES: lines.append(f"| {r['model']} | {c} | {r[c+'_precision']:.6f} | {r[c+'_recall']:.6f} | {r[c+'_f1']:.6f} |")
    lines += ['', f"I minus C prime Macro F1 {delta['macro_f1']*100:.4f} percentage points and accuracy {delta['accuracy']*100:.4f} points.", 'Single seed results on an already explored validation cohort do not establish generalization or causality. Derived humidity from daily aggregates is not observed daily mean relative humidity. No additional features or hidden sizes were tested.']
    (OUT/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),flush=True)

if __name__=='__main__': main()
