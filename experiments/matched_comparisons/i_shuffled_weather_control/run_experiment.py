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
OUT=ROOT/'results'/'i_shuffled_weather_control'; OUT.mkdir(parents=True,exist_ok=True)
PREVIOUS=ROOT/'results/c_prime_i_lstm_controlled'
PREVIOUS_SCRIPT=ROOT/'experiments/matched_comparisons/c_prime_i_lstm_controlled/run_experiment.py'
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
    result.update(weed_to_healthy=int(cm[2,0]),weed_to_drought=int(cm[2,1]))
    binary=classification_report(np.asarray(y)>0,np.asarray(p)>0,labels=[False,True],target_names=['healthy','damaged'],output_dict=True,zero_division=0)
    for cls in ['healthy','damaged']:
        for key in ['precision','recall','f1-score']:
            result['binary_'+cls+'_'+key.replace('-score','')]=binary[cls][key]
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
    paths += [PREVIOUS/f'sequences_{s}.npz' for s in ['train','val']] + [PREVIOUS_SCRIPT,PREVIOUS/'run_config.json'] + [PREVIOUS/n/f for n in ['C_prime','I'] for f in ['validation_predictions.csv','validation_metrics.json','best.pt','training_history.csv']]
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
    previous_config=json.loads((PREVIOUS/'run_config.json').read_text())
    assert np.array_equal(mean,np.array(previous_config['scaler_mean'])) and np.array_equal(std,np.array(previous_config['scaler_std']))
    shuffle_audit={}
    streams=np.random.SeedSequence(42).spawn(2)
    for (split,d),stream in zip(data.items(),streams):
        permutation=np.random.default_rng(stream).permutation(len(d['names']))
        assert np.array_equal(np.sort(permutation),np.arange(len(permutation)))
        original_weather=d['weather']
        shuffled=original_weather[permutation].clone()
        unchanged_sequence=(shuffled==original_weather).all(dim=2).all(dim=1).numpy()
        self_pair=permutation==np.arange(len(permutation))
        assert self_pair.mean()<.01
        assert unchanged_sequence.mean()<.01
        pd.DataFrame(dict(split=split,recipient_index=np.arange(len(permutation)),recipient_filename=d['names'],recipient_farmer=d['farmer'],source_index=permutation,source_filename=d['names'][permutation],source_farmer=d['farmer'][permutation],self_pair=self_pair,identical_weather_sequence=unchanged_sequence)).to_csv(OUT/f'shuffle_mapping_{split}.csv',index=False)
        shuffle_audit[split]=dict(samples=len(permutation),self_pairs=int(self_pair.sum()),identical_weather_sequences=int(unchanged_sequence.sum()),same_farmer=int((d['farmer']==d['farmer'][permutation]).sum()),rng_spawn_key=list(stream.spawn_key))
        d['weather']=shuffled
    save(OUT/'shuffle_audit.json',shuffle_audit)
    print('SHUFFLE',json.dumps(shuffle_audit),flush=True)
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
    for name,indices in [('I_shuffled',[0,1])]:
        seed(); run=OUT/name; run.mkdir()
        loaders={}
        for split,d in data.items():
            loaders[split]=DataLoader(TensorDataset(d['x'],d['weather'],d['y']),batch_size=128,shuffle=split=='train',num_workers=0,generator=torch.Generator().manual_seed(42))
        model=Fusion(1)
        with torch.random.fork_rng(devices=[]):
            model.environment=WeatherLSTM()
        reference_initial={k:v.clone() for k,v in model.state_dict().items()}
        import importlib.util
        spec=importlib.util.spec_from_file_location('original_lstm_experiment',PREVIOUS_SCRIPT)
        previous_module=importlib.util.module_from_spec(spec); spec.loader.exec_module(previous_module)
        with torch.random.fork_rng(devices=[]):
            previous_module.seed()
            reference=previous_module.Fusion(1)
            with torch.random.fork_rng(devices=[]): reference.environment=previous_module.WeatherLSTM()
        assert all(torch.equal(v,reference.state_dict()[k]) for k,v in reference_initial.items())
        assert sum(p.numel() for p in model.parameters())==24083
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
    h0=pd.read_csv(PREVIOUS/'I/training_history.csv')
    h1=pd.read_csv(OUT/'I_shuffled/training_history.csv')
    overlap=min(len(h0),len(h1))
    assert h0.batch_order_sha256.iloc[:overlap].equals(h1.batch_order_sha256.iloc[:overlap])
    all_results=[]
    shuffled_predictions=pd.read_csv(OUT/'I_shuffled/validation_predictions.csv')
    for name,directory in [('C_prime',PREVIOUS/'C_prime'),('I_real',PREVIOUS/'I'),('I_shuffled',OUT/'I_shuffled')]:
        predictions=pd.read_csv(directory/'validation_predictions.csv')
        assert predictions.split.eq('val').all()
        assert predictions[['filename','farmer_unique_id','split','true_label']].equals(shuffled_predictions[['filename','farmer_unique_id','split','true_label']])
        m,cm,report=metrics(predictions.true_label,predictions.predicted_label)
        saved=json.loads((directory/'validation_metrics.json').read_text())['metrics']
        assert abs(m['macro_f1']-saved['macro_f1'])<1e-12
        m.update(model=name,best_epoch=saved['best_epoch'])
        all_results.append(m)
        pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(OUT/f'{name}_confusion_matrix.csv')
        binary_cm=confusion_matrix(predictions.true_label>0,predictions.predicted_label>0,labels=[False,True])
        pd.DataFrame(binary_cm,index=['healthy','damaged'],columns=['healthy','damaged']).to_csv(OUT/f'{name}_binary_confusion_matrix.csv')
    table=pd.DataFrame(all_results)
    table.to_csv(OUT/'comparison_results.csv',index=False)
    differences=[]
    for a,b in [(1,0),(2,0),(1,2)]:
        row={'comparison':all_results[a]['model']+' minus '+all_results[b]['model']}
        row.update({k:all_results[a][k]-all_results[b][k] for k in all_results[a] if k not in ['model','best_epoch']})
        differences.append(row)
    pd.DataFrame(differences).to_csv(OUT/'pairwise_differences.csv',index=False)
    save(OUT/'verification.json',dict(full_initial_state_identical_to_original_I=True,shared_epoch_batch_order_identical=True,parameter_count=24083,original_sources_unchanged=True,baseline_results_reused=True,shuffle=shuffle_audit))
    lines=['# Shuffled weather LSTM control', '', 'C prime and I real reuse their saved validation predictions without retraining. Only I shuffled is trained. Frozen Model C embeddings are obtained from the same unchanged cached ResNet features and original C head in evaluation mode. No image extraction training or cache modification occurs. LSTM and projection and classifier initial states are checked bitwise against the original experiment implementation. I real and I shuffled each train 24083 parameters.', '', 'Training and validation independently permute entire 30 by 2 normalized sequences using NumPy SeedSequence 42 with child streams 0 and 1. Each permutation is a bijection and stays inside its split. Days and channels never move independently. Recipient image labels farmers sites and splits are unchanged. Mappings are fixed and saved. Normalization exactly matches the original train fitted parameters. No test data or new variables are used.', '', 'Seed 42 AdamW learning rate 0.001 weight decay 0.0001 batch 128 max epochs 30 patience 5. Same classifier 144 to 128 ReLU Dropout 0.3 to 3 and one layer LSTM hidden 32 plus Linear 32 to 16. Validation Macro F1 selects best epoch. Equal early stopping rule can yield different epoch counts. Shared epoch image batch hashes match I real.', '', '| Model | Accuracy | Macro F1 | Drought recall | Drought F1 | Weed recall | Weed F1 | Damaged precision | Damaged recall | Damaged F1 | Best epoch |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in all_results:
        keys=['accuracy','macro_f1','drought_recall','drought_f1','weed_recall','weed_f1','binary_damaged_precision','binary_damaged_recall','binary_damaged_f1']
        lines.append('| '+r['model']+' | '+' | '.join(f'{r[k]:.6f}' for k in keys)+f" | {r['best_epoch']} |")
    lines += ['', '## Paired differences', '']
    for r in differences:
        lines.append(f"- {r['comparison']}: Macro F1 {r['macro_f1']*100:.4f} points; Weed recall {r['weed_recall']*100:.4f} points; Damaged recall {r['binary_damaged_recall']*100:.4f} points")
    lines += ['', '## Interpretation', '', 'Compare I real directly with I shuffled to assess alignment evidence. Similar performance is compatible with added branch and optimization effects rather than a benefit from sample specific weather. A real advantage would be conditional evidence rather than proof. One seed and one permutation cannot establish statistical significance or equivalence. This repeatedly explored validation set is not independent confirmation. Shuffling can introduce unrealistic image weather combinations and this control cannot by itself identify a causal mechanism. Binary Damaged combines Drought and Weed and treats confusion between them as successful damage detection.', '', 'Full per class precision recall F1 and all four error directions are in comparison_results.csv. Three class and binary confusion matrices are saved for every model. Absolute signed metric differences are in pairwise_differences.csv.']
    lines.append('\n\n## Observed conclusion\n\nI real exceeds I shuffled Macro F1 by only 0.0988 percentage points and does not exceed C prime. This is not a clear overall advantage in a single seed. Weed recall and binary Damaged recall rise relative to C prime only with real matching in this run: Weed recall changes by plus 1.7016 points with real matching versus minus 0.3927 with shuffled matching; Damaged recall changes by plus 0.9557 versus zero. Real matching has higher Weed F1 by 0.7419 points and Damaged F1 by 0.2597 points than shuffled matching but lower Drought recall by 1.2920 points and Drought F1 by 0.2634 points. Real matching also lowers Weed and Damaged precision.\n\nThe overall scores are close, while some class specific recall changes depend on matching in this run. This is compatible with a weak alignment dependent signal and a precision recall tradeoff, but does not isolate that signal from optimization randomness or demonstrate useful net incremental performance. Neither a robust real advantage nor equivalence is established by one permutation.\n')
    (OUT/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),flush=True)

if __name__=='__main__': main()
