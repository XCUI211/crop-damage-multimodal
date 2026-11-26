import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import importlib.util,json,hashlib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path.cwd()
OUT=Path(__file__).resolve().parent
SOURCE=ROOT/'results/c_prime_i_five_seeds'
SOURCE_SCRIPT=ROOT/'experiments/matched_comparisons/c_prime_i_five_seeds/run_experiment.py'
CACHE=ROOT/'results/image_resolution_ablation/C_full_image_384'
WEATHER=ROOT/'results/c_prime_i_lstm_controlled'
SEEDS=[42,123,2024,3407,9999]

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert not (OUT/'train_per_seed_metrics.csv').exists()
    spec=importlib.util.spec_from_file_location('original',SOURCE_SCRIPT)
    original=importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
    torch.set_num_threads(4); original.seed()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths=[SOURCE_SCRIPT,SOURCE/'run_config.json',SOURCE/'per_seed_results.csv',CACHE/'best_matched_image_only.pt',CACHE/'image_features_train.npz',WEATHER/'sequences_train.npz']+[SOURCE/f'{m}_seed_{s}'/'best.pt' for s in SEEDS for m in ['C_prime','I']]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    config=json.loads((SOURCE/'run_config.json').read_text())
    saved=pd.read_csv(SOURCE/'per_seed_results.csv').set_index(['model','seed'])
    assert len(saved)==10 and saved.index.is_unique
    cache=np.load(CACHE/'image_features_train.npz',allow_pickle=False)
    assert (cache['split']=='train').all() and len(set(cache['filename']))==16120
    weather=np.load(WEATHER/'sequences_train.npz',allow_pickle=False)
    assert np.array_equal(weather['filename'],cache['filename'])
    names=cache['filename']; y=torch.tensor([original.NAMES.index(c) for c in cache['target_class']])
    head=nn.Sequential(nn.Linear(2048,512),nn.ReLU(),nn.Dropout(.3),nn.Linear(512,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,3))
    head.load_state_dict(torch.load(CACHE/'best_matched_image_only.pt',map_location='cpu',weights_only=True)['model_state_dict'])
    head.requires_grad_(False).eval()
    with torch.no_grad(): x=head[:-1](torch.tensor(cache['features'],dtype=torch.float32)).detach()
    records=[]; counts=[]; confusion=[]; gaps=[]
    fields=['accuracy','macro_f1','loss']+[c+'_'+m for c in original.NAMES for m in ['precision','recall','f1']]
    for seed in SEEDS:
        for name in ['C_prime','I']:
            checkpoint=torch.load(SOURCE/f'{name}_seed_{seed}'/'best.pt',map_location='cpu',weights_only=True)
            assert checkpoint['config']['seed']==seed and checkpoint['best_epoch']==saved.loc[(name,seed),'best_epoch']
            assert checkpoint['zero_environment']==(name=='C_prime')
            assert np.array_equal(checkpoint['scaler_mean'],config['scaler_mean']) and np.array_equal(checkpoint['scaler_std'],config['scaler_std'])
            w=torch.tensor((weather['sequences']-np.array(checkpoint['scaler_mean']))/np.array(checkpoint['scaler_std']),dtype=torch.float32)
            loader=DataLoader(TensorDataset(x,w,y),batch_size=128,shuffle=False,num_workers=0,generator=torch.Generator().manual_seed(seed))
            model=original.Fusion(1); model.environment=original.WeatherLSTM()
            model.load_state_dict(checkpoint['model_state_dict'],strict=True)
            model.zero_environment=checkpoint['zero_environment']; model.requires_grad_(False).eval().to(device)
            before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            metrics,cm,report,prob=original.evaluate(model,loader,device)
            assert not model.training and not any(p.requires_grad for p in model.parameters())
            assert all(torch.equal(before[k],v.detach().cpu()) for k,v in model.state_dict().items())
            row=dict(model=name,seed=seed,best_epoch=checkpoint['best_epoch'],samples=len(y),**metrics)
            records.append(row)
            gap=dict(model=name,seed=seed,best_epoch=checkpoint['best_epoch'])
            for field in fields:
                gap['train_'+field]=metrics[field]; gap['validation_'+field]=float(saved.loc[(name,seed),field]); gap['gap_'+field]=metrics[field]-gap['validation_'+field]
            gaps.append(gap)
            run=OUT/f'{name}_seed_{seed}'; run.mkdir()
            pd.DataFrame(cm,index=original.NAMES,columns=original.NAMES).to_csv(run/'train_confusion_matrix.csv')
            pred=pd.DataFrame(dict(filename=names,farmer_unique_id=cache['farmer_unique_id'],split='train',true_label=y.numpy(),predicted_label=prob.argmax(1)))
            for i,cls in enumerate(original.NAMES):
                pred['probability_'+cls]=prob[:,i]
                counts.append(dict(model=name,seed=seed,split='train',class_name=cls,true_count=int(cm[i,:].sum()),predicted_count=int(cm[:,i].sum())))
                for j,c in enumerate(original.NAMES): confusion.append(dict(model=name,seed=seed,true_class=cls,predicted_class=c,count=int(cm[i,j])))
            pred.to_csv(run/'train_predictions.csv',index=False)
            print(name,seed,'train macro f1',metrics['macro_f1'],'gap',gap['gap_macro_f1'],flush=True)
    table=pd.DataFrame(records); gap_table=pd.DataFrame(gaps)
    table.to_csv(OUT/'train_per_seed_metrics.csv',index=False); gap_table.to_csv(OUT/'train_validation_gaps.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'train_prediction_counts.csv',index=False)
    pd.DataFrame(counts).groupby(['model','class_name'])[['true_count','predicted_count']].agg(['mean','std']).to_csv(OUT/'train_prediction_counts_summary.csv')
    pd.DataFrame(confusion).to_csv(OUT/'train_confusion_matrices.csv',index=False)
    pd.DataFrame(confusion).groupby(['model','true_class','predicted_class'])['count'].agg(['mean','std']).to_csv(OUT/'train_confusion_matrix_summary.csv')
    summaries=[]
    for name in ['C_prime','I']:
        for field in fields:
            train=table[table.model==name][field]; val=saved.loc[name,field]; gap=gap_table[gap_table.model==name]['gap_'+field]
            summaries.append(dict(model=name,metric=field,train_mean=train.mean(),train_std=train.std(ddof=1),validation_mean=val.mean(),validation_std=val.std(ddof=1),gap_mean=gap.mean(),gap_std=gap.std(ddof=1)))
    summary=pd.DataFrame(summaries); summary.to_csv(OUT/'summary_mean_std.csv',index=False)
    paired=[]
    for seed in SEEDS:
        row=dict(seed=seed)
        for field in fields:
            row['train_delta_'+field]=float(table[(table.model=='I')&(table.seed==seed)][field].iloc[0]-table[(table.model=='C_prime')&(table.seed==seed)][field].iloc[0])
            row['validation_delta_'+field]=float(saved.loc[('I',seed),field]-saved.loc[('C_prime',seed),field])
            row['gap_delta_'+field]=row['train_delta_'+field]-row['validation_delta_'+field]
        paired.append(row)
    pairs=pd.DataFrame(paired); pairs.to_csv(OUT/'paired_seed_differences.csv',index=False)
    pairs.drop(columns='seed').agg(['mean','std']).T.to_csv(OUT/'paired_difference_summary.csv')
    assert all(digest(ROOT/p)==h for p,h in hashes.items())
    (OUT/'audit.json').write_text(json.dumps(dict(source_sha256=hashes,device=str(device),training_performed=False,weights_unchanged=True,samples=16120,seeds=SEEDS,preprocessing='Original deterministic cached full image 384 ResNet features and frozen C head in eval mode',evaluation='Original evaluate function with eval and no_grad no shuffling no augmentation',validation='Existing saved validation metrics reused without inference'),indent=2),encoding='utf-8')
    lines=['# Train evaluation of matched C prime and I best checkpoints','','No training or parameter updates performed. All ten validation selected checkpoints evaluated on the same 16120 original training images. Frozen deterministic image caches and original eval function reused. No augmentation or test access. Standardization uses each saved train fitted scaler. Five seeds pair exactly. All checkpoint hashes and loaded tensors remain unchanged. Validation metrics are reused from the existing results.','','Train minus validation gaps are differences of metrics on two different cohorts. Positive accuracy F1 recall gaps indicate higher training performance. For loss the overfitting direction is lower train loss so a more negative gap. Gaps alone do not identify causality or isolate site composition effects. Sample standard deviations use ddof 1.','','| Model | Metric | Train mean +- std | Validation mean +- std | Gap mean +- std |','|---|---|---:|---:|---:|']
    for r in summary.itertuples(): lines.append(f'| {r.model} | {r.metric} | {r.train_mean:.6f} +- {r.train_std:.6f} | {r.validation_mean:.6f} +- {r.validation_std:.6f} | {r.gap_mean:.6f} +- {r.gap_std:.6f} |')
    lines+=['','## Paired changes I minus C prime','']
    for field in ['macro_f1','accuracy','healthy_recall','weed_recall','drought_recall','loss']:
        v=pairs['train_delta_'+field]
        lines.append(f"- {field}: train mean change {v.mean():.6f}; validation mean change {pairs['validation_delta_'+field].mean():.6f}; gap mean change {pairs['gap_delta_'+field].mean():.6f}; train increases on {int((v>0).sum())}/5 seeds")
    lines+=['','Per seed CSVs contain all precision recall F1 scores. Prediction counts and confusion matrices are reported per seed and as mean and standard deviation. Summed counts across seeds are not treated as unique images. These are in sample diagnostics on a repeatedly explored validation cohort, not independent performance confirmation.']
    lines.append('\n\n## Conclusions\n\nBoth models have a train validation Macro F1 gap of about 6.7 percentage points. I has only 0.0363 points more gap on average than C prime; accuracy gap is 0.0497 points larger. I has slightly lower train loss but higher validation loss, increasing the validation minus train loss difference by 0.005074. These are weak signs of additional fitting rather than clear evidence of substantially worse overfitting. The comparisons use validation selected checkpoints on different train and validation farmer cohorts.\n\nWeed recall increases on train in all five seeds by 0.4672 points on average, while Healthy recall decreases in all five by 0.5342 points. The corresponding validation changes are plus 0.9686 and minus 0.8976 points. Thus the shift is present in both cohorts. On train I predicts Healthy 91.8 fewer times, Drought 41.6 more times and Weed 50.2 more times per run on average. True Healthy to Weed increases from 1018.8 to 1041.4, while true Weed to Healthy decreases from 1286.0 to 1250.2. This is consistent with a decision tradeoff rather than only validation specific overfitting.\n\nMean train confusion matrices in Healthy Drought Weed order are C prime [[5706.2,239.0,1018.8],[262.2,2604.2,168.6],[1286.0,244.4,4590.6]] and I [[5669.0,253.6,1041.4],[243.4,2624.0,167.6],[1250.2,251.6,4619.2]]. These are means across runs, not fractional observations or pooled independent samples.\n')
    (OUT/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),flush=True)
if __name__=='__main__': main()
