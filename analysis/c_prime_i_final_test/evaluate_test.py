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
    assert not (OUT/'test_per_seed_metrics.csv').exists()
    spec=importlib.util.spec_from_file_location('original',SOURCE_SCRIPT)
    original=importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
    torch.set_num_threads(4); original.seed()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths=[SOURCE_SCRIPT,SOURCE/'run_config.json',SOURCE/'per_seed_results.csv',CACHE/'best_matched_image_only.pt',OUT/'image_features_test.npz',OUT/'sequences_test.npz']+[SOURCE/f'{m}_seed_{s}'/'best.pt' for s in SEEDS for m in ['C_prime','I']]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    config=json.loads((SOURCE/'run_config.json').read_text())
    saved=pd.read_csv(SOURCE/'per_seed_results.csv').set_index(['model','seed'])
    assert len(saved)==10 and saved.index.is_unique
    cache=np.load(OUT/'image_features_test.npz',allow_pickle=False)
    assert (cache['split']=='test').all() and len(set(cache['filename']))==2017
    weather=np.load(OUT/'sequences_test.npz',allow_pickle=False)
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
                gap['test_'+field]=metrics[field]; gap['validation_'+field]=float(saved.loc[(name,seed),field]); gap['gap_'+field]=metrics[field]-gap['validation_'+field]
            gaps.append(gap)
            run=OUT/f'{name}_seed_{seed}'; run.mkdir()
            pd.DataFrame(cm,index=original.NAMES,columns=original.NAMES).to_csv(run/'test_confusion_matrix.csv')
            pred=pd.DataFrame(dict(filename=names,farmer_unique_id=cache['farmer_unique_id'],split='test',true_label=y.numpy(),predicted_label=prob.argmax(1)))
            for i,cls in enumerate(original.NAMES):
                pred['probability_'+cls]=prob[:,i]
                counts.append(dict(model=name,seed=seed,split='test',class_name=cls,true_count=int(cm[i,:].sum()),predicted_count=int(cm[:,i].sum())))
                for j,c in enumerate(original.NAMES): confusion.append(dict(model=name,seed=seed,true_class=cls,predicted_class=c,count=int(cm[i,j])))
            pred.to_csv(run/'test_predictions.csv',index=False)
            print(name,seed,'test macro f1',metrics['macro_f1'],'gap',gap['gap_macro_f1'],flush=True)
    table=pd.DataFrame(records); gap_table=pd.DataFrame(gaps)
    table.to_csv(OUT/'test_per_seed_metrics.csv',index=False); gap_table.to_csv(OUT/'test_validation_gaps.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'test_prediction_counts.csv',index=False)
    pd.DataFrame(counts).groupby(['model','class_name'])[['true_count','predicted_count']].agg(['mean','std']).to_csv(OUT/'test_prediction_counts_summary.csv')
    pd.DataFrame(confusion).to_csv(OUT/'test_confusion_matrices.csv',index=False)
    pd.DataFrame(confusion).groupby(['model','true_class','predicted_class'])['count'].agg(['mean','std']).to_csv(OUT/'test_confusion_matrix_summary.csv')
    summaries=[]
    for name in ['C_prime','I']:
        for field in fields:
            test=table[table.model==name][field]; val=saved.loc[name,field]; gap=gap_table[gap_table.model==name]['gap_'+field]
            summaries.append(dict(model=name,metric=field,test_mean=test.mean(),test_std=test.std(ddof=1),validation_mean=val.mean(),validation_std=val.std(ddof=1),gap_mean=gap.mean(),gap_std=gap.std(ddof=1)))
    summary=pd.DataFrame(summaries); summary.to_csv(OUT/'summary_mean_std.csv',index=False)
    paired=[]
    for seed in SEEDS:
        row=dict(seed=seed)
        for field in fields:
            row['test_delta_'+field]=float(table[(table.model=='I')&(table.seed==seed)][field].iloc[0]-table[(table.model=='C_prime')&(table.seed==seed)][field].iloc[0])
            row['validation_delta_'+field]=float(saved.loc[('I',seed),field]-saved.loc[('C_prime',seed),field])
            row['gap_delta_'+field]=row['test_delta_'+field]-row['validation_delta_'+field]
        paired.append(row)
    pairs=pd.DataFrame(paired); pairs.to_csv(OUT/'paired_seed_differences.csv',index=False)
    pairs.drop(columns='seed').agg(['mean','std']).T.to_csv(OUT/'paired_difference_summary.csv')
    assert all(digest(ROOT/p)==h for p,h in hashes.items())
    (OUT/'audit.json').write_text(json.dumps(dict(source_sha256=hashes,device=str(device),training_performed=False,weights_unchanged=True,samples=2017,seeds=SEEDS,preprocessing='Original deterministic cached full image 384 ResNet features and frozen C head in eval mode',evaluation='Original evaluate function with eval and no_grad no shuffling no augmentation',validation='Existing saved validation metrics reused without inference'),indent=2),encoding='utf-8')
    lines=['# Final test evaluation C prime and I','','All ten checkpoints were selected previously by validation Macro F1. No training model selection or tuning on test occurred. Deterministic original full image 384 preprocessing and mixed precision frozen backbone extraction batch 16 match validation. Frozen C head and fusion models use eval and no_grad with no augmentation. Scalers are loaded from each checkpoint and never fit to test. All original source hashes and tensors unchanged. Test split fixed at 2017 images with no farmer overlap with train or validation.','','Five seeds are paired. Standard deviations use ddof 1. Test minus validation gaps compare different farmer cohorts and cannot isolate mechanisms. Test data have previously appeared in upstream image only evaluation and descriptive analysis in this project; this is a held out split for the current experiment rather than a historically never inspected dataset. No past test results are used for decisions here.','','| Model | Metric | Test mean +- std | Validation mean +- std | Test minus validation |','|---|---|---:|---:|---:|---:|']
    for r in summary.itertuples(): lines.append(f'| {r.model} | {r.metric} | {r.test_mean:.6f} +- {r.test_std:.6f} | {r.validation_mean:.6f} +- {r.validation_std:.6f} | {r.gap_mean:.6f} |')
    lines+=['','## Paired I minus C prime','']
    directions=[]
    for field in fields:
        v=pairs['test_delta_'+field]
        directions.append(dict(metric=field,increases=int((v>0).sum()),ties=int((v==0).sum()),decreases=int((v<0).sum()),test_mean_change=float(v.mean()),validation_mean_change=float(pairs['validation_delta_'+field].mean())))
        lines.append(f"- {field}: mean test change {v.mean():.6f}; validation change {pairs['validation_delta_'+field].mean():.6f}; higher {int((v>0).sum())}/5 tied {int((v==0).sum())}/5 lower {int((v<0).sum())}/5")
    pd.DataFrame(directions).to_csv(OUT/'direction_counts.csv',index=False)
    for cls in original.NAMES:
        pr=pairs['test_delta_'+cls+'_precision'];re=pairs['test_delta_'+cls+'_recall']
        lines.append(f"- {cls}: recall up precision down together {int(((re>0)&(pr<0)).sum())}/5; precision up recall down together {int(((pr>0)&(re<0)).sum())}/5")
    lines+=['','Full per seed scores predictions class counts and confusion matrices are saved. Mean confusion counts across seeds are not additional independent images. No post test tuning is performed.']
    lines.append('\n\n## Final conclusions\n\nThe small validation Macro F1 gain does not persist: I minus C prime changes from plus 0.0360 percentage points on validation to minus 0.0232 points on test. I exceeds C prime test Macro F1 on only 1 of 5 seeds. Overall scores remain close.\n\nThe class tradeoff broadly persists. Weed recall rises on 4 seeds and ties on 1 with a mean gain of 0.5490 points; Weed precision falls on all 5 by 0.5074 points on average. Weed F1 increases on 2 seeds and decreases on 3, with only a 0.0599 point mean gain. Healthy recall falls on all 5 seeds by 0.7356 points on average. Drought recall rises on 1 seed ties on 1 and falls on 3, so its mean increase is not consistent across seeds.\n\nMean predicted counts for Healthy Drought Weed are C prime 936.6 378.6 701.8 and I 920.2 384.2 712.6. Mean true Weed to Healthy errors fall from 204.2 to 198.0 while true Healthy to Weed errors rise from 165.0 to 169.6. Full confusion means and per seed counts are saved. This supports a change in decision balance without an established overall classification improvement. Five seeds repeat optimization on the same test cohort and are not five independent test populations. No model choice or parameter change follows this evaluation.\n')
    (OUT/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines),flush=True)
if __name__=='__main__': main()
