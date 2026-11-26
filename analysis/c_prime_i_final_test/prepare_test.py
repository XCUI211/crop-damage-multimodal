from pathlib import Path
import sys,csv,json,hashlib
from collections import Counter
from datetime import date,timedelta
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path.cwd()))
from analysis.era5_integration_statistics.analyze_era5 import source_records
ROOT=Path.cwd()
OUT=Path(__file__).resolve().parent
BANDS={'temperature_mean':'mean_2m_air_temperature','temperature_min':'minimum_2m_air_temperature','temperature_max':'maximum_2m_air_temperature','dewpoint':'dewpoint_2m_temperature','precipitation':'total_precipitation'}

def main():
    assert not (OUT/'daily_30d_samples.csv').exists()
    all_samples=pd.read_csv(ROOT/'processed/sample.csv',dtype=str)
    assignments=pd.read_csv(ROOT/'processed/split_assignments.csv',dtype=str).set_index('filename')
    assert all_samples.filename.is_unique
    assert all_samples.set_index('filename')['split'].sort_index().equals(assignments['split'].sort_index())
    test=all_samples[all_samples.split=='test'].copy()
    assert len(test)==2017
    assert not set(test.farmer_unique_id)&set(all_samples[all_samples.split!='test'].farmer_unique_id)
    samples=test[['filename','split','target_class','farmer_unique_id','site_id','image_relpath']].to_dict('records')
    index=pd.read_csv(ROOT/'processed/environment_file_index.csv',dtype=str).set_index(['farmer_unique_id','site_id'])
    assert index.index.is_unique
    labels={}; raw_labels=Counter(); hashes={}; cache={}; audit=Counter(); missing=[]; arrays=[]; clipped=0
    for i,r in enumerate(samples):
        p=Path(r['image_relpath']).parent.parent/'labels'/Path(r['filename']).with_suffix('.json')
        content=p.read_bytes(); hashes[str(p)]=hashlib.sha256(content).hexdigest()
        obj=json.loads(content); assert isinstance(obj,list) and len(obj)==1
        label=obj[0]
        assert label['filename']==r['filename'] and str(label['farmer_unique_id'])==r['farmer_unique_id'] and str(label['site_id'])==r['site_id']
        raw_labels[label['damage']]+=1
        assert {'G':'healthy','DR':'drought','WD':'weed'}[label['damage']]==r['target_class']
        day=date.fromisoformat(label['date'][:10])
        r.update(image_date=day.isoformat(),damage_raw=label['damage'],extent_raw=label.get('extent',''),growth_stage=label.get('growth_stage',''),relative_humidity_source='derived_from_daily_mean_temperature_and_dewpoint')
        key=(r['farmer_unique_id'],r['site_id'])
        if key not in cache:
            path=Path(index.loc[key,'era5_files'])
            assert path.is_file()
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            cache[key],_,_=source_records(path,*key,audit)
        sequence=[]; valid=Counter(); image_clipped=0
        for lag in range(30,0,-1):
            observed=cache[key].get(day-timedelta(days=lag),{})
            for name,band in BANDS.items():
                value=observed.get(band,np.nan)
                r[f'era5_{name}_day_{lag}_{"mm" if name=="precipitation" else "c"}']=value
                valid[name]+=int(np.isfinite(value))
            t=r[f'era5_temperature_mean_day_{lag}_c']; td=r[f'era5_dewpoint_day_{lag}_c']
            rh=100*np.exp(17.625*td/(243.04+td)-17.625*t/(243.04+t)) if np.isfinite(t) and np.isfinite(td) and abs(243.04+t)>1e-8 and abs(243.04+td)>1e-8 else np.nan
            image_clipped+=int(np.isfinite(rh) and (rh<0 or rh>100))
            rh=float(np.clip(rh,0,100))
            r[f'era5_relative_humidity_day_{lag}_pct']=rh
            valid['derived_relative_humidity']+=int(np.isfinite(rh))
            sequence.append([t,rh])
        r['derived_rh_clipped_days']=image_clipped; clipped+=image_clipped
        for name,n in valid.items():
            r['valid_days_'+name]=n
            if n<30: missing.append(dict(filename=r['filename'],split=r['split'],variable=name,valid_days=n,missing_days=30-n))
        arrays.append(sequence)
        if (i+1)%500==0: print('BUILD',i+1,len(samples),flush=True)
    pd.DataFrame(samples).to_csv(OUT/'daily_30d_samples.csv',index=False)
    pd.DataFrame(missing,columns=['filename','split','variable','valid_days','missing_days']).to_csv(OUT/'missingness.csv',index=False)
    report=dict(samples=len(samples),split_counts=dict(Counter(r['split'] for r in samples)),raw_manual_labels=dict(raw_labels),archive_count=len(cache),archive_audit=dict(audit),rh_clipped_sample_days=clipped,missing_sample_variables=len(missing),excluded_samples=0,sequence_order='day 30 through day 1',source_sha256=hashes)
    (OUT/'data_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (OUT/'data_rules.md').write_text('Daily ERA5 from publisher archives matched by indexed farmer and site and internal record identifiers. Image dates and manual labels are verified against publisher label JSON. Only the existing test sample list is included. Original metadata columns are preserved. Windows exclude acquisition day. Kelvin is converted to Celsius and rainfall metres to mm. Day 1 is one day before acquisition. Derived RH uses 100 exp(17.625 Td / (243.04 + Td) minus 17.625 T / (243.04 + T)) and is clipped to 0 to 100. It is an estimate from daily aggregates rather than observed daily mean humidity. No missing value is imputed. Rainfall minimum maximum temperature and dewpoint are exported but not LSTM inputs. LSTM uses only daily mean temperature and derived RH in chronological order day 30 to day 1. Evaluation reuses stored training scaler parameters without fitting on test. Shared weather observations are weighted by their occurrence in image samples.',encoding='utf-8')
    if missing: raise RuntimeError('Missing daily values reported no training allowed')
    arrays=np.asarray(arrays,dtype=np.float32)
    for split in ['test']:
        mask=np.array([r['split']==split for r in samples])
        np.savez(OUT/f'sequences_{split}.npz',sequences=arrays[mask],filename=np.array([r['filename'] for r in samples])[mask])
    print('COMPLETE',len(samples),'archives',len(cache),'clipped sample days',clipped,flush=True)
def extract():
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision.models import resnet50,ResNet50_Weights
    from src.run_image_resolution import FullImage
    from src.dataset import CropDataset
    from src.preliminary_mlp import set_seed
    torch.set_num_threads(4);set_seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config=json.loads((ROOT/'results/mlp_multimodal_preliminary/run_config.json').read_text())
    backbone_path=Path(config['checkpoint_source'])
    assert hashlib.sha256(backbone_path.read_bytes()).hexdigest()==config['checkpoint_sha256']
    backbone=resnet50(weights=None);backbone.fc=nn.Linear(2048,3)
    checkpoint=torch.load(backbone_path,map_location='cpu',weights_only=True)
    assert checkpoint['label_mapping']=={'healthy':0,'drought':1,'weed':2}
    backbone.load_state_dict(checkpoint['model_state_dict']);backbone.fc=nn.Identity()
    backbone.requires_grad_(False).eval().to(device)
    rows=pd.read_csv(OUT/'daily_30d_samples.csv',dtype=str).to_dict('records')
    preset=ResNet50_Weights.IMAGENET1K_V2.transforms()
    loader=DataLoader(CropDataset(rows,ROOT,FullImage(384,preset.mean,preset.std)),batch_size=16,shuffle=False,num_workers=0,generator=torch.Generator().manual_seed(42))
    parts=[]
    for step,(images,labels) in enumerate(loader,1):
        with torch.inference_mode(),torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            features=backbone(images.to(device))
        assert features.shape==(len(images),2048) and torch.isfinite(features).all()
        parts.append(features.float().cpu().numpy())
        if step%25==0:print('TEST_FEATURES',step,len(loader),flush=True)
    np.savez(OUT/'image_features_test.npz',features=np.concatenate(parts),**{key:np.array([r[key] for r in rows]) for key in ['filename','split','target_class','farmer_unique_id']})
    (OUT/'image_extraction_audit.json').write_text(json.dumps(dict(checkpoint=str(backbone_path),sha256=hashlib.sha256(backbone_path.read_bytes()).hexdigest(),preprocessing='Original FullImage 384 RGB bilinear longest side resize symmetric normalized zero padding',batch_size=16,autocast=device.type=='cuda',samples=len(rows)),indent=2),encoding='utf-8')
if __name__=='__main__':
    main()
    extract()

