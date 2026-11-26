import os
import json
import hashlib
from pathlib import Path
from urllib.parse import urlparse,unquote
import numpy as np
import pandas as pd
ROOT=Path.cwd()
OUT=ROOT/'results'/'c_prime_l_das_five_seeds'; OUT.mkdir(parents=True,exist_ok=True)
RAW=ROOT/'raw/EotG_data_final.tar/EotG_data_final_no_git'
CACHE=ROOT/'results/image_resolution_ablation/C_full_image_384'

def main():
    assert not (OUT/'das_metadata.csv').exists()
    index={}
    for county in os.scandir(RAW/'EotG_images'):
        if county.is_dir():
            for entry in os.scandir(county.path):
                if entry.is_dir() and entry.name.startswith('img_'):
                    index.setdefault(entry.name,[]).append(Path(entry.path)/(entry.name+'.json'))
    rows=[]; hashes={}
    def read(p):
        b=p.read_bytes(); hashes[str(p.relative_to(ROOT))]=hashlib.sha256(b).hexdigest(); return json.loads(b)
    for split in ['train','val']:
        cache=np.load(CACHE/f'image_features_{split}.npz',allow_pickle=False)
        assert (cache['split']==split).all()
        for i,name in enumerate(cache['filename']):
            label=read(RAW/'labels'/(Path(name).stem+'.json'))
            assert len(label)==1
            label=label[0]
            assert label['filename']==name and label['farmer_unique_id']==cache['farmer_unique_id'][i]
            assert {'G':'healthy','DR':'drought','WD':'weed'}[label['damage']]==cache['target_class'][i]
            paths=index.get('img_'+Path(name).stem,[])
            das=np.nan; sow=None; status='missing_stac'
            if paths:
                assert len(paths)==1
                item=read(paths[0]); pr=item['properties']
                assert Path(unquote(urlparse(item['assets']['image']['href']).path)).name==name
                assert Path(unquote(urlparse(item['assets']['label']['href']).path)).name==Path(name).stem+'.json'
                for f in ['farmer_unique_id','site_id','season','crop_name']:
                    assert str(pr[f])==str(label[f])
                assert pd.Timestamp(pr['datetime']).date()==pd.Timestamp(label['date']).date()
                sow=pr.get('sowing_date'); stamp=pd.to_datetime(sow,errors='coerce')
                if pd.isna(stamp):status='missing_or_invalid_sowing_date'
                else:
                    das=(pd.Timestamp(label['date']).date()-stamp.date()).days
                    status='valid' if das>=0 else 'negative_das'
            rows.append(dict(filename=name,split=split,target_class=cache['target_class'][i],farmer_unique_id=label['farmer_unique_id'],site_id=str(label['site_id']),season=label['season'],image_date=label['date'],sowing_date=sow,das_raw=das,status=status))
        print('Read',split,len(cache['filename']),flush=True)
    d=pd.DataFrame(rows)
    conflict=d.groupby(['farmer_unique_id','site_id','season']).sowing_date.transform('nunique')>1
    d.loc[conflict,'status']='conflicting_sowing_dates'
    assert not set(d.loc[d.split=='train','farmer_unique_id'])&set(d.loc[d.split=='val','farmer_unique_id'])
    d.to_csv(OUT/'das_metadata.csv',index=False)
    quality=d.groupby(['split','status']).size().reset_index(name='samples')
    quality.to_csv(OUT/'data_quality.csv',index=False)
    d[d.status!='valid'].to_csv(OUT/'invalid_das.csv',index=False)
    (OUT/'source_hashes.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
    print(quality.to_string(index=False),flush=True)
    print(d[(d.split=='train')&(d.status=='valid')].das_raw.describe().to_string(),flush=True)
if __name__=='__main__': main()
