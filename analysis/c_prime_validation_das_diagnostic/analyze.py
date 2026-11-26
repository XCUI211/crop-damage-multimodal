import json
import hashlib
from pathlib import Path
from urllib.parse import unquote, urlparse
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
RAW=ROOT/'raw/EotG_data_final.tar/EotG_data_final_no_git'
SEEDS=[42,123,2024,3407,9999]
HASHES={}

def read_json(p):
    b=p.read_bytes()
    HASHES[str(p.relative_to(ROOT))]=hashlib.sha256(b).hexdigest()
    return json.loads(b)

def predictions(seed):
    p=ROOT/f'results/c_prime_i_five_seeds/C_prime_seed_{seed}/validation_predictions.csv'
    HASHES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    d=pd.read_csv(p).set_index('filename')
    assert d.index.is_unique and d.split.eq('val').all()
    return d

def boot(x,y):
    ids={k:i for i,k in enumerate(sorted(set(x.farmer)|set(y.farmer)))}
    w=np.random.default_rng(42).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=2000)
    def get(d):
        d=d.sort_values('das')
        v=d.das.to_numpy(); z=w[:,d.farmer.map(ids).to_numpy()]
        n=z.sum(1); c=z.cumsum(1)
        lo=(c>((n-1)//2)[:,None]).argmax(1)
        hi=(c>(n//2)[:,None]).argmax(1)
        return v,z,n,(z@v)/np.maximum(n,1),(v[lo]+v[hi])/2
    vx,wx,nx,mx,medx=get(x)
    vy,wy,ny,my,medy=get(y)
    cy=np.column_stack([np.zeros(2000),wy.cumsum(1)])
    l=cy[:,np.searchsorted(vy,vx,'left')]
    h=cy[:,np.searchsorted(vy,vx,'right')]
    delta=(wx*(l+h)).sum(1)/np.maximum(nx*ny,1)-1
    valid=(nx>0)&(ny>0)
    r={'bootstrap_valid':int(valid.sum())}
    for name,v in [('mean_difference',mx-my),('median_difference',medx-medy),('cliffs_delta',delta)]:
        r[name+'_ci_low'],r[name+'_ci_high']=np.quantile(v[valid],[.025,.975])
    return r

def main():
    if (OUT/'comparisons.csv').exists(): raise FileExistsError('Refusing overwrite')
    base=predictions(42)
    rows=[]; schemas={}; labelsets={}
    for name,r in base.iterrows():
        lp=RAW/'labels'/(Path(name).stem+'.json')
        data=read_json(lp)
        assert len(data)==1
        label=data[0]
        assert label['filename']==name and label['farmer_unique_id']==r.farmer_unique_id
        assert {'G':0,'DR':1,'WD':2}[label['damage']]==r.true_label
        for k in ['damage','extent','growth_stage']:
            labelsets.setdefault(k,set()).add(str(label[k]))
        candidates=list((RAW/'EotG_images').glob('*/img_'+Path(name).stem+'/img_'+Path(name).stem+'.json'))
        status='missing_stac'; sow=None; das=np.nan
        if candidates:
            assert len(candidates)==1
            item=read_json(candidates[0]); pr=item['properties']
            for k in pr: schemas[k]=schemas.get(k,0)+1
            assert Path(unquote(urlparse(item['assets']['image']['href']).path)).name==name
            assert Path(unquote(urlparse(item['assets']['label']['href']).path)).name==lp.name
            for k in ['farmer_unique_id','site_id','season','crop_name']:
                assert str(pr[k])==str(label[k]),(name,k)
            assert pd.Timestamp(pr['datetime']).date()==pd.Timestamp(label['date']).date()
            sow=pr.get('sowing_date')
            stamp=pd.to_datetime(sow,errors='coerce')
            if pd.isna(stamp): status='missing_or_invalid_sowing_date'
            else:
                das=(pd.Timestamp(label['date']).normalize()-stamp.normalize()).days
                status='negative_das' if das<0 else 'valid'
        rows.append(dict(filename=name,true_label=int(r.true_label),farmer=label['farmer_unique_id'],site=str(label['site_id']),season=label['season'],image_date=label['date'],sowing_date=sow,das=das,extent=label['extent'],stage=label['growth_stage'],status=status))
    d=pd.DataFrame(rows).set_index('filename')
    counts=d.groupby(['farmer','site','season']).sowing_date.nunique(dropna=True)
    conflicts=set(counts[counts>1].index)
    conflict=np.array([(r.farmer,r.site,r.season) in conflicts for r in d.itertuples()])
    d.loc[conflict,'status']='conflicting_sowing_dates'
    valid=d.status.eq('valid')
    d.loc[~valid,'das']=np.nan
    pd.DataFrame([dict(status=k,n=int(v)) for k,v in d.status.value_counts().items()]).to_csv(OUT/'data_quality.csv',index=False)
    pd.DataFrame([dict(field=k,present=n) for k,n in schemas.items()]).to_csv(OUT/'stac_field_inventory.csv',index=False)
    print('Metadata:',d.status.value_counts().to_dict(),'DAS',d.das.describe().to_dict(),flush=True)
    desc=[]; tests=[]; stages=[]
    for seed in SEEDS:
        p=predictions(seed)
        assert set(p.index)==set(d.index)
        p=p.loc[d.index]
        assert np.array_equal(p.true_label,d.true_label) and np.array_equal(p.farmer_unique_id,d.farmer)
        t=d.true_label; pred=p.predicted_label
        hh=d[(t==0)&(pred==0)]
        groups=[]
        for ext,mask in [('all',np.ones(len(d),bool)),('10',d.extent.eq(10)),('20',d.extent.eq(20)),('10_or_20',d.extent.isin([10,20]))]:
            dh=d[(t==1)&(pred==0)&mask]
            dd=d[(t==1)&(pred==1)&mask]
            groups.append(('missed_drought_vs_healthy',ext,'Drought_to_Healthy','Healthy_to_Healthy',dh,hh))
            groups.append(('within_drought',ext,'Drought_to_Healthy','Drought_to_Drought',dh,dd))
        groups.append(('reverse_confusion','all','Healthy_to_Drought','Healthy_to_Healthy',d[(t==0)&(pred==1)],hh))
        for comp,ext,ga,gb,aa,bb in groups:
            key=dict(seed=seed,comparison=comp,extent=ext,group_a=ga,group_b=gb)
            for group,g in [(ga,aa),(gb,bb)]:
                v=g.das.dropna(); q=v.quantile([.1,.25,.5,.75,.9])
                desc.append(dict(**key,group=group,total=len(g),n=len(v),missing=int(g.das.isna().sum()),missing_fraction=float(g.das.isna().mean()),farmers=g.loc[v.index,'farmer'].nunique(),mean=v.mean(),median=v.median(),sd=v.std(ddof=1),minimum=v.min(),maximum=v.max(),q1=q.loc[.25],q3=q.loc[.75],iqr=q.loc[.75]-q.loc[.25],p10=q.loc[.1],p90=q.loc[.9]))
                for stage,n in g.stage.value_counts(dropna=False).items():
                    stages.append(dict(**key,group=group,stage=str(stage),n=int(n),proportion=n/len(g)))
            x=aa.dropna(subset=['das']); y=bb.dropna(subset=['das'])
            r=dict(**key,n_a=len(x),n_b=len(y),farmers_a=x.farmer.nunique(),farmers_b=y.farmer.nunique(),small_group=len(x)<20 or len(y)<20 or min(x.farmer.nunique(),y.farmer.nunique())<10)
            if len(x) and len(y):
                u,pv=mannwhitneyu(x.das,y.das,alternative='two-sided',method='asymptotic')
                r.update(u_statistic=u,p_value=pv,mean_difference=x.das.mean()-y.das.mean(),median_difference=x.das.median()-y.das.median(),cliffs_delta=2*u/(len(x)*len(y))-1)
                r.update(boot(x,y))
            tests.append(r)
        print('Completed',seed,flush=True)
    t=pd.DataFrame(tests)
    def bh(v):
        a=v.to_numpy(); out=np.full(len(a),np.nan); idx=np.flatnonzero(np.isfinite(a)); order=idx[np.argsort(a[idx])]
        out[order]=np.minimum(1,np.minimum.accumulate((a[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1]); return out
    t['q_bh']=t.groupby('seed').p_value.transform(bh)
    pd.DataFrame(desc).to_csv(OUT/'das_group_statistics.csv',index=False)
    pd.DataFrame(stages).to_csv(OUT/'growth_stage_distributions.csv',index=False)
    t.to_csv(OUT/'comparisons.csv',index=False)
    stable=[]
    for key,g in t.groupby(['comparison','extent','group_a','group_b'],sort=False):
        r=dict(zip(['comparison','extent','group_a','group_b'],key))
        for f in ['n_a','n_b','mean_difference','median_difference','cliffs_delta']:
            for stat in ['mean','min','max']:r[f+'_'+stat]=getattr(g[f],stat)()
        r.update(positive_seeds=int((g.cliffs_delta>0).sum()),negative_seeds=int((g.cliffs_delta<0).sum()),q_below_05_seeds=int((g.q_bh<.05).sum()),cluster_ci_excludes_zero_seeds=int(((g.cliffs_delta_ci_low>0)|(g.cliffs_delta_ci_high<0)).sum()))
        stable.append(r)
    pd.DataFrame(stable).to_csv(OUT/'seed_stability.csv',index=False)
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in HASHES.items())
    (OUT/'audit.json').write_text(json.dumps(dict(sources=HASHES,label_values={k:sorted(v) for k,v in labelsets.items()},validation_n=len(d),valid_das=int(valid.sum()),conflicting_farmer_site_seasons=len(conflicts),das_definition='Image calendar date minus publisher STAC sowing_date in days',no_imputation=True,no_test_access=True,no_training=True,source_files_unchanged=True,bootstrap_replicates=2000,bootstrap_seed=42),indent=2),encoding='utf-8')
    print(pd.DataFrame(stable).to_string(index=False),flush=True)

if __name__=='__main__': main()
