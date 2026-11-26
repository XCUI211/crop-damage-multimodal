import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
SEEDS = [42, 123, 2024, 3407, 9999]
REPS = 2000
sources = [ROOT / 'analysis/c_model_confusion_pair_environment/aligned_validation_features.csv', ROOT / 'analysis/c_384_era5_error_groups/aligned_validation_samples_era5.csv']
sources += [ROOT / f'results/c_prime_i_five_seeds/C_prime_seed_{s}/validation_predictions.csv' for s in SEEDS]
hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
if (OUT / 'pairwise_tests.csv').exists():
    raise FileExistsError('Existing outputs will not be overwritten')
a, b = [pd.read_csv(p).set_index('filename') for p in sources[:2]]
assert a.index.is_unique and b.index.is_unique and set(a.index) == set(b.index)
b = b.loc[a.index]
assert a['split'].eq('val').all() and b['split'].eq('val').all()
for col in ['farmer_unique_id', 'site_id', 'image_date']:
    assert a[col].astype(str).equals(b[col].astype(str)), col
assert np.array_equal(a.true_label.map({0:'healthy',1:'drought',2:'weed'}), b.true_class.str.lower())
assert np.allclose(a.extent_raw, b.extent, equal_nan=True)
a['rain_sum_30d_mm'] = a.rain_sum_30d
a['temperature_mean_30d_c'] = a.temp_mean_30d - 273.15
a['dewpoint_mean_30d_c'] = b.era5_dewpoint_mean_30d_c
age = (pd.to_datetime(a.image_date) - pd.to_datetime(a.sar1_date)).dt.days
assert np.array_equal(age, a.sar1_gap_days)
valid_sar = age.between(1,30) & np.isfinite(a.sar1_vv) & np.isfinite(a.sar1_vh)
a['sar_vv_minus_vh_db'] = (a.sar1_vv - a.sar1_vh).where(valid_sar)
a['longest_dry_spell_30d'] = a.longest_consecutive_dry_spell_30d
FEATURES = ['rain_sum_30d_mm','temperature_mean_30d_c','sar_vv_minus_vh_db','dewpoint_mean_30d_c','longest_dry_spell_30d']
assert not a.farmer_unique_id.isna().any()
bins = {}
for f in FEATURES:
    v = a[f].dropna().to_numpy()
    bins[f] = np.arange(-.5,31.5) if f == 'longest_dry_spell_30d' else np.histogram_bin_edges(v, bins='fd')
pd.DataFrame([{'feature':f,'method':'integer bins' if f == FEATURES[-1] else 'Freedman Diaconis full validation fixed edges','edges':json.dumps(bins[f].tolist())} for f in FEATURES]).to_csv(OUT/'binning_rules.csv',index=False)

def describe(df, f):
    v = df[f].dropna()
    counts, edges = np.histogram(v, bins=bins[f]) if len(v) else (np.zeros(len(bins[f])-1),bins[f])
    modes = []
    if len(v):
        if f == FEATURES[-1]:
            modes = v.mode().tolist()
        else:
            modes = [[float(edges[i]),float(edges[i+1])] for i in np.flatnonzero(counts == counts.max())]
    q = v.quantile([.1,.25,.5,.75,.9])
    return dict(total=len(df),n=len(v),missing=len(df)-len(v),missing_fraction=(len(df)-len(v))/len(df) if len(df) else np.nan,farmers=df.loc[v.index,'farmer_unique_id'].nunique(),mean=v.mean(),median=v.median(),mode_or_modal_intervals=json.dumps(modes),sd=v.std(ddof=1),minimum=v.min(),maximum=v.max(),q1=q.loc[.25],q3=q.loc[.75],iqr=q.loc[.75]-q.loc[.25],p10=q.loc[.1],p90=q.loc[.9])

def bootstrap(x,y):
    farmers = sorted(set(x.farmer_unique_id) | set(y.farmer_unique_id))
    ids = {f:i for i,f in enumerate(farmers)}
    w = np.random.default_rng(42).multinomial(len(farmers),np.full(len(farmers),1/len(farmers)),size=REPS)
    def values(d):
        d=d.sort_values('value')
        v=d.value.to_numpy()
        z=w[:,d.farmer_unique_id.map(ids).to_numpy()]
        n=z.sum(axis=1)
        c=z.cumsum(axis=1)
        lo=(c > ((n-1)//2)[:,None]).argmax(axis=1)
        hi=(c > (n//2)[:,None]).argmax(axis=1)
        med=(v[lo]+v[hi])/2
        return v,z,n,(z@v)/np.maximum(n,1),med
    vx,wx,nx,mx,medx=values(x)
    vy,wy,ny,my,medy=values(y)
    cy=np.column_stack([np.zeros(REPS),wy.cumsum(axis=1)])
    less=cy[:,np.searchsorted(vy,vx,side='left')]
    equal=cy[:,np.searchsorted(vy,vx,side='right')]-less
    delta=2*(wx*(less+.5*equal)).sum(axis=1)/np.maximum(nx*ny,1)-1
    keep=(nx>0)&(ny>0)
    result={'bootstrap_valid':int(keep.sum()),'union_farmers':len(farmers)}
    for name,v in [('mean_difference',mx-my),('median_difference',medx-medy),('cliffs_delta',delta)]:
        ci=np.quantile(v[keep],[.025,.975])
        result[name+'_ci_low'],result[name+'_ci_high']=ci
    return result

def comparisons(d):
    t=d.true_label
    p=d.predicted_label
    hh=(t==0)&(p==0)
    yield 'comparison_1','all','Drought_to_Healthy','Healthy_to_Healthy',d[(t==1)&(p==0)],d[hh]
    yield 'comparison_2','all','Weed_to_Healthy','Healthy_to_Healthy',d[(t==2)&(p==0)],d[hh]
    for label,ext in [('10',[10]),('20',[20]),('10_or_20',[10,20])]:
        base=(t==1)&d.extent_raw.isin(ext)
        correct=d[base&(p==1)]
        for name,mask in [('Drought_wrong',p!=1),('Drought_to_Healthy',p==0),('Drought_to_Weed',p==2)]:
            wrong=d[base&mask]
            yield 'comparison_3',label,'Drought_correct',name,correct,wrong
            yield 'comparison_4',label,name,'Healthy_to_Healthy',wrong,d[hh]

stats=[]
tests=[]
counts=[]
for seed,path in zip(SEEDS,sources[2:]):
    p=pd.read_csv(path).set_index('filename')
    assert p.index.is_unique and set(p.index)==set(a.index)
    p=p.loc[a.index]
    assert p.split.eq('val').all()
    assert np.array_equal(p.true_label,a.true_label)
    assert np.array_equal(p.farmer_unique_id,a.farmer_unique_id)
    d=a.copy()
    d['predicted_label']=p.predicted_label
    assert d.predicted_label.isin([0,1,2]).all()
    for comparison,extent,ga,gb,x,y in comparisons(d):
        key=dict(seed=seed,comparison=comparison,extent=extent,group_a=ga,group_b=gb)
        counts.append(dict(**key,n_a=len(x),n_b=len(y),farmers_a=x.farmer_unique_id.nunique(),farmers_b=y.farmer_unique_id.nunique()))
        for f in FEATURES:
            for group,g in [(ga,x),(gb,y)]:
                stats.append(dict(**key,feature=f,group=group,**describe(g,f)))
            xx=x.loc[x[f].notna(),['farmer_unique_id',f]].rename(columns={f:'value'})
            yy=y.loc[y[f].notna(),['farmer_unique_id',f]].rename(columns={f:'value'})
            r=dict(**key,feature=f,n_a=len(xx),n_b=len(yy),small_sample_warning=len(xx)<20 or len(yy)<20 or xx.farmer_unique_id.nunique()<10 or yy.farmer_unique_id.nunique()<10)
            if len(xx) and len(yy):
                u,pval=mannwhitneyu(xx.value,yy.value,alternative='two-sided',method='asymptotic')
                ha=np.histogram(xx.value,bins[f])[0]/len(xx)
                hb=np.histogram(yy.value,bins[f])[0]/len(yy)
                r.update(u_statistic=u,p_value=pval,mean_difference=xx.value.mean()-yy.value.mean(),median_difference=xx.value.median()-yy.value.median(),cliffs_delta=2*u/(len(xx)*len(yy))-1,histogram_overlap=np.minimum(ha,hb).sum())
                r.update(bootstrap(xx,yy))
            tests.append(r)
    print('Completed seed',seed,flush=True)

def bh(p):
    out=np.full(len(p),np.nan)
    valid=np.flatnonzero(np.isfinite(p))
    order=valid[np.argsort(np.asarray(p)[valid])]
    out[order]=np.minimum(1,np.minimum.accumulate((np.asarray(p)[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
    return out

t=pd.DataFrame(tests)
t['q_bh_within_seed']=t.groupby('seed').p_value.transform(lambda v:bh(v.to_numpy()))
s=pd.DataFrame(stats)
c=pd.DataFrame(counts)
s.to_csv(OUT/'descriptive_statistics.csv',index=False)
t.to_csv(OUT/'pairwise_tests.csv',index=False)
c.to_csv(OUT/'group_counts.csv',index=False)
keys=['comparison','extent','group_a','group_b','feature']
rows=[]
for key,g in t.groupby(keys,sort=False):
    r=dict(zip(keys,key))
    for field in ['n_a','n_b','mean_difference','median_difference','cliffs_delta','histogram_overlap']:
        r[field+'_mean']=g[field].mean()
        r[field+'_min']=g[field].min()
        r[field+'_max']=g[field].max()
    r.update(positive_effect_seeds=int((g.cliffs_delta>0).sum()),negative_effect_seeds=int((g.cliffs_delta<0).sum()),fdr_significant_seeds=int((g.q_bh_within_seed<.05).sum()),cluster_ci_excludes_zero_seeds=int(((g.cliffs_delta_ci_low>0)|(g.cliffs_delta_ci_high<0)).sum()),small_sample_seeds=int(g.small_sample_warning.sum()))
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT/'seed_stability.csv',index=False)
pd.DataFrame([dict(feature=f,n=len(a),available=a[f].notna().sum(),missing=a[f].isna().sum()) for f in FEATURES]).to_csv(OUT/'completeness.csv',index=False)
sar=[]
for k,g in a.groupby('true_label'):
    sar.append(dict(true_label=int(k),n=len(g),valid_sar=int(valid_sar.loc[g.index].sum()),gap_mean=age.loc[g.index].mean(),gap_median=age.loc[g.index].median(),gap_min=age.loc[g.index].min(),gap_max=age.loc[g.index].max()))
pd.DataFrame(sar).to_csv(OUT/'sar_gap_statistics.csv',index=False)
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
(OUT/'source_manifest.json').write_text(json.dumps(dict(sources=hashes,seeds=SEEDS,bootstrap_replicates=REPS,bootstrap_seed=42,validation_images=len(a),validation_farmers=a.farmer_unique_id.nunique(),drought_missing_extent=int(a.loc[a.true_label==1,'extent_raw'].isna().sum()),invalid_sar=int((~valid_sar).sum()),rain_source='TAMSAT',dry_threshold_mm_per_day=1,window='image date minus 30 through minus 1',temperature_conversion='Kelvin minus 273.15',sar_units='dB',source_files_unchanged=True),indent=2),encoding='utf-8')
print(pd.DataFrame(rows).query("comparison == 'comparison_1' or comparison == 'comparison_2'").to_string(index=False))
