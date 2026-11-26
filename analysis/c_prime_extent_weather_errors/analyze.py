import json
import hashlib
import importlib.util
from pathlib import Path
from datetime import date,timedelta
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('weather_source',ROOT/'analysis/c_model_complementary_signal/analyze.py')
w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
spec2=importlib.util.spec_from_file_location('cluster_stats',ROOT/'analysis/c_prime_validation_das_diagnostic/analyze.py')
b=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(b)
FEATURES=['rain_sum_30d_mm','temperature_mean_30d_c']
NAMES=['Healthy','Drought','Weed']
def main():
    assert not (OUT/'pairwise_tests.csv').exists()
    path=ROOT/'results/c_prime_i_five_seeds/C_prime_seed_42/validation_predictions.csv'
    w.record(path);pred=pd.read_csv(path)
    assert pred.filename.is_unique and pred.split.eq('val').all() and len(pred)==2020
    rows=[]
    for r in pred.itertuples():
        lp=ROOT/'raw/EotG_data_final.tar/EotG_data_final_no_git/labels'/(Path(r.filename).stem+'.json')
        w.record(lp);raw=json.loads(lp.read_text());assert len(raw)==1;l=raw[0]
        assert l['filename']==r.filename and l['farmer_unique_id']==r.farmer_unique_id
        assert {'G':0,'DR':1,'WD':2}[l['damage']]==r.true_label
        farmer=str(l['farmer_unique_id']);site=str(l['site_id']);day=pd.Timestamp(l['date']).date()
        rain=w.source(farmer,site,'tamsat');temp=w.source(farmer,site,'era5')
        rv=np.array([rain.get(day-timedelta(days=i),{}).get('rain',np.nan) for i in range(1,31)])
        tv=np.array([temp.get(day-timedelta(days=i),{}).get('mean_2m_air_temperature',np.nan) for i in range(1,31)])
        ext=pd.to_numeric(l.get('extent'),errors='coerce')
        group='low_10_20' if ext in [10,20] else 'higher_ge30' if ext>=30 else 'missing' if pd.isna(ext) else 'other'
        rows.append(dict(filename=r.filename,farmer=farmer,true_label=r.true_label,predicted_label=r.predicted_label,extent=ext,extent_group=group,rain_sum_30d_mm=rv.sum() if np.isfinite(rv).all() else np.nan,temperature_mean_30d_c=tv.mean()-273.15 if np.isfinite(tv).all() else np.nan,rain_days=int(np.isfinite(rv).sum()),temperature_days=int(np.isfinite(tv).sum())))
    d=pd.DataFrame(rows)
    counts=d.groupby(['true_label','extent_group','predicted_label']).agg(n=('filename','size'),farmers=('farmer','nunique')).reset_index()
    counts.to_csv(OUT/'group_counts.csv',index=False)
    descriptions=[];tests=[]
    def desc(g,f):
        v=g[f].dropna();return dict(total=len(g),n=len(v),missing=len(g)-len(v),farmers=g.loc[v.index,'farmer'].nunique(),mean=v.mean(),median=v.median(),sd=v.std(),q25=v.quantile(.25),q75=v.quantile(.75),minimum=v.min(),maximum=v.max())
    def compare(x,y,key):
        for f in FEATURES:
            dx,dy=desc(x,f),desc(y,f)
            for role,stats in [('error',dx),('reference',dy)]:descriptions.append(dict(**key,feature=f,role=role,**stats))
            xx=x.loc[x[f].notna(),['farmer',f]].rename(columns={f:'das'});yy=y.loc[y[f].notna(),['farmer',f]].rename(columns={f:'das'})
            r=dict(**key,feature=f,n_error=len(xx),n_reference=len(yy),mean_error=dx['mean'],mean_reference=dy['mean'],median_error=dx['median'],median_reference=dy['median'],small_group=len(xx)<20 or len(yy)<20 or dx['farmers']<10 or dy['farmers']<10)
            if len(xx) and len(yy):
                u,p=mannwhitneyu(xx.das,yy.das,alternative='two-sided',method='asymptotic')
                r.update(u=u,p_value=p,cliffs_delta=2*u/(len(xx)*len(yy))-1,mean_difference=dx['mean']-dy['mean'],median_difference=dx['median']-dy['median'])
                edges=np.histogram_bin_edges(d[f].dropna(),bins='fd');hx=np.histogram(xx.das,edges)[0]/len(xx);hy=np.histogram(yy.das,edges)[0]/len(yy)
                r['histogram_overlap']=np.minimum(hx,hy).sum();r.update(b.boot(xx,yy))
            tests.append(r)
    for label in [1,2]:
        for extent in ['low_10_20','higher_ge30']:
            base=d[(d.true_label==label)&(d.extent_group==extent)]
            for target in [v for v in range(3) if v!=label]:
                x=base[base.predicted_label==target]
                for comparison,y in [('same_class_same_extent',base[base.predicted_label==label]),('confused_class_all_extents',d[(d.true_label==target)&(d.predicted_label==target)])]:
                    compare(x,y,dict(damage_class=NAMES[label],extent_group=extent,error=NAMES[label]+'->'+NAMES[target],comparison=comparison,reference=NAMES[label if comparison=='same_class_same_extent' else target]+'->'+NAMES[label if comparison=='same_class_same_extent' else target]))
            print('Completed',NAMES[label],extent,flush=True)
    t=pd.DataFrame(tests);valid=t.p_value.notna();ps=t.loc[valid,'p_value'];order=ps.sort_values().index
    t.loc[order,'q_bh']=np.minimum(1,np.minimum.accumulate((t.loc[order,'p_value'].to_numpy()*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
    t.to_csv(OUT/'pairwise_tests.csv',index=False);pd.DataFrame(descriptions).to_csv(OUT/'descriptive_statistics.csv',index=False)
    pd.DataFrame([dict(feature=f,total=len(d),available=d[f].notna().sum(),missing=d[f].isna().sum()) for f in FEATURES]).to_csv(OUT/'completeness.csv',index=False)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in w.HASHES.items())
    (OUT/'source_manifest.json').write_text(json.dumps(dict(source_hashes=w.HASHES,source_audit=w.AUDIT,validation_n=len(d),farmers=d.farmer.nunique(),rain_source='TAMSAT daily mm',temperature_source='ERA5 daily mean 2m air temperature K minus 273.15',window='image date minus 30 through minus 1',bootstrap='2000 paired farmer cluster resamples seed42',comparison_direction='error minus reference',scope='C prime seed42 validation only',no_model_training=True,no_test_access=True),indent=2),encoding='utf-8')
    print(t[['extent_group','error','comparison','feature','n_error','n_reference','median_error','median_reference','cliffs_delta','q_bh','cliffs_delta_ci_low','cliffs_delta_ci_high']].to_string(index=False))
if __name__=='__main__':main()
