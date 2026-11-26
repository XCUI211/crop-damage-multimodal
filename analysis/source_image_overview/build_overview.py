import json,csv,random,html,os,hashlib
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
RAW=ROOT/'raw/EotG_data_final.tar/EotG_data_final_no_git'
OUT=Path(__file__).resolve().parent
MAP={'G':'Healthy','DR':'Drought','WD':'Weed'}
def read(p):
    return [(r,p) for r in json.loads(p.read_text(encoding='utf-8'))]
def main():
    assert not (OUT/'selected_images.csv').exists()
    files=sorted((RAW/'labels').glob('*.json'))
    allrows=[]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i,rows in enumerate(pool.map(read,files)):
            allrows.extend(rows)
            if i%5000==0:print('Read labels',i,flush=True)
    rawcounts=Counter(str(r.get('damage')) for r,p in allrows)
    eligible=[];excluded=Counter()
    for r,p in allrows:
        if r.get('damage') not in MAP:excluded['manual_damage_outside_requested_classes']+=1;continue
        if str(r.get('crop_name')).lower()!='maize':excluded['not_maize']+=1;continue
        ip=RAW/'images'/r['filename']
        if not ip.is_file():excluded['missing_source_image']+=1;continue
        eligible.append((r,p,ip))
    rng=random.Random(42);rng.shuffle(eligible)
    selected=[];sheets=[];audit=[];rejected=[]
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
    title=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',32)
    for raw,cls in MAP.items():
        candidates=[x for x in eligible if x[0]['damage']==raw]
        stages=sorted({str(x[0].get('growth_stage')) for x in candidates})
        for st in stages:
            for ex in sorted({str(x[0].get('extent')) for x in candidates if str(x[0].get('growth_stage'))==st}):
                audit.append(dict(class_name=cls,stage=st,extent=ex,available=sum(str(x[0].get('growth_stage'))==st and str(x[0].get('extent'))==ex for x in candidates)))
        picked=[];usedfar=Counter();usedstage=Counter();usedcell=Counter();usedext=Counter()
        while len(picked)<30:
            assert candidates
            def rank(x):
                r=x[0];st=str(r.get('growth_stage'));ex=str(r.get('extent'))
                return (usedstage[st],0 if raw=='G' else usedcell[st,ex],0 if raw=='G' else usedext[ex],usedfar[str(r['farmer_unique_id'])])
            candidate=min(candidates,key=rank);candidates.remove(candidate)
            r,lp,ip=candidate
            try:
                with Image.open(ip) as im:im.load()
            except Exception as e:rejected.append(dict(filename=r['filename'],reason=str(e)));continue
            picked.append(candidate);st=str(r.get('growth_stage'));ex=str(r.get('extent'))
            usedstage[st]+=1;usedcell[st,ex]+=1;usedext[ex]+=1;usedfar[str(r['farmer_unique_id'])]+=1
        picked.sort(key=lambda x:('SVFM'.find(str(x[0].get('growth_stage'))) if str(x[0].get('growth_stage')) in 'SVFM' else 99,float(x[0].get('extent') or 0),x[0]['filename']))
        sheet=Image.new('RGB',(2000,2210),'#edf0f3');draw=ImageDraw.Draw(sheet)
        draw.text((20,14),cls+' | 30 source maize images',font=title,fill='black')
        draw.text((20,55),'Manual stage and extent | Entire image retained | Coverage sample, not prevalence sample',font=font,fill='black')
        for i,(r,lp,ip) in enumerate(picked):
            with Image.open(ip) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');size=im.size;thumb=ImageOps.contain(im,(388,270))
            x=(i%5)*400+6;y=90+(i//5)*350
            draw.rectangle((x,y,x+388,y+338),fill='white')
            sheet.paste(thumb,(x+(388-thumb.width)//2,y+(270-thumb.height)//2))
            draw.text((x+4,y+274),f'{i+1:02d}  Stage {r.get("growth_stage")}  Extent {r.get("extent")}',font=font,fill='black')
            name=r['filename'];draw.text((x+4,y+298),name[:48],font=small,fill='black')
            draw.text((x+4,y+317),str(r['farmer_unique_id'])+' | '+str(r['date'])[:10],font=small,fill='black')
            selected.append(dict(class_name=cls,panel=i+1,filename=name,growth_stage=r.get('growth_stage'),extent_raw=r.get('extent'),farmer_unique_id=r['farmer_unique_id'],site_id=r['site_id'],image_date=r['date'],width=size[0],height=size[1],image_path=ip.relative_to(ROOT).as_posix(),label_path=lp.relative_to(ROOT).as_posix(),image_sha256=hashlib.sha256(ip.read_bytes()).hexdigest()))
        sheet.save(OUT/(cls.lower()+'_overview.jpg'),quality=94);sheets.append(sheet)
        print(cls,dict(usedstage),'unique farmers',len(usedfar),flush=True)
    sheets[0].save(OUT/'all_classes_overview.pdf',save_all=True,append_images=sheets[1:],resolution=150)
    for name,rows in [('selected_images',selected),('available_stage_extent_counts',audit)]:
        with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    parts=['<!doctype html><meta charset="utf-8"><title>EotG source image overview</title><style>body{font-family:Arial;background:#eee;margin:24px}.grid{display:grid;grid-template-columns:repeat(5,1fr);gap:12px}figure{margin:0;background:white;padding:8px}img{width:100%;height:190px;object-fit:contain}figcaption{font-size:13px;overflow-wrap:anywhere}</style><h1>EotG source maize images</h1><p>Manual labels. Click an image to open the unchanged source. Coverage selection, not a random prevalence sample.</p>']
    for cls in MAP.values():
        parts.append('<h2>'+cls+'</h2><div class="grid">')
        for r in selected:
            if r['class_name']!=cls:continue
            rel=os.path.relpath(ROOT/r['image_path'],OUT).replace(os.sep,'/');rel=html.escape(rel,quote=True)
            cap=html.escape(f"{r['panel']:02d} | Stage {r['growth_stage']} | Extent {r['extent_raw']} | {r['farmer_unique_id']} | {r['filename']}")
            parts.append(f'<figure><a href="{rel}"><img loading="lazy" src="{rel}"></a><figcaption>{cap}</figcaption></figure>')
        parts.append('</div>')
    (OUT/'overview.html').write_text(''.join(parts),encoding='utf-8')
    (OUT/'audit.json').write_text(json.dumps(dict(label_records=len(allrows),raw_damage_counts=rawcounts,eligible=len(eligible),exclusions=excluded,unreadable_candidates=rejected,seed=42,selected=90,rule='Balance stages then stage extent cells then extent then farmers except Healthy balances stages and farmers only with seeded tie order',no_splits_used=True,no_model_evaluation=True),indent=2),encoding='utf-8')
    (OUT/'README.md').write_text('# Source image overview\n\nHealthy Drought and Weed each have 30 images selected from publisher maize images using manual damage labels G DR WD. Selection balances available growth stage and extent combinations with a seeded tie order and farmer diversity preference. Raw stage codes and extent values are retained without relabeling. Healthy extent is not interpreted as damage severity. Unavailable stage combinations cannot be illustrated. This coverage sample is not representative of prevalence or suitable for estimating accuracy.\n\nOpen overview.html to inspect and click original images or all_classes_overview.pdf for three contact sheets. selected_images.csv lists full filenames source paths image hashes and manual metadata. No existing code data model or split was changed. No inference or model evaluation was performed.\n',encoding='utf-8')
if __name__=='__main__':main()
