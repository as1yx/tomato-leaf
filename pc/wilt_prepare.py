"""Inspect and preprocess AgML copies of Liu 2025 c2x8rynybg.1 for a PC-only feasibility test."""
from pathlib import Path
import collections,sys,io,json,hashlib,csv
import numpy as np
from PIL import Image,ImageOps
root=Path(__file__).resolve().parents[1]
base=root/'data/wilt'
out=root/'results/wilt'
sys.path.insert(0,str(base/'deps'))
import duckdb
db=duckdb.connect(config={'threads':2})
files=[i for i in json.loads((base/'hf.json').read_bytes()) if i['path'].endswith('.parquet')]
def main():
    for d in ['crops','context']: (base/d).mkdir(exist_ok=True)
    groups=collections.Counter()
    cats=collections.Counter()
    rows=[];skips=collections.Counter()
    exifs=collections.Counter()
    for i,info in enumerate(files):
        p=base/(str(i)+'.parquet')
        with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==info['lfs']['oid']
        c=db.execute('select image.path, image.bytes, objects, disease from read_parquet(?)',[str(p)])
        while True:
            item=c.fetchone()
            if item is None:break
            path,b,obj,dis=item
            groups[dis]+=1
            cats.update(obj['categories'])
            cat={'Wilt':6,'GrayMold':1,'Viral':2}[dis]
            if set(obj['categories']).intersection({1,2,6})-{cat}:
                skips['mixed_or_mismatched']+=1;continue
            boxes=[tuple(map(int,bb)) for k,bb in zip(obj['categories'],obj['bbox']) if k==cat]
            if not boxes:
                skips['no_leaf']+=1;continue
            x,y,w,h=max(boxes,key=lambda t:t[2]*t[3])
            if min(w,h)<75:skips['too_small']+=1;continue
            img=Image.open(io.BytesIO(b))
            exif=img.getexif().get(274,1)
            exifs[exif]+=1
            if x<0 or y<0 or x+w>img.width+1 or y+h>img.height+1:
                skips['invalid']+=1;continue
            key=hashlib.sha256(b).hexdigest()
            # xywh annotations in encoded image coordinates. Use a square view without warping.
            side=min(max(w,h),*img.size)
            x0=max(0,min(x+w//2-side//2,img.width-side))
            y0=max(0,min(y+h//2-side//2,img.height-side))
            crop=img.crop((x0,y0,x0+side,y0+side)).convert('RGB')
            if exif==6:crop=crop.transpose(Image.Transpose.ROTATE_270)
            # For negative control only: pick a large square avoiding ALL annotated boxes.
            if dis in ('Wilt','GrayMold'):
                def outside():
                    for frac in (.32,.24,.16,.1,.06):
                        k=int(frac*min(img.size))
                        for xx in np.linspace(0,img.width-k,8,dtype=int):
                            for yy in np.linspace(0,img.height-k,8,dtype=int):
                                if not any(xx<a+c and yy<b_+d and xx+k>a and yy+k>b_ for a,b_,c,d in obj['bbox']):
                                    return (int(xx),int(yy),int(xx+k),int(yy+k))
                region=outside()
                if region:
                    bg=img.crop(region).convert('RGB')
                    if exif==6:bg=bg.transpose(Image.Transpose.ROTATE_270)
                    bg.resize((224,224),Image.Resampling.BILINEAR).save(base/'context'/(key+'.png'),compress_level=1)
            crop=crop.resize((224,224),Image.Resampling.BILINEAR)
            dest=base/'crops'/(key+'.png')
            crop.save(dest,compress_level=1)
            rows.append(dict(image=dest.relative_to(root).as_posix(),original=path,sha=key,group=path.split('_')[1],source=dis,cat=cat,x=x,y=y,w=w,h=h,crop_x=x0,crop_y=y0,crop_side=side,boxes=len(boxes),orientation=exif))
        print(i,len(rows),flush=True)
    audit=dict(counts=groups,all_box_labels=cats,skipped=skips,orientations=exifs,groups=collections.Counter(r['source']+'_'+r['group'] for r in rows),n=len(rows),unique=len(set(r['sha'] for r in rows)))
    print(audit,flush=True)
    (out/'audit.json').write_text(json.dumps(audit,indent=2))
    with (out/'leaf_boxes.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':main()
