"""Private Kaggle worker for predeclared checkpoint evaluation."""
import sys, os, json, hashlib, time, gzip, io, gc
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
CACHE=HERE/'cache'
OUT=Path('/kaggle/working')
PRIVATE=OUT/'n5_private'
PRIVATE.mkdir(exist_ok=True)
N5=os.environ['N5_HASH']
DAY=int(os.environ['N5_DAY'])
TAG=os.environ['N5_TARGET']

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def dump(p, data):
    p.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False),encoding='utf8')

def note(*args):
    print('N5',*args,flush=True)

def ref(r):
    return r['partition']==1 and r['seed']==2027 and r.get('arm','wide')=='wide'

def tag(r):
    return '_'.join(map(str,[r['model'],r.get('arm','supplement'),r['partition'],r['seed']]))

rows=read(HERE/'n4_results.json')+read(HERE/'nnunet_results.json')
assert len({tag(r) for r in rows})==len({r['checkpoint'] for r in rows})==72
assert all(r['status']=='PASS' and (r['epochs']==50 and r['iterations']==8750 if r['model']=='nnUNet_2d'
           else len(r['curve'])==50 and r['curve'][-1][:2]==[50,8750] and r['updates']==8750) for r in rows)
assert sum(map(ref,rows))==7
def discover(timing_only):
    from n5models import discover as resolve
    use=[r for r in rows if not timing_only or ref(r)]
    pairs=resolve(use)
    assert [p[0] for p in pairs]==use
    dump(HERE/'paths.json',{tag(r):str(p) for r,p in pairs})
    note('DIGESTS_OK',len(pairs))
    from n5data import load_timing
    assert len(load_timing(CACHE))==100

def device_init(supp, cpu, threads):
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if not supp:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    device=torch.device('cpu' if cpu else 'cuda:0')
    if not cpu:
        assert torch.cuda.get_device_name(0)=='Tesla T4'
    note('ENV',str(torch.__version__),str(device),threads,'supp' if supp else 'main')
    return device

def decode(sample):
    import numpy as np
    from PIL import Image
    group,img,mask=sample
    with Image.open(io.BytesIO(img)) as im:
        w,h=im.size
        rgb=np.array(im.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
    gt=None
    if mask is not None:
        with Image.open(io.BytesIO(mask)) as im:
            assert im.size==(w,h)
            gt=np.array(im.convert('L'))>=128
            assert gt.any()
    return rgb,gt,(h,w)

def materialize():
    import numpy as np
    from n5data import load_cases,load_metadata
    note('FAR_AUDIT_START')
    cases=load_cases(CACHE,far=True)
    metadata=load_metadata()
    counts={'internal':197,'positive':432,'healthy':7662}
    assert {k:len(v) for k,v in cases.items()}==counts
    rgb=np.lib.format.open_memmap(CACHE/'rgb.npy',mode='w+',dtype=np.uint8,shape=(sum(counts.values()),256,256,3))
    items=[]
    with (CACHE/'masks.bin').open('wb') as f:
        for k in counts:
            for i,sample in enumerate(cases[k]):
                arr,gt,shape=decode(sample)
                group=int(sample[0])
                fid,flag=metadata[k][i] if k!='internal' else (group,True)
                rgb[len(items)]=arr
                assert (gt is None)==(k=='healthy')
                if gt is not None:
                    f.write(np.packbits(gt).tobytes())
                items.append((k,i,group,int(fid),bool(flag),shape))
            note('NATIVE_INPUT',k,len(cases[k]))
    rgb.flush()
    dump(CACHE/'items.json',items)
    assert len(items)==8291

def predict(model,x,device):
    import torch
    x=x.to(device,non_blocking=False)
    y=model.network(x).float()
    assert tuple(y.shape)==(len(x),1,256,256) and torch.isfinite(y).all()
    return y

def verify(pairs,device,supp):
    import torch,numpy as np
    import torch.nn.functional as F
    from n5data import load_val
    from n5models import load_model
    from n5metrics import self_test
    self_test(device)
    results=[]
    with torch.no_grad():
        for part in [1,2,3]:
            selected=[(r,p) for r,p in pairs if r['partition']==part]
            if not selected:continue
            vals=[decode(t) for t in load_val(CACHE,part)]
            assert len(vals)==100
            prepared=None
            for r,p in selected:
                model=load_model(r,p,device)
                try:
                    if prepared is None or supp:
                        prepared=torch.stack([model.prepare(v[0]) for v in vals])
                    check=[]
                    for start in range(0,100,4):
                        with torch.inference_mode():
                            ys=predict(model,prepared[start:start+4],device)
                        if supp:ys=ys.cpu()
                        for j,y in enumerate(ys):
                            gt=vals[start+j][1]
                            pred=F.interpolate(y[None],size=gt.shape,mode='bilinear',align_corners=False)[0,0]>=0
                            pred=pred.cpu().numpy()
                            both=int(np.count_nonzero(pred & gt))
                            total=int(pred.sum()+gt.sum())
                            check.append((2*both/total,both/(total-both)))
                    a,b=np.mean(check,axis=0)
                    delta=float(max(abs(a-r['dice']),abs(b-r['iou'])))
                    results.append(dict(model=tag(r),checkpoint=r['checkpoint'],dice=float(a),iou=float(b),error=delta))
                    if not delta<=1e-5:
                        raise ValueError(('Validation mismatch',tag(r),delta,float(a),float(b),r['dice'],r['iou']))
                finally:
                    model.close()
                    del model
            note('PARITY',part,len(selected),max(x['error'] for x in results))
    assert len(results)==len(pairs)
    dump(OUT/('validation_'+('extra' if supp else 'main')+'.json'),results)

def scoring(pairs,device,supp):
    import torch,numpy as np,cv2
    from n5metrics import score
    from n5models import load_model
    cv2.setNumThreads(1)
    items=read(CACHE/'items.json')
    pixels=np.load(CACHE/'rgb.npy',mmap_mode='c')
    assert len(items)==len(pixels)==8291
    masks=[]
    assert (CACHE/'masks.bin').stat().st_size==sum((h*w+7)//8 for k,_,_,_,_,(h,w) in items if k!='healthy')
    with (CACHE/'masks.bin').open('rb') as f:
        for k,i,g,fid,flag,(h,w) in items:
            value=None
            if k!='healthy':
                value=np.unpackbits(np.frombuffer(f.read((h*w+7)//8),dtype='u1'),count=h*w).reshape(h,w).view(bool)
            masks.append(value)
        assert not f.read(1)
    shapes=[tuple(v[-1]) for v in items]
    # The common six have identical input normalisation. nnU-Net uses its own planner.
    prepared=prepared_plan=None
    for r,p in pairs:
        start=time.monotonic()
        name=tag(r)
        note('START',name)
        model=load_model(r,p,device)
        try:
            with torch.inference_mode():
                if prepared is None or r.get('plan')!=prepared_plan:
                    if prepared is None:prepared=torch.empty((len(items),3,256,256),dtype=torch.float32)
                    prepared_plan=r.get('plan')
                    for j,arr in enumerate(pixels):
                        prepared[j].copy_(model.prepare(arr))
                        if j and j%2000==0:note('PREP',name,j)
                else:
                    for idx in (0,197,629,len(items)-1):
                        if not torch.equal(prepared[idx],model.prepare(pixels[idx])):
                            raise ValueError('Inconsistent cached preprocessing')
                result=[]
                for j in range(0,len(items),4):
                    y=predict(model,prepared[j:j+4],device)
                    if supp:y=y.cpu()
                    result.extend(score(y,masks[j:j+4],shapes[j:j+4],include_fp100=True))
                assert len(result)==len(items)
                dest=PRIVATE/(name+'.json.gz')
                with gzip.open(dest,'wt',encoding='utf8',compresslevel=2) as f:
                    json.dump(dict(plan=N5,checkpoint=r['checkpoint'],rows=result),f,allow_nan=False,separators=(',',':'))
                note('FIT_OK',name,len(result),round(time.monotonic()-start,1),digest(dest))
        finally:
            model.close()
            del model
            gc.collect()
            torch.cuda.empty_cache()

def report():
    from n5stats import summarise
    items=read(CACHE/'items.json')
    assert len(items)==8291
    dump(PRIVATE/'cohort_groups.json',items)
    def records():
        for r in rows:
            with gzip.open(PRIVATE/(tag(r)+'.json.gz'),'rt',encoding='utf8') as f:
                data=json.load(f)
            assert data['plan']==N5 and data['checkpoint']==r['checkpoint'] and len(data['rows'])==len(items)
            for score,(k,i,g,fid,flag,shape) in zip(data['rows'],items,strict=True):
                yield dict(model=r['model'],arm=r.get('arm','supplement'),partition=r['partition'],seed=r['seed'],
                           cohort=k,index=i,group=g,folder=fid,has_positives=flag,**score)
    note('BOOTSTRAP_START',len(rows)*len(items))
    summary=summarise(list(records()),OUT)
    dump(OUT/'n5_compact.json',summary)
    note('STATS_DONE',digest(OUT/'n5_statistics.json'))

def worker(task,kind,threads):
    supp=kind=='extra'
    paths=read(HERE/'paths.json')
    pairs=[(r,Path(paths[tag(r)])) for r in rows if tag(r) in paths and (r['model']=='nnUNet_2d')==supp]
    if task=='score':
        # Balance two lanes across the heavier networks. Keep the extra pipeline separate.
        if not supp:
            part=int(kind)
            pairs=[(r,p) for j,(r,p) in enumerate(sorted(pairs,key=lambda q:(q[0]['model'],q[0]['seed'],q[0]['partition'],q[0]['arm']))) if (j%2)==part]
    device=device_init(supp,TAG=='cpu',threads)
    if task=='timing':
        from n5data import load_timing
        from n5timing import run_timing
        use=[(r,p) for r,p in pairs if ref(r)]
        assert len(use)==(1 if supp else 6)
        dest=OUT/f'day{DAY}'/(TAG+str(threads)+'_'+kind)
        dest.mkdir(parents=True,exist_ok=True)
        info=run_timing(use,load_timing(CACHE),device,dest)
        note('TIMING_OK',info['target'],kind,digest(dest/'timing_summary.json'))
        for label,v in info['results'].items():
            if 'pipeline' in v: note('LATENCY',label,v['inference']['mean_ms'],v['pipeline']['p95_ms'])
    elif task=='check':verify(pairs,device,supp)
    elif task=='score':scoring(pairs,device,supp)
    else:raise ValueError(task)

if __name__=='__main__':
    assert __debug__
    task=sys.argv[1]
    CACHE.mkdir(exist_ok=True)
    if task=='discover':discover(sys.argv[2]=='timing')
    elif task=='data':materialize()
    elif task=='report':report()
    else:worker(task,sys.argv[2],int(sys.argv[3]))
