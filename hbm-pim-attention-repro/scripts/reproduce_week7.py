"""Run from project root. Default: L256 d128 smoke test. --all: 40 settings."""
import argparse, csv, re, shutil, subprocess as sp, tempfile
from pathlib import Path
import numpy as np

def check(ok,msg):
    if not ok: raise ValueError(str(msg))

def load(path,keys):
    with np.load(path,allow_pickle=False) as a:
        return tuple(a[x] for x in keys)

def inputs(L,d):
    name=f'L{L}_d{d}'
    dest=root/'inputs'/f'{name}.npz'
    if dest.exists():
        arr=load(dest,'qkv')
    elif (L,d)==(256,128):
        p=src/'week5/run_attention_v0_precision9_L256_d128'
        arr=load(p/'host_softmax.npz','qk')+load(p/'av_reference.npz','v')
        other=load(src/'week4/run_qk_L256_d128/reference.npz','qk')+load(src/'week5/run_attention_v1_L256_d128/reference.npz','v')
        for a,b in zip(arr,other): np.testing.assert_array_equal(a,b)
    else:
        folder={(256,64):'attention_v0_L256_d64_a_3qlqd7',(4096,64):'attention_L4096_d64_hmg1sa1i',(4096,128):'attention_v0_L4096_d128_sma5eema'}.get((L,d),'batch_mid_lengths_l3at8n3i/'+name)
        arr=load(src/'week7'/folder/'case.npz','qkv')
    for a,shape in zip(arr,[(d,),(L,d),(L,d)]):
        check(a.shape==shape and a.dtype==np.float16 and np.isfinite(a).all(),name)
    if not dest.exists():
        dest.parent.mkdir(exist_ok=True)
        with dest.open('xb') as f: np.savez_compressed(f,**dict(zip('qkv',arr)))
    return arr

def soft(x,d):
    x=x/np.sqrt(d)
    e=np.exp(x-x.max())
    return e/e.sum()

def stage(op,A,x,L,d,lat):
    ver='v1' if lat else 'v0'
    suffix=[f'_d{d}']
    if op=='qk': suffix+=['','_d128']
    names=[f'{op}_{ver}_L{L}{s}_split' for s in suffix]
    test=next((n for n in names if n in tests),None)
    check(test,names)
    log=out/f'{op}_L{L}_d{d}_lat{lat}.log'
    n=256 if op=='qk' else L
    count=len(A)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        w=Path(tmp)
        (w/'ini').mkdir()
        (w/'logs').mkdir()
        shutil.copy(root/'configs/system_hbm_64ch.ini',w)
        ini='HBM2_samsung_2M_16B_x64.ini'
        cfg=(root/'configs'/ini).read_text()
        cfg=re.sub(r'(?m)^[ \t]*REDSUM_LATENCY[ \t]*=.*$','',cfg)
        (w/'ini'/ini).write_text(cfg.rstrip()+f'\nREDSUM_LATENCY={lat}\n')
        data=w/'data/gemv'
        data.mkdir(parents=True)
        for key,a,shape in [('input',x[None,:],(1,n)),('weight',A,(4096,n)),('output',(A.astype(float)@x.astype(float))[None,:],(1,4096))]:
            pad=np.zeros(shape,np.float16)
            pad[:a.shape[0],:a.shape[1]]=a
            np.save(data/f'gemv_{key}_4096x{n}.npy',pad)
        with log.open('w') as f:
            ret=sp.run([sim,'--gtest_filter=PIMKernelFixture.'+test],cwd=w,stdout=f,stderr=sp.STDOUT)
    t=log.read_text(errors='replace')
    check(ret.returncode==0 and re.search(r'\[\s*PASSED\s*\]\s+1 test\.',t),log)
    check(re.search(fr'{op.upper()}_CHECK valid={count} .*nonzero_padding=0\b',t),log)
    m=re.search(r'GEMV_PHASE_CYCLES preload=(\d+) post_preload=(\d+) total=(\d+) use_redsum=(\d+)',t)
    check(m,log)
    p,b,total,flag=map(int,m.groups())
    check(p+b==total and flag==int(bool(lat)),log)
    if lat:
        issues=re.findall(r'REDSUM_ISSUE cycle=(\d+) ready=(\d+) latency=(\d+)',t)
        commits=re.findall(r'REDSUM_COMMIT cycle=(\d+) ready=(\d+)',t)
        check(len(issues)==len(commits)==8,log)
        for (i,r,l),(c,u) in zip(issues,commits):
            check(int(i)+lat==int(r) and r==c==u and int(l)==lat,log)
    tag='QK_SCORE' if op=='qk' else 'AV_OUTPUT'
    pairs=sorted((int(i),float(v)) for i,v in re.findall(fr'^{tag} (\d+) (\S+)',t,re.M))
    check([i for i,v in pairs]==list(range(count)),log)
    y=np.array([v for i,v in pairs])
    check(np.isfinite(y).all(),log)
    return y,p,b

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--all',action='store_true')
    ap.add_argument('--repo',type=Path,default=Path.home()/'Desktop/PIMSimulator')
    ap.add_argument('--source',type=Path,default=Path.home()/'Desktop/pim-attention')
    args=ap.parse_args()
    root=Path.cwd()
    src=args.source
    cases=[(L,d) for L in [256,512,1024,2048,4096] for d in [64,128]]
    with (root/'results/week7_all40.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    ref={(int(r['L']),int(r['d']),int(float(r['latency'] or 0))):r for r in rows}
    check(len(rows)==40 and set(ref)=={(L,d,l) for L,d in cases for l in (0,1,4,16)},'Unexpected CSV grid')
    arrays={case:inputs(*case) for case in cases}
    out=Path(tempfile.mkdtemp(prefix='replay_',dir=root))
    print('Inputs checked: 10. Logs:',out,flush=True)
    build=out/'build'
    base=(root/'simulator/base_commit.txt').read_text().strip()
    check(re.fullmatch('[a-f0-9]{40}',base),base)
    sp.run(['git','clone','--no-hardlinks','--no-checkout',args.repo,build],check=True)
    for cmd in [['git','checkout','--detach',base],['git','apply',root/'simulator/simulator.patch'],['scons','-f','Sconstruct','-j4','sim']]:
        sp.run(cmd,cwd=build,check=True)
    sim=build/'sim'
    tests=sp.check_output([sim,'--gtest_list_tests'],cwd=build,text=True).split()
    fields='L d version latency qk_preload qk_post av_preload av_post full_max full_mean total_cycles'.split()
    with (out/'replayed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for L,d in (cases if args.all else [(256,128)]):
            q,k,v=arrays[L,d]
            ideal=soft(k.astype(float)@q.astype(float),d)@v.astype(float)
            for lat in ([0,4,1,16] if args.all else [0,4]):
                s,a,b=stage('qk',k,q,L,d,lat)
                weights=soft(s,d).astype(np.float16)
                y,c,e=stage('av',v.T,weights,L,d,lat)
                if lat==4: anchor=s,weights,y
                if lat in (1,16):
                    for x,z in zip((s,weights,y),anchor): np.testing.assert_array_equal(x,z)
                err=np.abs(y-ideal)
                row=dict(zip(fields,[L,d,'V1' if lat else 'V0',lat or '',a,b,c,e,err.max(),err.mean(),a+b+c+e]))
                writer.writerow(row)
                f.flush()
                old=ref[L,d,lat]
                for key in fields[4:]:
                    check(abs(float(old[key])-row[key])<=(1e-9 if key.startswith('full') else 0),(L,d,lat,key,old[key],row[key]))
                print('PASS',L,d,row['version'],lat,row['total_cycles'],flush=True)
    print('Verified',40 if args.all else 2,'settings:',out/'replayed.csv')
