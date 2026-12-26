# faint K dwarfs, a queue of CCDs: download the curves into memory, clean them, run BLS, save peaks and packed curves. python frun.py S <nproc> <threads> [comma-separated tags]
import sys,time,os,json,numpy as np,pandas as pd,traceback,urllib3
from multiprocessing import Process; from concurrent.futures import ThreadPoolExecutor
S=sys.argv[1]; sys.path.insert(0,S+'/py'); import ccdg; from fnt import *; from tm import shape,aR
out=S+'/f'; TMAX=float(os.environ.get('TMAX','14.6')); TMIN=float(os.environ.get('TMIN','0'))
def grab(g,s,c,d,pool):
    b=ccdg.fetch(pool,ccdg.url(g,s,c,d))
    if b is None: return 0
    if b==b'': return 1
    try:
        h,t=ccdg.parse(b); f=t['ap'].astype('f4'); f[(t['q'].astype(int)&ccdg.BAD)!=0]=np.nan; tic=h.get('TICID','').strip("' "); return len(b),t['cad'].astype('i4'),f,t['t'].astype('f8'),int(tic) if tic.isdigit() else 0
    except Exception: return 1
def dens(M,R): return M/R**3
def inject(F,t,L,rng,n):
    """n copies of stars with injected transits; returns the rows and a table"""
    i=rng.choice(len(F),n,replace=len(F)<n); R=L.R.values[i]; M=np.clip(R,.45,.95)**1.05; P=np.exp(rng.uniform(np.log(1.),np.log(13.),n)); b=rng.uniform(0,.95,n); rp=np.exp(rng.uniform(np.log(5.),np.log(16.),n)); k=rp*.009168/R; ph=rng.uniform(0,1,n); O=F[i].copy(); tt=np.where(np.isfinite(t),t,-1e9)
    for j in range(n):
        t0=t[np.isfinite(t)][0]+ph[j]*P[j]; x=(tt-t0+P[j]/2)%P[j]-P[j]/2; m=np.abs(x)<.3; q=np.zeros(len(t)); a=aR(P[j],dens(M[j],R[j])); 
        if m.any() and a>1.2: q[m]=shape(x[m],b[j],k[j],a,P[j],1/48.)*k[j]**2
        O[j]*=(1-q)
    return O,pd.DataFrame(dict(i=i,P=P,b=b,rp=rp,k=k,ph=ph))
def group(tag,L,pool,th,log):
    s,c,d=map(int,tag.split('_')); t0=time.time(); ids=L.source_id.tolist()
    with ThreadPoolExecutor(th) as ex: R=list(ex.map(lambda g:grab(g,s,c,d,pool),ids))
    t1=time.time(); ok=[k for k,r in enumerate(R) if isinstance(r,tuple)]; miss=sum(r==0 for r in R if not isinstance(r,tuple)); fail=len(R)-len(ok)-miss
    if len(ok)<60: open(out+f'/pk/{tag}.csv','w').write('i\n'); log(dict(tag=tag,n=len(L),got=len(ok),miss=miss,fail=fail,note='too few')); return
    nb=sum(R[k][0] for k in ok); c0=min(R[k][1][0] for k in ok); c1=max(R[k][1][-1] for k in ok); N=c1-c0+1; F=np.full((len(ok),N),np.nan,'f4'); T=[]
    for j,k in enumerate(ok):
        _,cad,f,t,_t=R[k]; F[j,cad-c0]=f
        if j%max(1,len(ok)//40)==0: x=np.full(N,np.nan); x[cad-c0]=t; T.append(x)
    tic=np.array([R[k][4] for k in ok]); del R; T=np.array(T); t=np.nanmedian(T,0); dtb=float(np.nanmax(np.nanmax(T,0)-np.nanmin(T,0)))*1440; g=np.isfinite(t); t=np.interp(np.arange(N),np.where(g)[0],t[g])
    L=L.iloc[ok].reset_index(drop=True); L['tic']=tic; md=np.nanmedian(F,1); F=F/md[:,None]; k=(np.isfinite(F).mean(1)>.35)&(md>0); L=L[k].reset_index(drop=True); F=F[k]; n=len(F)
    rng=np.random.default_rng(s*100+c*10+d); ni=max(10,int(.08*n)); Fi,inj=inject(F,t,L,rng,ni); X=np.concatenate([F,Fi]); del F,Fi
    ra=np.where(L.ra.values>180,L.ra.values-360,L.ra.values) if L.ra.max()-L.ra.min()>180 else L.ra.values; xy=np.c_[(ra-ra.mean())*np.cos(np.radians(L.dec.values)),L.dec.values]; xy=np.r_[xy,xy[inj.i.values]]
    Y=clean(X,n,10); del X; Y,W,reg,sg=local(Y,xy,n); W,cut=tails(Y,W,reg,n); t2=time.time(); tr=t-t[0]; per=pgrid(tr[-1]); sn=np.empty(len(per)); H=[]; s3=np.full(len(Y),np.nan); no=np.zeros(N,bool)
    inv=rng.choice(n,int(.15*n),replace=False); J=[(i,0) for i in range(n)]+[(n+i,2) for i in range(ni)]+[(i,1) for i in inv]
    for i,kind in J:
        if not (np.isfinite(sg[i]) and sg[i]>0): continue
        y=Y[i].astype('f8'); f=np.isfinite(y); w=np.where(f,W[reg[i]]/sg[i]**2,0.).astype('f8'); y=np.where(f,y,0.)
        if kind==1: y=-y
        z=y/sg[i]; g=np.zeros(N,bool); g[1:-1]=(z[1:-1]<-4.5)&(z[:-2]>-1.8)&(z[2:]>-1.8); w[g]=0; y=np.minimum(y,4*sg[i])
        if kind==0: s3[i]=boxnoise(y,w,no,6)
        bls(tr,y,w,per,DS,sn); K=peaks(per,sn,3)
        for r,(j,sde) in enumerate(K):
            if r>0 and sn[j]<7.5: break
            P=per[j]; 
            # refine the period on a finer grid
            pp=P*(1+np.linspace(-1.5,1.5,7)*np.log(per[1]/per[0])); B=[best(tr,y,w,p,DS) for p in pp]; q=int(np.argmax([b[0] for b in B])); P=pp[q]; q,tc,dd=B[q]
            v=vet(tr,y,w,P,tc,dd/48.) if q>=6.5 else np.full(12,np.nan); H.append((i if kind<2 else i-n,kind,r,P,tc+t[0],dd/2.,q,sde,*v))
    H=pd.DataFrame(H,columns=['i','kind','rank','P','t0','dur','sn','sde','nt','depth','snw','snr','sb','odd','even','sec','snoth','photh','chi','fmax']); q=H.kind<2; H['star']=-1; H.loc[q,'star']=L['ix'].values[H.i[q]]; H.loc[~q,'star']=L['ix'].values[inj.i.values[H.i[~q]]]
    H.round(6).to_csv(out+f'/pk/{tag}.csv',index=False); inj['star']=L['ix'].values[inj.i]; inj['t0']=t[0]+inj.ph*inj.P; inj.round(5).to_csv(out+f'/inj/{tag}.csv',index=False)
    q=np.where(np.isfinite(Y[:n]),np.clip(np.round(Y[:n]/1e-4),-32000,32000),-32768).astype('i2'); np.savez_compressed(out+f'/Y/{tag}.npz',star=L['ix'].values.astype('i4'),tic=tic[k],q=q,t=t,W=W.astype('f2'),reg=reg[:n].astype('u1'),sg=sg[:n].astype('f4'),s3=s3[:n].astype('f4'))
    a=H[(H['rank']==0)]; log(dict(tag=tag,n=len(L),got=n,miss=miss,fail=fail,MB=round(nb/1e6),dl=round(t1-t0,1),cl=round(t2-t1,1),bls=round(time.time()-t2,1),dtb=round(dtb,2),cut=round(float(cut.mean()),3),s3=round(float(np.nanmedian(s3))*1e6),n8=int(((a.kind==0)&(a.snr>=7)&(a.sn>=8)).sum()),i8=int(((a.kind==1)&(a.snr>=7)&(a.sn>=8)).sum()),ni=len(inv)))
def work(k,nproc,tags,G,th):
    pool=urllib3.PoolManager(maxsize=th,headers={'User-Agent':'python-urllib3'}); f=open(out+f'/log{k}.jsonl','a')
    def log(o): f.write(json.dumps(o,ensure_ascii=False)+'\n'); f.flush()
    for t in tags[k::nproc]:
        if os.path.exists(out+f'/pk/{t}.csv'): continue
        if os.path.exists(out+'/STOP'): return
        while os.path.exists(out+'/PAUSE'): time.sleep(5)
        try: group(t,G[t],pool,th,log)
        except Exception as e: log(dict(tag=t,err=traceback.format_exc()[-500:]))
# camera fields that the Ogiebo Survey had at the time searched only up to 2.2 d go first
FREE={(14,1),(14,2),(15,1),(16,1),(16,2),(17,1),(17,2),(18,1),(18,2),(18,3),(19,1),(19,2),*[(s,c) for s in range(20,26) for c in (1,2,3)],*[(26,c) for c in (1,2,3,4)]}
if __name__=='__main__':
    nproc,th=int(sys.argv[2]),int(sys.argv[3]); only=sys.argv[4].split(',') if len(sys.argv)>4 else None
    st=pd.read_pickle(S+'/f/stars.pkl'); st['ix']=np.arange(len(st)); z=np.load(S+'/f/sect.npz'); D=pd.DataFrame({k:z[k] for k in ('i','sec','cam','ccd')}); T=st['T'].values[D.i.values]; D=D[(T<TMAX)&(T>=TMIN)]
    D['tag']=D.sec.astype(str)+'_'+D.cam.astype(str)+'_'+D.ccd.astype(str); G={t:st.iloc[g.i.values].reset_index(drop=True) for t,g in D.groupby('tag')}; tags=sorted(G,key=lambda t:tuple(map(int,t.split('_')))); rng=np.random.default_rng(3); tags=[tags[i] for i in rng.permutation(len(tags))]; tags.sort(key=lambda t:tuple(map(int,t.split('_')[:2])) not in FREE)
    if only: tags=[t for t in only if t in G]
    for x in ('pk','Y','inj'): os.makedirs(out+'/'+x,exist_ok=True)
    print(len(tags),'CCDs;',sum(len(G[t]) for t in tags),'star-sectors; stars',len(set(np.concatenate([G[t].ix.values for t in tags]))),flush=True)
    if nproc==1 and only: work(0,1,tags,G,th)
    else:
        ps=[Process(target=work,args=(k,nproc,tags,G,th)) for k in range(nproc)]; [p.start() for p in ps]; [p.join() for p in ps]
    print('done',flush=True)
