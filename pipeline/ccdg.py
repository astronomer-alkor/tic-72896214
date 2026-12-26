# One CCD in one sector: stream TGLC curves of all chosen stars into memory, bin to 30 min, remove what stars of the CCD share, look for single dips
import numpy as np,struct,io,time,sys,os
from concurrent.futures import ThreadPoolExecutor
import urllib3
B='https://stpubdata.s3.amazonaws.com/mast/hlsp/tglc/s%04d/cam%d-ccd%d/%s/hlsp_tglc_tess_ffi_gaiaid-%d-s%04d-cam%d-ccd%d_tess_v1_llc.fits'
def url(g,s,c,d):
    z=('00'+str(g))[:16]   # folder = '00' + the Gaia id, not zero-padded to 21 digits
    return B%(s,c,d,'/'.join(z[i:i+4] for i in range(0,16,4)),g,s,c,d)
DT=np.dtype([('t','>f8'),('psf','>f4'),('ap','>f4'),('cp','>f4'),('ca','>f4'),('bg','>f4'),('cad','>i4'),('q','>i2'),('tq','>i2')])
def header(b,p):
    h={}
    while True:
        blk=b[p:p+2880].decode('latin1'); p+=2880
        for i in range(0,2880,80):
            c=blk[i:i+80]
            if c[:8]=='END     ': return h,p
            if c[8:10]=='= ':
                v=c[10:].split('/')[0].strip(); h[c[:8].strip()]=v
        if p>len(b): raise ValueError('no END')
def parse(b):
    h,p=header(b,0)
    if h.get('NAXIS')!='0':
        n=abs(int(h['BITPIX']))//8
        for k in range(1,int(h['NAXIS'])+1): n*=int(h['NAXIS%d'%k])
        p+=(n+2879)//2880*2880
    h2,p=header(b,p)
    if int(h2['NAXIS1'])!=DT.itemsize: raise ValueError('row %s'%h2['NAXIS1'])
    d=np.frombuffer(b,DT,count=int(h2['NAXIS2']),offset=p)
    return h,d
def fetch(pool,u):
    for k in range(4):
        try:
            r=pool.request('GET',u,timeout=urllib3.Timeout(connect=10,read=40),retries=False)
            if r.status==200: return r.data
            if r.status in (403,404): return None
        except Exception: pass
        time.sleep(1+2*k)
    return b''
BAD=1|2|4|8|16|32|128|4096|8192|16384   # 2048 (predicted scattered light) is kept
def load(ids,s,c,d,pool,th=16):
    with ThreadPoolExecutor(th) as ex: raw=list(ex.map(lambda g:fetch(pool,url(g,s,c,d)),ids))
    nb=sum(len(r) for r in raw if r); miss=sum(r is None for r in raw); fail=sum(r==b'' for r in raw)
    P=[]; keep=[]
    for i,r in enumerate(raw):
        if not r: continue
        try: h,t=parse(r)
        except Exception as e: fail+=1; continue
        P.append((h,t)); keep.append(i)
    return P,np.array(keep,int),dict(bytes=nb,miss=miss,fail=fail)
def binned(P,step):
    # common grid by cadence number; mean of the good frames in a 30-min cell
    c0=min(t['cad'][0] for _,t in P); c1=max(t['cad'][-1] for _,t in P); n=(c1-c0)//step+1; m=len(P)
    F=np.full((m,n),np.nan,'f8'); Q=F.copy(); G=F.copy(); T=np.full((m,n),np.nan,'f8')
    for i,(h,t) in enumerate(P):
        k=(t['cad']-c0)//step; ok=((t['q'].astype(int)&BAD)==0)&np.isfinite(t['ap'])
        kk=k[ok]; w=np.bincount(kk,minlength=n).astype(float); w[w<(2 if step>1 else 1)]=np.nan
        F[i]=np.bincount(kk,t['ap'][ok].astype('f8'),n)/w; T[i]=np.bincount(kk,t['t'][ok].astype('f8'),n)/w; G[i]=np.bincount(kk,t['bg'][ok].astype('f8'),n)/w
        p=t['psf'][ok].astype('f8'); 
        if np.isfinite(p).all(): Q[i]=np.bincount(kk,p,n)/w
    return F,Q,G,T,int(c0)
def rmed(a,w):
    from scipy.ndimage import median_filter
    b=a.copy(); bad=~np.isfinite(b); idx=np.arange(b.size)
    if bad.all(): return b
    b[bad]=np.interp(idx[bad],idx[~bad],b[~bad]); return median_filter(b,w,mode='nearest')
mad=lambda x,ax=None:1.4826*np.nanmedian(np.abs(x-np.nanmedian(x,axis=ax,keepdims=ax is not None)),axis=ax)
DUR=(4,6,9,13,18,26)   # in 30-min cells: 2; 3; 4.5; 6.5; 9; 13 h
def base(n): return max(n,8)
def depth(Y,n,g=1,half=None,side=None):
    """Depth of a box n cells long centred between cells: a line through the two shoulders minus the mean inside. Returns D, the number of points inside and left/right, the start index"""
    m=base(n); W=np.isfinite(Y).astype('f8'); y=np.where(W>0,Y,0.); N=Y.shape[1]; x=np.arange(N,dtype='f8')
    z=np.zeros((Y.shape[0],1)); cs=lambda a:np.concatenate([z,np.cumsum(a,1)],1)
    C0,C1,C2,Y0,Y1=cs(W),cs(W*x),cs(W*x*x),cs(y),cs(y*x)
    a=np.arange(m+g,N-n-g-m+1)          # start of the box
    c=a+(n-1)/2.
    def win(p,q): return C0[:,q]-C0[:,p],C1[:,q]-C1[:,p],C2[:,q]-C2[:,p],Y0[:,q]-Y0[:,p],Y1[:,q]-Y1[:,p]
    L=win(a-g-m,a-g); R=win(a+n+g,a+n+g+m)
    p,q=(a,a+n) if half is None else ((a,a+n//2) if half==0 else (a+n-n//2,a+n))
    I=win(p,q)
    S0,S1,S2,T0,T1=[L[k]+R[k] for k in range(5)]
    S1c=S1-c*S0; S2c=S2-2*c*S1+c*c*S0; T1c=T1-c*T0
    with np.errstate(all='ignore'):
        det=S0*S2c-S1c**2; A=(S2c*T0-S1c*T1c)/det; Bb=(S0*T1c-S1c*T0)/det
        xi=I[1]/I[0]-c; D=A+Bb*xi-I[3]/I[0]
        if side is not None: # one shoulder only, level without slope
            s=L if side==0 else R; D=s[3]/s[0]-I[3]/I[0]
    ok=(I[0]>=.7*(q-p))&(L[0]>=.6*m)&(R[0]>=.6*m)
    D=np.where(ok,D,np.nan)
    return D,a,I[0],L[0],R[0]
def clean(F,T,K=6,it=3,win=97):
    """F: normalised curves (stars x cells). Fast part = curve minus a running median of ~2 d; components shared by the CCD from its quiet stars; subtraction with outlier rejection"""
    H=np.array([f-rmed(f,win) for f in F]); s=mad(H,1); good=np.isfinite(s)&(s>0)
    ok=np.isfinite(H[good]).mean(0)>.8; X=np.where(np.isfinite(H),H,0)[:,ok]
    q=np.where(good&(s<np.nanpercentile(s[good],70)))[0]
    A=X[q]/s[q,None]; A=np.clip(A,-6,6)
    K=min(K,max(0,len(q)//12))
    if K==0: return F.copy(),H,np.zeros((0,F.shape[1]))
    U,Sv,V=np.linalg.svd(A-np.median(A,0)*0,full_matrices=False); V=V[:K]
    M=np.zeros_like(X)
    w=np.ones_like(X)
    for _ in range(it):
        # weighted least squares for each star
        G=np.einsum('kt,lt,st->skl',V,V,w); b=np.einsum('kt,st->sk',V,X*w); G+=1e-9*np.eye(K)
        co=np.linalg.solve(G,b[...,None])[...,0]; M=co@V; r=X-M; sr=mad(r,1)[:,None]; w=(np.abs(r)<4*sr).astype('f8')
    out=F.copy(); out[:,ok]-=M; Vf=np.full((K,F.shape[1]),np.nan); Vf[:,ok]=V
    return out,H,Vf
def ses(Y):
    r=[]
    for n in DUR:
        D,a,ni,nl,nr=depth(Y,n); s=mad(D,1); r.append((n,D,a,s))
    return r
