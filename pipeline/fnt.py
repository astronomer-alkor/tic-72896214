# blind search for repeating transits of faint stars: cleaning the curves of one CCD and a fast BLS (numba)
import numpy as np,numba as nb
from scipy.linalg import eigh
mad=lambda x,ax=None:1.4826*np.nanmedian(np.abs(x-np.nanmedian(x,axis=ax,keepdims=ax is not None)),axis=ax)
@nb.njit(cache=True)
def rmed1(x,w):
    # running median of odd width w over finite points (window in grid cells, gaps do not count)
    n=len(x); h=w//2; o=np.empty(n); buf=np.empty(w+2); m=0
    for j in range(0,min(h,n)):
        if x[j]==x[j]:
            k=m
            while k>0 and buf[k-1]>x[j]: buf[k]=buf[k-1]; k-=1
            buf[k]=x[j]; m+=1
    for i in range(n):
        j=i+h
        if j<n and x[j]==x[j]:
            k=m
            while k>0 and buf[k-1]>x[j]: buf[k]=buf[k-1]; k-=1
            buf[k]=x[j]; m+=1
        j=i-h-1
        if j>=0 and x[j]==x[j]:
            k=np.searchsorted(buf[:m],x[j])
            while k<m-1: buf[k]=buf[k+1]; k+=1
            m-=1
        o[i]=np.nan if m<h//2 else (buf[m//2] if m%2 else .5*(buf[m//2-1]+buf[m//2]))
    return o
@nb.njit(cache=True)
def rmed(X,w):
    O=np.empty_like(X)
    for i in range(X.shape[0]): O[i]=rmed1(X[i],w)
    return O
def clean(F,nq=0,K=10,it=2,win=97,w2=49):
    """F: normalised curves (mean 1); the first nq rows are real stars (the shared components are built from them), injected copies may follow. Returns the flattened residual"""
    H=F-rmed(F,win); s=mad(H,1); nq=nq or len(F); g=np.isfinite(s)&(s>0); fin=np.isfinite(H); ok=fin[:nq][g[:nq]].mean(0)>.8; X=np.where(fin,H,0)[:,ok].astype('f4')
    q=np.where(g[:nq]&(s[:nq]<np.nanpercentile(s[:nq][g[:nq]],70)))[0]; K=min(K,max(0,len(q)//30))
    if K>0:
        A=np.clip(X[q]/s[q,None],-5,5).astype('f4'); C=(A.T@A).astype('f8'); n=C.shape[0]; ev,V=eigh(C,subset_by_index=[n-K,n-1]); V=V.T[::-1].astype('f4'); iu=[(a,b) for a in range(K) for b in range(a,K)]
        VV=np.array([V[a]*V[b] for a,b in iu],'f4'); w=(np.abs(X)<4*s[:,None]).astype('f4'); M=np.zeros_like(X)
        for _ in range(it):
            g2=w@VV.T; G=np.zeros((len(X),K,K)); 
            for k,(a,b) in enumerate(iu): G[:,a,b]=G[:,b,a]=g2[:,k]
            G+=1e-3*np.eye(K)*np.maximum(1e-6,np.einsum('sii->s',G)/K)[:,None,None]; co=np.linalg.solve(G,((X*w)@V.T).astype('f8')[...,None])[...,0].astype('f4'); M=co@V; r=X-M; sr=mad(r,1)[:,None]; w=(np.abs(r)<4*np.where(sr>0,sr,1)).astype('f4')
        H[:,ok]-=M
    Y=H-rmed(H,w2); return Y
def local(Y,xy,nq,nx=4):
    """local (in nx x nx squares of the CCD) common median and relative noise at every moment"""
    s=mad(Y,1); lo,hi=xy[:nq].min(0),xy[:nq].max(0)+1e-9; k=np.clip(((xy-lo)/(hi-lo)*nx).astype(int),0,nx-1); reg=k[:,0]*nx+k[:,1]; W=np.ones((nx*nx,Y.shape[1]),'f4'); Y=Y.copy()
    for r in range(nx*nx):
        i=np.where(reg==r)[0]; q=i[i<nq]; q=q[np.isfinite(s[q])&(s[q]>0)]
        if len(q)<25:
            q=np.arange(nq); q=q[np.isfinite(s[q])&(s[q]>0)]
        z=Y[q]/s[q,None]; m=np.nanmedian(z,0); m=np.where(np.isfinite(m),m,0); Y[i]-=m[None]*s[i,None]; u=mad(z-m,0); u=np.where(np.isfinite(u)&(u>0),u,9.); W[r]=np.clip(1/np.maximum(u/np.median(u[u<9]) if (u<9).any() else u,.9)**2,0,1.2)
    return Y,W,reg,s
def tails(Y,W,reg,nq,n=5,thr=3.5,fr=.02):
    """moments when many stars of a square have outlying 2.5-h means at once (scattered light, start of an orbit): weight 0"""
    f=np.isfinite(Y[:nq]); y=np.where(f,Y[:nq],0).astype('f8'); c=np.cumsum(np.c_[np.zeros(len(y)),y],1); k=np.cumsum(np.c_[np.zeros(len(y)),f],1); N=y.shape[1]; h=n//2; a=np.clip(np.arange(N)-h,0,N); b=np.clip(np.arange(N)+h+1,0,N); m=k[:,b]-k[:,a]
    with np.errstate(all='ignore'): z=np.where(m>=n*.6,(c[:,b]-c[:,a])/m,np.nan); z/=mad(z,1)[:,None]
    W=W.copy(); cut=np.zeros(W.shape[0])
    for r in range(W.shape[0]):
        i=np.where(reg[:nq]==r)[0]
        if len(i)<25: i=np.arange(nq)
        v=z[i]; ok=np.isfinite(v); q=(np.abs(np.where(ok,v,0))>thr).sum(0)/np.maximum(ok.sum(0),1); bad=q>max(fr,3./len(i)); W[r,bad]=0; cut[r]=bad.mean()
    return W,cut
def pgrid(T,pmin=.7,pmax=13.5,D=.11):
    n=int(np.ceil(2*T/D*np.log(pmax/pmin))); return pmin*np.exp(np.arange(n)*np.log(pmax/pmin)/(n-1))
DS=np.array([3,4,5,6,8,10,12],'i8')   # box lengths in units of 0.5 h: 1.5-6 h
@nb.njit(cache=True,fastmath=True)
def fold(t,wy,w,P,m,s,r):
    f=1/P
    for b in range(m): s[b]=0.; r[b]=0.
    for i in range(len(t)):
        x=t[i]*f; b=int((x-int(x))*m); s[b]+=wy[i]; r[b]+=w[i]
@nb.njit(cache=True,fastmath=True)
def scan(cs,cr,m,d,rmin,iW):
    # largest S^2/(R(1-R/W)) over all box starts; dips only (S<0)
    best=np.float32(0)
    for b in range(m):
        S=cs[b+d]-cs[b]; R=cr[b+d]-cr[b]; S=min(S,np.float32(0)); R=max(R,rmin); q=S*S/(R*(1-R*iW)); best=max(best,q)
    return best
@nb.njit(cache=True,fastmath=True)
def bls(t,y,w,per,DS,sn):
    """t in days from the start (no gaps), y the residual (dip < 0), w = 1/sigma^2. sn: the largest box S/N for each period"""
    dm=DS.max(); mx=int(per.max()*48)+dm+3; s=np.empty(mx,np.float32); r=np.empty(mx,np.float32); cs=np.empty(mx+1,np.float32); cr=np.empty(mx+1,np.float32); W=w.sum(); g=np.where(w>0)[0]; tt=t[g].astype(np.float64); ww=(w[g]/W).astype(np.float32); wy=(w[g]*y[g]/W).astype(np.float32)
    for ip in range(len(per)):
        m=int(per[ip]*48); fold(tt,wy,ww,per[ip],m,s,r); a=np.float32(0); c=np.float32(0); cs[0]=0; cr[0]=0
        for b in range(m+dm):
            q=b if b<m else b-m; a+=s[q]; c+=r[q]; cs[b+1]=a; cr[b+1]=c
        best=np.float32(0)
        for d in DS:
            if d>.25*m: break
            best=max(best,scan(cs,cr,m,d,np.float32(.4*d/m),np.float32(1)))
        sn[ip]=np.sqrt(best*W)
@nb.njit(cache=True)
def best(t,y,w,P,DS):
    # for one period: S/N, middle of the dip (days from the start), length (cells)
    m=int(P*48); dm=DS.max(); s=np.zeros(m+dm); r=np.zeros(m+dm); W=w.sum(); B=0.; b0=0; d0=3
    for i in range(len(t)):
        if w[i]>0: x=t[i]/P; b=int((x-int(x))*m); s[b]+=w[i]*y[i]; r[b]+=w[i]
    for b in range(dm): s[m+b]=s[b]; r[m+b]=r[b]
    for d in DS:
        if d>.25*m: break
        for b in range(m):
            S=s[b:b+d].sum(); R=max(r[b:b+d].sum(),.4*d*W/m)
            if S<0:
                q=S*S/(R*(1-R/W))
                if q>B: B=q; b0=b; d0=d
    return np.sqrt(B),(b0+d0/2.)/m*P,d0
@nb.njit(cache=True)
def boxnoise(y,w,inn,d):
    # scatter of the means in a running box of d cells outside the transits
    n=len(y); o=np.empty(n); m=0
    for a in range(0,n-d+1):
        S=0.;R=0.;bad=False
        for i in range(a,a+d):
            if inn[i]: bad=True; break
            if w[i]>0: S+=w[i]*y[i]; R+=w[i]
        if not bad and R>.6*d*.8: o[m]=S/R; m+=1
    if m<20: return np.nan
    v=np.sort(np.abs(o[:m]-np.median(o[:m]))); return 1.4826*v[m//2]
@nb.njit(cache=True)
def vet(t,y,w,P,t0,dur,step=1/48.):
    """features: number of transits, depth, S/N with white and with red noise, odd/even, dip at phase 0.5 and the worst one outside the transit, agreement of the transits with each other"""
    n=len(t); inn=np.zeros(n,np.bool_); ph=np.empty(n); k=np.empty(n,np.int64)
    for i in range(n):
        x=(t[i]-t0)/P; k[i]=int(np.floor(x+.5)); ph[i]=(x-k[i])*P; inn[i]=abs(ph[i])<=dur*.5+step*.5
    kmin=k.min(); K=k.max()-kmin+1; S=np.zeros(K); R=np.zeros(K); N=np.zeros(K)
    for i in range(n):
        if abs(ph[i])<=dur*.5 and w[i]>0: q=k[i]-kmin; S[q]+=w[i]*y[i]; R[q]+=w[i]; N[q]+=1
    d=max(2,int(round(dur/step))); sb=boxnoise(y,w,inn,d); nt=0; Ss=0.; Rs=0.; o=np.zeros((2,2))
    for q in range(K):
        if N[q]>=.6*dur/step: nt+=1; Ss+=S[q]; Rs+=R[q]; o[(q+kmin)%2,0]+=S[q]; o[(q+kmin)%2,1]+=R[q]
    if nt==0: return np.zeros(12)
    D=-Ss/Rs; chi=0.; mx=0.
    for q in range(K):
        if N[q]>=.6*dur/step: z=(-S[q]/R[q]-D)/sb; chi+=z*z; mx=max(mx,-S[q])
    odd=-o[1,0]/o[1,1] if o[1,1]>0 else np.nan; ev=-o[0,0]/o[0,1] if o[0,1]>0 else np.nan
    # best box of the same length outside the main minimum
    m=max(8,int(P*48)); s=np.zeros(m+d); r=np.zeros(m+d)
    for i in range(n):
        if w[i]>0: b=int((ph[i]/P+.5)*m); b=min(max(b,0),m-1); s[b]+=w[i]*y[i]; r[b]+=w[i]
    for b in range(d): s[m+b]=s[b]; r[m+b]=r[b]
    A=0.;B=0.; best=0.; bf=0.; sec=0.
    for b in range(d): A+=s[b]; B+=r[b]
    for b in range(m):
        c=((b+d/2.)/m-.5); c=c-np.floor(c+.5)
        if abs(c)*P>dur*1.0+step and B>0:
            q=-A/B; z=q*np.sqrt(B)
            if z>best: best=z; bf=c
            if abs(abs(c)-.5)<.5/m+1e-9: sec=q
        A+=s[b+d]-s[b]; B+=r[b+d]-r[b]
    snr=D*np.sqrt(nt)/sb; snw=D*np.sqrt(Rs)
    return np.array([nt,D,snw,snr,sb,odd,ev,sec,best,bf,chi/max(1,nt-1),mx/max(1e-9,-Ss)])
def peaks(per,sn,k=5,sep=.012):
    # the k best separated peaks; sde is the height above the running median of the periodogram in units of its scatter
    n=len(per); w=min(201,(n//2)*2-1); md=rmed1(sn,w); z=sn-md; s=1.4826*np.median(np.abs(z-np.median(z))); sde=z/s if s>0 else z; v=sn.copy(); R=[]
    for _ in range(k):
        j=int(np.argmax(v))
        if v[j]<=0: break
        R.append((j,sde[j])); v[np.abs(np.log(per/per[j]))<sep]=0
    return R
