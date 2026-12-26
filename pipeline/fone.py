# one signal: all TGLC curves of the star (S14-26 from the search, S40-55 downloaded), precise P and T0, depth by sector, folding, fit, a sheet for the eye
import sys,os,json,numpy as np,pandas as pd,urllib3,warnings; warnings.simplefilter('ignore'); S=sys.argv[1]; sys.path.insert(0,S+'/py'); import ccdg; from fnt import *; from tm import shape,aR; from concurrent.futures import ThreadPoolExecutor
from vpix import where
pool=urllib3.PoolManager(maxsize=16,headers={'User-Agent':'python-urllib3'}); st=None
def stars():
    global st
    if st is None: st=pd.read_pickle(S+'/f/stars.pkl')
    return st
def flat(t,f,b,w=49):
    y=f-rmed1(f,w); s=mad(y); z=y/s; wt=np.where(np.isfinite(y),1/s**2,0.); 
    n=len(z); g=np.zeros(n,bool); g[1:-1]=(z[1:-1]<-4.5)&(z[:-2]>-1.8)&(z[2:]>-1.8); wt[g]=0; bz=(b-rmed1(b,97)); sb=mad(bz); wt[np.abs(bz)>12*sb]=0; wt[:3]=0; wt[-3:]=0
    return np.minimum(np.where(np.isfinite(y),y,0),4*s),wt
def refine(t,y,w,P0,frac,D=.1,nmax=6000):
    T=t[-1]-t[0]; n=int(min(nmax,max(21,2*T/D*2*frac))); pp=P0*(1+np.linspace(-frac,frac,n|1)); sn=np.empty(len(pp)); tr=t-t[0]; bls(tr,y,w,pp,DS,sn); j=int(np.argmax(sn)); p2=pp[j]*(1+np.linspace(-1.5,1.5,31)*(pp[1]/pp[0]-1)); s2=np.empty(len(p2)); bls(tr,y,w,p2,DS,s2); P=p2[int(np.argmax(s2))]; q,tc,d=best(tr,y,w,P,DS); return P,tc+t[0],d/2.,q,pp,sn
def fold(t,P,T0): x=(t-T0)/P; return (x-np.floor(x+.5))*P
def fit(ph,y,w,P,R,sigR=.06):
    """fit of k, b, rho, shift and level to the folded curve; M ~ R^1.05"""
    from scipy.optimize import least_squares
    m=(np.abs(ph)<.35)&(w>0); x,yy,e=ph[m],y[m],1/np.sqrt(w[m]); b_=np.round(x/.008).astype(int); u=np.unique(b_); X=np.array([np.average(x[b_==v],weights=1/e[b_==v]**2) for v in u]); Y=np.array([np.average(yy[b_==v],weights=1/e[b_==v]**2) for v in u]); E=np.array([np.sqrt(1/(1/e[b_==v]**2).sum()) for v in u]); rho0=R**1.05/R**3; best_=None
    def mod(p): k,b,lr,dt,c=p; return c-k*k*shape(X-dt,min(b,1+k-.01),k,aR(P,rho0*np.exp(lr)),P,1/48.)
    for b0 in (.1,.5,.8,.95):
        f=lambda p:np.r_[(Y-mod(p))/E,p[2]/(3*sigR)]
        try: r=least_squares(f,[np.sqrt(max(1e-4,-np.min(Y)*.8)),b0,0.,0.,0.],bounds=([.005,0,-1.5,-.08,-.01],[.5,1.4,1.5,.08,.01]),x_scale=[.02,.2,.2,.01,.001])
        except Exception: continue
        if best_ is None or r.cost<best_.cost: best_=r
    # chi^2 curve over b
    cb=[]
    for b0 in np.arange(0,1.2,.1):
        f=lambda q:np.r_[(Y-mod([q[0],b0,q[1],q[2],q[3]]))/E,q[1]/(3*sigR)]
        try: r=least_squares(f,[best_.x[0],best_.x[2],best_.x[3],best_.x[4]],bounds=([.005,-1.5,-.08,-.01],[.5,1.5,.08,.01]),x_scale=[.02,.2,.01,.001]); cb.append((round(b0,1),2*r.cost,r.x[0]))
        except Exception: pass
    return best_.x,2*best_.cost,len(u),cb,(X,Y,E,mod(best_.x))
SRC=None
def run(star,P0,plot=True,secs=None,frac=.006):
    global SRC
    if SRC is None:
        from fsec import Src; SRC=Src(S)
    s=SRC.st.iloc[star]; L=SRC.get(star,**({} if secs is None else dict(secs=secs))); os.makedirs(S+'/f/sh',exist_ok=True)
    if not L: return dict(star=star,err='no curves')
    Q=[(q['sec'],q['cam'],q['ccd'],q['t'],q['yy'],q['ww'],q['f'],None) for q in L]; tic=max(q['tic'] for q in L)
    def cat(k): return [np.concatenate([q[j] for q in Q if k(q[0])]) if any(k(q[0]) for q in Q) else np.zeros(0) for j in (3,4,5)]
    o=dict(star=star,tic=tic,source_id=int(s.source_id),n1=sum(q[0]<30 for q in Q),n2=sum(q[0]>30 for q in Q)); t1,y1,w1=cat(lambda x:x<30); P1,T1,D1,sn1,_,_=refine(t1,y1,w1,P0,frac); o.update(P1=P1,sn1=sn1)
    t2,y2,w2=cat(lambda x:x>30)
    if len(t2)>200: P2,T2,D2,sn2,pp,ss=refine(t2,y2,w2,P1,.004); o.update(P2=P2,sn2=sn2,med2=float(np.median(ss)))
    t,y,w=cat(lambda x:True); P,T0,D,sn,pp,ss=refine(t,y,w,P1,.004); v=vet(t-t[0],y,w,P,T0-t[0],D/24); o.update(P=P,T0=T0,dur=D,sn=sn,nt=v[0],depth=v[1],snr=v[3],sb=v[4],odd=v[5],even=v[6],sec=v[7],snoth=v[8],photh=v[9],chi=v[10],fmax=v[11]); o['oe']=abs(v[5]-v[6])/(v[4]*np.sqrt(4/max(v[0],2)))
    # depth by sector and by transit
    ds=[]
    for (se,c,d,tt,yy,ww,f,b) in Q:
        a=vet(tt-tt[0],yy,ww,P,T0-tt[0],D/24); ds.append((se,float(a[1]),float(a[4]/np.sqrt(max(a[0],1))) if a[0]>0 else np.nan,int(a[0])))
    o['ds']=json.dumps([(a,round(b*1e6) if b==b else None,round(c*1e6) if c==c else None,n) for a,b,c,n in ds]); g=[x for x in ds if x[3]>0 and x[2]==x[2]]; o['nsec_ok']=sum(x[1]/x[2]>3 for x in g); o['nsec']=len(g)
    if len(g)>1: a=np.array([x[1] for x in g]); e=np.hypot([x[2] for x in g],.08*np.median(a)); m=np.sum(a/e**2)/np.sum(1/e**2); o['chisec']=float(((a-m)**2/e**2).sum()/(len(g)-1))
    # sinusoids at P/2, P, 2P outside the dip in the unprocessed curve (only a 5-d trend removed per sector)
    A=[]
    for q in Q:
        r=q[6]-rmed1(q[6],241); ph=fold(q[3],P,T0); m=np.isfinite(r)&(np.abs(ph)>D/24*.7)&(q[5]>0)
        if m.sum()<200: continue
        X=np.c_[np.ones(m.sum()),*[fn(2*np.pi*q[3][m]/p) for p in (P/2,P,2*P) for fn in (np.sin,np.cos)]]; c=np.linalg.lstsq(X,r[m],rcond=None)[0]; A.append([np.hypot(c[1],c[2]),np.hypot(c[3],c[4]),np.hypot(c[5],c[6])])
    if A: a=np.median(A,0); o.update(aP2=a[0],aP=a[1],a2P=a[2])
    ph=fold(t,P,T0)
    try: x,ch,nb_,cb,(X,Y,E,M)=fit(ph,y,w,P,s.R); o.update(k=x[0],b=x[1],lrho=x[2],Rp=x[0]*s.R/.009168,chi2=ch,nbin=nb_,cb=json.dumps([(a,round(b,1),round(c,3)) for a,b,c in cb]))
    except Exception as e: o['err']=repr(e)[:80]; X=None
    if plot:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(2,4,figsize=(19,7)); ax=ax.ravel(); bn=lambda p,z,W,h:(lambda k:(np.array([p[k==u].mean() for u in np.unique(k)]),np.array([np.average(z[k==u],weights=W[k==u]) for u in np.unique(k)]),np.array([1/np.sqrt(W[k==u].sum()) for u in np.unique(k)])))(np.floor(p/h).astype(int)); m=w>0; dp=max(o['depth'],1e-3)
        a,b,c=bn(ph[m],y[m],w[m],max(P/120,.02)); ax[0].plot(ph[m]/P,y[m]*1e2,'.',ms=1,c='.8'); ax[0].errorbar(a/P,b*1e2,c*1e2,fmt='k.',ms=4,lw=.6); ax[0].set_ylim(-1.8*dp*1e2,1.2*dp*1e2); ax[0].set_title(f"star {star} DR3 {int(s.source_id)} T {s['T']:.2f} R {s.R:.2f} P {P:.5f}",fontsize=8)
        z=np.abs(ph)<.3; a,b,c=bn(ph[m&z]*24,y[m&z],w[m&z],.35); ax[1].plot(ph[m&z]*24,y[m&z]*1e2,'.',ms=1.5,c='.75'); ax[1].errorbar(a,b*1e2,c*1e2,fmt='k.',ms=5,lw=.8); ax[1].set_ylim(-1.8*dp*1e2,1.*dp*1e2)
        if X is not None: ax[1].plot(X*24,M*1e2,'r-',lw=1); ax[1].set_title(f"depth {dp*1e2:.2f}% S/N {sn:.0f}/{o['snr']:.0f} Rp {o['Rp']:.1f} b {o['b']:.2f} ln rho {o['lrho']:.2f} χ² {o['chi2']:.0f}/{o['nbin']}",fontsize=8)
        n=np.round((t-T0)/P).astype(int)
        for q_,cc,l in ((0,'tab:blue','even'),(1,'tab:red','odd')):
            z2=m&z&(n%2==q_)
            if z2.sum()>10: a,b,c=bn(ph[z2]*24,y[z2],w[z2],.5); ax[2].errorbar(a,b*1e2,c*1e2,fmt='.-',c=cc,ms=5,lw=.7,label=l)
        ax[2].legend(fontsize=7); ax[2].set_title(f"even/odd {o['even']*1e2:.2f}/{o['odd']*1e2:.2f} ({o['oe']:.1f}σ)",fontsize=8); p5=fold(t,P,T0+P/2); z=np.abs(p5)<.3; a,b,c=bn(p5[m&z]*24,y[m&z],w[m&z],.5); ax[3].errorbar(a,b*1e2,c*1e2,fmt='k.',ms=5,lw=.8); ax[3].set_ylim(-1.2*dp*1e2,1.*dp*1e2); ax[3].set_title(f"phase 0.5: {o['sec']*1e2:.3f}%; worst outside {o['snoth']:.1f}σ at {o['photh']:.2f}",fontsize=8)
        ax[4].errorbar([x[0] for x in ds],[x[1]*1e2 for x in ds],[3*x[2]*1e2 for x in ds],fmt='ko',ms=4,lw=.8); ax[4].axhline(dp*1e2,c='r',lw=.6); ax[4].axhline(0,c='.6',lw=.6); ax[4].set_title(f"depth by sector (±3σ): {o['nsec_ok']}/{o['nsec']}",fontsize=8); ax[5].plot((pp/P-1)*1e3,ss,lw=.5); ax[5].set_title(f"periodogram ±0.4%: S14-26 {o['sn1']:.1f}, S40+ {o.get('sn2',0):.1f}",fontsize=8)
        q=max(Q,key=lambda q:np.isfinite(q[6]).mean()/mad(np.diff(q[6]))); ax[6].plot(q[3],q[6],'k.',ms=1.5); k=np.arange(np.ceil((q[3][0]-T0)/P),(q[3][-1]-T0)/P+1); [ax[6].axvline(T0+j*P,c='r',lw=.4,alpha=.6) for j in k]; ax[6].set_title(f'S{q[0]} unprocessed',fontsize=8); lo,hi=np.nanpercentile(q[6],[.3,99.7]); ax[6].set_ylim(lo-.01,hi+.01)
        r=np.concatenate([q[6]-rmed1(q[6],241) for q in Q]); z=np.isfinite(r)&m; a,b,c=bn(ph[z],r[z],w[z],P/40); ax[7].plot(a/P,b*1e2,'k.-',ms=4,lw=.5); ax[7].set_title(f"5-d trend: sinusoids P/2 {o.get('aP2',0)*1e2:.2f}% P {o.get('aP',0)*1e2:.2f}% 2P {o.get('a2P',0)*1e2:.2f}%",fontsize=8)
        for x in ax: x.tick_params(labelsize=7)
        plt.tight_layout(pad=.5); plt.savefig(f'{S}/f/sh/{star}.png',dpi=62); plt.close()
    return o
if __name__=='__main__':
    os.makedirs(S+'/f/lc',exist_ok=True)
    for a in sys.argv[2:]:
        i,p=a.split(':'); o=run(int(i),float(p)); print({k:(round(float(v),5) if isinstance(v,(float,np.floating)) else v) for k,v in o.items()})
