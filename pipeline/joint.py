# joint fit: TESS (own photometry, all sectors) + ZTF + Gaia epoch photometry. python joint.py S star P T0 dur_h Rs sRs rho srho Teff [steps]
# rho in solar units; the geometry is shared (P, T0, b, rho), each band has its own k; the baseline of each transit is a line removed analytically; errors are multiplied by the red noise
import sys,os,json,numpy as np,pandas as pd,numba as nb,warnings; warnings.simplefilter('ignore'); S=sys.argv[1]; sys.path.insert(0,S+'/py'); from qt import _dip,GX,GW,T14; from scipy.optimize import least_squares,minimize
mad=lambda a:1.4826*np.nanmedian(np.abs(a-np.nanmedian(a)))
LD={'T':(.43,.18),'g':(.80,.03),'r':(.58,.14),'i':(.46,.17),'G':(.55,.15),'BP':(.68,.10),'RP':(.44,.18)}   # Teff≈4500–4700 K, log g≈4.6 (Claret)
@nb.njit(cache=True,fastmath=True)
def resid(h,ex,y,w,tr,Q,k,b,P,rho,u1,u2,ns,GX,GW,nt):
    aR=4.2083*P**(2/3)*rho**(1/3); n=len(h); r=np.empty(n); ci=b/aR
    for i in range(n):
        s=0.; m=ns if ex[i]>.003 else 1
        for j in range(m):
            p=2*np.pi*(h[i]+((j+.5)/m-.5)*ex[i])/P; z=aR*np.sqrt(np.sin(p)**2+(ci*np.cos(p))**2)
            if z<1+k: s+=_dip(z,k,u1,u2,GX,GW)
        r[i]=(y[i]+s/m)*w[i]
    c=np.zeros((nt,2))
    for i in range(n): c[tr[i],0]+=Q[i,0]*r[i]; c[tr[i],1]+=Q[i,1]*r[i]
    for i in range(n): r[i]-=Q[i,0]*c[tr[i],0]+Q[i,1]*c[tr[i],1]
    return r
def basis(h,w,tr,nt):
    Q=np.zeros((len(h),2))
    for j in range(nt):
        i=np.where(tr==j)[0]; q,_=np.linalg.qr(np.c_[np.ones(len(i)),h[i]]*w[i][:,None]); Q[i]=q
    return Q
def flat(D,P,T0,dur,win=.9,col='f'):
    """curve without slow changes: running median over the points outside the transits; outliers and bad background removed"""
    O=[]
    for s,d in D.groupby('sec'):
        t,f,bg,ex=d.t.values,d[col].values,d.bg.values,d.ex.values; o=np.argsort(t); t,f,bg,ex=t[o],f[o],bg[o],ex[o]; k=bg<np.median(bg)+8*mad(bg)+40; t,f,ex=t[k],f[k],ex[k]
        x=(t-T0)/P; h=(x-np.floor(x+.5))*P*24; out=np.abs(h)>dur/2*1.25; g=np.arange(t[0],t[-1]+.1,.1); to,fo=t[out],f[out]; lo=np.searchsorted(to,g-win/2); hi=np.searchsorted(to,g+win/2); m=np.array([np.median(fo[a:b]) if b-a>6 else np.nan for a,b in zip(lo,hi)]); q=np.isfinite(m)
        if q.sum()<5: continue
        b=np.interp(t,g[q],m[q]); near=np.abs(np.interp(t,to,np.arange(len(to)))-0)*0; r=f/b-1; gd=np.array([np.min(np.abs(g[q]-v)) for v in t])<.15; s0=mad(r[out&gd]); k=gd&(np.where(out,np.abs(r)<5*s0,(r<5*s0)&(r>-.08-6*s0))); O.append(pd.DataFrame(dict(t=t[k],r=r[k],h=h[k],n=np.floor(x[k]+.5).astype(int),sec=s,ex=ex[k],s0=s0)))
    return pd.concat(O)
def rebin(F,mins=10.):
    A=F[F.ex>.006]; B=F[F.ex<=.006].copy()
    if not len(B): return F
    b=np.floor(B.t/(mins/1440)).astype(int); g=B.groupby([b,'sec','n']); R=g.agg(t=('t','mean'),r=('r','mean'),h=('h','mean'),ex=('ex','size'),s0=('s0','first')).reset_index(level=['sec','n']); R=R[R.ex>=2]; R['s0']=R.s0/np.sqrt(R.ex); R['ex']=R.ex*200/86400; return pd.concat([A,R[A.columns] if len(A) else R])
def windows(F,dur,arm=4.):
    W=F[np.abs(F.h)<dur/2+arm].copy(); g=W.groupby('n'); ok=[]
    for n,d in g:
        c=d.ex.median()*24; a=np.abs(d.h)
        inn=(a<dur/2).sum()*c; l=((d.h<-dur/2)).sum()*c; r=((d.h>dur/2)).sum()*c
        if inn>.6*dur and l>.35*arm and r>.35*arm: ok.append(n)
    W=W[W.n.isin(ok)]; W['tr']=pd.factorize(W.n)[0]; return W
def beta(F,P,T0,dur,arm=4.,nph=60):
    """how many times the noise of the depth on the transit duration exceeds white noise: the same box depth estimate at false phases, by sector"""
    R={}
    for s,d in F.groupby('sec'):
        t,r=d.t.values,d.r.values; D=[]; E=[]
        for ph in np.linspace(dur/24*1.6,P-dur/24*1.6,nph):
            for j in range(int((t[0]-T0-ph)/P)-1,int((t[-1]-T0-ph)/P)+2):
                h=(t-T0-ph-j*P)*24; i=np.abs(h)<dur/2; o=(np.abs(h)>dur/2)&(np.abs(h)<dur/2+arm); x=(t-T0)/P; it=np.abs((x-np.floor(x+.5))*P*24)<dur/2*1.25; i&=~it; o&=~it; c=d.ex.median()*24
                if i.sum()*c<.7*dur or (o&(h<0)).sum()*c<1.4 or (o&(h>0)).sum()*c<1.4: continue
                A=np.c_[np.ones(o.sum()),h[o]]; co=np.linalg.lstsq(A,r[o],rcond=None)[0]; D.append(r[i].mean()-co[0]-co[1]*h[i].mean()); V=np.linalg.inv(A.T@A); g=np.array([1,h[i].mean()]); E.append(np.sqrt(1/i.sum()+g@V@g))
        if len(D)>8: E=np.array(E); s0=mad(d.r.values[np.abs(d.h)>dur/2*1.3]); R[s]=max(1.,mad(np.array(D)/E)/s0)
        else: R[s]=1.3
    return R
def ztf(star,P,T0,dur):
    f=f'{S}/f/ztf/{star}.csv.gz'
    if not os.path.exists(f): return {}
    import fztf; d=pd.read_csv(f); st=pd.read_pickle(S+'/f/stars.pkl').iloc[star]; g=fztf.objs(d); g['sep']=np.hypot((g.ra-st.ra)*np.cos(np.radians(st.dec)),g.dec-st.dec)*3600; o=g.sort_values(['sep']).o.iloc[0] if g.sep.min()<1.5 else None
    if o is None: return {}
    L=fztf.prep(d,g,o); R={}
    # HJD(UTC)+69 s is already converted in prep; the difference HJD-BJD of up to 4 s does not matter
    for i,b in enumerate('gri'):
        q=L[:,3]==i
        if q.sum()<60: continue
        t,m,e=L[q,0],L[q,1],L[q,2]; x=(t-T0)/P; h=(x-np.floor(x+.5))*P; y=10**(-.4*m)-1; out=np.abs(h)*24>dur/2*1.3; w=1/e[out]**2; y=(1+y)/(1+np.average(y[out],weights=w))-1; s=max(1.,mad(y[out]/(e[out]*.921))); k=np.abs(y)<.25; R[b]=(t[k],y[k],(e*.921*s)[k])
    return R
def gaiaep(sid):
    f=f'{S}/f/g4/{sid}_EPOCH_PHOTOMETRY.csv'
    if not os.path.exists(f) or os.path.getsize(f)<500: return {}
    d=pd.read_csv(f); R={}
    for b,l in (('g','G'),('bp','BP'),('rp','RP')):
        t=d[b+'_obs_time'].values-1802.5; f_=d[b+'_flux'].values; e=d[b+'_flux_error'].values; k=np.isfinite(t)&np.isfinite(f_)&(e>0); t,f_,e=t[k],f_[k],e[k]
        if len(t)<8: continue
        m=np.median(f_); y=f_/m-1; e=e/m; s=mad(y); R[l]=(t,y,np.hypot(e,np.sqrt(max(s**2-np.median(e)**2,0))))
    return R
def main(star,P,T0,dur,Rs,sRs,rho,srho,Te,steps=2500,tag=''):
    D,I=pd.read_pickle(f"{S}/f/{os.environ.get('LCD','lcx')}/{star}.pkl"); drop=[int(v) for v in os.environ.get('DROP','').split(',') if v]; D=D[~D.sec.isin(drop)]; st=pd.read_pickle(S+'/f/stars.pkl').iloc[star]; sid=int(st.source_id); out=dict(star=star,sid=sid)
    lds=dict(LD); 
    for it in range(2):
        F=rebin(flat(D,P,T0,dur)); W=windows(F,dur); be=beta(F,P,T0,dur); nt=int(W.tr.max())+1; Tj=(T0+W.n.values*P); tt=W.t.values; ex=W.ex.values; y=W.r.values; w=1/(W.s0.values*np.array([be[s] for s in W.sec])); tr=W.tr.values.astype(np.int64); Q=basis((tt-Tj)*24,w,tr,nt); nn=W.n.values
        Z=ztf(star,P,T0,dur); G=gaiaep(sid); 
        def rT(p,kk=None): return resid(tt-(p[1]+nn*p[0]),ex,y,w,tr,Q,p[2] if kk is None else kk,p[3],p[0],np.exp(p[4]),p[5],p[6],7,GX,GW,nt)
        ph=lambda t,P_,T_:(lambda x:(x-np.floor(x+.5))*P_)((t-T_)/P_)
        def rB(p,b,k,A):
            t,yy,e=A; h=ph(t,p[0],p[1]); q=np.abs(h)<dur/24*1.5; u=lds[b]; aR=4.2083*p[0]**(2/3)*np.exp(p[4])**(1/3); f=np.array([_dip(aR*np.hypot(np.sin(2*np.pi*x/p[0]),p[3]/aR*np.cos(2*np.pi*x/p[0])),k,u[0],u[1],GX,GW) for x in h[q]]); return (yy[q]+f)/e[q]
        bands=[(b,A) for b,A in list(Z.items())+[(b,G[b]) for b in ('G',) if b in G]]
        lr0,slr=np.log(rho),srho/rho
        def lnp(p,full=False):
            if not (0<p[2]<.6 and 0<=p[3]<1+p[2] and 0<p[5]<1 and -.2<p[6]<.7 and p[5]+p[6]<1 and -2<p[4]<3): return -np.inf
            c=(rT(p)**2).sum()+((p[4]-lr0)/slr)**2+((p[5]-lds['T'][0])/.08)**2+((p[6]-lds['T'][1])/.08)**2
            for b,A in bands: c+=(rB(p,b,p[2],A)**2).sum()
            return -.5*c
        best=None
        for b0 in (.1,.4,.65,.8,.9):
            k0=np.sqrt(max(out.get('d0',.015),.002)); x0=np.array([P,T0,k0,b0,lr0,*lds['T']]); sc=np.array([dur/24/8/max(1,np.ptp(nn)),dur/24/8,.01,.1,slr,.08,.08]); r=minimize(lambda v:-lnp(x0+v*sc) if np.isfinite(lnp(x0+v*sc)) else 1e12,np.zeros(7),method='Nelder-Mead',options=dict(maxiter=2500,xatol=1e-3,fatol=1e-3,adaptive=True))
            if best is None or r.fun<best[0]: best=(r.fun,x0+r.x*sc,sc)
        p=best[1]; P,T0=p[0],p[1]; dur=max(.5,T14(P,p[2],p[3],np.exp(p[4])))
    # sampling
    rng=np.random.default_rng(7); nw=36; X=p+rng.normal(0,.5,(nw,7))*best[2]; X[:,3]=np.abs(X[:,3]); X[:,3]=np.minimum(X[:,3],.97); L=np.array([lnp(v) for v in X]); 
    for i in range(nw):
        while not np.isfinite(L[i]): X[i]=p+rng.normal(0,.2,7)*best[2]; X[i,3]=abs(X[i,3]); L[i]=lnp(X[i])
    C=[]
    for s_ in range(steps):
        for hf in (0,1):
            a=np.arange(nw)%2==hf; me=np.where(a)[0]; ot=np.where(~a)[0]; z=((rng.random(len(me))*(np.sqrt(2)-1/np.sqrt(2))+1/np.sqrt(2)))**2; Y=X[rng.choice(ot,len(me))]; N=Y+z[:,None]*(X[me]-Y); LN=np.array([lnp(v) for v in N]); acc=np.log(rng.random(len(me)))<6*np.log(z)+LN-L[me]; X[me[acc]]=N[acc]; L[me[acc]]=LN[acc]
        if s_>=steps*.4 and s_%5==0: C.append(np.c_[X,L])
    C=np.concatenate(C); q=lambda a:[float(v) for v in np.percentile(a,[15.87,50,84.13])]; rs=rng.normal(Rs,sRs,len(C)); ro=np.exp(C[:,4]); aR=4.2083*C[:,0]**(2/3)*ro**(1/3); t14=np.array([T14(a,k,b,r_) for a,k,b,r_ in C[::5][:,[0,2,3]].tolist() for r_ in [0]] ) if False else np.array([T14(c[0],c[2],c[3],np.exp(c[4])) for c in C[::5]])
    # reference epoch of T0: move to the mean epoch of the transits, where the error is smallest
    n0=int(round(-np.cov(C[:,0],C[:,1])[0,1]/np.var(C[:,0]))); T0c=C[:,1]+n0*C[:,0]
    out.update(P=q(C[:,0]),T0=q(T0c),n0=n0,k=q(C[:,2]),b=q(C[:,3]),rho=q(ro),u1=q(C[:,5]),u2=q(C[:,6]),Rp=q(C[:,2]*rs*109.076/1.0),aR=q(aR),inc=q(np.degrees(np.arccos(np.clip(C[:,3]/aR,0,1)))),T14=q(t14),graz=float((C[:,3]>1-C[:,2]).mean()),b95=float(np.percentile(C[:,3],95)),Rp975=float(np.percentile(C[:,2]*rs*109.076,97.5)),nt=nt,npt=len(tt),chi2=float((rT(p)**2).sum()),lnL=float(C[:,7].max()),best=[float(v) for v in p],sec={int(s):int(W[W.sec==s].n.nunique()) for s in W.sec.unique()},beta={int(a):round(float(b_),2) for a,b_ in be.items()},dur=float(dur))
    # model depth and significance: linear amplitude of the transit shape, by sector, odd/even, at false phases
    def amp(h,exx,yy,ww,trr,QQ,ntt,p=p):
        m=-(resid(h,exx,np.zeros_like(yy),ww,trr,QQ,p[2],p[3],p[0],np.exp(p[4]),p[5],p[6],7,GX,GW,ntt)); r=yy*ww; c=np.zeros((ntt,2)); np.add.at(c,trr,QQ*r[:,None]); r=r-(QQ*c[trr]).sum(1); return (r*m).sum()/(m*m).sum(),1/np.sqrt((m*m).sum())
    A0=amp(tt-(p[1]+nn*p[0]),ex,y,w,tr,Q,nt); dm=_dip(p[3],p[2],p[5],p[6],GX,GW); out.update(amp=[float(v) for v in A0],depth_mid=float(dm),snr=float(abs(A0[0])/A0[1]))
    def sub(msk):
        t2=pd.factorize(tr[msk])[0].astype(np.int64); n2=int(t2.max())+1; a=amp((tt-(p[1]+nn*p[0]))[msk],ex[msk],y[msk],w[msk],t2,Q[msk],n2); return [round(float(a[0]*dm*1e3),2),round(float(a[1]*dm*1e3),2),n2]
    out['sect']={int(s):sub(W.sec.values==s) for s in W.sec.unique()}; out['odd']=sub(nn%2!=0) if (nn%2!=0).any() else None; out['even']=sub(nn%2==0) if (nn%2==0).any() else None
    if out['odd'] and out['even']: out['oe']=round(abs(out['odd'][0]-out['even'][0])/np.hypot(out['odd'][1],out['even'][1]),2)
    # false phases: the same shape, shifted middle
    N=[]; phs=np.arange(dur/24*1.2,P-dur/24*1.2,dur/24/3)
    for s0 in phs:
        F2=F.copy(); it=np.abs(F.h)<dur/2*1.15; F2=F2[~it]; x=(F2.t-(p[1]+s0))/p[0]; F2['n']=np.floor(x+.5).astype(int); F2['h']=(x-np.floor(x+.5))*p[0]*24; W2=windows(F2,dur)
        if not len(W2): N.append((np.nan,np.nan)); continue
        n3=int(W2.tr.max())+1; w2=1/(W2.s0.values*np.array([be[s] for s in W2.sec])); tr2=W2.tr.values.astype(np.int64); a=amp(W2.h.values/24,W2.ex.values,W2.r.values,w2,tr2,basis(W2.h.values,w2,tr2,n3),n3); N.append((a[0]*dm*1e3,a[1]*dm*1e3))
    N=np.array(N); zf=N[:,0]/N[:,1]; j=int(np.nanargmax(zf)); i5=int(np.argmin(np.abs(phs/P-.5))); out['false']=dict(n=int(np.isfinite(zf).sum()),scatter=round(float(mad(zf)),2),maxz=round(float(zf[j]),2),maxph=round(float(phs[j]/P),3),maxd=round(float(N[j,0]),2),ph05=[round(float(v),2) for v in N[i5]],minz=round(float(np.nanmin(zf)),2)); out['snr_false']=round(out['snr']/max(1,mad(zf)),1)
    # bands: own k with the same geometry
    B={}
    for b,A in list(Z.items())+list(G.items()):
        f0=lambda k:((rB(p,b,k,A))**2).sum(); g=np.linspace(0,.35,141); c=np.array([f0(k) for k in g]); L_=np.exp(-.5*(c-c.min())); h=ph(A[0],p[0],p[1]); nin=int((np.abs(h)*24<dur/2).sum()); dd=np.array([_dip(p[3],k,*lds[b],GX,GW) for k in g]); i=int(np.argmin(c)); zz=np.interp(p[2],g,c)-c.min(); s_=1/np.sqrt((1/A[2][np.abs(h)*24<dur/2*.7]**2).sum()) if nin else np.nan
        cs=np.cumsum(L_)/L_.sum(); B[b]=dict(nin=nin,k=[round(float(np.interp(v,cs,g)),4) for v in (.1587,.5,.8413)],kbest=round(float(g[i]),4),d=round(float(dd[i]*1e3),1),dT=round(float(np.interp(p[2],g,dd)*1e3),1),snr=round(float(np.sqrt(max(c[0]-c.min(),0))),1),dchi_same=round(float(zz),2))
    out['bands']=B; json.dump(out,open(f'{S}/f/fit/{star}{tag}.json','w'),ensure_ascii=False); np.save(f'{S}/f/fit/{star}{tag}_chain.npy',C[::4].astype('f4') if False else C[::4]); return out
if __name__=='__main__':
    a=sys.argv; o=main(int(a[2]),*map(float,a[3:11]),steps=int(a[11]) if len(a)>11 else 2500); 
    f=lambda v:f'{v[1]:.5g} (+{v[2]-v[1]:.2g} −{v[1]-v[0]:.2g})'
    print(f"### {o['star']} P {o['P'][1]:.7f} ± {(o['P'][2]-o['P'][0])/2:.7f}  T0 {o['T0'][1]:.5f} ± {(o['T0'][2]-o['T0'][0])/2:.5f}"); print('k',f(o['k']),'b',f(o['b']),'ρ',f(o['rho']),'Rp',f(o['Rp']),'a/R',f(o['aR']),'i',f(o['inc']),'T14',f(o['T14']),'grazing',round(o['graz'],3),'b95',round(o['b95'],3)); print('transits',o['nt'],'points',o['npt'],'χ²',round(o['chi2'],1),'S/N',round(o['snr'],1),'with false phases',o['snr_false'],'central depth, ppt',round(o['depth_mid']*1e3,2)); print('sectors',o['sect'],'β',o['beta']); print('odd',o['odd'],'even',o['even'],'difference in sigma',o.get('oe')); print('false phases',o['false']); print('bands',json.dumps(o['bands'],ensure_ascii=False))
