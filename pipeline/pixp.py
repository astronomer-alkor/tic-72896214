# pixel check of a repeating signal: difference image (outside the dip minus inside), stacked over all transits of a sector, from the full-frame cubes
# python pixp.py S star P T0 dur_h sec[,sec...]|all|late  [ra dec Tmag if the star is not in the sample]
import sys,os,json,numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore'); S=sys.argv[1]; sys.path.insert(0,S+'/py'); import cube; from vpix import where; from scipy.optimize import least_squares
from scipy.special import erf
BAD=1|2|4|8|16|32|128|4096|8192|16384
def psf(xx,yy,x,y,s): a=np.sqrt(2)*s; return .25*(erf((xx-x+.5)/a)-erf((xx-x-.5)/a))*(erf((yy-y+.5)/a)-erf((yy-y-.5)/a))
def gaia(S,star,ra,dec,r=150):
    f=f'{S}/f/nb/{star}.csv'; os.makedirs(S+'/f/nb',exist_ok=True)
    if os.path.exists(f): return pd.read_csv(f)
    # the ESA archive is sometimes overloaded: CfA VizieR mirror, I/355
    import subprocess,io
    u='https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=I/355/gaiadr3&-c=%.6f%+.6f&-c.rs=%d&-out=Source,RA_ICRS,DE_ICRS,Gmag,BPmag,RPmag,Plx,e_Plx,pmRA,pmDE,RUWE,Teff&-out.max=5000'%(ra,dec,r); q=subprocess.run(['curl','-sS','-m','120',u],capture_output=True,text=True).stdout; L=[l for l in q.split('\n') if l and l[0]!='#']; d=pd.read_csv(io.StringIO('\n'.join([L[0]]+L[3:])),sep='\t'); d=d.apply(pd.to_numeric,errors='coerce'); d.columns=['source_id','ra','dec','g','bp','rp','plx','eplx','pmra','pmdec','ruwe','te']; ids=[l.split('\t')[0] for l in L[3:]]; d['source_id']=[int(x) for x in ids]; C=(d.bp-d.rp).fillna(1.); d['T']=d.g-.00522555*C**3+.0891337*C**2-.633923*C+.0324473; d.to_csv(f,index=False); return d
def sector(star,ra,dec,T,s,c,d,P,T0,dur,n=13,nb=None,keep=False,ax=None):
    z=cube.cutout(S,s,c,d,ra,dec,n,cache=keep); q=z['q'].astype(int); t=z['t']; x=z['x'].astype(float); x0,y0=z['xy']; ok=((q&BAD)==0)&np.isfinite(t)&np.isfinite(x).all((1,2))&(x.sum((1,2))>0); t,x=t[ok],x[ok]
    yy,xx=np.mgrid[:n,:n]; rr=np.hypot(yy-y0,xx-x0); m=np.median(x,0); far=rr>3.5; bp=far&(m<np.percentile(m[far],40)); bg=np.median(x[:,bp],1); X=x-bg[:,None,None]; cad=np.median(np.diff(t))*24; k=max(1,int(round(.5/cad)))
    if k>1:   # bin to 30 min
        b=np.floor(t*48).astype(int); u,i=np.unique(b,return_inverse=True); N=np.bincount(i); g=N>=k*.5; Y=np.zeros((len(u),n*n)); np.add.at(Y,i,X.reshape(len(t),-1)); X=(Y/N[:,None])[g].reshape(-1,n,n); t=(np.bincount(i,t)/N)[g]; bg=(np.bincount(i,bg)/N)[g]
    arm=max(4.,dur); gap=.35; F=X.reshape(len(t),-1); sbg=np.abs(bg-np.median(bg)); 
    def stack(T00):
        D=[]; W=[]; h0=[]; j0,j1=int(np.ceil((t[0]-T00)/P)),int(np.floor((t[-1]-T00)/P))
        for j in range(j0,j1+1):
            h=(t-T00-j*P)*24; inn=np.abs(h)<max(dur/2*.8,.26); o=(np.abs(h)>dur/2+gap)&(np.abs(h)<dur/2+gap+arm)
            if inn.sum()<max(1,.5*dur*.8*2) or (o&(h<0)).sum()<arm*.9 or (o&(h>0)).sum()<arm*.9: continue
            A=np.c_[np.ones(o.sum()),h[o]]; co,_,_,_=np.linalg.lstsq(A,F[o],rcond=None); v=co[0]+co[1]*h[inn].mean()-F[inn].mean(0); res=(F[o]-A@co)[:,(rr<3).ravel()].std(); D.append(v); W.append(inn.sum()/res**2); h0.append(j)
        if not D: return None
        D=np.array(D); W=np.array(W); W=np.minimum(W,3*np.median(W)); return (W[:,None]*D).sum(0)/W.sum(),h0,D,W
    a=stack(T0)
    if a is None: return dict(sec=s,err='no complete transits')
    d0=a[0].reshape(n,n); sh=np.arange(dur/24*1.3,P-dur/24*1.3,max(dur/24*.7,P/60)); NN=[v[0] for v in (stack(T0+q_) for q_ in sh) if v is not None]; NN=np.array(NN).reshape(-1,n,n); NN=NN-np.median(NN,0)*0; amp=np.abs(NN[:,rr>2.5]).mean(1); NN=NN[amp<3*np.median(amp)]; sd=np.maximum(1.4826*np.median(np.abs(NN-np.median(NN,0)),0),1e-3); sd=np.hypot(sd,.15*np.median(sd))
    # direct image: Gaia stars, one common PSF width and a small shift
    M=np.median(X,0); yr=(np.median(t)+57000-57388)/365.25; w=z['w']; nb=nb.copy(); r_=nb.ra+nb.pmra.fillna(0)*yr/3.6e6/np.cos(np.radians(nb.dec)); d_=nb.dec+nb.pmdec.fillna(0)*yr/3.6e6; px,py=w.all_world2pix(np.c_[r_,d_],0).T; nb['x']=px-z['x0']; nb['y']=py-z['y0']; g=nb[(nb.x>-2)&(nb.x<n+1)&(nb.y>-2)&(nb.y<n+1)&(nb['T']<T+5.5)].copy(); fl=10**(-.4*(g['T'].values-20.44))
    use=rr<4.5
    def mod(p): return p[3]*sum(f*psf(xx,yy,a_+p[0],b_+p[1],abs(p[2])) for f,a_,b_ in zip(fl,g.x,g.y))+p[4]
    f0=lambda p:((M-mod(p))[use])/np.sqrt(np.abs(M[use])+30); r=least_squares(f0,[0,0,.75,1.,0.],bounds=([-1,-1,.45,.3,-1e4],[1,1,1.3,3,1e4]),loss='soft_l1'); dx,dy,sg=r.x[0],r.x[1],abs(r.x[2])
    i0=int(np.argmin(np.hypot(g.x-x0,g.y-y0)+3*np.abs(g['T']-T))); tx,ty=g.x.values[i0]+dx,g.y.values[i0]+dy; use2=np.hypot(yy-ty,xx-tx)<3.2
    def one(I,x_,y_): p=psf(xx,yy,x_,y_,sg)[use2]; e=sd[use2]; B=np.c_[p,np.ones(use2.sum())]/e[:,None]; c_,_,_,_=np.linalg.lstsq(B,I[use2]/e,rcond=None); r_=I[use2]/e-B@c_; return c_[0],(r_**2).sum(),np.sqrt(np.linalg.inv(B.T@B)[0,0])
    def pos(I,x_=None,y_=None):
        x_=tx if x_ is None else x_; y_=ty if y_ is None else y_; best=None
        for a_,b_ in ((x_,y_),(x_+.8,y_),(x_-.8,y_),(x_,y_+.8),(x_,y_-.8)):
            f=lambda p:((I-p[2]*psf(xx,yy,p[0],p[1],sg)-p[3])[use2])/sd[use2]
            try: r=least_squares(f,[a_,b_,max(one(I,a_,b_)[0],1.),0.],x_scale=[.1,.1,max(abs(I).max(),1),1])
            except Exception: continue
            if best is None or r.cost<best.cost: best=r
        return best.x[:2] if best is not None else (np.nan,np.nan)
    p=pos(d0); E=np.array([pos(d0+v-np.median(NN,0)) for v in NN[:40]]); er=1.4826*np.median(np.abs(E-np.median(E,0)),0) if len(E)>5 else np.array([np.nan]*2); A0,c0,e0=one(d0,tx,ty); eA=1.4826*np.median(np.abs([one(v,tx,ty)[0] for v in NN])); ft=r.x[3]*fl[i0]
    o=dict(sec=s,cam=c,ccd=d,ntr=len(a[1]),dx=p[0]-tx,dy=p[1]-ty,ex=er[0],ey=er[1],shift=float(np.hypot(p[0]-tx,p[1]-ty)),nsig=float(np.hypot((p[0]-tx)/np.hypot(er[0],.04),(p[1]-ty)/np.hypot(er[1],.04))),depth=A0/ft*1e6,edepth=eA/ft*1e6,chi2t=c0,sg=sg,ftarget=ft,npix=int(use2.sum()))
    R=[]
    for u in range(len(g)):
        if u==i0 or np.hypot(g.x.values[u]+dx-tx,g.y.values[u]+dy-ty)>3.2: continue
        a_,c_,e_=one(d0,g.x.values[u]+dx,g.y.values[u]+dy); R.append((int(g.source_id.values[u]),round(float(np.hypot(g.x.values[u]-g.x.values[i0],g.y.values[u]-g.y.values[i0])*21),1),round(float(g['T'].values[u]),2),round(a_/(r.x[3]*fl[u])*100,1),round(c_-c0,1)))
    o['nb']=sorted(R,key=lambda v:v[4])[:8]; o['D']=d0; o['sd']=sd; o['M']=M; o['pos']=(tx,ty,p[0],p[1]); o['g']=g.assign(x=g.x+dx,y=g.y+dy); o['tj']=[T0+j*P for j in a[1]]
    return o
if __name__=='__main__':
    star=int(sys.argv[2]); P,T0,dur=map(float,sys.argv[3:6]); 
    if len(sys.argv)>9: ra,dec,T=map(float,sys.argv[7:10])
    else: r=pd.read_pickle(S+'/f/stars.pkl').iloc[star]; ra,dec,T=r.ra,r.dec,r['T']
    a=sys.argv[6]; secs=range(14,112) if a=='all' else range(56,112) if a=='late' else [int(v) for v in a.split(',')]; nb=gaia(S,star,ra,dec); J=[]
    for s in secs:
        i,c,d,_,_=where(np.array([ra]),np.array([dec]),s)
        if len(i): J.append((s,int(c[0]),int(d[0])))
    print('sectors',J,flush=True); O=[]
    for s,c,d in J:
        try: o=sector(star,ra,dec,T,s,c,d,P,T0,dur,nb=nb)
        except Exception as e: print(s,'error',repr(e)[:150],flush=True); continue
        if 'err' in o: print(s,o['err'],flush=True); continue
        O.append(o); print(f"S{s} {c}-{d} transits {o['ntr']} shift {o['shift']:.2f} px ({o['dx']:+.2f}±{o['ex']:.2f}, {o['dy']:+.2f}±{o['ey']:.2f}; {o['nsig']:.1f}σ) depth {o['depth']:.0f}±{o['edepth']:.0f} ppm χ² {o['chi2t']:.0f}/{o['npix']} neighbours(Δχ²): "+' '.join(f"[{a}″ T{b} needed {c_}% Δχ² {e:+.0f}]" for _,a,b,c_,e in o['nb'][:4]),flush=True)
    if O:
        w=np.array([[1/np.hypot(o['ex'],.04)**2,1/np.hypot(o['ey'],.04)**2] for o in O]); v=np.array([[o['dx'],o['dy']] for o in O]); k=np.isfinite(w).all(1)&np.isfinite(v).all(1); m=(w[k]*v[k]).sum(0)/w[k].sum(0); e=1/np.sqrt(w[k].sum(0)); print(f"together (the CCD axes differ, only the size in pixels of each): {m.round(3)} ± {e.round(3)}"); de=np.array([[o['depth'],o['edepth']] for o in O]); W=1/de[:,1]**2; print(f"mean depth {(W*de[:,0]).sum()/W.sum():.0f} ± {W.sum()**-.5:.0f} ppm, χ² {((de[:,0]-(W*de[:,0]).sum()/W.sum())**2*W).sum():.1f}/{len(de)-1}")
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; k=min(len(O),8); fig,ax=plt.subplots(2,k,figsize=(3.1*k,6.2),squeeze=False)
        for j,o in enumerate(O[:k]):
            vm=np.abs(o['D']).max(); ax[0,j].imshow(np.log10(np.clip(o['M'],1,None)),origin='lower',cmap='viridis'); ax[1,j].imshow(o['D'],origin='lower',cmap='RdBu_r',vmin=-vm,vmax=vm); tx,ty,px,py=o['pos']; g=o['g']; ax[0,j].scatter(g.x,g.y,s=np.clip(60*10**(-.2*(g['T']-T)),2,120),fc='none',ec='w',lw=.7); ax[1,j].plot(tx,ty,'g+',ms=11); ax[1,j].plot(px,py,'kx',ms=8); ax[0,j].set_xlim(-.5,12.5); ax[0,j].set_ylim(-.5,12.5); ax[0,j].set_title(f"S{o['sec']} {o['cam']}-{o['ccd']} σ {o['sg']:.2f}",fontsize=8); ax[1,j].set_title(f"shift {o['shift']:.2f} ({o['nsig']:.1f}σ) {o['depth']:.0f}±{o['edepth']:.0f}",fontsize=8)
        for x in ax.ravel(): x.tick_params(labelsize=6)
        plt.tight_layout(pad=.4); os.makedirs(S+'/f/px',exist_ok=True); plt.savefig(f'{S}/f/px/{star}.png',dpi=62)
        pd.to_pickle([{k_:v_ for k_,v_ in o.items()} for o in O],f'{S}/f/px/{star}.pkl')
