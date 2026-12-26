# mass of the companion from single Gaia DR4 spectra (RVS): for each epoch the likelihood of the radial velocity against a template, then a joint fit (gamma, K) with known P and T0
# python rvsk.py S star[:P:T0:source_id:M] ... ; the templates are mean spectra of bright K dwarfs (f/g4/tpl)
import sys,os,io,json,zipfile,glob,numpy as np,pandas as pd; S=sys.argv[1]; D=S+'/f/g4/'; c_=299792.458
TP={'5031808453624044800':(1.130,-13.17),'3057712223051571200':(1.149,-18.40),'3852570413083923072':(1.211,29.75),'3101923001490347392':(1.277,-7.34),'4364527594192166400':(1.464,34.12),'6171492074455952128':(1.641,-4.80),'1872046574983497216':(1.715,-64.59)}
def readz(f):
    z=zipfile.ZipFile(f); O={}
    for n in z.namelist():
        d=pd.read_csv(io.BytesIO(z.read(n))); O[str(d.transit_id.iloc[0])]=(d.wavelength.values,d.flux.values,d.flux_error.values)
    return O
def tmpl(k):
    d=pd.read_csv(f'{D}tpl/{k}.csv'); return d.wavelength.values,np.where(np.isfinite(d.flux.values),d.flux.values,1.)
def smooth(y,w):   # continuum: running mean
    k=np.ones(w)/w; n=np.convolve(np.ones(len(y)),k,'same'); return np.convolve(y,k,'same')/n
V=np.arange(-400,400.1,1.)
def like(wl,f,e,tw,tf,v0t):
    """-2lnL(v) for one epoch: model a*T(v)+b0+b1*x; the velocity of the template v0t is subtracted. returns chi2(v), chi2_0"""
    m=np.isfinite(f)&np.isfinite(e)&(e>0)&(wl>846.6)&(wl<869.4)
    if m.sum()<300: return None
    f,e,wl=f[m],e[m],wl[m]; s=1.4826*np.median(np.abs((f-np.median(f))/e)); g=np.abs((f-np.median(f))/e)<5.5*max(s,1); f,e,wl=f[g],e[g],wl[g]; w=1/e**2; x=(wl-858)/12
    C=np.empty(len(V))
    B=np.c_[np.ones(len(x)),x]; Q=[]
    for j,v in enumerate(V):
        T=np.interp(wl/(1+(v+v0t)/c_)*1.0,tw,tf); A=np.c_[T,B]; W=A*w[:,None]; try_=np.linalg.solve(A.T@W,W.T@f); a=try_[0]
        if a<0: A=B; W=A*w[:,None]; try_=np.linalg.solve(A.T@W,W.T@f)
        r=f-A@try_; C[j]=(r*r*w).sum()
    return C,len(f)
def run(star,sid,P,T0,M,bprp,verb=True,inj=(0,)):
    E=pd.read_csv(f'{D}{sid}_EPOCH_PARAMETERS_RVS_SINGLE.csv'); Z=readz(f'{D}{sid}_EPOCH_SPECTRUM_RVS.csv'); k=min(TP,key=lambda q:abs(TP[q][0]-bprp)); tw,tf=tmpl(k); v0=0.; L=[]; T=[]; cat=[]
    for r in E.itertuples():
        t=str(r.transit_id)
        if t not in Z or not np.isfinite(r.obs_time_rv): continue
        q=like(*Z[t],tw,tf,v0)
        if q is None: continue
        C,n=q; sc=max(C.min()/(n-3),1.); L.append(-.5*C/sc); T.append(r.obs_time_rv-1802.5); cat.append((r.radial_velocity,r.radial_velocity_error,V[np.argmin(C)],C.max()-C.min()))
    L=np.array(L); L-=np.log(np.exp(L-L.max(1,keepdims=True)).sum(1,keepdims=True))+L.max(1,keepdims=True); T=np.array(T); cat=np.array(cat); phi=2*np.pi*(T-T0)/P
    K1=28.4329e-3*(P/365.25)**(-1/3)*M**(-2/3)   # km/s per Jupiter mass
    def post(shift=None,phase=phi):
        KK=np.arange(-60,60.1,.5); GG=np.arange(-250,250.1,1.); O=np.zeros((len(KK),len(GG))); eps=.02/len(V)
        PL=(1-.02)*np.exp(L)+eps   # 2% for a "random" spectrum
        PL=np.log(PL)
        for a,Kk in enumerate(KK):
            v=GG[None,:]-Kk*np.sin(phase)[:,None]+(0 if shift is None else -shift[:,None]); O[a]=sum(np.interp(v[i],V,PL[i],left=np.log(eps),right=np.log(eps)) for i in range(len(L)))
        p=np.exp(O-O.max()); pk=p.sum(1); pk/=pk.sum(); g=p.sum(0); g/=g.sum(); Kb=(KK*pk).sum(); s=np.sqrt(((KK-Kb)**2*pk).sum()); cum=np.cumsum(pk); up=np.interp([.95,.975],cum,KK); a,b=np.unravel_index(np.argmax(O),O.shape); return dict(K=Kb,eK=s,up95=up[0],up975=up[1],Kbest=KK[a],G=(GG*g).sum(),eG=np.sqrt(((GG-(GG*g).sum())**2*g).sum()),lnL=O.max(),lnL0=O[len(KK)//2].max(),pk=pk,KK=KK)
    o=post(); out=dict(star=star,sid=sid,n=len(L),K=o['K'],eK=o['eK'],up=o['up975'],G=o['G'],eG=o['eG'],mass=o['K']/K1,emass=o['eK']/K1,mup=o['up975']/K1,dlnL=o['lnL']-o['lnL0'],K1=K1,tpl=k)
    if verb: 
        Kbd=28.4329*(P/365.25)**(-1/3)*94/((M+.09)**(2/3))/1000; print(f"=== {star} {sid} epochs {len(L)} template BP-RP {TP[k][0]}: γ {o['G']:+.1f}±{o['eG']:.1f} km/s; K = {o['K']:+.1f} ± {o['eK']:.1f} km/s (97.5%: < {o['up975']:.1f}) -> mass {o['K']/K1:+.0f} ± {o['eK']/K1:.0f} M_Jup, < {o['up975']/K1:.0f} M_Jup; ΔlnL(K against 0) {o['lnL']-o['lnL0']:.1f}; the lightest M dwarf (0.09 Msun) would give {Kbd:.1f} km/s")
        # test: inject an orbit with K=Kbd (shift the likelihoods) and see whether it is found; also random phases
        R=[]; rng=np.random.default_rng(1)
        for s in (Kbd,): q=post(shift=-(-s*np.sin(phi))*-1); print(f"   control: injected K={s:.1f} → {q['K']-0:.1f} ± {q['eK']:.1f}")
        F=[post(phase=phi+a)['K'] for a in np.arange(.5,6,.6)]; print('   K at wrong phases:',np.round(F,1))
        print('   epochs: catalogue against these velocities (median difference)',round(float(np.nanmedian(cat[:,0]-cat[:,2])),1),'; best by contrast:',[(round(a),round(b),round(c),round(float(d),1)) for a,b,c,d in cat[np.isfinite(cat).all(1)][np.argsort(-cat[np.isfinite(cat).all(1)][:,3])][:5]])
    return out
if __name__=='__main__':
    st=pd.read_pickle(S+'/f/stars.pkl'); O=pd.DataFrame([json.loads(l) for l in open(S+'/f/one.jsonl')]).drop_duplicates('star',keep='last').set_index('star')
    for a in sys.argv[2:]:
        v=a.split(':'); i=int(v[0]); s=st.iloc[i]; P,T0=(float(v[1]),float(v[2])) if len(v)>2 and v[1] else (O.P[i],O['T0'][i]); sid=v[3] if len(v)>3 else int(s.source_id); M=float(v[4]) if len(v)>4 else float(s.R)**.95; run(i,sid,P,T0,M,s.bp-s.rp)
