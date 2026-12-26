# final mass limits: P,T0 from the joint fit, K>=0, errors x1.45 (480 random phases of 40 stars), companion mass solved exactly
import sys,importlib.util,json,os,numpy as np,pandas as pd
S=sys.argv[1]; L_=sys.argv[2:]; sp=importlib.util.spec_from_file_location('rvsk',S+'/py/rvsk.py'); m=importlib.util.module_from_spec(sp); sys.argv=['x',S]; sp.loader.exec_module(m)
SP=json.load(open(S+'/f/starpar.json')); st=pd.read_pickle(S+'/f/stars.pkl'); INF=float(os.environ.get("INF","1.45"))
def mass(K,P,M,i=np.pi/2):   # km/s -> M_Jup
    x=np.zeros_like(K,float)
    for _ in range(60): x=K*1e3/28.4329*(P/365.25)**(1/3)*(M+x*9.5458e-4)**(2/3)/np.sin(i)
    return x
OUT={}
for a in L_:
    i=int(a); ff=f'{S}/f/fit/{i}_p.json'; ff=ff if os.path.exists(ff) else f'{S}/f/fit/{i}.json'; f=json.load(open(ff)); s=st.iloc[i]; sid=int(s.source_id); q=SP[str(i)]; M=q.get('M') or q.get('Ms') or float(s.R)**.95; P,T0=f['P'][1] if isinstance(f['P'],list) else f['P'],f['T0'][1] if isinstance(f['T0'],list) else f['T0']
    o=m.run(i,sid,P,T0,M,s.bp-s.rp,verb=False); 
    # posterior of K with inflated errors
    r=o; KK=np.arange(-60,60.1,.5)
    # pk is recalculated through run (it returns K,eK but not pk) -> Gaussian approximation with a check
    K,e=o['K'],o['eK']*INF; g=np.arange(0,80,.02); p=np.exp(-.5*((g-K)/e)**2); p/=p.sum(); c=np.cumsum(p); up=np.interp([.6827,.95,.975,.997],c,g); mu=mass(up,P,M); Ks=28.4329*(P/365.25)**(-1/3)*np.array([94.3,83.8])/((M+np.array([.09,.08]))**(2/3))/1e3
    z=(Ks-K)/e; ln=.5*(z**2-((0.2-K)/e)**2)
    print(f"{i}{'p' if ff.endswith('_p.json') else ' OLD ephemeris'} TIC {int(q.get('tic',0)) if isinstance(q,dict) else ''} {sid} epochs {o['n']} M* {M:.3f} P {P:.6f}: γ {o['G']:+.1f}±{o['eG']*INF:.1f}, K {K:+.1f}±{e:.1f} km/s -> mass {float(mass(np.array(abs(K)),P,M))*np.sign(K):+.0f}±{float(mass(np.array(e),P,M)):.0f}; K≥0: 95% <{mu[1]:.0f}, 97,5% <{mu[2]:.0f}, 99,7% <{mu[3]:.0f} M_Jup; a star of 0.09/0.08 Msun would give {Ks[0]:.1f}/{Ks[1]:.1f} km/s: {z[0]:.1f}/{z[1]:.1f}σ, ln(planet/star) {ln[0]:.1f}/{ln[1]:.1f}; ΔlnL(K vs 0) {o['dlnL']:.1f}",flush=True)
    OUT[i]=dict(K=K,eK=e,G=o['G'],eG=o['eG']*INF,up95=float(mu[1]),up975=float(mu[2]),up997=float(mu[3]),n=o['n'],Kstar=float(Ks[0]),zstar=float(z[0]),lnB=float(ln[0]))
fo=S+'/f/g4/rvfin_p.json'; old=json.load(open(fo)) if os.path.exists(fo) else {}; old.update({str(k):v for k,v in OUT.items()}); json.dump(old,open(fo,'w'),indent=1)
