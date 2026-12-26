# does the lcp.py photometry eat part of the dip: put an artificial dip into the frames themselves (cube cutouts) and compare the curves before and after
# python injlcp.py S star depth_ppt sector,sector...
import sys,json,inspect,numpy as np,pandas as pd; S=sys.argv[1]; sys.path.insert(0,S+'/py'); import lcp; from pixp import gaia; from vpix import where
star=int(sys.argv[2]); dl=float(sys.argv[3])/1e3; secs=list(map(int,sys.argv[4].split(',')))
src=inspect.getsource(lcp.sector).replace("    return pd.DataFrame(dict(t=t","    HK.update(ft=ft,Pt=Pt,ok=ok,t=t,tx=tx,ty=ty)\n    return pd.DataFrame(dict(t=t"); HK={}; lcp.HK=HK; exec(compile(src,'lcp_sector','exec'),lcp.__dict__)
r=pd.read_pickle(S+'/f/stars.pkl').iloc[star]; ra,dec,T=r.ra,r.dec,r['T']; nb=gaia(S,star,ra,dec); F=json.load(open(f'{S}/f/fit/{star}_p.json')); P,T0,T14=F['P'][1],F['T0'][1],F['T14'][1]; F0=(P,T0,T14); cut0=lcp.cut
for s in secs:
    i,c,d,_,_=where(np.array([ra]),np.array([dec]),s); lcp.cut=cut0; a,_=lcp.sector(star,ra,dec,T,s,int(c[0]),int(d[0]),nb,F0); K=dict(HK)
    for ph in (.23,.37,.61):
        h=((K['t']-T0)/P-ph); h=(h-np.round(h))*P*24; inn=np.abs(h)<T14/2; out=(np.abs(h)>T14/2+.5)&(np.abs(h)<6)
        z0=cut0(star,s,int(c[0]),int(d[0]),ra,dec); z={k:z0[k] for k in z0.files}; x=z['x'].astype(float).copy(); ix=np.flatnonzero(K['ok']); x[ix[inn]]-=dl*K['ft']*K['Pt'][None]; z['x']=x; lcp.cut=lambda *A,z=z:z
        b,_=lcp.sector(star,ra,dec,T,s,int(c[0]),int(d[0]),nb,F0); o=[]
        for col in ('f','f2','ap'): dd=a[col].values-b[col].values; o.append((dd[inn].mean()-dd[out].mean())/dl)
        sh=[(a[q].values-b[q].values)[inn].mean()*21 for q in ('sx','sy')]
        print(f'{star} S{s} phase {ph}: points inside {inn.sum()}, fraction of the depth returned: main {o[0]:.3f}, backup {o[1]:.3f}, aperture {o[2]:.3f}; false frame shift {sh[0]:+.4f}, {sh[1]:+.4f}″',flush=True)
