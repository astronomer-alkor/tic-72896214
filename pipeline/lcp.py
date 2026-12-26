# photometry with the official TESS PRFs (SPOC) for a star of the sample in all sectors: cube cutout -> scene from Gaia -> difference PRF photometry of every frame
# python lcp.py S star [comma-separated sectors]  -> f/lcp/<star>.pkl = (D, I); time is BJD_TDB-2457000 at the star itself (the BARYCORR of the CCD is removed once)
import sys,os,re,time,json,subprocess,numpy as np,pandas as pd,warnings; warnings.simplefilter('ignore'); S=sys.argv[1]; sys.path.insert(0,S+'/py'); import cube; from vpix import where; from pixp import gaia,BAD
from astropy.io import fits; from astropy.wcs import WCS; from astropy.coordinates import get_body_barycentric; from astropy.time import Time; import astropy.units as u; from scipy.optimize import least_squares; from scipy.ndimage import map_coordinates
AU_D=499.004783836/86400; U='https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/start_s0004'; LS={}
def bary(t,ra,dec):
    n=np.array([np.cos(np.radians(ra))*np.cos(np.radians(dec)),np.sin(np.radians(ra))*np.cos(np.radians(dec)),np.sin(np.radians(dec))]); g=np.linspace(np.nanmin(t),np.nanmax(t),60); r=get_body_barycentric('earth',Time(g+2457000,format='jd',scale='tdb')).xyz.to(u.au).value; return np.interp(t,g,(n@r)*AU_D)
def ls(c,d):
    if (c,d) not in LS:
        t=subprocess.run(['curl','-sS','-f','-m','60','-A','Mozilla/5.0',f'{U}/cam{c}_ccd{d}/'],capture_output=True,text=True).stdout; LS[c,d]={(int(a),int(b)):n for n,a,b in re.findall(r'href="([^"/]*row(\d{4})-col(\d{4})\.fits)"',t)}
        if not LS[c,d]: raise RuntimeError(f'no PRF list {c}-{d}')
    return LS[c,d]
def prf(c,d,col,row):
    L=ls(c,d); R=sorted({v for v,_ in L}); C=sorted({v for _,v in L}); y=min(max(row,R[0]),R[-1]-1); x=min(max(col,C[0]),C[-1]-1); r0,r1=max(v for v in R if v<=y),min(v for v in R if v>y); c0,c1=max(v for v in C if v<=x),min(v for v in C if v>x); G={}
    for a in (r0,r1):
        for b in (c0,c1):
            p=f'{S}/prf/{L[a,b]}'
            if not os.path.exists(p): subprocess.run(['curl','-sS','-f','-m','60','-A','Mozilla/5.0','-o',p,f'{U}/cam{c}_ccd{d}/{L[a,b]}'],check=True)
            G[a,b]=fits.getdata(p).astype(float)
    fr,fc=(y-r0)/(r1-r0),(x-c0)/(c1-c0); return (1-fr)*(1-fc)*G[r0,c0]+(1-fr)*fc*G[r0,c1]+fr*(1-fc)*G[r1,c0]+fr*fc*G[r1,c1]
def Pm(A,xx,yy,x,y,br=1.): c=(A.shape[0]-1)/2; return map_coordinates(A,[c+9*(yy-y)/br,c+9*(xx-x)/br],order=1,mode='constant',cval=0.)/br**2
def cut(star,s,c,d,ra,dec):
    f=f'{S}/cutp/{star}_{s}.npz'
    if not os.path.exists(f): z=cube.cutout(S,s,c,d,ra,dec,13,cache=False); np.savez(f,t=z['t'],bar=z['bar'],x=z['x'],q=z['q'],xy=np.array(z['xy']),x0=z['x0'],y0=z['y0'],hdr=z['w'].to_header_string(relax=True),cam=c,ccd=d)
    return np.load(f)
def sector(star,ra,dec,T,s,c,d,nb0,F0):
    z=cut(star,s,c,d,ra,dec); q=z['q'].astype(int); x=z['x'].astype(float); t=z['t']; b_=np.nan_to_num(z['bar']); ok=((q&BAD)==0)&np.isfinite(t)&np.isfinite(x).all((1,2))&(x.sum((1,2))>0); t,x=(t-b_)[ok],x[ok]; t=t+bary(t,ra,dec); n=x.shape[1]; x0,y0=z['xy']; w=WCS(fits.Header.fromstring(str(z['hdr']))); X0,Y0=int(z['x0']),int(z['y0']); A=prf(c,d,X0+x0+1,Y0+y0+1)
    yy,xx=np.mgrid[:n,:n].astype(float); yr=(np.median(t)+57000-57388)/365.25; nb=nb0.copy(); px,py=w.all_world2pix(np.c_[nb.ra+nb.pmra.fillna(0)*yr/3.6e6/np.cos(np.radians(nb.dec)),nb.dec+nb.pmdec.fillna(0)*yr/3.6e6],0).T; nb['x']=px-X0; nb['y']=py-Y0
    g=nb[(nb.x>-5)&(nb.x<n+5)&(nb.y>-5)&(nb.y<n+5)&(nb['T']<20.5)].reset_index(drop=True); i0=int(np.argmin(np.hypot(g.x-x0,g.y-y0)+3*np.abs(g['T']-T))); fl=10**(-.4*(g['T'].values-20.44)); gx,gy=g.x.values,g.y.values
    P,T0,dur=F0; h=((t-T0)/P-np.round((t-T0)/P))*P*24; m=np.median(x,0); rr=np.hypot(yy-y0,xx-x0); far=rr>3.2; bp=far&(m<np.percentile(m[far],30)); bg=np.median(x[:,bp],1); X=x-bg[:,None,None]; mb=np.median(bg); good=bg<mb+8*1.4826*np.median(np.abs(bg-mb))+30; M=np.median(X[good&(np.abs(h)>dur/2+.1)],0)
    use=rr<5.2; sig=np.sqrt((.02*M)**2+np.abs(M)/50+4); oth=np.arange(len(g))!=i0
    def lin(v,mode):
        C=np.array([f*Pm(A,xx,yy,a+v[0],b+v[1],v[2]) for f,a,b in zip(fl,gx,gy)]); B=[C.sum(0)] if mode=='c' else [C[i0],C[oth].sum(0)]; B=np.array(B+[np.ones_like(M),xx-x0,yy-y0])[:,use]/sig[use]; Y=M[use]/sig[use]; wt=np.ones(len(Y))
        for _ in range(8): k=np.linalg.lstsq((B*wt).T,Y*wt,rcond=None)[0]; r=Y-k@B; wt=1/np.sqrt(1+(r/2)**2)
        return k,r
    sol={}
    for mode in 'ct':
        f=lambda v:(lambda k,r:np.sign(r)*np.sqrt(2*(np.sqrt(1+r**2)-1)))(*lin(v,mode)); b=min((least_squares(f,[dx,dy,1.],bounds=([-1,-1,.8],[1,1,1.5]),x_scale=[.05,.05,.03]) for dx,dy in ((0,0),(.1,-.1),(-.1,.1))),key=lambda r:r.cost); k,r=lin(b.x,mode); sol[mode]=(b.x,k,r.std())
    v,k,sc=sol['c']; ft=k[0]*fl[i0]; tx,ty=gx[i0]+v[0],gy[i0]+v[1]; e=.04
    mod=lambda a:k[0]*sum(f*Pm(A,xx,yy,p+a[0],q_+a[1],a[2]) for f,p,q_ in zip(fl,gx,gy)); Mx=(mod(v+np.array([e,0,0]))-mod(v-np.array([e,0,0])))/(2*e); My=(mod(v+np.array([0,e,0]))-mod(v-np.array([0,e,0])))/(2*e)
    Pt=Pm(A,xx,yy,tx,ty,v[2]); dX=X-M; var=np.abs(M)+np.median(bg)+20; rt=np.hypot(yy-ty,xx-tx)
    def fit(terms,rad): u_=rt<rad; Q=np.stack(terms,-1)[u_]; W=1/var[u_]; return np.linalg.solve((Q*W[:,None]).T@Q,(Q*W[:,None]).T)@dX[:,u_].T
    one=np.ones_like(Pt); B=fit([Pt,one,Mx,My,xx-tx,yy-ty],3.6); B2=fit([Pt,one,Mx,My],3.2); a_=rt<1.6; ap=1+dX[:,a_].sum(1)/ft/Pt[a_].sum(); ex={0:1800,1:600,2:200}[0 if s<=26 else 1 if s<=55 else 2]/86400
    f1=1+B[0]/ft; nz=1.4826*np.median(np.abs(np.diff(f1[good])-np.median(np.diff(f1[good]))))/np.sqrt(2)
    return pd.DataFrame(dict(t=t,f=f1,f2=1+B2[0]/ft,ap=ap,bg=bg,sx=B[2],sy=B[3],sec=s,ex=ex)),dict(sec=s,cam=c,ccd=d,n=len(t),noise=nz*1e6,br=v[2],scale=k[0],scale_t=sol['t'][1][0],scale_n=sol['t'][1][1],dx=v[0],dy=v[1],scat=sc,cont=1-ft*Pt[a_].sum()/M[a_].sum(),bg=float(np.median(bg)),tfix=1)
if __name__=='__main__':
    star=int(sys.argv[2]); fo=f'{S}/f/lcp/{star}.pkl'; r=pd.read_pickle(S+'/f/stars.pkl').iloc[star]; ra,dec,T=r.ra,r.dec,r['T']; nb=gaia(S,star,ra,dec); D,I=pd.read_pickle(fo) if os.path.exists(fo) else (pd.DataFrame(),pd.DataFrame()); have=set(I.sec) if len(I) else set(); only=set(map(int,sys.argv[3].split(','))) if len(sys.argv)>3 else None
    O={}
    for l in open(S+'/f/one.jsonl'):
        o=json.loads(l)
        if o.get('star')==star and 'P' in o: O=o
    fj=f'{S}/f/fit/{star}.json'; F=json.load(open(fj)) if os.path.exists(fj) else None; F0=(F['P'][1],F['T0'][1],F['dur']) if F else (O['P'],O['T0'],O['dur'])
    for s in range(14,112):
        if s in have or (only and s not in only): continue
        i,c,d,_,_=where(np.array([ra]),np.array([dec]),s)
        if not len(i): continue
        try: a,b=sector(star,ra,dec,T,s,int(c[0]),int(d[0]),nb,F0)
        except FileNotFoundError: print(s,'no cube',flush=True); continue
        except Exception as ex: print(s,'failure',repr(ex)[:160],flush=True); continue
        D=pd.concat([D,a]); I=pd.concat([I,pd.DataFrame([b])]); pd.to_pickle((D,I),fo); print(star,{k:(round(float(v),3) if isinstance(v,(float,np.floating)) else v) for k,v in b.items()},flush=True)
