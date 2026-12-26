# ZTF: curves of the star and its neighbours (IRSA), folding with the TESS period, refining the period, looking for an eclipsing neighbour. python fztf.py S star:P:T0:dur ...
import sys,os,io,time,json,numpy as np,pandas as pd,urllib3,warnings; warnings.simplefilter('ignore'); S=sys.argv[1]; sys.path.insert(0,S+'/py'); from fnt import *
pool=urllib3.PoolManager(maxsize=4,headers={'User-Agent':'python-urllib3'})
def grab(star,ra,dec,rad=38.):
    f=f'{S}/f/ztf/{star}.csv.gz'
    if os.path.exists(f): return pd.read_csv(f)
    import subprocess
    u=f'https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves?POS=CIRCLE+{ra:.6f}+{dec:.6f}+{rad/3600:.5f}&FORMAT=csv&BAD_CATFLAGS_MASK=32768'; tmp=f'{S}/f/ztf/{star}.tmp'
    for k in range(3):
        r=subprocess.run(['curl','-sS','-m','560','-o',tmp,'-w','%{http_code}',u],capture_output=True,text=True)
        if r.stdout.strip()=='200' and os.path.getsize(tmp)>100: break
        time.sleep(15+30*k)
    else: raise RuntimeError('ZTF: '+r.stdout+r.stderr[:100])
    d=pd.read_csv(tmp); os.remove(tmp); d=d[['oid','ra','dec','filtercode','hjd','mjd','mag','magerr','catflags','field','ccdid','exptime']]; d.to_csv(f,index=False); return d
def objs(d,tol=1.5):
    """group the oid by position"""
    g=d.groupby('oid').agg(ra=('ra','first'),dec=('dec','first'),n=('mag','size'),mag=('mag','median'),fl=('filtercode','first')).reset_index(); g['o']=-1; k=0
    for i in g.sort_values('n',ascending=False).index:
        if g.o[i]>=0: continue
        s=np.hypot((g.ra-g.ra[i])*np.cos(np.radians(g.dec[i])),g.dec-g.dec[i])*3600; g.loc[(s<tol)&(g.o<0),'o']=k; k+=1
    return g
def prep(d,g,o):
    R=[]
    for i in g[g.o==o].oid:
        q=d[d.oid==i]
        if len(q)<15: continue
        m=q.mag.values-np.median(q.mag.values); s=mad(m); e=np.hypot(q.magerr.values,max(1e-3,0)); k=np.maximum(1,s/np.median(e)); R.append(np.c_[q.hjd.values-2457000+69.184/86400,m,e*k,np.full(len(q),{'zg':0,'zr':1,'zi':2}[q.filtercode.iloc[0]])])
    return np.concatenate(R) if R else np.zeros((0,4))
def depth(L,P,T0,dur,clip=5):
    x=(L[:,0]-T0)/P; ph=(x-np.floor(x+.5))*P*24; inn=np.abs(ph)<dur/2*.8; out=np.abs(ph)>dur/2*1.3; w=1/L[:,2]**2; z=L[:,1]
    if inn.sum()<3 or out.sum()<20: return np.nan,np.nan,int(inn.sum())
    m=np.average(z[out],weights=w[out]); q=np.average(z[inn],weights=w[inn])-m; return q,1/np.sqrt(w[inn].sum()),int(inn.sum())
def search(L,P,T0,dur,sP,Tref):
    """search for the period around P (±4 sP) with the phase fixed by TESS (T0 at Tref) ±0.03 d: depth/error"""
    span=max(abs(L[:,0].min()-Tref),abs(L[:,0].max()-Tref)); st=dur/24/8*P/span; pp=P+np.arange(-4*sP,4*sP+st,st); tt=np.arange(-.03,.031,.01) if sP*300/P>.01 else np.array([0.]); B=(-9,P,0); C=[]
    for p in pp:
        b=max(((lambda q:q[0]/q[1] if q[1]==q[1] else -9)(depth(L,p,T0+dt,dur)),dt) for dt in tt); C.append(b[0]); 
        if b[0]>B[0]: B=(b[0],p,b[1])
    return B,pp,np.array(C)
def run(star,P,T0,dur,sP=None,plot=True):
    global st
    r=st.iloc[star]; d=grab(star,r.ra+ (r.pmra*4/3.6e6/np.cos(np.radians(r.dec)) if 'pmra' in st else 0),r.dec); g=objs(d); g['sep']=np.hypot((g.ra-r.ra)*np.cos(np.radians(r.dec)),g.dec-r.dec)*3600; O=[]
    for o in sorted(g.o.unique()):
        q=g[g.o==o]; L=prep(d,g,o)
        if len(L)<30: continue
        n0=len(L); dd,e,ni=depth(L,P,T0,dur); a=dict(o=int(o),sep=round(float(q.sep.min()),1),dra=round(float(((q.ra-r.ra)*np.cos(np.radians(r.dec))*3600).iloc[0]),1),ddec=round(float(((q.dec-r.dec)*3600).iloc[0]),1),mag={k:round(float(v),2) for k,v in q.groupby('fl').mag.median().items()},n=n0,d=round(dd*1e3,1),e=round(e*1e3,1),ni=ni)
        if sP:
            B,pp,C=search(L,P,T0,dur,sP,T0); dd,e,ni=depth(L,B[1],T0+B[2],dur); a.update(snz=round(float(B[0]),1),Pz=round(float(B[1]),6),dt=round(float(B[2]),3),dz=round(dd*1e3,1),ez=round(e*1e3,1),niz=ni,med=round(float(np.median(C)),1),p99=round(float(np.percentile(C,99)),1),np=len(pp)); 
            for f,l in ((0,'g'),(1,'r'),(2,'i')):
                k=L[:,3]==f
                if k.sum()>60: x=depth(L[k],B[1],T0+B[2],dur); a['d'+l]=f'{x[0]*1e3:.0f}±{x[1]*1e3:.0f}({x[2]})'
        O.append(a)
    return pd.DataFrame(O).sort_values('sep'),d,g
if __name__=='__main__':
    st=pd.read_pickle(S+'/f/stars.pkl'); pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
    for a in sys.argv[2:]:
        v=a.split(':'); t=time.time(); O,d,g=run(int(v[0]),float(v[1]),float(v[2]),float(v[3]),float(v[4]) if len(v)>4 else None); r=st.iloc[int(v[0])]; print('star',v[0],'DR3',int(r.source_id),'G',round(r.gmag,2),'rows',len(d),round(time.time()-t,1),'s'); print(O.to_string(index=False))
