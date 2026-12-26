# cutouts straight from the TESS full-frame image cubes in the open storage (stpubdata): faster and more reliable than TESScut
import numpy as np,io,os,sys,time,urllib3,warnings; from concurrent.futures import ThreadPoolExecutor; warnings.simplefilter('ignore')
from astropy.io import fits; from astropy.wcs import WCS
pool=urllib3.PoolManager(maxsize=24,headers={'User-Agent':'python-urllib3'}); B='https://stpubdata.s3.amazonaws.com/tess/public/mast/tess-s%04d-%d-%d-cube.fits'
def rng(u,a,b):
    for k in range(5):
        try:
            r=pool.request('GET',u,headers={'Range':f'bytes={a}-{b if b is not None else ""}'},timeout=urllib3.Timeout(connect=10,read=90),retries=False)
            if r.status in (200,206): return r.data
            if r.status in (403,404): raise FileNotFoundError(u)
        except FileNotFoundError: raise
        except Exception: pass
        time.sleep(1+2*k)
    raise RuntimeError('no answer '+u)
def info(S,s,c,d):
    f=f'{S}/cut/cube_{s}_{c}_{d}.npz'
    if os.path.exists(f):
        z=np.load(f,allow_pickle=False); return z
    u=B%(s,c,d); h=rng(u,0,2880*40-1); H=[]; p=0
    for e in range(2):
        q=b''
        while True:
            blk=h[p:p+2880]; q+=blk; p+=2880
            if b'END     '+b' '*8 in blk or blk.rstrip().endswith(b'END'): break
        H.append(fits.Header.fromstring(q.decode('latin1')))
    I=H[1]; dim=[I['NAXIS%d'%k] for k in range(1,I['NAXIS']+1)]; off=p; size=int(np.prod(dim))*4; end=off+(size+2879)//2880*2880
    tb=rng(u,end,None); pr=fits.PrimaryHDU().header.tostring().encode(); T=fits.open(io.BytesIO(pr+tb))[1]; D=T.data; nm=D.names
    t=(np.array(D['TSTART'],float)+np.array(D['TSTOP'],float))/2; q=np.array(D['DQUALITY'],int) if 'DQUALITY' in nm else np.zeros(len(t),int); bar=np.array(D['BARYCORR'],float) if 'BARYCORR' in nm else t*0
    good=np.where((q==0)&np.isfinite(t))[0]; k=good[len(good)//2]
    hh=fits.Header()
    for x in nm:
        if x in ('CTYPE1','CTYPE2','CRPIX1','CRPIX2','CRVAL1','CRVAL2','CD1_1','CD1_2','CD2_1','CD2_2','CUNIT1','CUNIT2','RADESYS','EQUINOX','A_ORDER','B_ORDER','AP_ORDER','BP_ORDER','A_DMAX','B_DMAX') or (x[:2] in('A_','B_') and x[2:3].isdigit()) or (x[:3] in ('AP_','BP_') and x[3:4].isdigit()):
            v=D[x][k]; v=v.item() if hasattr(v,'item') else v
            if isinstance(v,float) and not np.isfinite(v): continue
            hh[x]=v.strip() if isinstance(v,str) else v
    hh['NAXIS']=2
    np.savez_compressed(f,dim=dim,off=off,t=t,q=q,bar=bar,hdr=np.array([hh.tostring(sep='\n')])); return np.load(f)
def cutout(S,s,c,d,ra,dec,n=15,cache=True):
    """returns t, n x n frames, flags, the position of the star in the cutout, the WCS of the full frame and the corner of the cutout"""
    f=f'{S}/cut/c_{ra:.4f}_{dec:.4f}_{s}_{n}.npz'
    z=info(S,s,c,d); w=WCS(fits.Header.fromstring(str(z['hdr'][0]),sep='\n')); X,Y=w.all_world2pix([[ra,dec]],0)[0]
    x0=int(round(X))-n//2; y0=int(round(Y))-n//2
    if not os.path.exists(f):
        dim=z['dim']; nt=int(dim[1]); nx=int(dim[2]); ny=int(dim[3]) # FITS order: 2, frames, columns, rows
        u=B%(s,c,d); a0=max(0,x0); a1=min(nx,x0+n); r0=max(0,y0); r1=min(ny,y0+n)
        def row(r):
            a=int(z['off'])+((r*nx+a0)*nt*2)*4; b=a+(a1-a0)*nt*2*4-1; return np.frombuffer(rng(u,a,b),'>f4').reshape(a1-a0,nt,2)[:,:,0].astype('f4')
        with ThreadPoolExecutor(15) as ex: R=list(ex.map(row,range(r0,r1)))
        x=np.full((nt,n,n),np.nan,'f4')
        for r,v in zip(range(r0,r1),R): x[:,r-y0,a0-x0:a1-x0]=v.T
        if cache: np.savez(f,x=x)
    else: x=np.load(f)['x']
    return dict(t=z['t'],bar=z['bar'],x=x,q=z['q'],xy=(X-x0,Y-y0),w=w,x0=x0,y0=y0)
if __name__=='__main__':
    S=sys.argv[1]; t0=time.time(); o=cutout(S,int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),float(sys.argv[6])); print({k:(v.shape if hasattr(v,'shape') else v) for k,v in o.items()},round(time.time()-t0,1)); m=np.nanmedian(o['x'],0); np.set_printoptions(linewidth=200,suppress=True); print(m.round(0)); print(o['t'][:3],o['t'][-3:],o['bar'][:3])
