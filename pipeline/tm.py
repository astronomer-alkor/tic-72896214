# fast transit model (small planet, quadratic limb darkening) and a fit of a single event with the density of the star
import numpy as np
def ov(z,k):
    """overlap area of a disc k with the unit disc, as a fraction of the area of the small disc"""
    z=np.abs(z); r=np.zeros_like(z); r[z<=1-k]=1.; m=(z>1-k)&(z<1+k)
    if m.any():
        x=z[m]; a=np.arccos(np.clip((x*x+k*k-1)/(2*x*k),-1,1)); b=np.arccos(np.clip((x*x+1-k*k)/(2*x),-1,1)); s=.5*np.sqrt(np.clip((-x+k+1)*(x+k-1)*(x-k+1)*(x+k+1),0,None)); r[m]=(k*k*a+b-s)/(np.pi*k*k)
    return r
def ld(z,k,u1=.35,u2=.23):
    """brightness under the planet: take the point of the disc closest to the overlap average"""
    zz=np.where(z>1-k,(z-k+1)/2,z); mu=np.sqrt(np.clip(1-zz**2,0,1)); return (1-u1*(1-mu)-u2*(1-mu)**2)/(1-u1/3-u2/6)
def shape(tt,b,k,aR,P,exp=0.0,ns=5):
    """profile (1 = depth k^2 at the centre without limb darkening) at the moments tt (days from the middle)"""
    o=np.linspace(-.5,.5,2*ns+1)[1::2]*exp if exp>0 else np.array([0.]); T=np.asarray(tt)[...,None]+o; ph=2*np.pi*T/P; x=aR*np.sin(ph); ci=b/aR; y=b*np.cos(ph); z=np.sqrt(x*x+y*y); return (ov(z,k)*ld(z,k)).mean(-1)
def aR(P,rho):   # rho in solar units
    return 4.2083*(P**(2/3.))*rho**(1/3.)   # a/R for a circular orbit
def t14(P,b,k,rho): 
    a=aR(P,rho); s=np.sqrt(max((1+k)**2-b*b,0))/a; return P/np.pi*np.arcsin(min(1,s))
Pg=np.geomspace(2,1500,45); Bg=np.r_[0,.3,.5,.65,.75,.83,.89,.94,.98,1.02]
def fit(t,y,e,t0,dur,rho,exp=1/48.,k0=None,Pmin=0.,arm=None):
    """t in days, y relative flux, e error of a point. Returns a dict: chi^2 of the line, of the best model and of the model with P>Pmin, limits on P, depth"""
    w=max(1.5*dur/24,.35) if arm is None else arm; m=np.isfinite(y)&(np.abs(t-t0)<dur/48+w); t,y=t[m],y[m]
    if len(t)<12: return None
    x=t-t0; A0=np.c_[np.ones_like(x),x,x*x]; c=np.linalg.lstsq(A0,y,rcond=None)[0]; c0=((y-A0@c)**2).sum()/e**2; k=k0 or .05
    dt=np.arange(-1.,1.01,.25)*min(1.5/24,dur/24*.25)*2; out=np.full((len(Pg),len(Bg),len(dt)),np.inf); dep=np.zeros_like(out)
    # the linear part is removed by projection
    Qm,_=np.linalg.qr(A0); yr=y-Qm@(Qm.T@y)
    for i,P in enumerate(Pg):
        a=aR(P,rho)
        for j,b in enumerate(Bg):
            if b>=1+k or a<1.5: continue
            M=shape(x[None]-dt[:,None],b,k,a,P,exp); M=M-(M@Qm)@Qm.T; mm=(M*M).sum(1); my=M@yr; d=np.where(mm>1e-9,-my/np.maximum(mm,1e-9),0); ch=((yr*yr).sum()-np.where(d>0,my**2/np.maximum(mm,1e-9),0))/e**2; out[i,j]=ch; dep[i,j]=d
    i,j,l=np.unravel_index(np.argmin(out),out.shape); r=dict(n=len(t),c_line=c0,c_best=out[i,j,l],P=Pg[i],b=Bg[j],t0=t0+dt[l],k=np.sqrt(max(dep[i,j,l],0)),T14=t14(Pg[i],Bg[j],k,rho)*24)
    # weight over P: the prior is flat in b, over P it is P^(-5/3)*(grid step in lnP)*probability of one transit in the window ~1/P
    L=np.exp(-.5*(out-out.min()))*np.gradient(np.r_[Bg])[None,:,None]; pp=L.sum((1,2))*Pg**(-2/3.); pp/=pp.sum(); cu=np.cumsum(pp); r['P16'],r['P50'],r['P84'],r['P99']=[float(np.interp(v,cu,Pg)) for v in (.16,.5,.84,.99)]
    q=Pg>=Pmin
    if q.any():
        o=out[q]; ii,jj,ll=np.unravel_index(np.argmin(o),o.shape); r.update(c_P=o[ii,jj,ll],PP=Pg[q][ii],bP=Bg[jj],kP=np.sqrt(max(dep[q][ii,jj,ll],0)),T14P=t14(Pg[q][ii],Bg[jj],k,rho)*24); ph=L[q].sum((1,2))*Pg[q]**(-2/3.); r['fP']=float(ph.sum()/ (L.sum((1,2))*Pg**(-2/3.)).sum())
    return r
def model(t,r,rho,exp=1/48.,which='best'):
    P,b,k=(r['P'],r['b'],r['k']) if which=='best' else (r['PP'],r['bP'],r['kP']); return -k*k*shape(t-r['t0'],b,.05,aR(P,rho),P,exp)
if __name__=='__main__':
    # test: a synthetic event
    rng=np.random.default_rng(1); t=np.arange(-3,3,1/48.); rho=1.4; 
    for P,b,kk in ((40,.2,.05),(200,.6,.04),(15,.85,.06)):
        y=-kk**2*shape(t,b,kk,aR(P,rho),P,1/48.)+rng.normal(0,2e-4,len(t)); d=t14(P,b,kk,rho)*24; r=fit(t,y,2e-4,0.02,d*.85,rho,Pmin=10); print(P,b,kk,'T14 %.1f'%d,{a:round(float(v),3) for a,v in r.items()})
