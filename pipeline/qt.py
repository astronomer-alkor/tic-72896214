# exact transit model: quadratic limb darkening, integration over the radius (Gauss-Legendre over the angle), averaging over the exposure
import numpy as np, numba as nb
_x,_w=np.polynomial.legendre.leggauss(28); GX=(_x+1)/2; GW=_w/2
@nb.njit(cache=True,fastmath=True)
def _dip(z,k,u1,u2,GX,GW):
    """fraction of the light blocked at a centre distance z (in stellar radii)"""
    if z>=1+k: return 0.
    n0=np.pi*(1-u1/3-u2/6); s=0.
    lo=abs(z-k); hi=min(1.,z+k)
    if k>z:   # rings r<k-z are blocked completely
        r1=min(1.,k-z); m=len(GX)
        for i in range(m):
            r=r1*GX[i]; mu=np.sqrt(max(0.,1-r*r)); s+=GW[i]*r1*2*np.pi*r*(1-u1*(1-mu)-u2*(1-mu)**2)
    if hi>lo:
        for i in range(len(GX)):
            th=np.pi*GX[i]; r=lo+(hi-lo)*.5*(1-np.cos(th)); mu=np.sqrt(max(0.,1-r*r))
            if r<=0 or z<=0: a=np.pi
            else:
                c=(r*r+z*z-k*k)/(2*r*z); c=min(1.,max(-1.,c)); a=np.arccos(c)
            s+=GW[i]*np.pi*(hi-lo)*.5*np.sin(th)*2*a*r*(1-u1*(1-mu)-u2*(1-mu)**2)
    return s/n0
@nb.njit(cache=True,fastmath=True)
def transit(x,ex,P,k,b,aR,u1,u2,ns,GX,GW):
    """x: days from the middle of the transit; ex: exposure (days) of each point; returns relative flux"""
    f=np.empty(len(x)); ci=b/aR; lim=(1+k)
    for i in range(len(x)):
        s=0.; m=ns if ex[i]>.003 else 1
        for j in range(m):
            t=x[i]+((j+.5)/m-.5)*ex[i]; p=2*np.pi*t/P; c=np.cos(p)
            if c<0: continue
            z=aR*np.sqrt(np.sin(p)**2+(ci*c)**2)
            if z<lim: s+=_dip(z,k,u1,u2,GX,GW)
        f[i]=1-s/m
    return f
def lc(x,ex,P,k,b,rho,u1,u2,ns=7): return transit(np.asarray(x,float),np.broadcast_to(np.asarray(ex,float),np.shape(x)).copy(),P,k,b,4.2083*P**(2/3)*rho**(1/3),u1,u2,ns,GX,GW)
def T14(P,k,b,rho):
    a=4.2083*P**(2/3)*rho**(1/3); return P/np.pi*np.arcsin(min(1.,np.sqrt(max((1+k)**2-b*b,0))/a/np.sqrt(max(1-(b/a)**2,1e-9))))*24
if __name__=='__main__':
    # tests: uniform disc against the exact formula; limb darkening against a direct sum over a grid
    from math import acos,sqrt,pi
    def uni(z,k):
        if z>=1+k: return 0.
        if z<=1-k: return k*k
        return (k*k*acos((z*z+k*k-1)/(2*z*k))+acos((z*z+1-k*k)/(2*z))-.5*sqrt((-z+k+1)*(z+k-1)*(z-k+1)*(z+k+1)))/pi
    e=max(abs(_dip(z,k,0.,0.,GX,GW)-uni(z,k)) for k in (.05,.13,.2) for z in np.linspace(0,1.25,97)); print('uniform disc, largest difference %.1e'%e)
    g=np.linspace(-1,1,3001); xx,yy=np.meshgrid(g,g); r2=xx**2+yy**2; mu=np.sqrt(np.clip(1-r2,0,1)); I=np.where(r2<1,1-.45*(1-mu)-.2*(1-mu)**2,0); 
    for k,z in ((.13,0.),(.13,.5),(.13,.7),(.13,.9),(.17,1.0),(.17,1.1)): print(k,z,'grid %.6f'%(I[(xx-z)**2+yy**2<k*k].sum()/I.sum()),'model %.6f'%_dip(z,k,.45,.2,GX,GW))
