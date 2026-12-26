# fast (vectorised) calculation of which camera/CCD sees a star in each sector. Formulas and constants from tess-point (Levine_FPG), checked against it
import numpy as np
from tess_stars2px import Levine_FPG,TESS_Spacecraft_Pointing_Data
SC=TESS_Spacecraft_Pointing_Data(); D=np.pi/180
def fpg(sec):
    k=np.where(SC.sectors==sec)[0][0]; return Levine_FPG([SC.ras[k],SC.decs[k],SC.rolls[k]])
def rot(a,x,y): c,s=np.cos(D*a),np.sin(D*a); return c*x+s*y,-s*x+c*y
def where(ra,dec,sec):
    """star indices, camera, CCD, column, row (column and row in the frame system, from 1)"""
    F=fpg(sec); r,d=np.radians(ra),np.radians(dec); V=np.c_[np.cos(r)*np.cos(d),np.sin(r)*np.cos(d),np.sin(d)]; O=[]
    for j in range(4):
        W=V@F.rmat4[j].T; z=W[:,2]; k=np.where((z>np.sin(70*D))&(np.abs(W[:,0])<=np.tan(12.5*D)*z)&(np.abs(W[:,1])<=np.tan(12.5*D)*z))[0]
        if not len(k): continue
        x,y,z=W[k].T; q=np.hypot(x,y); t=q/z; c=F.optcon[j]; f=c[0]*t*sum(c[i]*t**(2*(i-1)) for i in range(1,len(c))); X,Y=-x/q*f,-y/q*f
        a,b=rot(F.asymang[j],X,Y); a=a*F.asymfac[j]; X,Y=rot(-F.asymang[j],a,b)
        ic=np.where(X>=0,np.where(Y>=0,0,3),np.where(Y>=0,1,2)); px=np.zeros((2,len(k)))
        for i in range(4):
            m=ic==i; u,v=rot(F.ccdang[j][i],X[m]-F.ccdxy0[j][i][0],Y[m]-F.ccdxy0[j][i][1]); px[0,m]=u/F.pixsz[j][i][0]-.5; px[1,m]=v/F.pixsz[j][i][1]-.5
        c0,r0=px[0]+45,px[1]+1; ok=(c0>44)&(c0<2093)&(r0>0)&(r0<2049); O.append(np.c_[k[ok],np.full(ok.sum(),j+1),ic[ok]+1,c0[ok],r0[ok]])
    O=np.concatenate(O) if O else np.zeros((0,5)); return O[:,0].astype(int),O[:,1].astype(int),O[:,2].astype(int),O[:,3],O[:,4]
def table(ra,dec,secs):
    R=[]
    for s in secs:
        i,c,d,x,y=where(ra,dec,s); R.append(np.c_[i,np.full(len(i),s),c,d,x,y])
    return np.concatenate(R)
if __name__=='__main__':
    import sys,time,pandas as pd; S=sys.argv[1]; st=pd.read_csv(S+'/cat/stars1.csv',usecols=['ra','dec']); z=np.load(S+'/cat/sect1.npz'); t=time.time(); R=table(st.ra.values,st.dec.values,range(1,56)); print(len(R),len(z['i']),round(time.time()-t,1),'s')
    A=set(zip(R[:,0].astype(int),R[:,1].astype(int),R[:,2].astype(int),R[:,3].astype(int))); B=set(zip(z['i'].tolist(),z['sec'].tolist(),z['cam'].tolist(),z['ccd'].tolist())); print('only in the new one',len(A-B),'only in the old one',len(B-A)); a=pd.DataFrame(R,columns=['i','s','c','d','x','y']).set_index(['i','s']); b=pd.DataFrame(dict(i=z['i'],s=z['sec'],x0=z['col'],y0=z['row'])).set_index(['i','s']); j=a.join(b,how='inner'); print('largest difference',(j.x-j.x0).abs().max(),(j.y-j.y0).abs().max())
