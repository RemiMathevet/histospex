"""DimDet, famille « globules rouges libres » (v0.1, 22/12/2026) : forme des érythrocytes de l'espace intervilleux ou d'une
lumière, µm/px ≤ 0,25 (NaN sinon). Objet rose sans noyau, bordé de blanc ; critères du drépanocyte : allongement,
perte de circularité, une ou deux spicules (pointes < 90° du contour lissé).
Couleurs natives (I0 de la lame), pas les concentrations : la règle ne dépend pas de l'échelle.
  globules_dens (par mm²) ; globules_ar_p50, _ar_p90 ; globules_circ_p10 ; globules_drepano_part (ar ≥ 1,8, circularité < 0,75, 1 ou
  2 spicules) ; NaN sous N_MIN globules. À lire sur au moins 100 globules par lame : en dessous, débris et doublets dominent. Non comptés : globules en paquets et dans les capillaires.
Contrôle : python test_globules.py
"""
import cv2,numpy as np; from scipy import ndimage as ndi; from skimage.measure import regionprops,label

MPP_MAX, N_MIN = 0.25, 10


def objets_rouges(im,mpp,I0=np.array([255.,255,255])):
    """globules rouges LIBRES (objet rose sans noyau, bordé de blanc) : -> liste de dict (forme), étiquettes"""
    x=np.clip(im.astype(np.float32),1,None)/I0.astype(np.float32); od=-np.log(np.minimum(x,1)); T=od.sum(-1); Ts=ndi.gaussian_filter(T,.25/mpp)
    loc=ndi.maximum_filter(ndi.gaussian_filter(T,.6/mpp),int(round(5/mpp))|1); M=(Ts>np.maximum(.5*loc,.18)); M=ndi.binary_opening(ndi.binary_fill_holes(M),iterations=max(1,int(round(.3/mpp)))); lab=label(M,connectivity=1); blanc=Ts<np.maximum(.35*loc,.15); O=[]
    for r in regionprops(lab):
        a=r.area*mpp**2
        if not 8<=a<=90 or r.bbox[0]==0 or r.bbox[1]==0 or r.bbox[2]==im.shape[0] or r.bbox[3]==im.shape[1]: continue
        y0,x0=max(r.bbox[0]-6,0),max(r.bbox[1]-6,0); s=(slice(y0,r.bbox[2]+6),slice(x0,r.bbox[3]+6)); m=lab[s]==r.label; o=od[s][m]; c=im[s][m].astype(np.float32); an=ndi.binary_dilation(m,iterations=int(round(.8/mpp)))&~ndi.binary_dilation(m,iterations=int(round(.25/mpp)))
        libre=blanc[s][an].mean() if an.any() else 0; g=np.median(c,0); rouge=g[0]-g[1]; bleu=np.percentile(o[:,0],90)       # OD du rouge : presque nulle dans un globule, forte dans un noyau
        if libre<.45 or rouge<30 or bleu>.35 or r.solidity<.72: continue
        yx=np.argwhere(m)*mpp; z=yx-yx.mean(0); w,v=np.linalg.eigh(np.cov(z.T)); u=z@v[:,1]; t=z@v[:,0]; L=np.ptp(u)+mpp; W=np.ptp(t)+mpp
        b=np.linspace(u.min(),u.max()+1e-6,11); la=np.array([np.ptp(t[(u>=b[i])&(u<b[i+1])])+mpp if ((u>=b[i])&(u<b[i+1])).any() else 0 for i in range(10)]); mi=np.array([t[(u>=b[i])&(u<b[i+1])].mean() if ((u>=b[i])&(u<b[i+1])).any() else 0 for i in range(10)])
        O.append(dict(y=r.centroid[0],x=r.centroid[1],aire=a,ar=float(np.sqrt(w[1]/max(w[0],1e-6))),L=L,W=W,sol=r.solidity,pointe=float(np.sort([la[0],la[-1]]).mean()/max(la.max(),mpp)),courbe=float(abs(mi[4:6].mean()-(mi[0]+mi[-1])/2)/L),libre=float(libre),rouge=float(rouge),lab=r.label))
    return O,lab


def forme(m,mpp,bras=1.2,seuil=90.):
    """contour lissé (σ 0,35 µm) d'un masque : -> circularité 4πA/P², nombre de spicules (angles < seuil, mesurés à ± bras µm, distants de ≥ 2,5 µm), angle le plus aigu, points des spicules (px)"""
    ctrs=cv2.findContours(cv2.copyMakeBorder(m.astype(np.uint8),1,1,1,1,cv2.BORDER_CONSTANT),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
    if not ctrs: return np.nan,0,np.nan,[]
    c=max(ctrs,key=len)[:,0].astype(float)-1
    if len(c)<12: return np.nan,0,np.nan,[]
    q=np.r_[c,c[:1]]; s=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))]*mpp; pas=.1; t=np.arange(0,s[-1],pas); z=np.c_[np.interp(t,s,q[:,0]),np.interp(t,s,q[:,1])]*mpp; z=ndi.gaussian_filter1d(z,.35/pas,axis=0,mode="wrap")
    P=np.hypot(*(np.roll(z,-1,0)-z).T).sum(); A=.5*np.sum(z[:,0]*np.roll(z[:,1],-1)-z[:,1]*np.roll(z[:,0],-1))
    if P<=0: return np.nan,0,np.nan,[]
    k=int(round(bras/pas)); u,v=np.roll(z,k,0)-z,np.roll(z,-k,0)-z
    an=np.degrees(np.arccos(np.clip((u*v).sum(1)/np.maximum(np.hypot(*u.T)*np.hypot(*v.T),1e-9),-1,1))); convexe=np.sign(A)*(v[:,0]*u[:,1]-v[:,1]*u[:,0])>0; an=np.where(convexe,an,180.); a,pt=an.copy(),[]
    while a.min()<seuil:
        j=int(a.argmin()); pt.append(z[j]/mpp); d=np.abs(np.arange(len(a))-j); a[np.minimum(d,len(a)-d)*pas<2.5]=180.
    return 4*np.pi*abs(A)/P**2,len(pt),float(an.min()),pt


def noms():
    return ["globules_dens", "globules_ar_p50", "globules_ar_p90", "globules_circ_p10", "globules_drepano_part"]


def globules(norm, img, mpp, I0=None, d=None):
    f = {n: np.nan for n in noms()}
    if mpp > MPP_MAX:
        return f
    O, lab = objets_rouges(img, mpp, np.array([255., 255, 255]) if I0 is None else np.asarray(I0, float))
    bo = ndi.find_objects(lab)
    G = [(q["ar"], *forme(lab[bo[q["lab"] - 1]] == q["lab"], mpp)[:2]) for q in O if q["sol"] >= 0.8 and 12 <= q["aire"] <= 45]
    f["globules_dens"] = len(G) / (img.shape[0] * img.shape[1] * mpp * mpp / 1e6)
    if len(G) >= N_MIN:
        ar, ci, sp = np.array(G, float).T
        f["globules_ar_p50"], f["globules_ar_p90"] = (float(np.percentile(ar, q)) for q in (50, 90))
        f["globules_circ_p10"] = float(np.nanpercentile(ci, 10)) if np.isfinite(ci).any() else np.nan
        f["globules_drepano_part"] = float(((ar >= 1.8) & (ci < 0.75) & np.isin(sp, (1, 2))).mean())
    return f
