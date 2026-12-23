"""DimDet, famille « pigment » (v0.1, 22/12/2026) : cellules chargées de pigment brun (sidérophages et macrophages pigmentés, une
seule classe). x20 et x40 (NaN au-delà de 0,5 µm/px). Jaune-orangé (b*) dans les pixels sombres du noyau et de sa
couronne de 2,5 µm, au-dessus du voisinage à 4-8 µm : le safran et les globules rouges continuent hors de la cellule, un pigment
s'y arrête. Couleurs natives (Lab), pas les concentrations : la règle ne dépend pas de l'échelle.
  pigment_cell_dens (par mm² de tissu), pigment_cell_part (part des noyaux), pigment_q_med (b*·µm² par cellule pigmentée),
  pigment_polarite_med (0 autour du noyau, 1 d'un seul côté).
Cellule pigmentée : Q confiné > Q_MIN et teinte dans TEINTE. Seuils posés sur très peu d'exemples : à valider.
Contrôle : python test_pigment.py
"""
import cv2,numpy as np

from semis import etiquettes_noyaux, mesures_noyaux
from tampon import garder

Q_MIN, TEINTE, MPP_MAX = 1.0, (28.0, 100.0), 0.5


def pigment_noyaux(lab,ids,c,T,mpp):
    """par noyau (noyau + couronne 2,5 µm, pixels sombres) : Q = excès de b* cumulé (b*·µm²) ; R = polarité 0-1 de cet excès autour du centre du noyau ; pole = Q·R ; teinte."""
    from scipy import ndimage as ndi
    Ls,a_,b_=c[...,0]/2.55,c[...,1]-128,c[...,2]-128; big=int(lab.max())+1; de,(iy,ix)=ndi.distance_transform_edt(lab==0,return_indices=True); z=(de*mpp<=2.5)&T&(Ls<=np.median(Ls[T])-15); pr=lab[iy,ix][z]
    cnt=np.maximum(np.bincount(lab.ravel(),minlength=big),1); yy,xx=np.indices(lab.shape); th=np.arctan2(yy[z]-(np.bincount(lab.ravel(),yy.ravel(),minlength=big)/cnt)[pr],xx[z]-(np.bincount(lab.ravel(),xx.ravel(),minlength=big)/cnt)[pr]); O=[]
    for s in (5.,max(5.,float(np.median(b_[lab>0]))+15)):
        w=np.maximum(b_[z]-s,0); f=lambda v:np.bincount(pr,v,minlength=big)[ids]; q=f(w); r=np.hypot(f(w*np.cos(th)),f(w*np.sin(th))); O+=[q*mpp**2,np.where(q>0,r/np.maximum(q,1e-9),0),r*mpp**2,np.degrees(np.arctan2(f(w*b_[z]),f(w*a_[z])))]
    # confiné : seuil propre à chaque noyau = b* p90 du voisinage à 4-8 µm (safran, globules rouges), au moins 5
    dm=de*mpp; an=(dm>=4)&(dm<=8)&T; pa=lab[iy,ix][an]; bv=b_[an]; o=np.lexsort((bv,pa)); n=np.bincount(pa,minlength=big); deb=np.r_[0,np.cumsum(n)[:-1]]; s_=np.full(big,5.); k=n>=30; s_[k]=np.maximum(5.,bv[o][(deb+np.floor(.9*(n-1))).astype(int)[k]])
    w=np.maximum(b_[z]-s_[pr],0); f=lambda v:np.bincount(pr,v,minlength=big)[ids]; q=f(w); r=np.hypot(f(w*np.cos(th)),f(w*np.sin(th))); O+=[q*mpp**2,np.where(q>0,r/np.maximum(q,1e-9),0),s_[ids],np.degrees(np.arctan2(f(w*b_[z]),f(w*a_[z])))]
    return np.array(O).T


def cellules(norm, img, mpp, I0=None, d=None, ref_lame=None):
    """-> (pigmenté (n,), Q confiné, polarité) des noyaux de semis.mesures_noyaux, dans leur ordre."""
    d = norm.decompose(img, I0) if d is None else d
    def f():
        lab, tissu = etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
        ids = mesures_noyaux(norm, img, mpp, I0, d, ref_lame)["id"].astype(int)
        if not len(ids):
            return np.zeros(0, bool), np.zeros(0), np.zeros(0)
        P = pigment_noyaux(lab, ids, cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32), tissu, mpp)
        q, r, te = P[:, 8], P[:, 9], P[:, 11]
        return (q > Q_MIN) & (te >= TEINTE[0]) & (te <= TEINTE[1]), q, r
    return garder(d, ("_pigment", mpp, ref_lame), f)


def noms():
    return ["pigment_cell_dens", "pigment_cell_part", "pigment_q_med", "pigment_polarite_med"]


def pigment(norm, img, mpp, I0=None, d=None, ref_lame=None):
    f = {n: np.nan for n in noms()}
    d = norm.decompose(img, I0) if d is None else d
    t = float((np.asarray(d["T"]) > 0.05).sum()) * mpp * mpp / 1e6
    if mpp > MPP_MAX or t * 1e6 < 100 * mpp * mpp:
        return f
    k, q, r = cellules(norm, img, mpp, I0, d, ref_lame)
    f["pigment_cell_dens"] = float(k.sum() / t)
    if len(k):
        f["pigment_cell_part"] = float(k.mean())
    if k.any():
        f["pigment_q_med"], f["pigment_polarite_med"] = float(np.median(q[k])), float(np.median(r[k]))
    return f
