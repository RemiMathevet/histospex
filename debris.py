"""DimDet « débris nucléaires » (v0.2, recherche ; 20/12/2026) : caryorrhexie, à part de la famille noyaux. La famille noyaux ne peut pas voir les débris : son détecteur ne garde que les objets ≥ 6 µm² (rayons 2-8 µm)
et ne mesure les mottes de chromatine qu'à l'intérieur des noyaux ; un grain de caryorrhexie fait ~1-3 µm.

Débris = petites taches de H plus petites qu'un disque de 1,5 µm de rayon : résidu « top-hat » de H (H − ouverture de H
par ce disque), rapporté au p99,5 de H du tissu (les nœuds syncytiaux et les noyaux donnent la référence de noirceur du
champ), hors noyaux segmentés (semis.etiquettes_noyaux, dilatés de 1 µm), hors hématies, dans le tissu (T > 0,05).
Tache = composante du résidu ≥ SEUIL_TACHE, de 0,3 à 6 µm², plus les petits noyaux ronds isolés (PETIT_UM2, v0.2).
µm/px ≤ 0,3 (x40) pour les taches ; NaN sinon.
Dimensions :
  debris_taches_dens   : taches par 1000 µm² de zone ;
  debris_tophat_p999   : 99,9e centile du résidu dans la zone ;
  debris_amas          : part des taches qui ont ≥ 2 autres taches à ≤ 5 µm (poussière groupée) ;
  debris_pres_hematies : part des taches à ≤ 3 µm d'une hématie (caryorrhexie vasculo-stromale) ;
  debris_hematies_part : part d'hématies dans le tissu (µm/px ≤ 1).

Limite, à lire comme un échec documenté : contre des grains pointés à la main (jeu interne de placenta HES, x40), aucun détecteur de
grains essayé (LoG fin, composantes sombres, top-hat, classifieurs appris) ne retrouve les clics. debris_taches_dens, _tophat_p999 et
_amas mesurent la texture fine du stroma, pas ses grains ; debris_hematies_part suit la perte de vaisseaux.
Invariance D4 vérifiée par test_debris.py.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import dims_determ as DD
import noyaux as NX
from semis import etiquettes_noyaux, mesures_noyaux

R_TACHE_UM, SEUIL_TACHE, AIRE_UM2, AMAS_UM, PRES_UM, MPP_MAX = 1.5, 0.2, (0.3, 6.0), 5.0, 3.0, 0.3
# v0.2 : un noyau segmenté de 6 à 10 µm², sans contact, plein (solidité ≥ 0,9) est aussi un grain candidat. Fragment
# dense, noyau pycnotique ou d'érythroblaste : le détecteur ne peut pas trancher, d'où le réglage ici.
PETIT_UM2 = 10.0


def noms():
    return ["debris_taches_dens", "debris_tophat_p999", "debris_amas", "debris_pres_hematies", "debris_hematies_part"]


def _disque(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def taches(norm, img, mpp, I0=None, d=None, ref_lame=None):
    """-> (centres (n, 2) px des taches, résidu top-hat relatif, zone de mesure, masque des hématies)."""
    d = norm.decompose(img, I0) if d is None else d
    H, T = np.asarray(d["H"], float), np.asarray(d["T"], float)
    Hs = ndi.gaussian_filter(H, max(0.7, 0.18 / mpp))
    tissu = T > 0.05
    ref = float(np.percentile(Hs[tissu], 99.5)) if tissu.sum() >= 100 else 1.0
    lab, tis_n = etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
    rouge = DD.masque_hematies(img)
    zone = tissu & ~ndi.binary_dilation(lab > 0, iterations=max(1, int(round(1.0 / mpp)))) & ~rouge
    th = (Hs - ndi.grey_opening(Hs, footprint=_disque(int(round(R_TACHE_UM / mpp))))) / max(ref, 1e-6)
    cl, n = ndi.label((th >= SEUIL_TACHE) & zone)
    c = np.zeros((0, 2))
    if n:
        aire = np.bincount(cl.ravel())[1:] * mpp * mpp
        ids = np.flatnonzero((aire >= AIRE_UM2[0]) & (aire <= AIRE_UM2[1])) + 1
        c = np.array(ndi.center_of_mass(np.ones_like(cl), cl, ids)).reshape(-1, 2)
    if lab.max():                    # petits noyaux ronds isolés : grains candidats aussi (voir PETIT_UM2)
        m = mesures_noyaux(norm, img, mpp, I0, d, ref_lame)
        pt = m["id"][(m["aire"] < PETIT_UM2) & (m["contact"] == 0) & (m["sol"] >= 0.9)].astype(int)
        if len(pt):
            c = np.vstack([c, np.array(ndi.center_of_mass(np.ones_like(lab), lab, pt)).reshape(-1, 2)])
    return c, th, zone, rouge


def debris(norm, img, mpp, I0=None, d=None, ref_lame=None):
    f = {k: np.nan for k in noms()}
    if mpp > 1.0:
        return f
    d = norm.decompose(img, I0) if d is None else d
    T = np.asarray(d["T"], float)
    tissu = T > 0.05
    if tissu.sum() < 100:
        return f
    rouge = DD.masque_hematies(img)
    f["debris_hematies_part"] = float(rouge[tissu].mean())
    if mpp > MPP_MAX:
        return f
    c, th, zone, rouge = taches(norm, img, mpp, I0, d, ref_lame)
    a = zone.sum() * mpp * mpp
    if a < 300:
        return f
    f["debris_taches_dens"] = len(c) / a * 1000
    f["debris_tophat_p999"] = float(np.percentile(th[zone], 99.9))
    if len(c) >= 3:
        k = np.array([len(v) - 1 for v in cKDTree(c * mpp).query_ball_point(c * mpp, AMAS_UM)])
        f["debris_amas"] = float((k >= 2).mean())
    if len(c):
        pres = ndi.distance_transform_edt(~rouge) * mpp <= PRES_UM
        ci = np.clip(np.rint(c).astype(int), 0, np.array(zone.shape) - 1)
        f["debris_pres_hematies"] = float(pres[ci[:, 0], ci[:, 1]].mean())
    return f
