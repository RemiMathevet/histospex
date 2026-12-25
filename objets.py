"""DimDet « objets et graphe de relations » (v0.3, recherche ; 20/12/2026) : objets segmentés dans le patch, leurs formes,
et le graphe de leurs relations (contact, « entoure », emboîtement), plus la place des noyaux dans ce graphe.

Origine : après toutes les familles et les compartiments, l'identité du tissu explique encore +0,07 à +0,27 de l'espace
d'un encodeur (H-optimus-0) : il manque la forme des objets et leurs relations (glandes, follicules, nids, lobules).

Objets = composantes connexes (8-connexité) de chaque compartiment de compartiments.carte (vide, cellulaire, fibreux,
amorphe), d'aire ≥ π·(3 µm)². Noyaux = centres de semis.noyaux (v0.3 : détecteur noyaux.py v0.4,
vérifié sur vérité terrain).
Graphe : nœuds = objets ; arête si deux objets sont à ≤ 2 px (dilatation carrée) ; B « entouré » par A si ≥ 80 % de
l'anneau extérieur de B (2 px, hors bord d'image) est en A.
Dimensions :
  obj_<type>_densite (objets / mm²), obj_<type>_aire_med_um2, obj_<type>_solidite_med, obj_<type>_allongement_med
    (formes sur les objets qui ne touchent pas le bord) ;
  entoure_<A>_<B>_part : part des objets B intérieurs entourés par A (12 couples ordonnés) ;
  glandes_densite (vide entouré par cellulaire, par mm²), nids_densite (cellulaire entouré par fibreux, par mm²) ;
  graphe_degre_moy, graphe_degre_cv (voisins distincts par objet) ;
  noyaux_<type>_part (part des noyaux dans chaque compartiment), noyaux_bord_vide_part (BORD du noyau à ≤ 4 µm environ d'un vide : bordures ;
    v0.3, avant : centre à ≤ 4 µm).
v0.2 (identifier le compartiment à basse résolution, puis rétablir la résolution dedans) :
  fin_lumiere_<compartiment>_densite / aire_med_um2 / bordee_part : petites lumières (T lissé à 0,5 µm, rayon 1,5 à
    40 µm) rangées dans le compartiment qui les entoure ; « bordée » = noyaux sur ≥ 25 % de l'anneau de 3 µm ;
  fin_loge_<compartiment>_densite / aire_med_um2 : poches de tissu (20 à 3000 µm²) fermées surtout par des noyaux
    (follicules à colloïde, acinus, cryptes).
Limite v0.2 (GTEx x10, x20) : petites lumières bordées fréquentes dans tout compartiment cellulaire (acinus, cryptes,
sinusoïdes, fentes) ; follicules thyroïdiens pas encore vus en grandes loges (noyaux folliculaires trop espacés : la
poche de colloïde fuit vers le stroma entre deux noyaux).
Limite v0.1 (contrôle GTEx x10) : la carte des compartiments, lissée à 10 µm, fond les lumières étroites des cryptes
dans le compartiment cellulaire (côlon : 0 glande), et l'épithélium folliculaire à une couche n'est pas « cellulaire »
(thyroïde : colloïde entourée d'épithélium 0,06) ; à reprendre avec des compartiments plus fins.
Invariance D4 vérifiée par test_objets.py (à 1e-6 près depuis le détecteur noyaux.py ; 2 % avec celui de dims_determ).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops

from compartiments import NOMS_K, carte
from tampon import matiere
from semis import etiquettes_noyaux, noyaux

A_MIN_UM, RING_PX, ENTOURE_MIN, BORD_VIDE_UM = 3.0, 2, 0.8, 5.0   # 5 µm du vide lissé à 2 µm (T < 0,08) = 4 µm du vrai bord
FIN_K = (2, 3, 4)                                     # compartiments où l'on cherche les petits objets (pas le vide)
LUM_R_UM, LOGE_A_UM2, BORDURE_UM, BORDEE_MIN, BARRIERE_UM = (1.5, 40.0), (20.0, 3000.0), 3.0, 0.25, 1.5


def noms():
    t = list(NOMS_K.values())
    return ([f"obj_{k}_{m}" for k in t for m in ("densite", "aire_med_um2", "solidite_med", "allongement_med")]
            + [f"entoure_{a}_{b}_part" for a in t for b in t if a != b]
            + ["glandes_densite", "nids_densite", "graphe_degre_moy", "graphe_degre_cv"]
            + [f"noyaux_{k}_part" for k in t] + ["noyaux_bord_vide_part"]
            + [f"fin_lumiere_{NOMS_K[k]}_{m}" for k in FIN_K for m in ("densite", "aire_med_um2", "bordee_part")]
            + [f"fin_loge_{NOMS_K[k]}_{m}" for k in FIN_K for m in ("densite", "aire_med_um2")])


def fins(K, M, nm, mpp, aire_mm2):
    """Niveau fin (v0.2 : la carte grossière identifie le compartiment, on rétablit la résolution
    dedans) : petites lumières (M = tampon.matiere, lissé à 0,5 µm, < T_VIDE) et loges bordées de noyaux (poches de tissu fermées par le
    masque nucléaire dilaté de 1,5 µm), rangées dans le compartiment grossier qui les entoure ou les contient."""
    from compartiments import T_VIDE
    f = {}
    h, w = K.shape
    vide = ndi.gaussian_filter(M, max(0.5, 0.5 / mpp), mode="reflect") < T_VIDE
    noy_b = ndi.binary_dilation(nm, iterations=max(1, round(1.0 / mpp)))     # noyau élargi : bordure de lumière
    rb = max(1, round(BORDURE_UM / mpp))
    def anneau(m, r):
        return ndi.binary_dilation(m, structure=np.ones((2 * r + 1,) * 2)) & ~m
    # petites lumières
    lab, n = ndi.label(vide, structure=np.ones((3, 3)))
    amin, amax = np.pi * (LUM_R_UM[0] / mpp) ** 2, np.pi * (LUM_R_UM[1] / mpp) ** 2
    par = {k: [] for k in FIN_K}
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None or sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w:
            continue
        sl2 = tuple(slice(max(s.start - rb - 1, 0), s.stop + rb + 1) for s in sl)
        m = lab[sl2] == i
        a = int(m.sum())
        if not amin <= a <= amax:
            continue
        an = anneau(m, rb)
        ka = K[sl2][an]
        ka = ka[ka != 1]
        if len(ka) == 0:
            continue
        k = int(np.bincount(ka, minlength=5).argmax())
        if k in par:
            par[k].append((a * mpp ** 2, float(noy_b[sl2][an].mean())))
    for k in FIN_K:
        v = par[k]
        f[f"fin_lumiere_{NOMS_K[k]}_densite"] = len(v) / aire_mm2
        if v:
            f[f"fin_lumiere_{NOMS_K[k]}_aire_med_um2"] = float(np.median([a for a, _ in v]))
            f[f"fin_lumiere_{NOMS_K[k]}_bordee_part"] = float(np.mean([b >= BORDEE_MIN for _, b in v]))
    # loges bordées de noyaux : poches de tissu fermées par la barrière (noyaux élargis ∪ vide)
    barriere = ndi.binary_dilation(nm, iterations=max(1, round(BARRIERE_UM / mpp))) | vide
    lab, n = ndi.label(~barriere)
    amin, amax = LOGE_A_UM2[0] / mpp ** 2, LOGE_A_UM2[1] / mpp ** 2
    par = {k: [] for k in FIN_K}
    r2 = max(1, round(2.0 / mpp))
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None or sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w:
            continue
        sl2 = tuple(slice(max(s.start - r2 - 1, 0), s.stop + r2 + 1) for s in sl)
        m = lab[sl2] == i
        a = int(m.sum())
        if not amin <= a <= amax:
            continue
        if noy_b[sl2][anneau(m, r2)].mean() < 0.5:        # fermée surtout par des noyaux, pas par du vide
            continue
        k = int(np.bincount(K[sl2][m], minlength=5).argmax())
        if k in par:
            par[k].append(a * mpp ** 2)
    for k in FIN_K:
        f[f"fin_loge_{NOMS_K[k]}_densite"] = len(par[k]) / aire_mm2
        if par[k]:
            f[f"fin_loge_{NOMS_K[k]}_aire_med_um2"] = float(np.median(par[k]))
    return f


def objets(norm, img, mpp, I0=None, d=None, ref_lame=None):
    d = norm.decompose(img, I0) if d is None else d
    K = carte(norm, img, mpp, I0, d, ref_lame)
    h, w = K.shape
    aire_mm2 = h * w * (mpp / 1000) ** 2
    f = {n: np.nan for n in noms()}
    a_min = np.pi * (A_MIN_UM / mpp) ** 2
    lab = np.zeros((h, w), np.int32)
    typ, n = [0], 0
    for k in NOMS_K:
        l, m = ndi.label(K == k, structure=np.ones((3, 3)))
        if m:
            taille = np.bincount(l.ravel())
            garde = np.flatnonzero(taille >= a_min)
            garde = garde[garde > 0]
            nouv = np.zeros(m + 1, np.int32)
            nouv[garde] = np.arange(n + 1, n + 1 + len(garde))
            lab = np.where(nouv[l] > 0, nouv[l], lab)
            typ += [k] * len(garde)
            n += len(garde)
    typ = np.array(typ)
    if n == 0:
        return f
    props = regionprops(lab)
    bord = {r.label for r in props if r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] == h or r.bbox[3] == w}
    inter_img = np.zeros((h, w), bool)
    inter_img[1:-1, 1:-1] = True
    voisins = {r.label: set() for r in props}
    entoure = {}                                         # label -> type entourant (ou 0)
    for r in props:
        sl = tuple(slice(max(s.start - RING_PX - 1, 0), s.stop + RING_PX + 1) for s in r.slice)
        m = lab[sl] == r.label
        anneau = ndi.binary_dilation(m, structure=np.ones((2 * RING_PX + 1,) * 2)) & ~m
        v = lab[sl][anneau]
        voisins[r.label] = set(np.unique(v)) - {0, r.label}
        if r.label not in bord:
            va = v[inter_img[sl][anneau] & (v > 0)]
            if len(va):
                t_, c_ = np.unique(typ[va], return_counts=True)
                entoure[r.label] = int(t_[np.argmax(c_)]) if c_.max() >= ENTOURE_MIN * len(va) else 0
    for k, nom in NOMS_K.items():
        rk = [r for r in props if typ[r.label] == k]
        f[f"obj_{nom}_densite"] = len(rk) / aire_mm2
        ri = [r for r in rk if r.label not in bord]
        if ri:
            f[f"obj_{nom}_aire_med_um2"] = float(np.median([r.area for r in ri]) * mpp ** 2)
            f[f"obj_{nom}_solidite_med"] = float(np.median([r.solidity for r in ri]))
            f[f"obj_{nom}_allongement_med"] = float(np.median([r.axis_major_length / max(r.axis_minor_length, 1.0) for r in ri]))
    for ka, a in NOMS_K.items():
        for kb, b in NOMS_K.items():
            if ka != kb:
                lb = [l for l in entoure if typ[l] == kb]
                if lb:
                    f[f"entoure_{a}_{b}_part"] = float(np.mean([entoure[l] == ka for l in lb]))
    f["glandes_densite"] = sum(1 for l, t in entoure.items() if typ[l] == 1 and t == 2) / aire_mm2
    f["nids_densite"] = sum(1 for l, t in entoure.items() if typ[l] == 2 and t == 3) / aire_mm2
    deg = np.array([len(v) for v in voisins.values()], float)
    f["graphe_degre_moy"] = float(deg.mean())
    f["graphe_degre_cv"] = float(deg.std() / deg.mean()) if deg.mean() > 0 else np.nan
    from semis import masque_noyaux
    nm, _ = masque_noyaux(norm, img, mpp, I0, d, ref_lame)
    f.update(fins(K, np.asarray(matiere(d, mpp), float), nm, mpp, aire_mm2))
    c, _ = noyaux(norm, img, mpp, I0, d, ref_lame)
    if len(c):
        ci = np.clip(np.rint(c).astype(int), 0, [h - 1, w - 1])
        tn = K[ci[:, 0], ci[:, 1]]
        for k, nom in NOMS_K.items():
            f[f"noyaux_{nom}_part"] = float(np.mean(tn == k))
        dv = ndi.distance_transform_edt(K != 1) * mpp
        # depuis le bord du noyau (un noyau basal d'épithélium a son centre à 5-10 µm de la lumière) ; les étiquettes
        # suivent l'ordre des centres de semis.noyaux (np.unique)
        lab, _ = etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
        dmin = np.asarray(ndi.minimum(dv, lab, np.unique(lab)[1:]))
        f["noyaux_bord_vide_part"] = float(np.mean(dmin <= BORD_VIDE_UM)) if (K == 1).any() else 0.0
    return f
