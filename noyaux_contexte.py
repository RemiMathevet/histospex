"""DimDet « noyaux dans leur contexte » (v0.2, recherche ; 20/12/2026) : les mesures des noyaux segmentés rapportées à
leur compartiment, et la géométrie de chaque noyau par rapport à ce qui l'entoure.

Origine : la famille noyaux résume un patch par des médianes sur TOUS ses noyaux (épithéliaux,
fibroblastes, lymphocytes mêlés) ; rétablir la résolution dans le compartiment, et lire la place du noyau.
Noyaux = détecteur noyaux.py v0.4 (semis.etiquettes_noyaux, segmenter + mesures + types, en lecture seule) ;
compartiments = compartiments.carte ; x10 et plus fin (µm/px ≤ 1), NaN à x5.

Dimensions :
  ctxk_<cellulaire|fibreux|amorphe>_<mesure> : noyaux dont le centre tombe dans le compartiment (NaN si le compartiment
    couvre moins de 5 % du patch, ou moins de 5 noyaux) : dens_mm2 (par mm² de compartiment), diam_p50, ar_p50, aire_cv,
    hyper_p50, fusiforme_part, lympho_part ; µm/px ≤ 0,5 : chromatine_cv_p50, nucleole_part ;
  ctx_axe_fibres_cos2 : ⟨cos 2Δ⟩ entre l'axe des noyaux allongés (rapport d'axes ≥ 1,5) et le champ des fibres (tenseur
    de structure de E, ρ = 8 µm, noyaux effacés de E avant le calcul : sinon le bord du noyau oriente le champ sur son
    propre axe), là où le champ est cohérent (≥ 0,3) ; +1 alignés (fibroblastes, léiomyocytes), −1 en travers ;
    ctx_axe_fibres_aligne_part : part à moins de 20° ;
  ctx_polarite_lumiere_cos2 : ⟨cos 2Δ⟩ entre l'axe des noyaux allongés à ≤ 30 µm d'un vide et la direction du vide le
    plus proche ; +1 perpendiculaires au bord (épithélium cylindrique), −1 couchés le long du bord (endothélium) ;
    ctx_lumiere_dist_p50_um : distance médiane au vide de ces noyaux (noyaux basaux loin du bord) ;
  ctx_strates_p50, ctx_strates_p90 : couches de noyaux depuis un vide, en sauts de Delaunay (arêtes ≤ 2,5 × ppv médian)
    entre noyaux non lymphocytaires du compartiment cellulaire, depuis ceux qui bordent un vide ; 0 = unistratifié ;
  ctx_axes_voisins_cos2 : ⟨cos 2(θi − θj)⟩ entre voisins de Delaunay allongés (courant, faisceaux) ;
    ctx_palissade : part de ces paires parallèles (< 20°) ET côte à côte (lien à > 60° de l'axe, plus court que le grand
    axe : deux rangées de noyaux bout à bout ne font pas une palissade).
Regard réel (GTEx, 40 patchs × 10 tissus, x10 / x20, médianes) : axe contre fibres haut partout (0,6-0,9 ; artère
0,80 / 0,88) sauf le foie (0,41 / 0,34) ; témoin isotrope synthétique sans alignement (le noyau effacé n'oriente pas
le champ). Limites : polarité négative partout (−0,1 à −0,35 : le « vide » de la carte grossière mêle graisse, vaisseaux
et mucus des cellules caliciformes ; le côlon n'est pas positif) ; strates : le côlon compte la lamina propria
cellulaire (p90 7 / 5), le malpighien œsophagien 2,4 / 4,9 ; palissade ≈ 0 en tissu normal.
v0.2 : polarité, distance et strates rapportées aux LUMIÈRES de compartiments_fins (vide franc bordé de noyaux).
Regard v0.2 (mêmes 10 tissus) : polarité moins négative (côlon −0,19 → −0,05 à x20, prostate −0,13 → −0,05) mais pas
positive ; probablement les endothéliums couchés des lumières vasculaires sans hématies et les fentes encore prises
pour des lumières.
Invariance D4 vérifiée par test_noyaux_contexte.py (et témoin isotrope).
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import Delaunay, QhullError, cKDTree

import noyaux as NX
from compartiments import MIN_PART, NOMS_K, RHO_COH_UM, carte
from compartiments_fins import carte_fine
from semis import etiquettes_noyaux, mesures_noyaux
from tourbillons import champ

MESURES_K = ("dens_mm2", "diam_p50", "ar_p50", "aire_cv", "hyper_p50", "fusiforme_part", "lympho_part")
MESURES_K20 = ("chromatine_cv_p50", "nucleole_part")
CTX = ("ctx_axe_fibres_cos2", "ctx_axe_fibres_aligne_part", "ctx_polarite_lumiere_cos2", "ctx_lumiere_dist_p50_um",
       "ctx_strates_p50", "ctx_strates_p90", "ctx_axes_voisins_cos2", "ctx_palissade")
ALLONGE, COH_MIN, ALIGNE, LUMIERE_UM, N_MIN_K, EFFACE_UM = 1.5, 0.3, np.cos(2 * np.radians(20)), 30.0, 5, 2.0


def noms():
    return ([f"ctxk_{k}_{m}" for k in ("cellulaire", "fibreux", "amorphe") for m in MESURES_K + MESURES_K20] + list(CTX))


def _axe2(orient):
    """Axe du noyau (orientation de scikit-image, depuis l'axe des lignes) en angle doublé dans le repère col + i·ligne
    du champ des fibres : direction (col, ligne) = (sin o, cos o)."""
    return -np.exp(-2j * orient)


def par_zone(K, noms_k, kn, m, ty, mpp, min_part=MIN_PART):
    """Mesures des noyaux (m, types ty) de chaque zone k de la carte K, kn = zone de chaque noyau : -> {ctxk_<zone>_<mesure>}."""
    f = {}
    for k, nom in noms_k.items():
        if (K == k).mean() < min_part:
            continue
        s = kn == k
        f[f"ctxk_{nom}_dens_mm2"] = float(s.sum() / ((K == k).sum() * mpp * mpp / 1e6))
        if s.sum() < N_MIN_K:
            continue
        f[f"ctxk_{nom}_diam_p50"] = float(np.median(m["diam"][s]))
        f[f"ctxk_{nom}_ar_p50"] = float(np.median(m["ar"][s]))
        f[f"ctxk_{nom}_aire_cv"] = float(m["aire"][s].std() / m["aire"][s].mean())
        h = m["hyper"][s]
        f[f"ctxk_{nom}_hyper_p50"] = float(np.nanmedian(h)) if np.isfinite(h).any() else np.nan
        f[f"ctxk_{nom}_fusiforme_part"] = float(ty["fusiforme"][s].mean())
        f[f"ctxk_{nom}_lympho_part"] = float(ty["lympho"][s].mean())
        if mpp <= 0.5:
            f[f"ctxk_{nom}_chromatine_cv_p50"] = float(np.median(m["Hcv"][s]))
            f[f"ctxk_{nom}_nucleole_part"] = float(m["nucleole"][s].mean())
    return f


def noyaux_contexte(norm, img, mpp, I0=None, d=None, ref_lame=None):
    f = {n: np.nan for n in noms()}
    if mpp > 1.0:
        return f
    d = norm.decompose(img, I0) if d is None else d
    H, E, T = (np.asarray(d[c], float) for c in "HET")
    lab, tissu = etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
    if lab.max() == 0:
        return f
    m = mesures_noyaux(norm, img, mpp, I0, d, ref_lame)
    n = len(m["id"])
    if n == 0:
        return f
    ty = NX.types(m)
    cen = np.array(ndi.center_of_mass(np.ones_like(lab), lab, m["id"].astype(int))).reshape(-1, 2)
    ci = np.clip(np.rint(cen).astype(int), 0, np.array(lab.shape) - 1)
    K = carte(norm, img, mpp, I0, d, ref_lame)
    kn = K[ci[:, 0], ci[:, 1]]
    # 1. mesures par compartiment
    f.update(par_zone(K, {k: nom for k, nom in NOMS_K.items() if nom != "vide"}, kn, m, ty, mpp))
    al = m["ar"] >= ALLONGE
    a2 = _axe2(m["orient"])
    # 2. axe contre champ des fibres, noyaux effacés de E (convolution normalisée de E hors noyaux)
    if al.any():
        nm = ndi.binary_dilation(lab > 0, iterations=max(1, int(round(1.0 / mpp))))
        s_ = EFFACE_UM / mpp
        hors = (~nm).astype(float)
        Ef = np.where(nm, ndi.gaussian_filter(E * hors, s_) / np.maximum(ndi.gaussian_filter(hors, s_), 1e-6), E)
        z, coh = champ(Ef, max(0.7, 1 / mpp), RHO_COH_UM / mpp, np.ones_like(tissu))
        zc, cc = z[ci[:, 0], ci[:, 1]], coh[ci[:, 0], ci[:, 1]]
        s = al & (cc >= COH_MIN)
        if s.sum() >= 3:
            c2 = np.real(a2[s] * np.conj(zc[s] / cc[s]))
            f["ctx_axe_fibres_cos2"] = float(c2.mean())
            f["ctx_axe_fibres_aligne_part"] = float((c2 >= ALIGNE).mean())
    # 3. polarité contre la lumière la plus proche (v0.2 : lumière bordée de la carte fine ; v0.1 : tout le vide grossier,
    # graisse, vaisseaux et mucus compris, polarité négative partout), distance à la lumière
    vide = carte_fine(norm, img, mpp, I0, d, ref_lame) == 1
    if vide.any():
        dist, (iy, ix) = ndi.distance_transform_edt(~vide, return_indices=True)
        dv = dist[ci[:, 0], ci[:, 1]] * mpp
        proche = (dv <= LUMIERE_UM) & ~ty["lympho"]
        if proche.sum() >= 3:
            f["ctx_lumiere_dist_p50_um"] = float(np.median(dv[proche]))
        s = proche & al & (dv > 0)
        if s.sum() >= 3:
            vy, vx = iy[ci[s, 0], ci[s, 1]] - cen[s, 0], ix[ci[s, 0], ci[s, 1]] - cen[s, 1]
            v2 = np.exp(2j * np.arctan2(vy, vx))
            f["ctx_polarite_lumiere_cos2"] = float(np.real(a2[s] * np.conj(v2)).mean())
    # 4. graphe de Delaunay : strates depuis le vide, voisins allongés, palissade
    if n >= 4:
        p = cen * mpp
        ppv = float(np.median(cKDTree(p).query(p, 2)[0][:, 1]))
        try:
            tri = Delaunay(p).simplices
        except QhullError:
            tri = None
        if tri is not None:
            ar_ = np.unique(np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), 1), axis=0)
            ar_ = ar_[np.linalg.norm(p[ar_[:, 0]] - p[ar_[:, 1]], axis=1) <= 2.5 * ppv]
            if vide.any():
                cel = (kn == 2) & ~ty["lympho"]
                bord = cel & (dv <= np.maximum(1.5 * m["diam"], 6.0))
                if bord.any() and cel.sum() >= N_MIN_K:
                    rang = np.full(n, -1)
                    rang[bord] = 0
                    e = ar_[cel[ar_[:, 0]] & cel[ar_[:, 1]]]
                    front, r = np.flatnonzero(bord), 0
                    while len(front):
                        r += 1
                        nv = np.concatenate([e[np.isin(e[:, 0], front), 1], e[np.isin(e[:, 1], front), 0]])
                        nv = np.unique(nv[rang[nv] < 0])
                        rang[nv] = r
                        front = nv
                    rg = rang[rang >= 0]
                    f["ctx_strates_p50"], f["ctx_strates_p90"] = float(np.median(rg)), float(np.percentile(rg, 90))
            e = ar_[al[ar_[:, 0]] & al[ar_[:, 1]]]
            if len(e) >= 3:
                par = np.real(a2[e[:, 0]] * np.conj(a2[e[:, 1]]))
                f["ctx_axes_voisins_cos2"] = float(par.mean())
                lien = np.exp(2j * np.arctan2(cen[e[:, 1], 0] - cen[e[:, 0], 0], cen[e[:, 1], 1] - cen[e[:, 0], 1]))
                axe = a2[e[:, 0]] + a2[e[:, 1]]
                cote = np.real(axe / np.maximum(np.abs(axe), 1e-12) * np.conj(lien)) <= -0.5   # lien à > 60° de l'axe
                grand = m["diam"] * np.sqrt(m["ar"])                                          # grand axe ≈ Ø équivalent × √ar
                cote &= np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1) <= 0.5 * (grand[e[:, 0]] + grand[e[:, 1]])
                f["ctx_palissade"] = float(((par >= ALIGNE) & cote).mean())
    return f
