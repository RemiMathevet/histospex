"""DimDet par compartiments (v0.2, recherche ; 20/12/2026) : segmenter d'abord le patch en compartiments
déterministes, puis mesurer chaque compartiment à part, avec la composition et les contacts entre compartiments.

Origine : les DimDet moyennent sur tout le patch et mélangent épithélium, stroma, graisse et lumières ; l'identité du
tissu explique encore +0,08 à +0,29 de l'espace ho0 au-delà de toutes les familles.

Carte (une étiquette par pixel), caractéristiques lissées à l'échelle des cellules :
  1 vide       : T lissé (σ 2 µm) < 0,15 (lumières, graisse, fentes) ;
  2 cellulaire : part de surface nucléaire lissée (σ = SIGMA_NOY_UM) ≥ SEUIL_NOY (épithéliums, lymphoïde, nids) ;
  3 fibreux    : reste du tissu, cohérence d'orientation du canal E (ρ = 8 µm) ≥ SEUIL_COH et énergie de détail de E
                 (σ 1 µm, lissée sur ρ) ≥ energie.ENERGIE_BASSE (collagène, muscle ; pas la colloïde striée par le couteau) ;
  4 amorphe    : reste du tissu (cytoplasmes peu nucléés, colloïde, hyalin, matrice homogène).
Détecteur de noyaux = semis.masque_noyaux (noyaux.py, vérifié sur vérité terrain).
Dimensions :
  comp_<k>_part (4) ; contact_<a>_<b>_mm (longueur de frontière entre deux compartiments, mm par mm², 6 paires) ;
  <cellulaire|fibreux|amorphe>__<dim> : les 54 DimDet de dims_determ.regions() calculées dans le compartiment
  (NaN si le compartiment couvre moins de MIN_PART du patch).
Invariance D4 vérifiée par test_compartiments.py. Les 54 héritées lisent aussi les noyaux de noyaux.py depuis le 22/12/2026.
"""
import numpy as np
from scipy import ndimage as ndi

import dims_determ as DD
from semis import etiquettes_noyaux, masque_noyaux
from energie import ENERGIE_BASSE, _energie
from tampon import flou, garder, lisse, matiere
from tourbillons import champ

NOMS_K = {1: "vide", 2: "cellulaire", 3: "fibreux", 4: "amorphe"}
MESURES_K = (2, 3, 4)
# SEUIL_NOY v0.2 : 0,2 → 0,13 (masques de noyaux.py ~0,7× plus serrés que ceux de dims_determ) : même part cellulaire
# moyenne du tissu (0,15) sur 600 patchs GTEx x10 / x20, corrélation 0,75 avec l'ancienne carte
SIGMA_NOY_UM, SEUIL_NOY, RHO_COH_UM, SEUIL_COH, T_VIDE, MIN_PART = 10.0, 0.13, 8.0, 0.35, 0.08, 0.05
# T_VIDE, à l'échelle commune : 0,15 classait vide une part du tissu des HES pâles,
# 0,08 n'en perd pas et prend tout le verre


_NR = None


def noms_regions():
    global _NR
    if _NR is None:
        import chroma
        S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
        S /= np.linalg.norm(S, axis=0)
        I0 = np.array([240., 240., 240.])
        norm = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
        od = np.zeros((64, 64, 3)) + 0.35 * S[:, 1]
        od[20:26, 20:26] = 0.9 * S[:, 0]
        img = np.clip(I0 * 10.0 ** -od, 0, 255).astype(np.uint8)
        _NR = tuple(sorted(DD.regions(norm, img, np.ones((64, 64), int), mpp=0.5, I0=I0)[1]))
    return list(_NR)


def noms():
    nr = noms_regions()
    paires = [(a, b) for a in NOMS_K for b in NOMS_K if a < b]
    return ([f"comp_{NOMS_K[k]}_part" for k in NOMS_K] + [f"contact_{NOMS_K[a]}_{NOMS_K[b]}_mm" for a, b in paires]
            + [f"{NOMS_K[k]}__{n}" for k in MESURES_K for n in nr])


def carte(norm, img, mpp, I0=None, d=None, ref_lame=None):
    d = norm.decompose(img, I0) if d is None else d
    return garder(d, ("_carte", mpp, ref_lame), lambda: _carte(norm, img, mpp, I0, d, ref_lame))


def _carte(norm, img, mpp, I0, d, ref_lame):
    T, E = np.asarray(d["T"], float), np.asarray(d["E"], float)
    nm, _ = masque_noyaux(norm, img, mpp, I0, d, ref_lame)
    tissu = lisse(np.asarray(matiere(d, mpp), float), max(0.7, 2 / mpp), d) >= T_VIDE
    fn = flou(nm, SIGMA_NOY_UM / mpp)
    # éosine seule : lire E + S sur l'HES étend « fibreux » sans rien apporter aux sondes essayées ;
    # le safran est lu par tourbillons, courbure, couplage, polarite, anneaux
    _, coh = champ(E, max(0.7, 1 / mpp), RHO_COH_UM / mpp, np.ones_like(tissu), d)
    # orienté ET texturé : la colloïde striée par le couteau est cohérente mais sans énergie de détail
    en = flou(_energie(E, max(0.7, 1 / mpp), d), RHO_COH_UM / mpp)
    k = np.full(T.shape, 4, np.int32)
    k[tissu & (coh >= SEUIL_COH) & (en >= ENERGIE_BASSE)] = 3
    k[tissu & (fn >= SEUIL_NOY)] = 2
    k[~tissu] = 1
    return k


def compartiments(norm, img, mpp, I0=None, d=None, ref_lame=None):
    d = norm.decompose(img, I0) if d is None else d
    k = carte(norm, img, mpp, I0, d, ref_lame)
    h, w = k.shape
    aire_mm2 = h * w * (mpp / 1000) ** 2
    f = {n: np.nan for n in noms()}
    for i, nom in NOMS_K.items():
        f[f"comp_{nom}_part"] = float((k == i).mean())
    for a in NOMS_K:
        for b in NOMS_K:
            if a < b:
                n = (((k[:, 1:] == a) & (k[:, :-1] == b)) | ((k[:, 1:] == b) & (k[:, :-1] == a))).sum() \
                    + (((k[1:] == a) & (k[:-1] == b)) | ((k[1:] == b) & (k[:-1] == a))).sum()
                f[f"contact_{NOMS_K[a]}_{NOMS_K[b]}_mm"] = float(n * mpp / 1000 / aire_mm2)
    lab = np.where(np.isin(k, MESURES_K) & (np.bincount(k.ravel(), minlength=5)[k] >= MIN_PART * k.size), k, 0)
    if lab.any():
        for i, v in DD.regions(norm, img, lab, mpp=mpp, I0=I0, d=d, noyaux=etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)[0]).items():
            for n, x in v.items():
                f[f"{NOMS_K[i]}__{n}"] = float(x)
    return f
