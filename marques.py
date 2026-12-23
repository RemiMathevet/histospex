"""DimDet, famille « marques nucléaires » (v0.1, recherche ; 21/12/2026) : deux noyaux voisins se ressemblent-ils plus que
deux noyaux pris au hasard dans le champ ?

Le semis (semis.py) dit où sont les noyaux, noyaux.types les range en classes ; ici les mesures continues de chaque noyau
(noyaux.mesures) sont les MARQUES d'un processus ponctuel. Variogramme normalisé de la marque m, paires de noyaux dont la
distance tombe dans la bande b :
    γ_m(b) = moyenne_{d_ij ∈ b} (m_i − m_j)² / (2 Var(m))
≈ 1 : marques distribuées au hasard sur les positions ; < 1 : voisins semblables (populations homogènes juxtaposées,
maturation par territoires) ; > 1 : voisins différents (mélange intime, lymphocytes entre de grandes cellules). Une même
distribution de tailles et un même semis peuvent donner des γ opposés. Pas de correction de bord : γ est une moyenne sur
des paires, pas une densité.
Marques : diam (log du diamètre équivalent), hyper (H moyen du noyau / H du fond du patch), ar (log du rapport d'axes), à
x10 et plus fin ; chromatine (CV de H dans le noyau) à x20 et plus fin, comme dans noyaux.py. Bandes : 0-12, 12-25,
25-50 µm. Support : NaN sous N_MIN noyaux ou P_MIN paires dans la bande (absence ≠ 0).
Invariance D4 (distances et marques invariantes) vérifiée par test_marques.py.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import noyaux as NX
import semis as SM

BANDES_UM = ((0.0, 12.0), (12.0, 25.0), (25.0, 50.0))
MARQUES_X10, MARQUES_X20 = ("diam", "hyper", "ar"), ("chromatine",)
N_MIN, P_MIN = 15, 20     # 30 / 50 laissait 98 % des tuiles x10 de décidue vides (16 noyaux dans 224 µm de décidue lâche)


def noms():
    return [f"marque_{m}_g{b:g}" for m in MARQUES_X10 + MARQUES_X20 for _, b in BANDES_UM]


def variogramme(c_um, v, bandes=BANDES_UM):
    """Positions (n, 2) en µm, marque (n,) -> [γ par bande], NaN si le support manque."""
    ok = np.isfinite(v)
    c_um, v = c_um[ok], v[ok]
    out = [np.nan] * len(bandes)
    if len(v) < N_MIN or np.var(v) <= 1e-12:
        return out
    p = cKDTree(c_um).query_pairs(bandes[-1][1], output_type="ndarray")
    if not len(p):
        return out
    d = np.hypot(*(c_um[p[:, 0]] - c_um[p[:, 1]]).T)
    dv2 = (v[p[:, 0]] - v[p[:, 1]]) ** 2
    for k, (a, b) in enumerate(bandes):
        m = (d >= a) & (d < b)
        if m.sum() >= P_MIN:
            out[k] = float(dv2[m].mean() / (2 * np.var(v)))
    return out


def marques(norm, img, mpp, I0=None, d=None, ref_lame=None):
    f = {n: np.nan for n in noms()}
    if mpp > 1.0:                                        # x5 : contours non résolus (comme noyaux.py)
        return f
    d = norm.decompose(img, I0) if d is None else d
    lab, tissu = SM.etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
    if lab.max() == 0:
        return f
    m = SM.mesures_noyaux(norm, img, mpp, I0, d, ref_lame)
    if len(m["id"]) < N_MIN:
        return f
    c = np.array(ndi.center_of_mass(np.ones_like(lab), lab, m["id"].astype(int))).reshape(-1, 2) * mpp
    V = {"diam": np.log(m["diam"]), "hyper": m["hyper"], "ar": np.log(m["ar"]), "chromatine": m["Hcv"]}
    for nom in MARQUES_X10 + (MARQUES_X20 if mpp <= 0.5 else ()):
        for (_, b), g in zip(BANDES_UM, variogramme(c, np.asarray(V[nom], float))):
            f[f"marque_{nom}_g{b:g}"] = g
    return f
