"""DimDet, famille « semis nucléaire » (v0.3, recherche ; 20/12/2026) : géométrie de la carte des centres des noyaux.

Origine : le parenchyme hépatique est un maillage régulier, la carte des noyaux y est « géométrique, presque
cristalline ». Le pavage par parois (pavage.py) voit mal les travées (cloisons sinusoïdales faibles) ; le semis des
noyaux se mesure sans paroi.

v0.2 : détecteur de noyaux.py v0.4 (vérifié sur vérité terrain NuInsSeg, MoNuSeg, PanNuke ; F1 0,70-0,78).

Points : centres (flottants) des noyaux de 6 à 400 µm², dans le tissu (T > 0,05) ; x5 : germes du détecteur.
Dimensions (NaN si moins de 10 points) :
  - semis_ppv_med_um, semis_ppv_cv : distance au plus proche voisin (un semis cristallin a un CV faible) ;
  - g(r), fonction de corrélation de paires, corrigée par l'autocorrélation du masque de tissu (forme quelconque) :
    semis_maille_um (r du premier pic après le trou), semis_g_pic (hauteur), semis_g_trou (g moyen sous ½ maille :
    exclusion entre noyaux), semis_g_oscillations (pics de g lissé, hauteur ≥ 1,1 et proéminence ≥ 0,15 : ordre à distance) ;
  - Delaunay (arêtes > 2,5 × ppv médian retirées), points intérieurs (hors enveloppe, à ≥ 1 ppv du bord d'image) :
    semis_psi6_med (ordre hexatique |⟨e^(6iθ)⟩| sur les voisins : 1 = réseau hexagonal, ≈ 0,3-0,4 = aléatoire),
    semis_voisins_6_part, semis_aire_cv (aires duales : ⅓ des triangles adjacents).
  - v0.3, x10 et plus fin : les mêmes mesures par population de noyaux semblables (noyaux.types) :
    semis_ronds_* (ni lymphocytaires ni fusiformes : hépatocytes, épithéliums), semis_fusiformes_*, semis_lymphos_* ;
    semis_x_lymphos_ronds_g10, semis_x_fusiformes_ronds_g10 : g croisé sous 10 µm (paires observées / attendues si les
    deux populations étaient semées indépendamment dans le masque ; > 1 = au contact des noyaux ronds) ;
  - sans détecteur (cristallo_H) : autocorrélation du champ H filtré à l'échelle
    des noyaux, corrigée par le masque : semisH_maille_um, semisH_pic (premier pic − creux), semisH_creux,
    semisH_oscillations, semisH_psi6_global (6e harmonique angulaire sur l'anneau de la maille).
Invariance D4 vérifiée par test_semis.py.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from scipy.spatial import Delaunay, QhullError, cKDTree

import dims_determ as DD
import noyaux as NX
from tampon import garder

DR_UM, R_MAX_UM, N_MIN = 1.0, 60.0, 10


MESURES = ("ppv_med_um", "ppv_cv", "maille_um", "g_pic", "g_trou", "g_oscillations", "psi6_med", "voisins_6_part", "aire_cv")
# v0.3 : semis par population de noyaux semblables (noyaux.types), x10 et plus fin ; le semis de tous les
# noyaux mélange des réseaux (hépatocytes et cellules des sinusoïdes) ; regard foie contre autres (600 patchs) : CV du
# plus proche voisin AUC 0,77 → 0,82 (x10) et 0,64 → 0,69 (x20) avec les seuls noyaux ronds ; ψ6 au hasard dans les deux
POPULATIONS = ("ronds", "fusiformes", "lymphos")
CROISES, R_CROISE_UM = (("lymphos", "ronds"), ("fusiformes", "ronds")), 10.0


def noms():
    return ([f"semis_{m}" for m in MESURES] + [f"semis_{q}_{m}" for q in POPULATIONS for m in MESURES]
            + [f"semis_x_{a}_{b}_g10" for a, b in CROISES]
            + ["semisH_maille_um", "semisH_pic", "semisH_creux", "semisH_oscillations", "semisH_psi6_global"])


def cristallo_H(H, tissu, mpp):
    """Cristallographie nucléaire SANS détecteur : autocorrélation du champ d'hématoxyline filtré à
    l'échelle des noyaux (DoG σ 2 / 4 µm), centré dans le tissu, normalisée par l'autocorrélation du masque
    (coefficient de corrélation à la distance r). Profil radial C(r) : creux (exclusion entre noyaux), premier pic
    (maille), oscillations (ordre à distance) ; |6e harmonique angulaire| de C sur l'anneau de la maille
    (réseau hexagonal d'un seul tenant → élevé ; plusieurs domaines ou désordre → faible ; invariant par rotation)."""
    h, w = H.shape
    x = ndi.gaussian_filter(H, 2 / mpp, mode="reflect") - ndi.gaussian_filter(H, 4 / mpp, mode="reflect")
    m = tissu.astype(float)
    x = np.where(tissu, x - x[tissu].mean(), 0)
    fx = lambda a: np.fft.rfft2(a, s=(2 * h, 2 * w))
    ac = lambda a, b: np.fft.fftshift(np.fft.irfft2(fx(a) * np.conj(fx(b)), s=(2 * h, 2 * w)))
    num, rec = ac(x, x), ac(m, m)
    var = (x ** 2).sum() / max(m.sum(), 1)
    C = np.where(rec > 0.2 * m.sum(), num / np.maximum(rec, 1e-9) / max(var, 1e-12), np.nan)
    oy, ox = np.indices(C.shape)
    rr, phi = np.hypot(oy - h, ox - w) * mpp, np.arctan2(oy - h, ox - w)
    bords = np.arange(0, min(R_MAX_UM, min(h, w) * mpp / 3) + DR_UM, DR_UM)
    ok = np.isfinite(C)
    cnt = np.histogram(rr[ok], bords)[0]
    prof = np.histogram(rr[ok], bords, weights=C[ok])[0] / np.maximum(cnt, 1)
    r = (bords[:-1] + bords[1:]) / 2
    f = {}
    creux = find_peaks(-prof)[0]
    if len(creux):
        i0 = creux[0]
        pics = [j for j in find_peaks(prof)[0] if j > i0]
        f["semisH_creux"] = float(prof[i0])
        if pics:
            j = pics[0]
            f["semisH_maille_um"], f["semisH_pic"] = float(r[j]), float(prof[j] - prof[i0])
            pl = ndi.gaussian_filter1d(prof[i0:], 1.0)
            f["semisH_oscillations"] = float(len(find_peaks(pl, prominence=0.02)[0]))
            an = ok & (np.abs(rr - r[j]) <= DR_UM)
            f["semisH_psi6_global"] = float(abs((C[an] * np.exp(6j * phi[an])).sum()) / max(np.abs(C[an]).sum(), 1e-12))
    return f


def etiquettes_noyaux(norm, img, mpp, I0=None, d=None, ref_lame=None):
    """-> (étiquettes des noyaux, masque de tissu T > 0,05). Détecteur de noyaux.py (v0.4, banc sur vérité terrain
    NuInsSeg, MoNuSeg, PanNuke), noyaux de 6 à 400 µm². x5 (µm/px > 1) : contour non résolu (comme noyaux.noyaux),
    disque du rayon du germe. ref_lame : niveau nucléaire de la lame (noyaux.niveau_patch), mesuré à x20, utilisé à tous les
    grossissements (noyaux.seuil_germes, v0.9)."""
    d = norm.decompose(img, I0) if d is None else d
    cle = ("_noyaux", mpp, ref_lame)
    if cle in d:                       # ponytail: cache dans d, objets demande la détection trois fois par patch
        return d[cle]
    H = np.asarray(d["H"], float)
    tissu = np.asarray(d["T"]) > 0.05
    lab, ws = np.zeros(H.shape, np.int32), None
    if tissu.sum() >= 100:
        rouge = DD.masque_hematies(img)
        if mpp > 1.0:
            c, ray, _ = NX.germes(NX.lisser(H, mpp), tissu & ~rouge, mpp, NX.seuil_germes(H, tissu, ref_lame, mpp))
            if len(c):
                mk = np.zeros(H.shape, np.int32)
                mk[c[:, 0], c[:, 1]] = np.arange(1, len(c) + 1)
                dist, (iy, ix) = ndi.distance_transform_edt(mk == 0, return_indices=True)
                proche = mk[iy, ix]
                lab = np.where(dist * mpp <= ray[proche - 1], proche, 0).astype(np.int32)
        else:
            lab, _, _, ws, _ = NX.segmentation(img, mpp, d, ref_lame)
        aire = np.bincount(lab.ravel(), minlength=lab.max() + 1) * mpp ** 2
        hors = (aire < NX.AIRE_UM2[0]) | (aire > NX.AIRE_UM2[1])
        hors[0] = True
        lab = np.where(hors[lab], 0, lab).astype(np.int32)
    d[cle] = (lab, tissu)
    d[("_bassins",) + cle[1:]] = ws
    return lab, tissu


def mesures_noyaux(norm, img, mpp, I0=None, d=None, ref_lame=None):
    """Mesures (noyaux.mesures) des étiquettes d'etiquettes_noyaux, partagées entre les familles."""
    d = norm.decompose(img, I0) if d is None else d
    lab, tissu = etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
    return garder(d, ("_mesures", mpp, ref_lame), lambda: NX.h_brut(NX.mesures(
        lab, *(np.asarray(d[c], float) for c in "HET"), tissu, mpp, ws=d[("_bassins", mpp, ref_lame)]), d))


def populations(norm, img, mpp, I0=None, d=None, ref_lame=None):
    """-> {population: centres (n, 2) px} des noyaux ronds (ni lymphocytaires ni fusiformes), fusiformes, lymphocytaires
    (noyaux.types) ; {} à x5 (contours non résolus)."""
    d = norm.decompose(img, I0) if d is None else d
    lab, tissu = etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
    if mpp > 1.0 or lab.max() == 0:
        return {}
    m = mesures_noyaux(norm, img, mpp, I0, d, ref_lame)
    if not len(m["id"]):
        return {}
    ty = NX.types(m)
    cen = np.array(ndi.center_of_mass(np.ones_like(lab), lab, m["id"].astype(int))).reshape(-1, 2)
    return {"ronds": cen[~ty["lympho"] & ~ty["fusiforme"]], "fusiformes": cen[ty["fusiforme"]], "lymphos": cen[ty["lympho"]]}


def masque_noyaux(norm, img, mpp, I0=None, d=None, ref_lame=None):
    """-> (masque des noyaux, masque de tissu)."""
    lab, tissu = etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
    return lab > 0, tissu


def noyaux(norm, img, mpp, I0=None, d=None, ref_lame=None):
    """-> (centres (n, 2) en px, flottants ; masque de tissu)."""
    lab, tissu = etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)
    ids = np.unique(lab)[1:]
    if not len(ids):
        return np.zeros((0, 2)), tissu
    return np.array(ndi.center_of_mass(np.ones_like(lab), lab, ids)).reshape(-1, 2), tissu


def _autocorrelation(tissu, mpp):
    """-> (recouvrement du masque avec lui-même décalé, en px ; norme du décalage en µm), par FFT."""
    h, w = tissu.shape
    F = np.fft.rfft2(tissu.astype(float), s=(2 * h, 2 * w))
    ac = np.fft.fftshift(np.fft.irfft2(F * np.conj(F), s=(2 * h, 2 * w)))
    oy, ox = np.indices(ac.shape)
    return ac, np.hypot(oy - h, ox - w) * mpp


def correlation_croisee(pa_um, pb_um, tissu, mpp, r_um):
    """g croisé moyen sous r_um : paires (a, b) observées / attendues si a et b étaient semés indépendamment au hasard dans
    le masque (λa λb × autocorrélation du masque sur le disque) ; > 1 = attraction (lymphocytes au contact des ronds)."""
    A = tissu.sum()
    if A == 0:
        return np.nan
    ac, rr = _autocorrelation(tissu, mpp)
    attendu = len(pa_um) * len(pb_um) * ac[rr <= r_um].sum() / A ** 2
    obs = sum(len(v) for v in cKDTree(pa_um).query_ball_tree(cKDTree(pb_um), r_um))
    return float(obs / attendu) if attendu > 0 else np.nan


def correlation_paires(p_um, tissu, mpp, r_max):
    """g(r) aux centres des anneaux de largeur DR_UM ; attente sous semis aléatoire dans le masque = λ² × somme de
    l'autocorrélation du masque sur l'anneau (calculée par FFT)."""
    m = tissu.astype(float)
    bords = np.arange(0, r_max + DR_UM, DR_UM)
    centres = (bords[:-1] + bords[1:]) / 2
    if m.sum() == 0:
        return centres, np.full(len(centres), np.nan)
    ac, rr = _autocorrelation(tissu, mpp)
    attendu = np.histogram(rr, bords, weights=ac)[0]                       # px² × px de décalage, par anneau
    n = len(p_um)
    lam = n / (m.sum() * mpp ** 2)
    attendu = attendu * mpp ** 4 * lam ** 2                                # paires ordonnées attendues
    paires = cKDTree(p_um).query_pairs(r_max, output_type="ndarray")
    dist = np.linalg.norm(p_um[paires[:, 0]] - p_um[paires[:, 1]], axis=1)
    obs = 2 * np.histogram(dist, bords)[0]
    g = np.where(attendu > 0, obs / np.maximum(attendu, 1e-12), np.nan)
    return centres, g


def semis(norm, img, mpp, I0=None, d=None, ref_lame=None):
    f = {k: np.nan for k in noms()}
    d = norm.decompose(img, I0) if d is None else d
    tis_H = np.asarray(d["T"]) > 0.05
    if tis_H.sum() >= 100:
        f.update(cristallo_H(np.asarray(d["H"], float), tis_H, mpp))
    c, tissu = noyaux(norm, img, mpp, I0, d, ref_lame)
    f.update(statistiques(c, tissu, mpp, "semis_"))
    pop = populations(norm, img, mpp, I0, d, ref_lame)
    for q, cq in pop.items():
        f.update(statistiques(cq, tissu, mpp, f"semis_{q}_"))
    for a, b in CROISES:
        if a in pop and len(pop[a]) >= 3 and len(pop[b]) >= 3:
            f[f"semis_x_{a}_{b}_g10"] = correlation_croisee(pop[a] * mpp, pop[b] * mpp, tissu, mpp, R_CROISE_UM)
    return f


def statistiques(c, tissu, mpp, pre):
    """Mesures du semis des centres c (px) dans le masque ; NaN sous N_MIN points."""
    f = {}
    if len(c) < N_MIN:
        return f
    h, w = tissu.shape
    p = c * mpp
    dd = cKDTree(p).query(p, 2)[0][:, 1]
    ppv = float(np.median(dd))
    f[f"{pre}ppv_med_um"] = ppv
    f[f"{pre}ppv_cv"] = float(dd.std() / dd.mean()) if dd.mean() > 0 else np.nan
    r_max = min(R_MAX_UM, min(h, w) * mpp / 3)
    if r_max >= 3 * DR_UM:
        r, g = correlation_paires(p, tissu, mpp, r_max)
        ok = np.isfinite(g)
        r, g = r[ok], g[ok]
        fen = (r > 0.5 * ppv) & (r < 2.5 * ppv)
        if fen.any():
            i = np.flatnonzero(fen)[np.argmax(g[fen])]
            f[f"{pre}maille_um"], f[f"{pre}g_pic"] = float(r[i]), float(g[i])
            trou = r < 0.5 * r[i]
            f[f"{pre}g_trou"] = float(g[trou].mean()) if trou.any() else np.nan
            gl = ndi.gaussian_filter1d(g[r > 0.5 * r[i]], 1.5)       # anneaux de 1 µm : g bruité sans lissage
            f[f"{pre}g_oscillations"] = float(len(find_peaks(gl, height=1.1, prominence=0.15)[0]))
    if len(p) >= 4:
        try:
            tri = Delaunay(p)
        except QhullError:
            tri = None
        if tri is not None:
            s = tri.simplices
            long_ = lambda a, b: np.linalg.norm(p[s[:, a]] - p[s[:, b]], axis=1)
            s = s[np.maximum.reduce([long_(0, 1), long_(1, 2), long_(0, 2)]) <= 2.5 * ppv]
            if len(s):
                voisins = [set() for _ in range(len(p))]
                aire = np.zeros(len(p))
                u, v = p[s[:, 1]] - p[s[:, 0]], p[s[:, 2]] - p[s[:, 0]]            # np.cross en 2D n'existe plus depuis numpy 2.5
                a_tri = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
                for k in range(3):
                    np.add.at(aire, s[:, k], a_tri / 3)
                    for j in range(3):
                        if j != k:
                            for a, b in zip(s[:, k], s[:, j]):
                                voisins[a].add(b)
                coque = set(np.unique(tri.convex_hull))
                marge = ppv / mpp
                inter = [i for i in range(len(p)) if i not in coque and len(voisins[i]) >= 3
                         and marge <= c[i, 0] <= h - 1 - marge and marge <= c[i, 1] <= w - 1 - marge]
                if len(inter) >= 3:
                    psi = []
                    for i in inter:
                        v = p[list(voisins[i])] - p[i]
                        psi.append(abs(np.exp(6j * np.arctan2(v[:, 0], v[:, 1])).mean()))
                    f[f"{pre}psi6_med"] = float(np.median(psi))
                    f[f"{pre}voisins_6_part"] = float(np.mean([len(voisins[i]) == 6 for i in inter]))
                    a = aire[inter]
                    f[f"{pre}aire_cv"] = float(a.std() / a.mean()) if a.mean() > 0 else np.nan
    return f
