"""DimDet, famille « anneaux » (v0.1, recherche) : objets ronds à centre distinct — glandes et tubes (lumière claire
bordée), alvéoles, adipocytes, follicules (centre rose), glomérules — et couronnes de noyaux.

Cartes : décomposition CHROMA de la lame (H, E, T) ; pâleur W = −T. Toutes en z ROBUSTES DU PATCH (médiane, MAD), pour
ne pas dépendre de l'intensité de la coloration (seuils relatifs : un patch rempli d'anneaux décale ses médianes, limite
connue de la v0.1).
Pour chaque rayon physique R (RAYONS_UM, gardé si 3 px ≤ R ≤ 1/4 du patch) :
  - blobs_<clairs|roses|sombres>_<R>um : densité (par mm²) des maxima du laplacien de gaussienne normalisé (σ = R/√2) sur
    W, E, H, au-dessus de 1 (unités z), comptés seulement si R est un maximum d'échelle (réponse ≥ rayons voisins) ; les
    centres d'anneaux, eux, sont tous les maxima à R (le centre clair d'un anneau a sa meilleure échelle vers 0,6 R) ;
  - anneaux_<clair|rose>_<R>um : centres clairs (W) ou roses (E) dont le BORD (0,8-1,25 R) est plus sombre en H que le
    CENTRE (0-0,5 R) de plus de 0,5, sur au moins 60 % de 16 secteurs ;
  - couronne_nucleaire_<R>um : anneaux clairs dont le bord est riche en H (> 1) et plus que le DEHORS (1,6-2 R).
  - couronne_safran_<R>um (22/12, HES ; NaN sur une H&E) : centres clairs cerclés de S (> 1, plus que le dehors, sur au
    moins 60 % du pourtour) : vaisseau ou canal gainé de collagène.
Synthèse : anneaux_couverture_med, anneaux_contraste_med (sur tous les anneaux retenus), concentricite_couches (nombre
de couches sombres successives du profil radial jusqu'à 3 R : moyenne par rayon, maximum sur les rayons).
Invariance D4 attendue (laplacien isotrope, voisinage carré, 16 angles) : vérifiée par test_anneaux.py.
"""
import warnings

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from tampon import dct, log_gauss, safran

RAYONS_UM = (5, 10, 20, 40, 80, 160)
R_MIN_PX, R_MAX_FRAC, N_ANG = 3.0, 0.25, 16
ZONES = {"centre": (0.0, 0.5), "bord": (0.8, 1.25), "dehors": (1.6, 2.0)}  # en multiples de R
SEUIL_BLOB, SEUIL_CENTRE, SEUIL_CONTRASTE, COUV_MIN = 1.0, 0.5, 0.5, 0.6
NOMS_PAR_R = ("blobs_clairs", "blobs_roses", "blobs_sombres", "anneaux_clair", "anneaux_rose", "couronne_nucleaire", "couronne_safran")
SYNTHESE = ("anneaux_couverture_med", "anneaux_contraste_med", "concentricite_couches")


def noms():
    return [f"{n}_{r}um" for r in RAYONS_UM for n in NOMS_PAR_R] + list(SYNTHESE)


def _z(x):
    """z robuste du patch ; écart plancher = 5 % de l'étendue p1-p99 (un patch presque uni ne gonfle pas son bruit)."""
    med = np.median(x)
    ec = max(1.4826 * np.median(np.abs(x - med)), 0.05 * (np.percentile(x, 99) - np.percentile(x, 1)))
    return (x - med) / (ec + 1e-6)


def bilineaire(z, y, x):
    """ndi.map_coordinates(z, [y, x], order=1, mode="constant", cval=nan) : NaN hors de l'image."""
    h, w = z.shape
    v = np.full(y.shape, np.nan)
    s = (y >= 0) & (x >= 0) & (y <= h - 1) & (x <= w - 1)
    y, x = y[s], x[s]
    i, j = np.minimum(y.astype(np.intp), h - 2), np.minimum(x.astype(np.intp), w - 2)
    ty, tx, q, r = y - i, x - j, i * w + j, z.ravel()
    v[s] = (1 - ty) * ((1 - tx) * r[q] + tx * r[q + 1]) + ty * ((1 - tx) * r[q + w] + tx * r[q + w + 1])
    return v


def _lire(z, c, rs):
    """Valeurs de z aux points (rayon × angle) autour des centres c (n, 2) ; NaN hors image. -> (n, len(rs), N_ANG)."""
    ang = np.arange(N_ANG) * 2 * np.pi / N_ANG
    yy = c[:, 0, None, None] + np.outer(rs, np.sin(ang))[None]
    xx = c[:, 1, None, None] + np.outer(rs, np.cos(ang))[None]
    return bilineaire(z, yy, xx)


def anneaux(norm, img, mpp, I0=None, d=None):
    d = norm.decompose(img, I0) if d is None else d
    zH, zE, zW = _z(d["H"]), _z(d["E"]), _z(-d["T"])
    zS = _z(d["S"]) if safran(d) else None
    h, w = zH.shape
    aire_mm2 = h * w * (mpp / 1000) ** 2
    f = {n: np.nan for n in noms()}
    couv_tous, contr_tous, couches = [], [], {}  # couches : rayon -> nombres de couches par anneau
    rayons = [r for r in RAYONS_UM if R_MIN_PX <= r / mpp <= R_MAX_FRAC * min(h, w)]
    cartes = {"clairs": zW, "roses": zE, "sombres": zH}
    # laplacien normalisé à chaque rayon gardé ; sélection d'échelle : un blob n'est retenu à R que si sa réponse y dépasse
    # celle des rayons voisins au même endroit (sinon, de faux petits blobs naissent dans les grands centres clairs)
    LOG = {}
    for nom, z in cartes.items():
        Z = dct(z)
        LOG[nom] = {r: -((r / mpp / np.sqrt(2)) ** 2) * log_gauss(z, r / mpp / np.sqrt(2), Z) for r in rayons}
    for i, Rum in enumerate(rayons):
        R = Rum / mpp
        t = f"{Rum}um"
        centres = {}
        for nom in cartes:
            L = LOG[nom][Rum]
            pk = (L == ndi.maximum_filter(L, size=2 * int(R) + 1, mode="reflect")) & (L > SEUIL_BLOB)
            centres[nom] = np.argwhere(pk).astype(float)              # candidats centres d'anneaux : tous les maxima à R
            sel = pk.copy()                                           # comptes de blobs : maximum d'échelle seulement
            for j in (i - 1, i + 1):
                if 0 <= j < len(rayons):
                    sel &= L >= LOG[nom][rayons[j]]
            f[f"blobs_{nom}_{t}"] = float(sel.sum()) / aire_mm2
        f[f"couronne_nucleaire_{t}"] = 0.0
        f[f"couronne_safran_{t}"] = np.nan if zS is None else 0.0
        for nom, cles, zc in (("clair", "clairs", zW), ("rose", "roses", zE)):
            c = centres[cles]
            if not len(c):
                f[f"anneaux_{nom}_{t}"] = 0.0
                continue
            Pc = _lire(zc, c, np.linspace(*ZONES["centre"], 3) * R)

            def bordes(z):
                """-> (anneaux dont le bord porte plus de z que le centre, couverture du pourtour, z au centre, au bord, dehors)"""
                P = {k: _lire(z, c, np.linspace(a, b, 3) * R) for k, (a, b) in ZONES.items()}
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    hc, hb, hd = (np.nanmean(P[k], (1, 2)) for k in ("centre", "bord", "dehors"))
                    valide = np.isfinite(P["bord"]).mean((1, 2)) >= 0.75
                    couv = (np.nanmax(P["bord"], 1) - hc[:, None] > SEUIL_CONTRASTE).mean(1)
                    return (valide & (np.nanmean(Pc, (1, 2)) > SEUIL_CENTRE) & (hb - hc > SEUIL_CONTRASTE) & (couv >= COUV_MIN),
                            couv, hc, hb, hd)
            ok, couv, hc, hb, hd = bordes(zH)
            if nom == "clair" and zS is not None:           # vide cerclé de collagène, noyaux ou non (vaisseau, canal)
                okS, _, _, sb, sd = bordes(zS)
                f[f"couronne_safran_{t}"] = float((okS & (sb > 1.0) & (sb > sd + 0.3)).sum()) / aire_mm2
            f[f"anneaux_{nom}_{t}"] = float(ok.sum()) / aire_mm2
            couv_tous += list(couv[ok]); contr_tous += list((hb - hc)[ok])
            if nom == "clair" and ok.any():
                f[f"couronne_nucleaire_{t}"] = float((ok & (hb > 1.0) & (hb > hd + 0.3)).sum()) / aire_mm2
                prof = np.nanmean(_lire(zH, c[ok], np.linspace(0, 3, 25) * R), 2)   # (n, 25) profil radial moyen
                for p in prof:
                    p = p[np.isfinite(p)]
                    if len(p) >= 9:  # couche = pic de proéminence ≥ max(0,3 ; 25 % de l'amplitude du profil), au-delà de 0,4 R
                        pics, _ = find_peaks(p, prominence=max(0.3, 0.25 * (p.max() - p.min())))
                        couches.setdefault(Rum, []).append(int((pics >= 4).sum()))
    f["anneaux_couverture_med"] = float(np.median(couv_tous)) if couv_tous else np.nan
    f["anneaux_contraste_med"] = float(np.median(contr_tous)) if contr_tous else np.nan
    # max sur les rayons de la moyenne par rayon : à petit rayon, le profil (≤ 3 R) ne voit pas les couches externes
    f["concentricite_couches"] = float(max(np.mean(v) for v in couches.values())) if couches else np.nan
    return f
