"""DimDet, famille « tourbillons » (v0.1, recherche) : champ d'orientation nématique, tourbillons et pas des spirales,
défauts topologiques. Cibles : tourbillons de muscle lisse ou de fibroblastes, pelures concentriques, perles, lamelles.

1. Tenseur de structure sur un canal CHROMA (E, H ; S en HES) : gradients gaussiens (σ = 1 µm), intégration ρ ∈ RHOS_UM.
   Champ nématique z = c·e^(2iθ) = −[(J11 − J22) + 2i·J12] / (J11 + J22), θ = orientation des structures (à 180° près),
   c = cohérence ∈ [0, 1] (0 hors tissu ou sans gradient).
2. Filtre de symétrie : m(x) = Σ_d z(x + d)·w(|d|)·e^(−2iφ(d)) / Σ_d w(|d|) (corrélation par FFT, z = 0 hors image),
   w(r) = r²·exp(−r²/2W²), W ∈ RAYONS_TOURB_UM. Autour d'une structure « +1 » de pas α (θ = φ + α) : m = c̄·e^(2iα).
   |m| = force du tourbillon ; α = arg(m)/2 : 0 radial (étoile), ±90° concentrique (cible), entre les deux spirale.
3. Défauts : indice de Poincaré de arg(z) sur chaque carré 2×2 (cohérence ≥ 0,2 en moyenne sur une fenêtre de 4ρ
   autour, le cœur d'un défaut étant incohérent par construction) : +1 → +1/2 (boucle),
   −1 → −1/2 (delta).
Dimensions (échelles gardées si W ≥ 6 px et ≤ 1/4 du patch, ρ ≥ 0,7 px ; sinon NaN) :
  coherence_<E|H|S>_<ρ>um_p50 / p90 ; tourbillon_<E|H|S>_<W>um_moy (|m| moyen sur le tissu) ;
  vortex_<E|H|S>_<W>um_densite : maxima locaux de |m| de pureté |m| / c̄_w ≥ 0,5 (moitié de l'orientation organisée
    autour du point) et c̄_w ≥ 0,1, à au moins W du bord, par mm² d'aire intérieure ;
  spiralite_med = médiane de |sin 2α| des vortex du canal E (0 radial ou concentrique, 1 spirale à 45°) ;
  concentrique_part / radial_part = part des vortex à cos 2α < −0,5 / > 0,5 ;
  defauts_plus_demi / defauts_moins_demi (canal E, ρ fin, par mm²).
Quantités sans signe : une symétrie miroir inverse le sens des spirales (α → −α) sans changer |sin 2α| ni cos 2α.
Invariance D4 vérifiée par test_tourbillons.py.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from tampon import canal, flou, garder, lisse, matiere, safran

CANAUX = ("E", "H", "S")                   # S (22/12) : collagène au safran, NaN sur une H&E
RHOS_UM = (4.0, 16.0, 32.0, 64.0)          # 32 et 64 µm (21/12) : champs à 4 et 8 µm/px ; le champ fin reste RHOS_UM[0]
RAYONS_TOURB_UM = (15.0, 40.0, 100.0, 200.0)
SIGMA_GRAD_UM, PURETE_MIN, COH_MIN, T_TISSU = 1.0, 0.5, 0.1, 0.08


def noms():
    out = []
    for c in CANAUX:
        out += [f"coherence_{c}_{r:g}um_p{q}" for r in RHOS_UM for q in (50, 90)]
        out += [f"tourbillon_{c}_{w:g}um_moy" for w in RAYONS_TOURB_UM]
        out += [f"vortex_{c}_{w:g}um_densite" for w in RAYONS_TOURB_UM]
    return out + ["spiralite_med", "concentrique_part", "radial_part", "defauts_plus_demi", "defauts_moins_demi"]


def _tenseur(x, sg, rho, d=None):
    """Tenseur de structure lissé (J11, J22, J12) ; rangé dans d si x est un de ses canaux."""
    def f():
        gy, gx = lisse(x, sg, d, (1, 0)), lisse(x, sg, d, (0, 1))
        return tuple(flou(a, rho) for a in (gx * gx, gy * gy, gx * gy))
    c = canal(d, x)
    return f() if c is None else garder(d, ("_tenseur", c, float(sg), float(rho)), f)


def champ(x, sg, rho, tissu, d=None):
    J11, J22, J12 = _tenseur(x, sg, rho, d)
    tr = J11 + J22
    ok = tissu & (tr > 1e-3 * np.percentile(tr, 99) + 1e-12)
    z = np.where(ok, -((J11 - J22) + 2j * J12) / np.where(ok, tr, 1), 0)
    return z, np.abs(z)


def symetrie(z, Wp):
    R = int(np.ceil(3 * Wp))
    dy, dx = np.mgrid[-R:R + 1, -R:R + 1]
    r2 = dx ** 2 + dy ** 2
    w = r2 * np.exp(-r2 / (2 * Wp ** 2))
    K = w * np.exp(2j * np.arctan2(dy, dx))                 # K(d) = w·e^(+2iφ) ; corrélation avec conj(K)
    # hors image = incohérent (z = 0), normalisé par le noyau entier : renormaliser par le support gardé fabriquait
    # des « étoiles » aux coins (quart de disque : |m| ≈ 2/π sur des bandes droites)
    m = fftconvolve(z, np.conj(K)[::-1, ::-1], mode="same") / w.sum()
    cw = fftconvolve(np.abs(z), w[::-1, ::-1], mode="same") / w.sum()    # cohérence moyenne sous la fenêtre
    return m, cw


def defauts(z, coh, rp):
    psi = np.angle(z)
    a, b, c, d = psi[:-1, :-1], psi[:-1, 1:], psi[1:, 1:], psi[1:, :-1]
    enr = lambda u, v: np.angle(np.exp(1j * (v - u)))
    k = np.rint((enr(a, b) + enr(b, c) + enr(c, d) + enr(d, a)) / (2 * np.pi)).astype(int)
    # la cohérence s'annule au cœur d'un défaut : fiabilité jugée sur le voisinage (fenêtre ≈ 4ρ), pas sur le cœur
    fiable = ndi.uniform_filter(coh, size=int(4 * rp) | 1, mode="constant")[:-1, :-1] >= 0.2
    return int(((k == 1) & fiable).sum()), int(((k == -1) & fiable).sum())


def tourbillons(norm, img, mpp, I0=None, d=None):
    d = norm.decompose(img, I0) if d is None else d
    T = np.asarray(d["T"])
    h, w = T.shape
    tissu = matiere(d, mpp) >= T_TISSU
    aire_mm2 = h * w * (mpp / 1000) ** 2
    f = {n: np.nan for n in noms()}
    sg = max(0.7, SIGMA_GRAD_UM / mpp)
    s2a, c2a = [], []
    for c in CANAUX:
        if c == "S" and not safran(d):
            continue
        x = np.asarray(d[c], np.float64)
        for rho in RHOS_UM:
            rp = rho / mpp
            if rp < 0.7 or rp > min(h, w) / 8:
                continue
            z, coh = champ(x, sg, rp, tissu, d)
            if tissu.mean() > 0.05:
                f[f"coherence_{c}_{rho:g}um_p50"] = float(np.percentile(coh[tissu], 50))
                f[f"coherence_{c}_{rho:g}um_p90"] = float(np.percentile(coh[tissu], 90))
            if c == "E" and rho == RHOS_UM[0]:
                p, mo = defauts(ndi.gaussian_filter(z.real, 1) + 1j * ndi.gaussian_filter(z.imag, 1), coh, rp)
                f["defauts_plus_demi"], f["defauts_moins_demi"] = p / aire_mm2, mo / aire_mm2
            if rho != RHOS_UM[0]:
                continue                                    # tourbillons sur le champ fin
            for W in RAYONS_TOURB_UM:
                Wp = W / mpp
                if Wp < 6 or Wp > min(h, w) / 4:
                    continue
                m, cw = symetrie(z, Wp)
                am = np.abs(m)
                marge = np.zeros_like(tissu)
                b_ = int(np.ceil(Wp))                       # vortex comptés à ≥ W du bord (aire intérieure)
                marge[b_:h - b_, b_:w - b_] = True
                f[f"tourbillon_{c}_{W:g}um_moy"] = float(am[tissu].mean()) if tissu.any() else np.nan
                mx = ndi.maximum_filter(am, size=int(Wp) | 1, mode="constant")
                # maxima à 1e-9 près, regroupés en composantes : les ex-aequo (bruit d'arrondi FFT) ne dépendent pas de l'orientation
                ok = (am >= mx - 1e-9 * (1 + mx)) & (am >= PURETE_MIN * cw) & (cw >= COH_MIN) & tissu & marge
                lab, nv = ndi.label(ok, structure=np.ones((3, 3)))
                f[f"vortex_{c}_{W:g}um_densite"] = nv / (marge.sum() * (mpp / 1000) ** 2)
                if nv and c == "E":                         # pas des spirales : fibres (éosine) seulement
                    u = m / np.maximum(am, 1e-9)
                    idx = np.arange(1, nv + 1)
                    ur, ui = np.asarray(ndi.mean(u.real, lab, idx)), np.asarray(ndi.mean(u.imag, lab, idx))
                    s2a += list(np.abs(ui)); c2a += list(ur)
    if s2a:
        f["spiralite_med"] = float(np.median(s2a))
        f["concentrique_part"] = float(np.mean(np.array(c2a) < -0.5))
        f["radial_part"] = float(np.mean(np.array(c2a) > 0.5))
    return f
