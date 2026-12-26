"""DimDet, famille « courbure et ondulation » des fibres (v0.1, recherche ; 19/12/2026).

Origine : les « tourbillons, volutes, enroulés » des descriptions sont surtout des faisceaux courbes, ondulés et
entrecroisés, pas des vortex : fibres droites ou sinusoïdales, à différentes échelles.

Champ : directeur n = (cos θ, sin θ) du tenseur de structure du canal E (tourbillons.champ, sans masque), à ρ ∈ RHOS_UM ;
« fibre » = pixel de cohérence ≥ COH_FIBRE dans le tissu lissé à l'échelle ρ.
1. Courbures de Frank, via v = ∇·(n nᵀ) = n (∇·n) + (n·∇) n : splay = |v·n| (éventail), bend = |v − (v·n) n|
   (flexion, = 1/R pour des fibres en arcs de rayon R). En mm⁻¹, sur les fibres dont le voisinage est cohérent.
2. Ondulation, profil d'alignement le long des fibres : R(d) = ⟨cos 2(θ(x ± d·n(x)) − θ(x))⟩ sur les fibres,
   d = 2…100 µm (≤ 1/3 du patch). persistance_um = premier d où R < 0,5 (borné au d maximal) ;
   fibres sinusoïdales : premier creux puis remontée de R (proéminence ≥ 0,05) → ondulation_periode_um (d du
   rebond), ondulation_force (rebond − creux), ondulation_angle (½ arccos du creux, en degrés) ; sinon 0 (période NaN).
   Mesure géométrique, pas propre au collagène : dans le foie, ce sont surtout les travées anastomosées qui la portent.
Entrecroisement retiré de la v0.1 : un filtre de crête à 8 orientations (accord cos⁴) ne sépare pas les croisements
réels (2e pic dans 2-7 % des pixels du tissu fibreux, sous la moyenne des orientations) ; à refaire avec un banc de
Gabor étroit (catalogue, candidates).
safran_<dim> (22/12/2026) : les mêmes mesures sur S, le collagène d'une HES (E y porte surtout cytoplasmes et muscle) ;
NaN sur une H&E.
Invariance D4 vérifiée par test_courbure.py.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from rapide import aligner
from tampon import flou, matiere, safran
from tourbillons import champ, SIGMA_GRAD_UM, T_TISSU

RHOS_UM = (4.0, 16.0, 32.0, 64.0)          # 32 et 64 µm (21/12) : champs à 4 et 8 µm/px
COH_FIBRE = 0.3
D_UM = tuple(range(2, 102, 2))
PROEM = 0.05


def noms():
    return _noms() + [f"safran_{n}" for n in _noms()]


def _noms():
    out = []
    for r in RHOS_UM:
        out += [f"courbure_{k}_{r:g}um_p{q}" for k in ("bend", "splay") for q in (50, 90)]
        out.append(f"part_bend_{r:g}um")
    return out + ["fibres_part", "persistance_um", "ondulation_periode_um", "ondulation_force", "ondulation_angle"]


def frank(u, mpp, rp):
    """-> (splay, bend) en mm⁻¹ ; u = e^(2iθ) (0 hors fibres)."""
    sd = max(1.0, rp / 2)
    d = lambda a, o: ndi.gaussian_filter(a, sd, order=o, mode="reflect")
    c, s = u.real, u.imag
    vx = 0.5 * (d(c, (0, 1)) + d(s, (1, 0)))         # x = colonnes, y = lignes
    vy = 0.5 * (d(s, (0, 1)) - d(c, (1, 0)))
    th = 0.5 * np.angle(u)
    nx, ny = np.cos(th), np.sin(th)
    sp = vx * nx + vy * ny
    k = 1000 / mpp
    return np.abs(sp) * k, np.hypot(vx - sp * nx, vy - sp * ny) * k, sd


def profil(u, fib, d_px):
    yy, xx = np.nonzero(fib)
    th = 0.5 * np.angle(u[yy, xx])
    nx, ny = np.cos(th), np.sin(th)
    num, den = aligner(u.real, u.imag, fib.astype(float), yy, xx, ny, nx, np.asarray(d_px, float))
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def courbure(norm, img, mpp, I0=None, d=None):
    d = norm.decompose(img, I0) if d is None else d
    f = {n: np.nan for n in noms()}
    f.update(_courbure(d, "E", mpp))
    if safran(d):
        f.update({f"safran_{n}": v for n, v in _courbure(d, "S", mpp).items()})
    return f


def _courbure(d, c, mpp):
    T = np.asarray(d["T"])
    E = np.asarray(d[c], np.float64)
    h, w = T.shape
    tissu = matiere(d, mpp) >= T_TISSU
    f = {n: np.nan for n in _noms()}
    sg = max(0.7, SIGMA_GRAD_UM / mpp)
    fin = None
    for rho in RHOS_UM:
        rp = rho / mpp
        if rp < 0.7 or rp > min(h, w) / 8:
            continue
        # champ calculé partout (J est déjà lissé sur ρ) : masquer les fentes pâles entre fibres avant de dériver
        # fabriquait des flexions sur des bandes droites
        z, coh = champ(E, sg, rp, np.ones_like(tissu), d)
        fib = (coh >= COH_FIBRE) & (flou(tissu, rp) >= 0.5)
        u = np.where(coh > 0.05, z / np.maximum(coh, 1e-12), 0)
        splay, bend, sd = frank(u, mpp, rp)
        ev = fib & (ndi.uniform_filter(fib.astype(float), size=int(4 * sd) | 1, mode="constant") > 0.9)
        if ev.sum() >= 50:
            for nom, a in (("bend", bend), ("splay", splay)):
                for q in (50, 90):
                    f[f"courbure_{nom}_{rho:g}um_p{q}"] = float(np.percentile(a[ev], q))
            f[f"part_bend_{rho:g}um"] = float(np.sum(bend[ev] ** 2) / max(np.sum(bend[ev] ** 2 + splay[ev] ** 2), 1e-12))
        if fin is None:
            fin = (u, fib)
    if fin is not None:
        u, fib = fin
        f["fibres_part"] = float(fib.sum() / max(tissu.sum(), 1))
        d_um = np.array([x for x in D_UM if 1 <= x / mpp <= min(h, w) / 3], float)
        if fib.sum() >= 50 and len(d_um) >= 5:
            R = profil(np.where(fib, u, 0), fib, d_um / mpp)
            if np.isfinite(R).any():
                bas = np.nonzero(R < 0.5)[0]
                if len(bas) == 0:
                    f["persistance_um"] = float(d_um[-1])
                else:
                    i = bas[0]
                    f["persistance_um"] = float(d_um[0] if i == 0 else
                                                d_um[i - 1] + (R[i - 1] - 0.5) / (R[i - 1] - R[i]) * (d_um[i] - d_um[i - 1]))
                f["ondulation_force"], f["ondulation_angle"] = 0.0, 0.0
                creux = find_peaks(-R, prominence=PROEM)[0]
                if len(creux):
                    i0 = creux[0]
                    j = i0 + int(np.nanargmax(R[i0:]))
                    if j > i0 and R[j] - R[i0] >= PROEM:
                        f["ondulation_periode_um"] = float(d_um[j])
                        f["ondulation_force"] = float(R[j] - R[i0])
                        f["ondulation_angle"] = float(np.degrees(0.5 * np.arccos(np.clip(R[i0], -1, 1))))
    return f
