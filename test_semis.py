"""Tests de la famille « semis nucléaire » : noyaux en réseau hexagonal (maille 20 µm, faible bruit) contre semis
aléatoire à distance minimale, maille retrouvée par g(r), invariance D4. Usage : python test_semis.py"""
import numpy as np

import chroma
import semis as SM

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
g = np.random.default_rng(0)
N, MPP, R_NOY = 448, 0.5, 3.0          # 224 µm de côté, noyaux de 3 µm de rayon


def rendre(centres_um, fond_H=0.0):
    """centres (cy, cx) : disques de R_NOY ; ou (cy, cx, demi-grand axe, demi-petit axe, angle) : ellipses. fond_H : H du
    fond (sans lui, l'hyperchromasie relative de noyaux.types n'est pas définie et aucun noyau n'est lymphocytaire)."""
    od = np.zeros((N, N, 3)) + 0.35 * S[:, 1] + fond_H * S[:, 0]
    yy, xx = np.indices((N, N)) * MPP
    for c in centres_um:
        cy, cx, a, b, th = c if len(c) == 5 else (*c, R_NOY, R_NOY, 0.0)
        u, v = (yy - cy) * np.cos(th) + (xx - cx) * np.sin(th), -(yy - cy) * np.sin(th) + (xx - cx) * np.cos(th)
        od[(u / a) ** 2 + (v / b) ** 2 < 1] = 0.9 * S[:, 0]
    return np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.01, od.shape)), 0, 255).astype(np.uint8)


def hexagonal(a=20.0, bruit=1.0):
    pts = []
    for i, y in enumerate(np.arange(5, N * MPP - 5, a * np.sqrt(3) / 2)):
        for x in np.arange(5 + (a / 2 if i % 2 else 0), N * MPP - 5, a):
            pts.append((y + g.normal(0, bruit), x + g.normal(0, bruit)))
    return pts


def aleatoire(n, dmin=8.0):
    pts = []
    while len(pts) < n:
        q = g.uniform(5, N * MPP - 5, 2)
        if all(np.hypot(*(q - np.array(p))) >= dmin for p in pts):
            pts.append(tuple(q))
    return pts


def melange():
    """v0.3 : gros noyaux ronds en réseau hexagonal, noyaux fusiformes semés au hasard entre eux, petits lymphocytes (Ø 4,4 µm) au contact des ronds (image A) ou au hasard (image B)."""
    ronds = [(y, x, 4.5, 4.5, 0.0) for y, x in hexagonal(a=24.0, bruit=0.5)]
    libre = lambda q, r, objets: all(np.hypot(q[0] - o[0], q[1] - o[1]) >= r + max(o[2], o[3]) + 1.5 for o in objets)
    fusi, lymA, lymB = [], [], []
    while len(fusi) < 40:
        q = g.uniform(8, N * MPP - 8, 2)
        if libre(q, 6.0, ronds + fusi):
            fusi.append((q[0], q[1], 6.0, 1.8, g.uniform(0, np.pi)))
    for y, x, *_ in ronds[::2]:
        a = g.uniform(0, 2 * np.pi)
        q = (y + 8.5 * np.sin(a), x + 8.5 * np.cos(a))
        if 4 < q[0] < N * MPP - 4 and 4 < q[1] < N * MPP - 4 and libre(q, 2.5, fusi + lymA):
            lymA.append((q[0], q[1], 2.2, 2.2, 0.0))
    while len(lymB) < len(lymA):
        q = g.uniform(4, N * MPP - 4, 2)
        if libre(q, 2.5, ronds + lymB):
            lymB.append((q[0], q[1], 2.2, 2.2, 0.0))
    fA = SM.semis(NORM, rendre(ronds + fusi + lymA, fond_H=0.1), MPP, I0=I0)
    fB = SM.semis(NORM, rendre(ronds + lymB, fond_H=0.1), MPP, I0=I0)
    assert fA["semis_ronds_psi6_med"] > 0.7 and fA["semis_ronds_psi6_med"] > fA["semis_psi6_med"] + 0.2, (fA["semis_ronds_psi6_med"], fA["semis_psi6_med"])
    assert fA["semis_ronds_ppv_cv"] < 0.15 < fA["semis_ppv_cv"], (fA["semis_ronds_ppv_cv"], fA["semis_ppv_cv"])
    assert 20 <= fA["semis_ronds_maille_um"] <= 28, fA["semis_ronds_maille_um"]
    assert fA["semis_x_lymphos_ronds_g10"] > 2 * fB["semis_x_lymphos_ronds_g10"], (fA["semis_x_lymphos_ronds_g10"], fB["semis_x_lymphos_ronds_g10"])
    return fA, fB


def main():
    fA, fB = melange()
    hx = hexagonal()
    img_h, img_a = rendre(hx), rendre(aleatoire(len(hx)))
    fh, fa = SM.semis(NORM, img_h, MPP, I0=I0), SM.semis(NORM, img_a, MPP, I0=I0)
    assert set(fh) == set(SM.noms())
    assert 17 <= fh["semis_maille_um"] <= 23 and 17 <= fh["semis_ppv_med_um"] <= 23, fh
    assert fh["semis_psi6_med"] > 0.7 and fa["semis_psi6_med"] < 0.55, (fh["semis_psi6_med"], fa["semis_psi6_med"])
    assert fh["semis_ppv_cv"] < 0.15 and fa["semis_ppv_cv"] > 0.2, (fh["semis_ppv_cv"], fa["semis_ppv_cv"])
    assert fh["semis_voisins_6_part"] > 0.6 > fa["semis_voisins_6_part"], (fh, fa)
    assert fh["semis_g_pic"] > fa["semis_g_pic"] + 1 and fh["semis_g_trou"] < 0.2, (fh, fa)
    # un semis aléatoire à distance minimale a lui aussi un peu d'ordre à courte distance : on exige seulement plus d'oscillations
    assert fh["semis_g_oscillations"] > fa["semis_g_oscillations"], (fh["semis_g_oscillations"], fa["semis_g_oscillations"])
    assert 17 <= fh["semisH_maille_um"] <= 23 and fh["semisH_pic"] > fa["semisH_pic"], (fh, fa)
    assert fh["semisH_psi6_global"] > 0.5 > fa["semisH_psi6_global"], (fh["semisH_psi6_global"], fa["semisH_psi6_global"])
    assert fh["semisH_oscillations"] > fa["semisH_oscillations"], (fh["semisH_oscillations"], fa["semisH_oscillations"])
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(img_h, k)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            h = SM.semis(NORM, t, MPP, I0=I0)
            for n in fh:
                a, b = fh[n], h[n]
                # v0.2 : détecteur noyaux.py (structurants par distance, symétriques) : invariance à l'arrondi près
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-9 + 1e-6 * abs(a), (k, flip, n, a, b)
    print(f"semis OK : hexagonal maille {fh['semis_maille_um']:.1f} µm, ψ6 {fh['semis_psi6_med']:.2f}, CV ppv {fh['semis_ppv_cv']:.2f}, "
          f"6 voisins {fh['semis_voisins_6_part']:.2f}, g pic {fh['semis_g_pic']:.1f}, oscillations {fh['semis_g_oscillations']:.0f} ; "
          f"aléatoire ψ6 {fa['semis_psi6_med']:.2f}, CV ppv {fa['semis_ppv_cv']:.2f}, 6 voisins {fa['semis_voisins_6_part']:.2f}, "
          f"g pic {fa['semis_g_pic']:.1f} ; sans détecteur (champ H) : maille {fh['semisH_maille_um']:.1f} µm, pic {fh['semisH_pic']:.2f} / {fa['semisH_pic']:.2f}, "
          f"ψ6 global {fh['semisH_psi6_global']:.2f} / {fa['semisH_psi6_global']:.2f}, oscillations {fh['semisH_oscillations']:.0f} / {fa['semisH_oscillations']:.0f} ; invariance D4 à 1e-6 près sur 8 transformations ; "
          f"populations : ψ6 des ronds {fA['semis_ronds_psi6_med']:.2f} contre tous {fA['semis_psi6_med']:.2f}, CV ppv {fA['semis_ronds_ppv_cv']:.2f} contre "
          f"{fA['semis_ppv_cv']:.2f}, g croisé lymphocytes-ronds sous 10 µm {fA['semis_x_lymphos_ronds_g10']:.1f} au contact contre {fB['semis_x_lymphos_ronds_g10']:.1f} au hasard")


if __name__ == "__main__":
    main()
