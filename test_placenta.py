"""Zones du placenta sur une image synthétique : villosité ronde (stroma rose, noyaux du liseré couchés le long du contour, un
capillaire plein d'hématies) sur fond blanc ; parts, tangence, arc, D4. Usage : python test_placenta.py"""
import numpy as np

import placenta as PL
import test_noyaux as TN


def main():
    mpp, N = 0.5, 224
    yy, xx = np.indices((N, N)); r = np.hypot(yy - 112, xx - 112)
    vrai, V = r < 90, (r < 84).astype(int)                               # contour du U-Net : 3 µm en dedans du vrai bord
    od = np.zeros((N, N, 3))
    S = TN.NORM.S_target
    od[vrai] = 0.35 * S[:, 1]
    for t in np.linspace(0, 2 * np.pi, 28, endpoint=False):            # noyaux du syncytium, 8 × 4 µm, tangents, sur les 3/4 du tour
        if t < 1.5 * np.pi:
            cy, cx = 112 + 82 * np.sin(t), 112 + 82 * np.cos(t)
            u, v = (yy - cy) * np.cos(t) - (xx - cx) * np.sin(t), (yy - cy) * np.sin(t) + (xx - cx) * np.cos(t)
            od[(u / 8) ** 2 + (v / 4) ** 2 < 1] = 1.2 * S[:, 0]
    img = np.clip(TN.I0 * 10.0 ** -od, 0, 255).astype(np.uint8)
    img[np.hypot(yy - 112, xx - 112) < 20] = (200, 90, 100)              # capillaire plein : G/R 0,45, B/R 0,5
    f = PL.placenta(TN.NORM, img, mpp, V, TN.I0)
    assert set(f) == set(PL.noms()), set(f) ^ set(PL.noms())
    assert abs(f["pla_intervilleux_part"] - (~vrai).mean()) < 0.01
    assert 0.03 < f["pla_vaisseau_part"] < 0.08 and 0.25 < f["pla_trophoblaste_part"] < 0.4, f
    assert f["pla_noyaux_tangents_cos2"] > 0.9 and 0.6 < f["pla_arc_p50"] < 0.95, (f["pla_noyaux_tangents_cos2"], f["pla_arc_p50"])
    assert f["ctxk_trophoblaste_dens_mm2"] > 10 * f["ctxk_stroma_dens_mm2"], f
    propres = [n for n in PL.noms() if n.startswith("pla_")]
    for t in (np.rot90, np.flipud, lambda x: np.swapaxes(x, 0, 1)):
        g = PL.placenta(TN.NORM, np.ascontiguousarray(t(img)), mpp, np.ascontiguousarray(t(V)), TN.I0)
        assert all(np.isnan(f[n]) and np.isnan(g[n]) or abs(f[n] - g[n]) < 1e-3 * (1 + abs(f[n])) for n in propres), [(n, f[n], g[n]) for n in propres]
    W = V.copy(); W[:, :12] = -1                                        # voisine ignorée : ni mesurée, ni intervilleux
    v = PL.placenta(TN.NORM, img, mpp, W, TN.I0)
    assert v["pla_stroma_part"] == f["pla_stroma_part"] and 0 < f["pla_intervilleux_part"] - v["pla_intervilleux_part"] < 0.1
    vide = PL.placenta(TN.NORM, img, mpp, np.zeros_like(V), TN.I0)
    assert vide["pla_intervilleux_part"] == 1.0 and np.isnan(vide["pla_stroma_part"])
    print("placenta OK :", {n: round(f[n], 3) for n in propres if np.isfinite(f[n])})


if __name__ == "__main__":
    main()
