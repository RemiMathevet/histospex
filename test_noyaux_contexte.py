"""Tests « noyaux dans leur contexte » : axe des noyaux contre champ des fibres (alignés / en travers), polarité contre
une lumière (radiaux / tangentiels), strates (une couche / quatre couches), palissade (côte à côte / bout à bout),
mesures par compartiment, invariance D4. Usage : python test_noyaux_contexte.py"""
import numpy as np

import chroma
import noyaux_contexte as NC

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
g = np.random.default_rng(0)
N, MPP = 448, 0.5                                     # 224 µm
YY, XX = np.indices((N, N)) * MPP


def rendre(noyaux, fond_E, lumieres=()):
    """noyaux : (cy, cx, demi-grand axe, demi-petit axe, angle depuis l'axe des colonnes vers les lignes), en µm."""
    od = fond_E[..., None] * S[:, 1] + 0.1 * S[:, 0]
    for cy, cx, a, b, th in noyaux:
        u = (XX - cx) * np.cos(th) + (YY - cy) * np.sin(th)
        v = -(XX - cx) * np.sin(th) + (YY - cy) * np.cos(th)
        od[(u / a) ** 2 + (v / b) ** 2 < 1] = 0.9 * S[:, 0]
    for cy, cx, r in lumieres:
        od[np.hypot(YY - cy, XX - cx) < r] = 0.0
    return np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.005, od.shape)), 0, 255).astype(np.uint8)


def fibres(th, en_travers=False):
    """Stroma strié selon th (période 4 µm), noyaux fusiformes alignés (ou en travers) sur une grille lâche."""
    fond = 0.45 + 0.3 * np.cos(2 * np.pi * (-(XX * np.sin(th)) + YY * np.cos(th)) / 4)
    nx = [(cy + g.normal(0, 1), cx + g.normal(0, 1), 6.0, 1.8, th + (np.pi / 2 if en_travers else 0))
          for cy in np.arange(12, 220, 22) for cx in np.arange(12, 220, 22)]
    return rendre(nx, fond)


def glande(couches=1, radial=True, ronds=False):
    """Lumière centrale (rayon 25 µm) bordée de noyaux allongés radiaux / tangentiels (pas de 10 µm), ou de couches de
    noyaux ronds de 7,2 µm (pas de 9 µm : ni lymphocytaires, assez serrés pour un compartiment cellulaire).
    Pas de 10 µm entre allongés : un anneau FERMÉ de noyaux jointifs fait remplir la lumière par noyaux.segmenter
    (binary_fill_holes sur tous les noyaux ; 1 noyau sur 62 740 en réel, signalé le 20/12)."""
    c, nx = (112, 112), []
    pas, ax = (9.0, (3.6, 3.6)) if ronds else (10.0, (3.5, 2.0))
    for k in range(couches):
        r = 31 + pas * k
        for a in np.arange(0, 2 * np.pi, pas / r):
            nx.append((c[0] + r * np.sin(a), c[1] + r * np.cos(a), *ax, a if radial else a + np.pi / 2))
    return rendre(nx, np.full((N, N), 0.3), [(c[0], c[1], 25.0)])


def rangs(palissade=True):
    """Rangées de noyaux allongés parallèles : côte à côte (axe perpendiculaire à la rangée) ou bout à bout."""
    nx = []
    for cy in np.arange(15, 215, 20):
        for cx in np.arange(10, 215, 5.5 if palissade else 15):
            nx.append((cy, cx, 5.0, 1.6, np.pi / 2 if palissade else 0.0))
    return rendre(nx, np.full((N, N), 0.3))


def main():
    for th in (np.pi / 6, 2 * np.pi / 3):
        fa, ft = NC.noyaux_contexte(NORM, fibres(th), MPP, I0=I0), NC.noyaux_contexte(NORM, fibres(th, True), MPP, I0=I0)
        assert fa["ctx_axe_fibres_cos2"] > 0.7 and ft["ctx_axe_fibres_cos2"] < -0.7, (th, fa["ctx_axe_fibres_cos2"], ft["ctx_axe_fibres_cos2"])
        assert fa["ctx_axe_fibres_aligne_part"] > 0.8 > 0.2 > ft["ctx_axe_fibres_aligne_part"], (fa["ctx_axe_fibres_aligne_part"], ft["ctx_axe_fibres_aligne_part"])
    assert set(fa) == set(NC.noms())
    # témoin : fond E texturé isotrope, noyaux d'orientation aléatoire ; le bord du noyau ne doit pas orienter le champ
    from scipy import ndimage as ndi
    fond = 0.45 + 0.6 * ndi.gaussian_filter(g.normal(0, 1, (N, N)), 2 / MPP)
    nx = [(cy + g.normal(0, 2), cx + g.normal(0, 2), 6.0, 1.8, g.uniform(0, np.pi)) for cy in np.arange(12, 220, 22) for cx in np.arange(12, 220, 22)]
    fi = NC.noyaux_contexte(NORM, rendre(nx, fond), MPP, I0=I0)["ctx_axe_fibres_cos2"]
    assert np.isnan(fi) or abs(fi) < 0.3, fi
    assert fa["ctxk_fibreux_fusiforme_part"] > 0.8, fa["ctxk_fibreux_fusiforme_part"]
    fr, ftg = NC.noyaux_contexte(NORM, glande(1, True), MPP, I0=I0), NC.noyaux_contexte(NORM, glande(1, False), MPP, I0=I0)
    assert fr["ctx_polarite_lumiere_cos2"] > 0.6 and ftg["ctx_polarite_lumiere_cos2"] < -0.6, (fr["ctx_polarite_lumiere_cos2"], ftg["ctx_polarite_lumiere_cos2"])
    f1, f4 = NC.noyaux_contexte(NORM, glande(1, ronds=True), MPP, I0=I0), NC.noyaux_contexte(NORM, glande(4, ronds=True), MPP, I0=I0)
    assert f1["ctx_strates_p90"] <= 1 and f4["ctx_strates_p90"] >= 2.5, (f1["ctx_strates_p90"], f4["ctx_strates_p90"])
    fp, fb = NC.noyaux_contexte(NORM, rangs(True), MPP, I0=I0), NC.noyaux_contexte(NORM, rangs(False), MPP, I0=I0)
    assert fp["ctx_palissade"] > 0.4 > 0.1 > fb["ctx_palissade"], (fp["ctx_palissade"], fb["ctx_palissade"])
    assert fp["ctx_axes_voisins_cos2"] > 0.8 and fb["ctx_axes_voisins_cos2"] > 0.8, (fp["ctx_axes_voisins_cos2"], fb["ctx_axes_voisins_cos2"])
    img = glande(4, ronds=True)
    f0 = NC.noyaux_contexte(NORM, img, MPP, I0=I0)
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(img, k)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            h = NC.noyaux_contexte(NORM, t, MPP, I0=I0)
            for nm in f0:
                a, b = f0[nm], h[nm]
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-9 + 1e-6 * abs(a), (k, flip, nm, a, b)
    print(f"noyaux_contexte OK : axe contre fibres {fa['ctx_axe_fibres_cos2']:.2f} alignés / {ft['ctx_axe_fibres_cos2']:.2f} en travers ; "
          f"polarité {fr['ctx_polarite_lumiere_cos2']:.2f} radiaux / {ftg['ctx_polarite_lumiere_cos2']:.2f} tangentiels ; strates p90 "
          f"{f1['ctx_strates_p90']:.0f} (une couche) / {f4['ctx_strates_p90']:.0f} (quatre) ; palissade {fp['ctx_palissade']:.2f} / "
          f"{fb['ctx_palissade']:.2f} (bout à bout) ; fusiformes dans le fibreux {fa['ctxk_fibreux_fusiforme_part']:.2f} ; "
          f"{len(f0)} dimensions ; invariance D4 à 1e-6 près")


if __name__ == "__main__":
    main()
