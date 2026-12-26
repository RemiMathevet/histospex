"""Tests de la famille « noyaux » : noyaux isolés comptés et mesurés, amas de lymphocytes séparés, noyau vésiculeux,
noyau dans un cytoplasme basophile, noyaux fusiformes alignés ou non, invariance D4. Usage : python test_noyaux.py"""
import numpy as np

import chroma
import noyaux as NX

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
g = np.random.default_rng(0)
N, MPP = 224, 0.5                      # 112 µm de côté, comme un patch x20 du corpus


def rendre(noyaux, fond_h=0.0, cyto=()):
    """noyaux : (cy, cx, a, b, angle, h_bord, h_coeur) en µm ; cyto : (cy, cx, r, h) disques basophiles."""
    h = np.full((N, N), fond_h)
    yy, xx = np.indices((N, N)) * MPP
    for cy, cx, r, hc in cyto:
        h[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = hc
    for cy, cx, a, b, ang, hb, hc in noyaux:
        u = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
        v = -(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)
        q = (u / a) ** 2 + (v / b) ** 2
        h[q < 1] = hb
        h[q < 0.45] = hc
    od = 0.30 * S[:, 1][None, None] + h[..., None] * S[:, 0][None, None]
    return np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.01, od.shape)), 0, 255).astype(np.uint8)


def dims(img):
    return NX.noyaux(NORM, img, MPP, I0=I0)


def n_noyaux(img):
    f = dims(img)
    return f["noy_dens"] * (img.shape[0] * MPP) ** 2 / 1e6


def test_isoles():
    pts = [(15 + 20 * i, 15 + 20 * j) for i in range(5) for j in range(5)]
    f = dims(rendre([(y, x, 3.0, 3.0, 0, 1.2, 1.2) for y, x in pts]))
    n = f["noy_dens"] * (N * MPP) ** 2 / 1e6
    assert abs(n - 25) <= 1, n
    assert 5.0 < f["noy_diam_p50"] < 7.5, f["noy_diam_p50"]          # Ø vrai 6 µm
    assert f["noy_ar_p50"] < 1.3 and f["noy_fusiforme_part"] == 0 and f["noy_contact_part"] == 0, f


def test_amas_lymphocytes():
    """Tapis hexagonal de noyaux de 3 µm de rayon, 6,6 µm entre centres (0,6 µm d'écart) : séparés un par un.
    Limite connue : à 6,2 µm (0,2 µm d'écart, 0,4 px à x20), 47 sur 168, les noyaux sont fusionnés dans l'image."""
    pts = []
    for i, y in enumerate(np.arange(20, 92, 6.6 * np.sqrt(3) / 2)):
        for x in np.arange(20 + (3.3 if i % 2 else 0), 92, 6.6):
            pts.append((y, x))
    n = n_noyaux(rendre([(y, x, 3.0, 3.0, 0, 1.4, 1.4) for y, x in pts]))
    assert abs(n - len(pts)) <= 0.1 * len(pts), (n, len(pts))


def test_type_lympho_pale():
    """v0.7 : sur fond sans H, un petit noyau rond pâle n'est pas un lymphocyte (hyper seul le prenait) ; un sombre l'est, même
    si hyper n'est pas défini ; ni les grands, ni les fusiformes, ni un noyau peu contrasté sur fond chargé."""
    c = dict(diam=[4, 4, 4, 7, 4, 4], Hm=[0.15, 0.5, 0.5, 0.5, 0.5, 0.5], hyper=[15, 50, np.nan, 50, 50, 1.3], ar=[1.1] * 4 + [2.0, 1.1])
    m = {k: np.array(v, float) for k, v in c.items()}
    m.update(id=np.arange(1, 7), sol=np.full(6, 0.95), vesic=np.zeros(0), nucleole=np.zeros(0))
    assert NX.types(m)["lympho"].tolist() == [False, True, True, False, False, False], NX.types(m)["lympho"]


def test_vesiculeux():
    """Gros noyau à chromatine marginée (bord 1,2, cœur 0,35) : un seul noyau, indice de vésiculation < 0,85."""
    nx = [(56, 56, 7.0, 7.0, 0, 1.2, 0.35)]
    f = dims(rendre(nx))
    assert abs(f["noy_dens"] * (N * MPP) ** 2 / 1e6 - 1) < 0.01, f["noy_dens"]
    assert f["noy_vesic_p50"] < 0.85 and f["noy_grand_part"] == 1, f
    plein = dims(rendre([(56, 56, 7.0, 7.0, 0, 1.2, 1.2)]))
    assert plein["noy_vesic_p50"] > f["noy_vesic_p50"] + 0.2, (plein["noy_vesic_p50"], f["noy_vesic_p50"])


def test_cytoplasme_basophile():
    """Acinus : noyaux (H 1,3) au centre de cellules au cytoplasme basophile (H 0,7) : comptés, pas le cytoplasme."""
    cel = [(20 + 18 * i, 20 + 18 * j) for i in range(4) for j in range(4)]
    n = n_noyaux(rendre([(y, x, 3.0, 3.0, 0, 1.3, 1.3) for y, x in cel], cyto=[(y, x, 8.0, 0.7) for y, x in cel]))
    assert abs(n - 16) <= 1, n


def test_fusiformes():
    al = [(15 + 16 * i, 15 + 20 * j, 7.0, 1.8, 0.3, 1.2, 1.2) for i in range(6) for j in range(5)]
    ra = [(y, x, a, b, g.uniform(0, np.pi), h, hc) for y, x, a, b, _, h, hc in al]
    fa, fr = dims(rendre(al)), dims(rendre(ra))
    assert fa["noy_fusiforme_part"] > 0.8 and fa["noy_ar_p50"] > 2.5, fa
    assert fa["noy_orient_ordre"] > 0.9 > 0.6 > fr["noy_orient_ordre"], (fa["noy_orient_ordre"], fr["noy_orient_ordre"])


def test_allonge_muscle():
    """v0.2 : noyau de léiomyocyte de 20 × 3 µm, effilé (H 0,7 au centre, 0,35 aux bouts) sur un cytoplasme chargé en H
    (0,3) : un seul noyau, mesuré en longueur (rapport d'axes ≥ 3,5). v0.1 : manqué (0 noyau)."""
    f = dims(effile(0.7, 0.35, 0.3))
    assert abs(f["noy_dens"] * (N * MPP) ** 2 / 1e6 - 1) < 0.01, f["noy_dens"]
    # rapport vrai 6,7 ; les bouts (H 0,35 sur fond 0,3) passent sous la mi-hauteur : ≥ 3,5 (v0.1 non effilé : 2,7)
    assert f["noy_ar_p50"] >= 3.5 and f["noy_diam_p50"] >= 5, (f["noy_ar_p50"], f["noy_diam_p50"])


def effile(hc, hb, fond):
    """Noyau fusiforme 20 × 3 µm dont H décroît linéairement du centre (hc) aux bouts (hb), sur un fond H = fond."""
    h = np.full((N, N), fond)
    yy, xx = np.indices((N, N)) * MPP
    u = (xx - 56) * np.cos(0.4) + (yy - 56) * np.sin(0.4)
    v = -(xx - 56) * np.sin(0.4) + (yy - 56) * np.cos(0.4)
    q = (u / 10.0) ** 2 + (v / 1.5) ** 2
    h[q < 1] = (hb + (hc - hb) * (1 - np.abs(u / 10.0)))[q < 1]
    od = 0.30 * S[:, 1][None, None] + h[..., None] * S[:, 0][None, None]
    return np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.01, od.shape)), 0, 255).astype(np.uint8)


def mottes(cy, cx, R=7.0, h_fond=0.45, h_motte=1.0):
    """Gros noyau : nucléoplasme pâle et mottes de chromatine (1 µm de rayon, ~2,6 µm d'écart) ; liste de noyaux."""
    out = [(cy, cx, R, R, 0, h_fond, h_fond)]
    for dy in np.arange(-R + 1.5, R - 1.4, 2.6):
        for dx in np.arange(-R + 1.5, R - 1.4, 2.6):
            if dy * dy + dx * dx < (R - 1.3) ** 2:
                out.append((cy + dy, cx + dx, 1.0, 1.0, 0, h_motte, h_motte))
    return out


def test_gros_motte():
    """v0.2 : deux gros noyaux (R 7 µm) à chromatine mottée (nucléoplasme 0,45 à peine au-dessus d'un cytoplasme basophile
    0,4) : 2 noyaux, ni des mottes ni un contour qui déborde sur le cytoplasme. v0.1 : 0 noyau."""
    img = rendre(mottes(30, 30) + mottes(80, 75), cyto=[(30, 30, 12, 0.4), (80, 75, 12, 0.4)])
    f = dims(img)
    n = f["noy_dens"] * (N * MPP) ** 2 / 1e6
    assert abs(n - 2) < 0.01, n
    assert f["noy_diam_p50"] >= 11, f["noy_diam_p50"]


def test_pale():
    """v0.2 : noyaux pâles (H 0,25) parmi des noyaux francs (H 1,4) qui fixent le seuil : retrouvés ; un fond texturé
    sans noyau ne donne rien."""
    francs = [(15 + 25 * i, 15, 3.0, 3.0, 0, 1.4, 1.4) for i in range(4)]
    pales = [(15 + 25 * i, 70, 3.5, 3.0, 0.5, 0.25, 0.25) for i in range(4)]
    assert abs(n_noyaux(rendre(francs + pales)) - 8) <= 1, n_noyaux(rendre(francs + pales))
    h = 0.15 + 0.05 * ndi_lisse(g.normal(0, 1, (N, N)), 4)
    od = 0.30 * S[:, 1][None, None] + h[..., None] * S[:, 0][None, None]
    fond = np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.01, od.shape)), 0, 255).astype(np.uint8)
    assert n_noyaux(fond) <= 2, n_noyaux(fond)


def test_provenance():
    """v0.3 : dimensions de provenance du détecteur — part de pâles, gros noyaux soudés et mottes, amas de lymphocytes."""
    fr = [(15 + 25 * i, 15, 3.0, 3.0, 0, 1.4, 1.4) for i in range(4)]
    pa = [(15 + 25 * i, 70, 3.5, 3.0, 0.5, 0.25, 0.25) for i in range(4)]
    assert abs(dims(rendre(fr + pa))["noy_pale_part"] - 0.5) < 0.01
    global N, MPP                                          # mottes : x40 (0,25 µm/px), même champ de 112 µm
    N, MPP = 448, 0.25
    try:
        cyto = [(30, 30, 12, 0.4), (80, 75, 12, 0.4)]
        mo = dims(rendre(mottes(30, 30) + mottes(80, 75), cyto=cyto))
        un = dims(rendre([(30, 30, 7, 7, 0, 1.0, 1.0), (80, 75, 7, 7, 0, 1.0, 1.0)], cyto=cyto))
    finally:
        N, MPP = 224, 0.5
    assert mo["noy_soude_part"] == 1 and un["noy_soude_part"] == 1 and mo["noy_echelle_p50"] >= 5.6
    assert mo["noy_mottes_dens_p50"] > 0.5 > 0.2 > un["noy_mottes_dens_p50"], (mo["noy_mottes_dens_p50"], un["noy_mottes_dens_p50"])
    assert mo["noy_mottage_p50"] > 0.02 > un["noy_mottage_p50"], (mo["noy_mottage_p50"], un["noy_mottage_p50"])
    assert mo["noy_grain_p50"] > 3 * un["noy_grain_p50"], (mo["noy_grain_p50"], un["noy_grain_p50"])   # v0.8 : lisse, le bord ne compte pas
    assert mo["noy_motte_unique_part"] == 0 and un["noy_motte_unique_part"] == 1, (mo["noy_motte_unique_part"], un["noy_motte_unique_part"])
    assert mo["noy_objets_p50"] > 2, mo["noy_objets_p50"]
    pts = [(y, x) for i, y in enumerate(np.arange(20, 92, 6.6 * np.sqrt(3) / 2))
           for x in np.arange(20 + (3.3 if i % 2 else 0), 92, 6.6)]
    assert dims(rendre([(y, x, 3.0, 3.0, 0, 1.4, 1.4) for y, x in pts]))["noy_amas_dens"] > 0
    assert dims(rendre(fr))["noy_amas_dens"] == 0


def test_anneau_ferme():
    """Lumière blanche (rayon 25 µm) bordée d'un anneau FERMÉ de chromatine (bande de 4 µm, H 1,1 ± 0,2 : un maximum tous
    les 7 µm, aucun creux sous la mi-hauteur) : la lumière n'est pas étiquetée et les noyaux de l'anneau ne sont pas
    gonflés d'un secteur de lumière (avant correctif : ~80 µm² chacun)."""
    yy, xx = np.indices((N, N)) * MPP
    r, th = np.hypot(yy - 56, xx - 56), np.arctan2(yy - 56, xx - 56)
    h = np.where((r >= 27) & (r <= 31), 1.1 + 0.2 * np.cos(th * round(2 * np.pi * 29 / 7.0)), 0.0)
    e = np.where(r < 25.0, 0.0, 0.30)
    od = e[..., None] * S[:, 1][None, None] + h[..., None] * S[:, 0][None, None]
    img = np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.01, od.shape)), 0, 255).astype(np.uint8)
    import dims_determ as DD
    d = NORM.decompose(img, I0)
    tis = d["T"] > 0.05
    lab, *_ = NX.segmenter(d["H"], tis, DD.masque_eosine_dense(img), MPP)
    m = NX.mesures(lab, d["H"], d["E"], d["T"], tis, MPP)
    assert ((lab > 0) & (r < 24)).sum() == 0, ((lab > 0) & (r < 24)).sum()
    assert len(m["id"]) >= 15 and m["aire"].max() < 40, (len(m["id"]), m["aire"].max())


def test_sombre_motte():
    """v0.5 : noyaux sombres sans plateau (corps 0,6, chromatine en mottes 2,2, flou optique 0,4 µm ; nœud syncytial,
    noyau dense) parmi des noyaux francs (H 1,0), x40, Ø vrai 6 µm (28,3 µm²) : contour au bord du noyau, pas réduit aux
    mottes. v0.4 (mi-hauteur de la motte la plus sombre) : 14-17,5 µm² (moyenne 16,1) ; v0.5 : 18-22 (20,7)."""
    from scipy import ndimage
    import dims_determ as DD
    n, mpp = 448, 0.25
    yy, xx = np.indices((n, n)) * mpp
    h, gg = np.zeros((n, n)), np.random.default_rng(1)
    for i in range(4):
        cy, cx = 20 + 25 * i, 25
        h[np.hypot(yy - cy, xx - cx) < 3.0] = 0.6
        for _ in range(9):
            a, rr = gg.uniform(0, 2 * np.pi), 2.2 * np.sqrt(gg.uniform())
            h[np.hypot(yy - cy - rr * np.sin(a), xx - cx - rr * np.cos(a)) < 0.6] = 2.2
        h[np.hypot(yy - cy, xx - 80) < 3.0] = 1.0
    h = ndimage.gaussian_filter(h, 0.4 / mpp)
    od = 0.30 * S[:, 1][None, None] + h[..., None] * S[:, 0][None, None]
    img = np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.01, od.shape)), 0, 255).astype(np.uint8)
    d = NORM.decompose(img, I0)
    tis = d["T"] > 0.05
    lab, *_ = NX.segmenter(d["H"], tis, DD.masque_eosine_dense(img), mpp)
    m = NX.mesures(lab, d["H"], d["E"], d["T"], tis, mpp)
    a = np.sort(m["aire"])                                  # les 4 plus petits sont les sombres
    assert len(a) == 8 and a[:4].mean() >= 19 and a[-1] <= 34, a


def ndi_lisse(x, s):
    from scipy import ndimage
    x = ndimage.gaussian_filter(x, s)
    return x / x.std()


def test_d4():
    nx = [(g.uniform(8, 104), g.uniform(8, 104), g.uniform(2.5, 6), g.uniform(1.5, 3), g.uniform(0, np.pi), 1.2, g.uniform(0.4, 1.2))
          for _ in range(40)]
    img = rendre(nx)
    ref = dims(img)
    for k in range(1, 4):
        for fl in (False, True):
            t = np.rot90(img, k)
            t = np.ascontiguousarray(t[:, ::-1] if fl else t)
            f = dims(t)
            for n in ref:
                a, b = ref[n], f[n]
                if not np.isfinite(a):
                    continue
                assert abs(a - b) <= 0.02 * max(1, abs(a)), (n, k, fl, a, b)


if __name__ == "__main__":
    for t in (test_isoles, test_amas_lymphocytes, test_type_lympho_pale, test_vesiculeux, test_cytoplasme_basophile, test_fusiformes,
              test_allonge_muscle, test_gros_motte, test_pale, test_provenance, test_anneau_ferme, test_sombre_motte, test_d4):
        t()
        print("OK", t.__name__)
