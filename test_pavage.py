"""Tests de la famille « pavage » : loges pâles à parois roses (graisse), loges roses à cloisons pâles (fibres en coupe),
follicules à colloïde jointifs ou épars (polarité éosine, contiguïté), bandes longitudinales (allongement), stroma
texturé sans loges, invariance D4. Usage : python test_pavage.py"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import chroma
import pavage as PV

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
g = np.random.default_rng(0)
N, PAS = 224, 50


def voronoi():
    c = np.arange(PAS // 2, N, PAS, dtype=float)
    pts = np.array([(y + g.uniform(-10, 10), x + g.uniform(-10, 10)) for y in c for x in c])
    yy, xx = np.indices((N, N))
    lab = cKDTree(pts).query(np.c_[yy.ravel(), xx.ravel()])[1].reshape(N, N)
    paroi = np.zeros((N, N), bool)
    paroi[1:] |= lab[1:] != lab[:-1]
    paroi[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    return ndi.binary_dilation(paroi), len(pts)


def rendre(od):
    return np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.01, od.shape)), 0, 255).astype(np.uint8)


def main():
    mpp = 1.0
    paroi, n = voronoi()
    graisse = rendre(np.where(paroi, 0.6, 0.03)[..., None] * S[:, 1])
    fibres = rendre(np.where(paroi, 0.03, 0.6)[..., None] * S[:, 1])
    tex = ndi.gaussian_filter(g.normal(0, 1, (N, N)), 2)
    stroma = rendre((0.35 + 0.25 * tex / tex.std())[..., None].clip(0.05, None) * S[:, 1])
    fg, ff, fs = (PV.pavage(NORM, im, mpp, I0=I0) for im in (graisse, fibres, stroma))
    attendu = n / (N * mpp / 1000) ** 2
    assert set(fg) == set(PV.noms())
    assert 0.6 * attendu < fg["pavage_clair_70um_densite"] < 1.3 * attendu, (fg["pavage_clair_70um_densite"], attendu)
    assert fg["pavage_clair_70um_part"] > 0.6 and fg["pavage_sombre_70um_part"] < 0.2, fg
    assert ff["pavage_sombre_70um_part"] > 0.6 and ff["pavage_clair_70um_part"] < 0.2, ff
    assert 4 <= fg["pavage_clair_70um_voisins_moy"] <= 7 and fg["pavage_clair_70um_solidite_med"] > 0.85, fg
    # texture de taches aléatoires : quelques loges de 70 µm à contraste limite (≈ 1 z) passent encore (limite connue)
    assert max(fs[f"pavage_{p}_{d:g}um_part"] for p in PV.POLARITES for d in (25.0, 70.0)) < 0.25, fs
    # follicules à colloïde (E) bordés de noyaux (H) : jointifs (Voronoï) ou épars dans du stroma
    paroi2 = ndi.binary_dilation(paroi, iterations=1)
    jointifs = rendre(np.where(paroi2[..., None], 0.5 * S[:, 0] + 0.1 * S[:, 1], 0.6 * S[:, 1]))
    yy, xx = np.indices((N, N)); rr = np.full((N, N), 1e9)
    for cy in (45, 179):
        for cx in (45, 179):
            rr = np.minimum(rr, np.hypot(yy - cy, xx - cx))
    fib = ndi.gaussian_filter(g.normal(0, 1, (N, N)), (1, 6))                       # stroma interfolliculaire : fibres et noyaux
    stroma_od = (0.3 + 0.15 * fib / fib.std())[..., None].clip(0.05, None) * S[:, 1]
    for cy, cx in g.integers(0, N, (60, 2)):
        stroma_od[max(cy - 2, 0):cy + 2, max(cx - 2, 0):cx + 2] = 0.6 * S[:, 0]
    epars = rendre(np.where((rr < 25)[..., None], 0.6 * S[:, 1], np.where((rr < 29)[..., None], 0.5 * S[:, 0] + 0.1 * S[:, 1], stroma_od)))
    fj, fe = PV.pavage(NORM, jointifs, mpp, I0=I0), PV.pavage(NORM, epars, mpp, I0=I0)
    assert fj["pavage_eosine_70um_part"] > 0.6, fj      # (la T synthétique de la paroi diffère de la colloïde : « clair » la voit aussi)
    assert fj["pavage_eosine_70um_contiguite_med"] > 0.7, fj["pavage_eosine_70um_contiguite_med"]
    # épars : des morceaux de stroma bordés de follicules passent aussi pour des loges ; on exige seulement jointifs ≫ épars
    assert fe["pavage_eosine_70um_densite"] > 0 and fe["pavage_eosine_70um_contiguite_med"] < fj["pavage_eosine_70um_contiguite_med"] - 0.3, fe
    # fibres en coupe longitudinale : bandes roses de 20 px séparées par des fentes pâles
    bandes = rendre(np.where((yy % 23 < 3)[..., None], 0.03 * S[:, 1], 0.6 * S[:, 1]))
    fb = PV.pavage(NORM, bandes, mpp, I0=I0)
    assert fb["pavage_sombre_70um_allongement_med"] > 3 and ff["pavage_sombre_70um_allongement_med"] < 2, (fb, ff)
    ref = fj
    img = jointifs
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(img, k)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            h = PV.pavage(NORM, t, mpp, I0=I0)
            for nm in ref:
                a, b = ref[nm], h[nm]
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-6 + 1e-4 * abs(a), (k, flip, nm, a, b)
    print(f"pavage OK : graisse {fg['pavage_clair_70um_densite']:.0f} loges/mm² (attendu {attendu:.0f}), part {fg['pavage_clair_70um_part']:.2f}, "
          f"voisins {fg['pavage_clair_70um_voisins_moy']:.1f}, solidité {fg['pavage_clair_70um_solidite_med']:.2f} ; fibres part sombre "
          f"{ff['pavage_sombre_70um_part']:.2f} ; stroma part max {max(fs[f'pavage_{p}_{d:g}um_part'] for p in PV.POLARITES for d in (25.0, 70.0)):.2f} ; "
          f"colloïde jointive : part éosine {fj['pavage_eosine_70um_part']:.2f}, contiguïté {fj['pavage_eosine_70um_contiguite_med']:.2f} ; "
          f"éparse {fe['pavage_eosine_70um_contiguite_med']:.2f} ; allongement bandes {fb['pavage_sombre_70um_allongement_med']:.1f} / "
          f"Voronoï {ff['pavage_sombre_70um_allongement_med']:.1f} ; invariance D4 sur 8 transformations")


if __name__ == "__main__":
    main()
