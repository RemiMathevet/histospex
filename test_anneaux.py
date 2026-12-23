"""Tests de la famille « anneaux » : anneaux synthétiques retrouvés au bon rayon, stroma uni sans anneau, centres roses,
couronnes de noyaux, invariance D4 (8 transformations du même patch). Usage : python test_anneaux.py"""
import numpy as np

import anneaux as A
import chroma

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
rng = np.random.default_rng(0)
yy, xx = np.indices((224, 224))


def rendre(od):
    return np.clip(I0 * 10.0 ** -(od + rng.normal(0, 0.01, od.shape)), 0, 255).astype(np.uint8)


def stroma():
    """Stroma éosinophile texturé, avec quelques noyaux épars (variance réaliste de H)."""
    from scipy import ndimage as ndi
    g = np.random.default_rng(1)
    od = np.zeros((224, 224, 3)) + 0.35 * S[:, 1]
    od += ndi.gaussian_filter(g.normal(0, 1, (224, 224)), 3)[..., None] * 0.08 * S[:, 0]
    od += np.clip(ndi.gaussian_filter(g.normal(0, 1, (224, 224)), 2), 0, None)[..., None] * 0.1 * S[:, 1]
    for cy, cx in g.integers(5, 219, (25, 2)):
        od[(yy - cy) ** 2 + (xx - cx) ** 2 < 9] = 0.8 * S[:, 0]
    return od


def avec_anneaux(centre="clair", R=20, n=6, noyaux=True):
    od = stroma()
    for cy, cx in [(50, 50), (50, 170), (112, 112), (170, 50), (170, 170), (112, 40)][:n]:
        r2 = (yy - cy) ** 2 + (xx - cx) ** 2
        od[r2 < (0.6 * R) ** 2] = 0.02 * S[:, 1] if centre == "clair" else 0.9 * S[:, 1]
        bord = (r2 >= (0.85 * R) ** 2) & (r2 < (1.15 * R) ** 2)
        if noyaux:
            ang = np.arctan2(yy - cy, xx - cx)
            bord &= (np.cos(10 * ang) > -0.3)                                  # couronne de noyaux, discontinue
        od[bord] = 0.9 * S[:, 0]
    return rendre(od)


def main():
    mpp = 1.0                                                                  # R = 20 px = 20 µm
    f = A.anneaux(NORM, avec_anneaux(), mpp, I0=I0)
    assert set(f) == set(A.noms()), "noms incohérents"
    assert f["anneaux_clair_20um"] > 0 and f["couronne_nucleaire_20um"] > 0, f
    assert np.isnan(f["anneaux_clair_80um"]) or f["anneaux_clair_80um"] == 0, "faux anneaux à 80 µm"
    u = A.anneaux(NORM, rendre(stroma()), mpp, I0=I0)
    assert all(u[k] == 0 or np.isnan(u[k]) for k in u if k.startswith(("anneaux_clair", "anneaux_rose", "couronne"))), "anneaux sur du stroma uni"
    r = A.anneaux(NORM, avec_anneaux(centre="rose"), mpp, I0=I0)
    assert r["anneaux_rose_20um"] > 0, r
    assert f["anneaux_couverture_med"] >= A.COUV_MIN
    # anneaux simples : 1 couche chacun (le bord), plus au plus le bord d'un anneau voisin vu dans le profil (≤ 3 R)
    assert 1 <= f["concentricite_couches"] < 1.5, f"anneau simple : {f['concentricite_couches']} couches"
    assert all(f[f"anneaux_clair_{r}um"] == 0 for r in (5, 10)), "faux petits anneaux dans les centres clairs"
    od = stroma()                                                              # pelure d'oignon : 3 anneaux concentriques
    r2 = (yy - 112) ** 2 + (xx - 112) ** 2
    od[r2 < 12 ** 2] = 0.02 * S[:, 1]
    for rr in (20, 32, 44):
        od[(r2 >= (rr - 3) ** 2) & (r2 < (rr + 3) ** 2)] = 0.9 * S[:, 0]
    o = A.anneaux(NORM, rendre(od), mpp, I0=I0)
    assert o["concentricite_couches"] >= 2.5, f"oignon : {o['concentricite_couches']} couches"
    # invariance D4 : 8 transformations, mêmes valeurs
    img = avec_anneaux()
    ref = A.anneaux(NORM, img, mpp, I0=I0)
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(img, k)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            g = A.anneaux(NORM, t, mpp, I0=I0)
            for n in ref:
                a, b = ref[n], g[n]
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-6 + 1e-6 * abs(a), (k, flip, n, a, b)
    print(f"anneaux OK : clair 20 µm {f['anneaux_clair_20um']:.0f}/mm², couronnes {f['couronne_nucleaire_20um']:.0f}/mm², "
          f"rose {r['anneaux_rose_20um']:.0f}/mm², couverture méd. {f['anneaux_couverture_med']:.2f}, "
          f"couches {f['concentricite_couches']}, invariance D4 exacte sur 8 transformations")


if __name__ == "__main__":
    main()
