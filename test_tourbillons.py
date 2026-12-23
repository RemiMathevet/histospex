"""Tests de la famille « tourbillons » : cible concentrique, étoile radiale, spirale logarithmique à 45°, bandes parallèles
(cohérentes mais sans tourbillon), invariance D4. Usage : python test_tourbillons.py"""
import numpy as np

import chroma
import tourbillons as TB

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
yy, xx = np.indices((224, 224)) - 111.5
r, phi = np.hypot(yy, xx) + 1e-6, np.arctan2(yy, xx)


def motif(phase):
    od = (0.35 + 0.3 * np.cos(phase))[..., None] * S[:, 1]
    return np.clip(I0 * 10.0 ** -od, 0, 255).astype(np.uint8)


def main():
    mpp = 1.0                                                                  # W = 15 et 40 µm gardés (15 et 40 px)
    cible = TB.tourbillons(NORM, motif(2 * np.pi * r / 10), mpp, I0=I0)        # anneaux concentriques, période 10 px
    etoile = TB.tourbillons(NORM, motif(24 * phi), mpp, I0=I0)                 # 24 rayons
    spirale = TB.tourbillons(NORM, motif(12 * (np.log(r) + phi)), mpp, I0=I0)  # spirale logarithmique, pas 45°
    bandes = TB.tourbillons(NORM, motif(2 * np.pi * (xx + yy) / 10), mpp, I0=I0)
    assert set(cible) == set(TB.noms())
    for nom, f in (("cible", cible), ("étoile", etoile), ("spirale", spirale)):
        assert f["vortex_E_40um_densite"] > 0, (nom, f["vortex_E_40um_densite"])
    assert cible["concentrique_part"] > 0.5 and cible["spiralite_med"] < 0.5, cible
    assert etoile["radial_part"] > 0.5 and etoile["spiralite_med"] < 0.5, etoile
    assert spirale["spiralite_med"] > 0.7, spirale
    assert bandes["coherence_E_4um_p50"] > 0.8, bandes["coherence_E_4um_p50"]
    assert bandes["tourbillon_E_40um_moy"] < 0.5 * cible["tourbillon_E_40um_moy"], (bandes["tourbillon_E_40um_moy"], cible["tourbillon_E_40um_moy"])
    img = motif(12 * (np.log(r) + phi))
    ref = TB.tourbillons(NORM, img, mpp, I0=I0)
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(img, k)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            g = TB.tourbillons(NORM, t, mpp, I0=I0)
            for n in ref:
                a, b = ref[n], g[n]
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-6 + 1e-4 * abs(a), (k, flip, n, a, b)
    print(f"tourbillons OK : cible concentrique {cible['concentrique_part']:.2f}, étoile radiale {etoile['radial_part']:.2f}, "
          f"spirale |sin 2α| {spirale['spiralite_med']:.2f}, bandes : cohérence {bandes['coherence_E_4um_p50']:.2f} et tourbillon "
          f"{bandes['tourbillon_E_40um_moy']:.2f} (cible {cible['tourbillon_E_40um_moy']:.2f}), invariance D4 sur 8 transformations")


if __name__ == "__main__":
    main()
