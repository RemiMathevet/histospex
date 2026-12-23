"""Tests de la famille « courbure et ondulation » : bandes droites (courbures nulles, pas d'ondulation, une seule
direction), cible (flexion ≈ 1/R, pas d'éventail), étoile (éventail), fibres sinusoïdales (période retrouvée),
invariance D4. Usage : python test_courbure.py"""
import numpy as np

import chroma
import courbure as CB

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
yy, xx = np.indices((224, 224)) - 111.5
r, phi = np.hypot(yy, xx) + 1e-6, np.arctan2(yy, xx)


def motif(onde):                      # onde ∈ [−1, 1] ; minimum d'éosine gardé dans le tissu
    od = (0.5 + 0.3 * onde)[..., None] * S[:, 1]
    return np.clip(I0 * 10.0 ** -od, 0, 255).astype(np.uint8)


def main():
    mpp = 1.0
    f = lambda o: CB.courbure(NORM, motif(o), mpp, I0=I0)
    bandes = f(np.cos(2 * np.pi * (xx + yy) / 10))
    cible = f(np.cos(2 * np.pi * r / 10))
    etoile = f(np.cos(24 * phi))
    onde = motif(np.cos(2 * np.pi * (yy - 4 * np.sin(2 * np.pi * xx / 40)) / 8))   # fibres sinusoïdales, λ = 40 µm
    ondule = CB.courbure(NORM, onde, mpp, I0=I0)
    assert set(bandes) == set(CB.noms())
    assert bandes["courbure_bend_4um_p50"] < 2 and bandes["courbure_splay_4um_p50"] < 2, bandes
    assert bandes["persistance_um"] == 74 and bandes["ondulation_force"] < 0.03, bandes
    assert 1000 / 200 < cible["courbure_bend_4um_p50"] < 1000 / 30, cible["courbure_bend_4um_p50"]
    assert cible["courbure_splay_4um_p50"] < cible["courbure_bend_4um_p50"] / 3, cible
    assert etoile["courbure_splay_4um_p50"] > 3 * etoile["courbure_bend_4um_p50"], etoile
    assert 32 <= ondule["ondulation_periode_um"] <= 48 and ondule["ondulation_force"] > 0.1, ondule
    ref = ondule
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(onde, k)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            g = CB.courbure(NORM, t, mpp, I0=I0)
            for n in ref:
                a, b = ref[n], g[n]
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-6 + 1e-4 * abs(a), (k, flip, n, a, b)
    print(f"courbure OK : bandes bend {bandes['courbure_bend_4um_p50']:.2f} mm⁻¹ persistance {bandes['persistance_um']:.0f} µm ; "
          f"cible bend {cible['courbure_bend_4um_p50']:.1f} / splay {cible['courbure_splay_4um_p50']:.1f} ; étoile splay "
          f"{etoile['courbure_splay_4um_p50']:.1f} / bend {etoile['courbure_bend_4um_p50']:.1f} ; ondulation {ondule['ondulation_periode_um']:.0f} µm "
          f"(force {ondule['ondulation_force']:.2f}, {ondule['ondulation_angle']:.0f}°) ; D4 sur 8 transformations")


if __name__ == "__main__":
    main()
