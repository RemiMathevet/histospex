"""Tests « compartiments fins » : un champ synthétique à quatre quadrants (glande : lumière bordée de noyaux
épithéliaux ; graisse : vides à cloisons minces ; vaisseau : lumière à hématies ; nappe lymphoïde à côté d'une plage
myxoïde), classe dominante de chaque région, dimensions, invariance D4. Usage : python test_compartiments_fins.py"""
import numpy as np

import chroma
import compartiments_fins as CF

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
g = np.random.default_rng(0)
N, MPP = 448, 0.5                                     # 224 µm
YY, XX = np.indices((N, N)) * MPP
INV = {c: k for k, c in CF.FINS.items()}


def champ():
    od = (0.45 + 0.3 * np.cos(2 * np.pi * (XX + 0.4 * YY) / 4))[..., None] * S[:, 1] + 0.1 * S[:, 0]   # stroma fibreux
    zones = {}
    # glande (centre 56, 56) : cytoplasme épithélial, noyaux de 8 µm à 22 µm du centre, lumière de 14 µm
    r = np.hypot(YY - 56, XX - 56)
    od[r < 30] = 0.5 * S[:, 1] + 0.1 * S[:, 0]
    for a in np.arange(0, 2 * np.pi, 2 * np.pi / 16):
        od[(YY - 56 - 22 * np.sin(a)) ** 2 + (XX - 56 - 22 * np.cos(a)) ** 2 < 16] = 0.9 * S[:, 0]
    od[r < 14] = 0.0
    zones["lumiere"] = r < 12
    # graisse (quadrant haut droit) : vides de 30 µm, cloisons de 2 µm, un noyau sur une cloison
    q = (YY < 110) & (XX > 114)
    sep = ((np.mod(YY, 32) < 2) | (np.mod(XX - 114, 32) < 2)) & q
    od[q] = 0.0
    od[sep] = 0.4 * S[:, 1]
    zones["cloisonne"] = q & ~ndi_dilate(sep, 6) & (YY > 4) & (XX < 220)
    # vaisseau (centre 168, 56) : paroi éosinophile, lumière de 14 µm, hématies dedans
    r = np.hypot(YY - 168, XX - 56)
    od[r < 22] = 0.6 * S[:, 1] + 0.1 * S[:, 0]
    od[r < 14] = 0.0
    zones["vaisseau"] = r < 12
    # nappe lymphoïde (haut du quadrant bas droit) et plage myxoïde (bas)
    for cy in np.arange(120, 160, 6.5):
        for cx in np.arange(124, 216, 6.5):
            od[(YY - cy - g.normal(0, 0.3)) ** 2 + (XX - cx - g.normal(0, 0.3)) ** 2 < 4.84] = 0.9 * S[:, 0]   # Ø 4,4 µm (jugés : médiane 4,1, p95 5,0)
    zones["lymphoide"] = (YY > 125) & (YY < 155) & (XX > 130) & (XX < 210)
    m = (YY > 175) & (YY < 220) & (XX > 125) & (XX < 220)
    od[m] = 0.09 * S[:, 0] + 0.02 * S[:, 1]
    zones["myxoide"] = (YY > 180) & (YY < 215) & (XX > 130) & (XX < 215)
    img = np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.005, od.shape)), 0, 255).astype(np.uint8)
    for k in range(25):                                     # hématies (règle G/R, B/R, R de dims_determ)
        a, rr = g.uniform(0, 2 * np.pi), g.uniform(0, 9)
        img[(YY - 168 - rr * np.sin(a)) ** 2 + (XX - 56 - rr * np.cos(a)) ** 2 < 4] = (200, 70, 70)
    return img, zones


def ndi_dilate(m, it):
    from scipy import ndimage as ndi
    return ndi.binary_dilation(m, iterations=it)


def main():
    img, zones = champ()
    F = CF.carte_fine(NORM, img, MPP, I0=I0)
    for c, z in zones.items():
        k, n = np.unique(F[z], return_counts=True)
        dom = CF.FINS[int(k[np.argmax(n)])]
        assert dom == c and n.max() / n.sum() > 0.6, (c, {CF.FINS[int(a)]: int(b) for a, b in zip(k, n)})
    f = CF.compartiments_fins(NORM, img, MPP, I0=I0)
    assert set(f) == set(CF.noms())
    assert f["fin_lumiere_densite"] > 0 and f["fin_vaisseau_densite"] > 0 and f["fin_cloisonne_densite"] > 0, f
    assert 400 <= f["fin_cloisonne_aire_med_um2"] <= 1000, f["fin_cloisonne_aire_med_um2"]
    assert f["fin_contact_epithelial_lumiere"] > 0, f
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(img, k)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            h = CF.compartiments_fins(NORM, t, MPP, I0=I0)
            for n in f:
                a, b = f[n], h[n]
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-9 + 1e-6 * abs(a), (k, flip, n, a, b)
    print("compartiments_fins OK : " + ", ".join(f"{c} retrouvé" for c in zones) + f" ; graisse {f['fin_cloisonne_aire_med_um2']:.0f} µm² "
          f"par vide ; lumière bordée à {f['fin_lumiere_bord_moy']:.2f} ; {len(f)} dimensions ; invariance D4 à 1e-6 près")


if __name__ == "__main__":
    main()
