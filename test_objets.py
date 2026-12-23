"""Tests « objets et graphe » : glandes (lumière blanche bordée d'un anneau de noyaux) dans un stroma fibreux, nids
(amas pleins de noyaux) dans le même stroma ; relations « entoure », densités de glandes et de nids, noyaux bordant
les lumières, invariance D4. Usage : python test_objets.py"""
import numpy as np

import chroma
import objets as OB

S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S /= np.linalg.norm(S, axis=0)
I0 = np.array([240., 240., 240.])
NORM = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
g = np.random.default_rng(0)
N, MPP = 448, 0.5                                     # 224 µm


def image(glandes=True):
    yy, xx = np.indices((N, N)) * MPP
    od = (0.45 + 0.3 * np.cos(2 * np.pi * (xx + 0.4 * yy) / 4))[..., None] * S[:, 1]   # stroma fibreux
    centres = [(56, 56), (56, 168), (168, 56), (168, 168)]
    for cy, cx in centres:
        r = np.hypot(yy - cy, xx - cx)
        od[r < 32] = 0.3 * S[:, 1]
        if glandes:                                             # anneau de noyaux autour d'une lumière
            pts = [(cy + 22 * np.sin(a), cx + 22 * np.cos(a)) for a in np.arange(0, 2 * np.pi, 2 * np.pi / 22)]
        else:                                                   # nid : disque de noyaux distincts (pas 7,5 µm ; v0.3 :
            pts = [(cy + dy, cx + dx) for dy in np.arange(-22.5, 23, 7.5) for dx in np.arange(-22.5, 23, 7.5)
                   if np.hypot(dy, dx) <= 24]                   # une masse de H pleine n'est pas un noyau)
        for ny, nx in pts:
            od[(yy - ny) ** 2 + (xx - nx) ** 2 < 9] = 0.9 * S[:, 0]
        if glandes:
            od[r < 16] = 0.0                                    # lumière
    return np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.005, od.shape)), 0, 255).astype(np.uint8)


def cryptes():
    """Nappe de noyaux serrés percée de 9 petites lumières (rayon 3 µm) bordées de noyaux : invisibles à 10 µm."""
    yy, xx = np.indices((N, N)) * MPP
    od = np.zeros((N, N, 3)) + 0.35 * S[:, 1]
    cent = [(cy, cx) for cy in (40, 112, 184) for cx in (40, 112, 184)]
    noyaux = [(y, x) for y in np.arange(4, 224, 7.5) for x in np.arange(4, 224, 7.5)
              if min(np.hypot(y - cy, x - cx) for cy, cx in cent) > 7]
    for cy, cx in cent:
        noyaux += [(cy + 7 * np.sin(a), cx + 7 * np.cos(a)) for a in np.arange(0, 2 * np.pi, 2 * np.pi / 7)]
    for ny, nx in noyaux:
        od[(yy - ny) ** 2 + (xx - nx) ** 2 < 6.25] = 0.9 * S[:, 0]
    for cy, cx in cent:
        od[np.hypot(yy - cy, xx - cx) < 3] = 0.0
    return np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.005, od.shape)), 0, 255).astype(np.uint8), len(cent)


def follicules():
    """4 disques de colloïde (rayon 20 µm) bordés d'un anneau de noyaux, dans un stroma rose."""
    yy, xx = np.indices((N, N)) * MPP
    od = np.zeros((N, N, 3)) + 0.3 * S[:, 1]
    cent = [(56, 56), (56, 168), (168, 56), (168, 168)]
    for cy, cx in cent:
        od[np.hypot(yy - cy, xx - cx) < 20] = 0.6 * S[:, 1]
        for a in np.arange(0, 2 * np.pi, 2 * np.pi / 18):
            ny, nx = cy + 22 * np.sin(a), cx + 22 * np.cos(a)
            od[(yy - ny) ** 2 + (xx - nx) ** 2 < 9] = 0.9 * S[:, 0]
    return np.clip(I0 * 10.0 ** -(od + g.normal(0, 0.005, od.shape)), 0, 255).astype(np.uint8), len(cent)


def main():
    ig, im = image(True), image(False)
    fg, fn = OB.objets(NORM, ig, MPP, I0=I0), OB.objets(NORM, im, MPP, I0=I0)
    attendu = 4 / (N * MPP / 1000) ** 2
    assert set(fg) == set(OB.noms())
    assert fg["entoure_cellulaire_vide_part"] > 0.9, fg["entoure_cellulaire_vide_part"]
    assert 0.7 * attendu <= fg["glandes_densite"] <= 1.3 * attendu, (fg["glandes_densite"], attendu)
    assert fn["glandes_densite"] == 0 and fn["entoure_fibreux_cellulaire_part"] > 0.9, fn
    assert 0.7 * attendu <= fn["nids_densite"] <= 1.3 * attendu, (fn["nids_densite"], attendu)
    assert fg["noyaux_bord_vide_part"] > 0.5 > fn["noyaux_bord_vide_part"], (fg["noyaux_bord_vide_part"], fn["noyaux_bord_vide_part"])
    # niveau fin (v0.2) : petites lumières dans le compartiment cellulaire, loges de colloïde bordées de noyaux
    ic, nc = cryptes()
    fc = OB.objets(NORM, ic, MPP, I0=I0)
    attendu_c = nc / (N * MPP / 1000) ** 2
    assert fc["glandes_densite"] < 0.5 * attendu_c, fc["glandes_densite"]                       # invisibles à 10 µm
    assert 0.7 * attendu_c <= fc["fin_lumiere_cellulaire_densite"] <= 1.3 * attendu_c, (fc["fin_lumiere_cellulaire_densite"], attendu_c)
    assert fc["fin_lumiere_cellulaire_bordee_part"] > 0.8, fc["fin_lumiere_cellulaire_bordee_part"]
    il, nl = follicules()
    fl = OB.objets(NORM, il, MPP, I0=I0)
    grandes = [k for k in ("cellulaire", "fibreux", "amorphe") if (fl[f"fin_loge_{k}_aire_med_um2"] or 0) > 600]
    assert grandes, fl
    loges = {k: fl[f"fin_loge_{k}_aire_med_um2"] for k in grandes}
    assert any(800 <= v <= 1600 for v in loges.values()), loges                  # π·(20 − ~2)² ≈ 1000 µm²
    for r in range(4):
        for flip in (False, True):
            t = np.rot90(ig, r)
            t = np.ascontiguousarray(t[:, ::-1] if flip else t)
            h = OB.objets(NORM, t, MPP, I0=I0)
            for nm in fg:
                a, b = fg[nm], h[nm]
                # v0.3 : détecteur noyaux.py (structurants par distance, symétriques) : invariance à l'arrondi près
                assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-9 + 1e-6 * abs(a), (r, flip, nm, a, b)
    print(f"objets OK : glandes {fg['glandes_densite']:.0f}/mm² (attendu {attendu:.0f}), lumières entourées d'épithélium "
          f"{fg['entoure_cellulaire_vide_part']:.2f}, noyaux bordant une lumière {fg['noyaux_bord_vide_part']:.2f} ; nids "
          f"{fn['nids_densite']:.0f}/mm², entourés de stroma {fn['entoure_fibreux_cellulaire_part']:.2f} ; niveau fin : cryptes "
          f"{fc['fin_lumiere_cellulaire_densite']:.0f}/mm² (attendu {attendu_c:.0f}, grossier {fc['glandes_densite']:.0f}), bordées "
          f"{fc['fin_lumiere_cellulaire_bordee_part']:.2f} ; follicules : loges {', '.join(f'{k} {v:.0f} µm²' for k, v in loges.items())} ; invariance D4 à 1e-6 près sur 8 transformations")


if __name__ == "__main__":
    main()
