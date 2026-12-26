"""Toutes les familles DimDet sur une image en une seule passe : une décomposition CHROMA et
une détection de noyaux partagées (les familles mettent leurs noyaux, bassins et carte fine en cache dans d), au lieu d'une
passe par famille qui refait tout. Aucune famille n'écrase une clé de d (vérifié) ; les noms de dimensions ne se
recouvrent pas entre familles (vérifié par le contrôle ci-dessous).
Partage (22/12/2026, tampon.py) : flous, énergies, tenseurs de structure, cartes de compartiments, segmentation et mesures des
noyaux ne sont calculés qu'une fois par tuile ; entropie locale compilée (energie.py) et interpolation unique des profils
(courbure.py). × 1,63 à 0,25 µm/px, × 1,50 à 0,5, × 1,38 à 1, × 1,32 à 2 (16 familles, 24 tuiles) ; mêmes valeurs à 1e-14 près.
Grands flous par transformée en cosinus (tampon.flou) : encore × 1,42 / 1,21 / 1,35 / 1,42 aux mêmes échelles (28 images, aucun écart).
Taille de tuile : au moins 224 µm de côté (448 px à x20). En dessous, les comptes d'objets dépendent du
cadrage ; semis et pavage restent les plus bruités.
Contrôle : python dims_tuile.py (la tuile de exemple/ : mêmes valeurs qu'en passes séparées, et le gain de temps).
"""
import importlib

import numpy as np

FAMILLES = ("regions", "anneaux", "energie", "tourbillons", "courbure", "pavage", "semis", "compartiments", "objets",
            "noyaux", "noyaux_contexte", "compartiments_fins", "debris", "marques", "couplage", "polarite", "pigment", "globules",
            "cercles", "lamelles")


def _fn(fam):
    fn = getattr(importlib.import_module(fam), fam)
    return fn, "ref_lame" in fn.__code__.co_varnames[:fn.__code__.co_argcount]


def famille(fam, norm, img, mpp, I0=None, d=None, ref_lame=None):
    if fam == "regions":
        import dims_determ as DD
        from semis import etiquettes_noyaux
        d = norm.decompose(img, I0) if d is None else d
        r = DD.regions(norm, img, np.ones(img.shape[:2], int), mpp=mpp, I0=I0, d=d,
                       noyaux=etiquettes_noyaux(norm, img, mpp, I0, d, ref_lame)[0]).get(1)
        if r is None:
            from compartiments import noms_regions
            return {k: np.nan for k in noms_regions()}
        return r
    fn, prend_ref = _fn(fam)
    return fn(norm, img, mpp, I0=I0, d=d, **({"ref_lame": ref_lame} if prend_ref else {}))


def toutes(norm, img, mpp, I0=None, ref_lame=None, familles=FAMILLES):
    d = norm.decompose(img, I0)
    out = {}
    for fam in familles:
        f = famille(fam, norm, img, mpp, I0, d, ref_lame)
        doublons = set(f) & set(out)
        if doublons:
            raise ValueError(f"{fam} : dimensions déjà prises par une autre famille : {sorted(doublons)[:5]}")
        out.update(f)
    return out


if __name__ == "__main__":
    import json, time
    from pathlib import Path
    from PIL import Image
    import echelle
    ex = Path(__file__).parent / "exemple"; cal = json.loads((ex / "gtex_rein.json").read_text())
    N, I0 = echelle.de_calib(cal); mpp = 2 * cal["mpp"]; ref = cal["ref_lame"] * N.gains[0]
    img = np.asarray(Image.open(ex / "gtex_rein.png").convert("RGB").reduce(2))
    t0 = time.time(); a = {}
    for fam in FAMILLES:
        a.update(famille(fam, N, img, mpp, I0, None, ref))       # une passe par famille (décomposition et noyaux refaits)
    t1 = time.time(); b = toutes(N, img, mpp, I0, ref); t2 = time.time()
    assert set(a) == set(b), set(a) ^ set(b)
    ecarts = [k for k in a if not ((np.isnan(a[k]) and np.isnan(b[k])) or abs(a[k] - b[k]) <= 1e-9 + 1e-6 * abs(a[k]))]
    assert not ecarts, [(k, a[k], b[k]) for k in ecarts[:5]]
    print(f"dims_tuile OK : {len(b)} dimensions identiques ; passes séparées {t1 - t0:.2f} s, passe unique {t2 - t1:.2f} s "
          f"(× {(t1 - t0) / (t2 - t1):.1f})")
