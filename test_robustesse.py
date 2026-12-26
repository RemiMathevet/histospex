"""Tests de robustesse et de régression sur cas limites : tuiles vides / uniformes / petites, noyaux colinéaires,
détection H&E vs HES dans echelle, profils de courbure avec NaN, absences hors échelle, cas dégénérés et reproductibilité
exacte sur exemple/gtex_rein.png.
Usage : pytest test_robustesse.py   ou   python test_robustesse.py"""
import json
import math
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

import absences
import chroma
import courbure as CB
import dims_determ as DD
import dims_tuile as DT
import dims_v1 as V1
import echelle
import globules as GL
import lamelles as LA
import noyaux as NX
import semis as SM

ICI = Path(__file__).parent
S_HES = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]])
S_HES /= np.linalg.norm(S_HES, axis=0)
I0_HES = np.array([240.0, 240.0, 240.0])
CAL_HES = {"I0": I0_HES.tolist(), "stats": {"mu": [0.2, 0.25, 0.18], "sigma": [0.1, 0.1, 0.1]},
           "stain_vectors": dict(zip("HES", S_HES.T.tolist()))}
N_HES, _ = echelle.de_calib(CAL_HES)


def _tuile_noyaux(pts, taille=224, mpp=0.5):
    od = np.zeros((taille, taille, 3)) + 0.35 * S_HES[:, 1]
    yy, xx = np.indices((taille, taille)) * mpp
    for cy, cx in pts:
        od[(yy - cy) ** 2 + (xx - cx) ** 2 < 9.0] = 1.0 * S_HES[:, 0]
    return np.clip(I0_HES * 10.0 ** -od, 0, 255).astype(np.uint8)


def test_schema_tuiles_vides_uniformes_et_petites():
    """Une tuile blanche, noire, uniforme ou minuscule renvoie toujours exactement les 855 dimensions, sans Inf,
    compatibles avec dims_v1.filtrer et sans RuntimeWarning d'overflow."""
    attendues = set(V1.V1)
    cas = {
        "blanc": np.full((64, 64, 3), 255, np.uint8),
        "noir": np.zeros((64, 64, 3), np.uint8),
        "rose": np.full((64, 64, 3), (230, 150, 190), np.uint8),
        "rouge": np.full((64, 64, 3), (200, 60, 50), np.uint8),
        "petit_8": np.full((8, 8, 3), (230, 150, 190), np.uint8),
        "minuscule_2": np.full((2, 2, 3), (230, 150, 190), np.uint8),
    }
    for mpp in (0.5, 2.0):
        for nom, img in cas.items():
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                f = DT.toutes(N_HES, img, mpp, I0_HES, 1.2)
            assert set(f) == attendues, (nom, mpp, len(f), sorted(attendues ^ set(f))[:5])
            assert not any(math.isinf(v) for v in f.values()), (nom, mpp)
            assert len(V1.filtrer(f)) == 720
            rw = [w for w in ws if issubclass(w.category, RuntimeWarning)]
            assert not rw, (nom, mpp, [(str(w.message), w.filename, w.lineno) for w in rw])


def test_noyaux_colineaires_sans_qhull_error():
    """Des noyaux alignés (Delaunay dégénéré) ou dupliqués ne lèvent ni QhullError ni division par zéro."""
    for n_pts in (5, 12):
        pts = [(56.0, 10.0 + 8.0 * i) for i in range(n_pts)]
        f = DT.toutes(N_HES, _tuile_noyaux(pts), 0.5, I0_HES, 1.2)
        assert set(f) == set(V1.V1)
        assert not any(math.isinf(v) for v in f.values())
    # points dupliqués et masque tissu vide dans semis.statistiques
    dup = np.array([[10.0, 10.0]] * 12)
    s_dup = SM.statistiques(dup, np.ones((64, 64), bool), 1.0, "semis_")
    assert math.isnan(s_dup["semis_ppv_cv"]) and "semis_psi6_med" not in s_dup
    pts_ok = np.random.default_rng(0).uniform(5, 55, (15, 2))
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        SM.statistiques(pts_ok, np.zeros((64, 64), bool), 1.0, "semis_")
        assert math.isnan(SM.correlation_croisee(pts_ok[:5], pts_ok[5:10], np.zeros((64, 64), bool), 1.0, 10.0))
    assert not [w for w in ws if issubclass(w.category, RuntimeWarning)]


def test_echelle_safran_gains_egaux():
    """de_calib reconnaît une lame HES même quand g_S == g_E (lame très pâle bornée à G_MAX ou médianes = CIBLE)."""
    n_pale, _ = echelle.de_calib({**CAL_HES, "stats": {"mu": [0.01, 0.01, 0.01]}})
    n_cible, _ = echelle.de_calib({**CAL_HES, "stats": {"mu": list(echelle.CIBLE)}})
    n_he, _ = echelle.de_calib({**CAL_HES, "stats": {"mu": [0.2, 0.25, 0.001]}})
    assert n_pale.safran is True and n_cible.safran is True and n_he.safran is False
    # compatibilité directe Echelle(norm, g) sans argument safran
    base = chroma.CHROMA(CAL_HES)
    assert echelle.Echelle(base, (1.6, 1.3, 1.3)).safran is False
    assert echelle.Echelle(base, (1.6, 1.3, 2.0)).safran is True
    assert echelle.Echelle(base, (1.0, 1.0, 1.0), safran=True).safran is True


def test_dims_determ_masque_vide_et_blanc():
    """couleur() et morpho() lèvent ValueError sur masque vide ; morpho() sur blanc (T < 0) n'émet pas de RuntimeWarning."""
    vide = np.zeros((32, 32), bool)
    img = np.full((32, 32, 3), 255, np.uint8)
    for fn in (lambda: DD.couleur(N_HES, img, vide, I0=I0_HES), lambda: DD.morpho(N_HES, img, vide, I0=I0_HES)):
        try:
            fn()
            assert False, "ValueError attendue sur masque vide"
        except ValueError:
            pass
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        DD.morpho(N_HES, img, np.ones((32, 32), bool), I0=I0_HES)
    assert not [w for w in ws if issubclass(w.category, RuntimeWarning)]


def test_courbure_profil_avec_nan():
    """Un profil d'alignement avec NaN en fin de courbe trouve quand même le rebond d'ondulation ; un profil tout NaN
    laisse persistance_um à NaN."""
    orig = CB.profil
    try:
        # profil synthétique : creux à i=2 (-0.2), rebond à i=5 (0.6), puis NaN
        def faux_profil(u, fib, d_px):
            r = np.full(len(d_px), np.nan)
            r[:7] = [0.9, 0.4, -0.2, 0.1, 0.4, 0.6, 0.3]
            return r
        CB.profil = faux_profil
        yy, xx = np.indices((224, 224))
        d = {"T": np.full((224, 224), 0.5), "E": 0.5 + 0.3 * np.cos(2 * np.pi * yy / 10)}
        f = CB._courbure(d, "E", 1.0)
        assert f["ondulation_periode_um"] == 12.0 and abs(f["ondulation_force"] - 0.8) < 1e-12, f
        # profil tout NaN -> persistance_um reste NaN
        CB.profil = lambda u, fib, d_px: np.full(len(d_px), np.nan)
        f_nan = CB._courbure(d, "E", 1.0)
        assert math.isnan(f_nan["persistance_um"]) and math.isnan(f_nan["ondulation_force"])
    finally:
        CB.profil = orig


def test_absences_courbure_et_concentricite():
    """concentricite_couches et les synthèses de courbure sont déclarées hors échelle (code 1) quand aucune échelle ne passe."""
    for nom in ("concentricite_couches", "fibres_part", "persistance_um", "ondulation_periode_um",
                "ondulation_force", "ondulation_angle", "safran_fibres_part", "safran_persistance_um"):
        assert not absences.a_l_echelle(nom, mpp=8.0, cote=10), nom
        assert absences.a_l_echelle(nom, mpp=0.5, cote=224), nom
    r = absences.raisons([np.nan, np.nan], ["concentricite_couches", "persistance_um"], mpp=8.0, cote=10, safran=True)[0]
    assert r.tolist() == [1, 1], r


def test_noyaux_lamelles_globules_cas_limites():
    """Cas limites isolés : mediane_par_etiquette sur carte vide, _sigmo extrême et n[2]==0, globules.forme sur masque vide."""
    med = NX.mediane_par_etiquette(np.ones((16, 16)), np.zeros((16, 16), np.int32), np.array([1, 2]))
    assert med.shape == (2,) and np.isnan(med).all()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        assert 0.0 <= LA._sigmo(-100.0, 0.03) < 1e-100 and LA._sigmo(100.0, 0.03) == 1.0
    assert not [w for w in ws if issubclass(w.category, RuntimeWarning)]
    n_ort = chroma.CHROMA({"I0": I0_HES.tolist(), "stats": {"mu": [0.2] * 3, "sigma": [0.1] * 3},
                           "stain_vectors": {"H": [0.0, 0.0, 1.0], "E": [1.0, 0.0, 0.0], "S": [0.0, 1.0, 0.0]}})
    img = np.full((64, 64, 3), (220, 150, 180), np.uint8)
    fl = LA.lamelles(n_ort, img, 0.5, I0_HES, {**n_ort.decompose(img, I0_HES), "_safran": False})
    assert np.isfinite(fl["lamelles_elast_mm_mm2"]) and np.isfinite(fl["lamelles_neutres_part"])
    circ, n_sp, ang, pts = GL.forme(np.zeros((16, 16), bool), 0.2)
    assert math.isnan(circ) and n_sp == 0 and math.isnan(ang) and pts == []


def test_determinisme_exemple_gtex():
    """Deux appels successifs sur exemple/gtex_rein.png donnent exactement les mêmes 855 valeurs, au bit près."""
    if not (ICI / "exemple").is_dir():
        return                                           # l'exemple ne vit que dans la version publique
    cal = json.loads((ICI / "exemple/gtex_rein.json").read_text())
    img = np.asarray(Image.open(ICI / "exemple/gtex_rein.png").convert("RGB"))
    N, I0 = echelle.de_calib(cal)
    ref = cal["ref_lame"] * N.gains[0]
    a = DT.toutes(N, img, cal["mpp"], I0, ref)
    b = DT.toutes(N, img, cal["mpp"], I0, ref)
    assert set(a) == set(b) == set(V1.V1)
    assert not any(math.isinf(v) for v in a.values())
    for k in a:
        assert np.array_equal(a[k], b[k], equal_nan=True), (k, a[k], b[k])


if __name__ == "__main__":
    for t in (test_schema_tuiles_vides_uniformes_et_petites, test_noyaux_colineaires_sans_qhull_error,
              test_echelle_safran_gains_egaux, test_dims_determ_masque_vide_et_blanc, test_courbure_profil_avec_nan,
              test_absences_courbure_et_concentricite, test_noyaux_lamelles_globules_cas_limites,
              test_determinisme_exemple_gtex):
        t()
        print("OK", t.__name__)
