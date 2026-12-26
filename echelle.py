"""Échelle commune des concentrations : les DimDet se mesurent APRÈS CHROMA (22/12/2026).

decompose() sépare les colorants mais garde l'intensité brute de la lame, alors que les seuils des familles (vide, énergie
basse, entropie sur [0, 2], plancher des germes…) sont en unités absolues. Une lame pâle voyait donc sa moitié classée vide.
Ici chaque canal est multiplié par un gain de lame, comme CHROMA.transfer (rang 3, gain médiane cible / médiane lame borné,
résidu K inchangé), mais dans l'espace des concentrations : pas d'aller-retour par une image 8 bits.
CIBLE = unités dans lesquelles les seuils sont écrits. Un seuil est ainsi relatif à la lame, quelle que soit sa pâleur.

    N, I0 = de_calib(calib)                      # puis dims_tuile.toutes(N, img, mpp, I0, ref_lame)
ref_lame doit être mesuré avec le même N, ou à l'échelle brute puis multiplié par N.gains[0].
Banc public (PLISM, 7 scanners), concentrations brutes -> gain par lame : part de variance due au champ 0,61 -> 0,73, dims stables
(>= 0,8) 62 -> 162, instables (< 0,5) 115 -> 57. Une lame très pauvre en noyaux atteint souvent la borne G_MAX sur H.
Contrôle : python echelle.py
"""
import numpy as np

import chroma

CIBLE = (0.188, 0.255, 0.181)   # médianes H, E, S du tissu ; H et E = médiane de 1 967 lames GTEx, S = E × 0,71 (rapport
                                # médian S / E mesuré sur des lames HES internes)
G_MAX = 6.0                     # borne du gain, comme z_clip de CHROMA.transfer


def gains(mu, cible=CIBLE):
    """Gains (H, E, S) d'une lame de médianes de concentration mu (rang 3, support positif : stats_full.mu)."""
    mu, cible = np.asarray(mu, float), np.asarray(cible, float)
    g = np.clip(np.divide(cible, mu, out=np.ones(3), where=mu > 1e-6), 1 / G_MAX, G_MAX)
    if mu[2] < 0.3 * mu[1]:                                  # H&E : pas de safran, le résidu S (S / E ≤ 0,2) suit l'éosine
        g[2] = g[1]
    return g


def de_calib(cal, mu=None):
    """-> (Echelle, I0) d'une calibration CHROMA (dict du JSON). mu : médianes rang 3 du tissu ; par défaut stats_full.mu, sinon
    stats.mu. ponytail: stats.mu ne vaut que sur l'H&E (48 lames GTEx : rang 3 / stats = 0,95 pour H, 1,18 pour E) ; sur l'HES il
    peut être nul pour H, l'appelant doit alors donner mu."""
    cal = {**cal, "stats": {"sigma": [1.0] * 3, **cal["stats"]}}
    mu = np.asarray(mu if mu is not None else (cal.get("stats_full") or cal["stats"])["mu"], float)
    return Echelle(chroma.CHROMA(cal), gains(mu), safran=bool(mu[2] > 1e-6 and mu[2] >= 0.3 * mu[1])), np.array(cal["I0"], float)


class Echelle:
    """CHROMA dont decompose() rend des concentrations à l'échelle commune. Le reste passe à la CHROMA d'origine."""

    def __init__(self, norm, g, safran=None):
        self.norm, self.gains = norm, np.asarray(g, float)
        self.safran = bool(self.gains[2] != self.gains[1]) if safran is None else bool(safran)

    def __getattr__(self, k):
        if k == "norm":                                      # copie ou pickle : pas encore d'attributs
            raise AttributeError(k)
        return getattr(self.norm, k)

    def decompose(self, img, I0=None):
        brut = self.norm.decompose(img, I0)
        d = dict(brut)
        c = np.stack([d["H"], d["E"], d["S"]], -1) * self.gains
        od = c @ self.norm.S_target.T + d["K_vector"]
        T = od @ chroma.GRAY
        H, E, S = c[..., 0], c[..., 1], c[..., 2]
        d.update(H=H, E=E, S=S, od=od, T=T, Sat=np.linalg.norm(od - T[..., None] * chroma.GRAY, axis=-1),
                 Cellularite=H / (E + 1e-2), Fibrose=S / (H + E + 1e-2), _safran=self.safran,
                 _brut=brut, _gains=self.gains)                 # règles calées sur H brut : noyaux.types (LYMPHO_H)
        return d

    get_channels = decompose


if __name__ == "__main__":
    S = np.column_stack([[0.65, 0.70, 0.29], [0.09, 0.99, 0.11], [0.10, 0.21, 0.97]]); S /= np.linalg.norm(S, axis=0)
    I0 = np.array([245., 245., 245.])
    N = chroma.CHROMA({"I0": I0.tolist(), "stats": {"mu": [0.] * 3, "sigma": [1.] * 3}, "stain_vectors": dict(zip("HES", S.T.tolist()))})
    c = np.random.default_rng(0).uniform(0.1, 0.5, (32, 32, 3))
    rendu = lambda k: np.clip(I0 * 10.0 ** -((c * k) @ S.T), 0, 255).round().astype(np.uint8)
    a, b = Echelle(N, (1, 1, 1)).decompose(rendu(1.0), I0), N.decompose(rendu(1.0), I0)
    assert a["_brut"]["H"] is not a["H"] and np.array_equal(a["_brut"]["H"], b["H"])
    assert all(np.allclose(a[k], b[k]) for k in b), "gain 1 = identité"
    p = Echelle(N, gains(np.median(c * 0.4, (0, 1)), np.median(c, (0, 1)))).decompose(rendu(0.4), I0)   # même champ, 2,5 × plus pâle
    assert all(np.abs(p[k] - b[k]).max() < 0.04 for k in "HEST"), {k: np.abs(p[k] - b[k]).max() for k in "HEST"}
    assert gains([0.2, 0.25, 0.001])[2] == gains([0.2, 0.25, 0.001])[1] and gains([1e-9, 0.25, 0.2])[0] == 1.0
    assert Echelle(N, gains([0.2, 0.25, 0.2])).safran and not Echelle(N, gains([0.2, 0.25, 0.001])).safran
    cal = {"I0": I0.tolist(), "stats": {"mu": [0.1, 0.2, 0.15]}, "stain_vectors": dict(zip("HES", S.T.tolist()))}
    assert np.array_equal(de_calib(cal)[0].gains, gains([0.1, 0.2, 0.15])) and "sigma" not in cal["stats"]
    assert np.array_equal(de_calib({**cal, "stats_full": {"mu": [0.05, 0.1, 0.1]}})[0].gains, gains([0.05, 0.1, 0.1]))
    print("echelle OK : gain 1 identique, champ 2,5 fois plus pâle ramené à la même mesure")
