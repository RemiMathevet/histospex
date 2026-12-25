"""matiere() : un trou à bord net reste vide, une plage pâle à bord flou devient de la matière, le verre plein champ reste vide même si le gain l'a monté."""
import numpy as np
from scipy import ndimage as ndi

import tampon as TP


def canaux(T, brut, hes=True):
    return {"T": T, "_safran": hes, "_brut": {"od": np.repeat(brut[..., None], 3, -1) / np.sqrt(3)}}


def vide(d, mpp):
    return ndi.gaussian_filter(TP.matiere(d, mpp), 2 / mpp) < 0.08


if __name__ == "__main__":
    for mpp in (0.25, 0.5, 1.0, 2.0):
        n = int(224 / mpp)
        y, x = np.mgrid[:n, :n] * mpp
        r = np.hypot(y - 112, x - 112)
        net, flou = np.where(r < 30, 0.02, 0.3), 0.04 + 0.26 / (1 + np.exp((45 - r) / 12))
        for hes in (True, False):
            v = vide(canaux(net, net * 0.6, hes), mpp)
            assert v[r < 25].all() and not v[r > 36].any(), (mpp, hes)
            assert (ndi.gaussian_filter(flou, 2 / mpp) < 0.08).any() and not vide(canaux(flou, flou * 0.6, hes), mpp).any(), (mpp, hes)
        verre = np.full((n, n), 0.10)                     # gain de 6 sur du verre : T au-dessus du seuil, densité brute presque nulle
        assert vide(canaux(verre, verre / 10), mpp).all() and not vide(canaux(verre, verre / 2), mpp).any()
        d = canaux(net, net * 0.6)
        assert np.array_equal(TP.matiere(canaux(net[::-1], net[::-1] * 0.6), mpp)[::-1], TP.matiere(d, mpp))
        petit = np.where(r < 4, 0.02, 0.3)                # trou de 50 µm² : hors de la règle, T tel quel
        assert np.array_equal(TP.matiere(canaux(petit, petit), mpp), petit)
    T = np.where(r < 30, 0.02, 0.3)
    assert np.array_equal(TP.matiere(canaux(T, T), 10.0), T)
    print("matiere OK : trou net vide, plage floue gardée, verre vide malgré le gain, 0,25 à 2 µm/px ; T inchangé au-delà de 4")
