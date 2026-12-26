"""K15.6a2 (C5, siatka S2 i krok 5 µs): T02, T37. Kontrole siatki i encji = testy K15.6a na przebiegu S2; tu nowe są karty S2 i ich różnice.
Reguły: raporty/K15_6b_specyfikacja_uzupelnienie_2.md (W1, W2)."""
import copy
import hashlib
import json

import pytest
import test_k15_6a as T
from test_k15_6a import (PM, test_funkcje_reguly, test_G1_model, test_przypadki_bledne, test_R1_regula_doboru, test_S1_siatka_otworu,  # noqa: F401
                         test_T02_objetosci_i_komorki, test_T37_panel_FEA, test_werdykty)

D, ROOT = T.D, T.ROOT


def _roz(a, b, pre=""):
    """Ścieżki różniących się liści dwóch kart (własne porównanie)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {x for k in a.keys() | b.keys() for x in _roz(a.get(k), b.get(k), f"{pre}/{k}")}
    return set() if a == b and type(a) is type(b) else {pre[1:]}


@pytest.fixture(scope="module")
def R(k156a2_run):
    return k156a2_run


def test_karty_S2(R):
    """W1: karty S2 różnią się od kart C5 tylko siatką, krokiem, licznikami kroków i opisami; chwile zapisu i odcinek te same."""
    s, c, k = ([T._j(f"{D}{n}{x}.json") for x in ("", "_S2")] for n in ("siatki", "cfd", "klapa"))
    assert {x for x in _roz(*s) if "pochodzenie" not in x} == {"autor", "CFD/id", "CFD/h_obudowa_m", "CFD/h_otoczenie_m"}
    assert {x for x in _roz(*c) if "pochodzenie" not in x} == {"autor", "opis", "cfd/dt_s", "wejscia/karta_siatek/plik", "wejscia/karta_siatek/sha256"}
    assert _roz(*k) == {"autor", "opis", "cfd/dt_s", "cfd/zapis_pol_co_krokow", "biegi/P1/kroki_odcinka", "wejscia/karta_B3/plik", "wejscia/karta_B3/sha256"}
    dt = k[1]["cfd"]["dt_s"]
    assert dt == c[1]["cfd"]["dt_s"] == 5e-6 and dt * k[1]["cfd"]["zapis_pol_co_krokow"] == pytest.approx(1e-3) and dt * k[1]["biegi"]["P1"]["kroki_odcinka"] == pytest.approx(2e-4)
    assert (s[1]["CFD"]["h_obudowa_m"], s[1]["CFD"]["h_otoczenie_m"], s[1]["CFD"]["h_otwor_m"]) == (0.065, 0.45, 0.02)


def test_wejscia(R):
    out, r = R
    for n in ("karta", "siatki_S2", "cfd_S2", "klapa_S2"):
        assert r["wejscia_sha256"][f"{D}{n}.json"] == T._sha(ROOT / f"{D}{n}.json"), n
    assert not {f"{D}{n}.json" for n in ("siatki", "cfd", "klapa")} & set(r["wejscia_sha256"])
    for n in ("cfd_S2", "klapa_S2"):
        for w in T._j(f"{D}{n}.json")["wejscia"].values():
            assert w["sha256"] == T._sha(ROOT / w["plik"]), w["plik"]
    assert not [p for p, s in r["pliki_sha256"].items() if T._sha(out / p) != s]
    sc = r["siatki"]["CFD"]
    assert (sc["id"], sc["h_obudowa_m"]) == ("CFD_h0065_o002", 0.065)


def test_R2_roznice_wobec_V3(R):
    k = R[1]["kontrole"]["R2"]
    assert k["status"] == "PASS" and {n: len(v["rozne"]) for n, v in k["karty"].items()} == {"karta": 9, "cfd": 4, "klapa": 3}
    assert k["karty"]["klapa"]["rozne"] == {"biegi/P1/kroki_odcinka": [20, 40], "cfd/dt_s": [1e-5, 5e-6], "cfd/zapis_pol_co_krokow": [100, 200]}


def test_T37_platy_i_pary(R, PM):  # noqa: F811
    """Test K15.6a z własnym przeliczeniem mesh_id siatki S2 (w teście K15.6a id siatki jest stałą)."""
    r = R[1]
    sk = "".join(f"{n}={T._sha(PM['case'] / 'constant/polyMesh' / n) if (PM['case'] / 'constant/polyMesh' / n).exists() else 'brak'};" for n in T.PLIKI_PM)
    h = hashlib.sha256(sk.encode()).hexdigest()[:16]
    assert r["CFD"]["mesh_id"] == r["kontrole"]["K4"]["mesh_id"] == f"V3-C5:CFD_h0065_o002:{h}"
    q = copy.deepcopy(r)
    q["CFD"]["mesh_id"] = q["kontrole"]["K4"]["mesh_id"] = f"V3-C5:CFD_h008_o002:{h}"
    T.test_T37_platy_i_pary((R[0], q), PM)


def test_gestsza_niz_poprzednia(R):
    """Siatka S2 ma ponad 1,5 raza więcej komórek niż siatka odebranego K15.6a."""
    a = json.loads((ROOT / "runs/K15.6a-20261222T074827-24e8a9f4/results.json").read_text(encoding="utf-8"))
    n = [x["kontrole"]["K3"]["n_komorek"] for x in (a, R[1])]
    assert n[1] > 1.5 * n[0]


def test_karty_wracaja():
    """Po przebiegu S2, także przerwanym wyjątkiem, moduł k15_6a znów czyta swoje karty."""
    from arcflash import k15_6a, k15_6a2
    przed = (k15_6a.SIATKI_REL, k15_6a.CFD_REL, k15_6a.KLAPA_REL, k15_6a.ROZNICE)
    with pytest.raises(ValueError), k15_6a2.karty_S2():
        assert k15_6a.CFD_REL.endswith("cfd_S2.json")
        raise ValueError
    assert (k15_6a.SIATKI_REL, k15_6a.CFD_REL, k15_6a.KLAPA_REL, k15_6a.ROZNICE) == przed
