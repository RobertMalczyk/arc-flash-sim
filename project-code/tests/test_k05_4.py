"""K05.4 — T04 Funkcje materiałów, T38 Material Database (V1, M05). Kryteria: raporty/K05_4_specyfikacja.md.
Wzorzec czytany wyłącznie tutaj: tests/fixtures/T04_T38_wzorzec.json. Wartości gazu liczone niezależnie, prosto ze stron
NIST (zrodla/NIST_S17/*.html) parserem tej warstwy testowej; pliki solverów (INP, .dat ccx, thermophysicalProperties)
czytane własnymi parserami."""
import hashlib
import html
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/T04_T38_wzorzec.json").read_text(encoding="utf-8"))
FX = ROOT / "inputs" / "fixture_TECH"


# ---------- niezależny wzorzec gazu (NIST HTML → Shomate → mieszanina) ----------
def _nist(path: Path) -> dict:
    s = path.read_text(encoding="utf-8", errors="replace")
    t = s[s.index("<table", s.index("Gas Phase Heat Capacity (Shomate Equation)")):]
    t = t[: t.index("</table>")]
    rows = {}
    for r in re.findall(r"<tr.*?</tr>", t, re.S):
        c = [html.unescape(re.sub(r"<.*?>", "", x)).strip() for x in re.findall(r"<t[hd].*?</t[hd]>", r, re.S)]
        rows[c[0]] = c[1:]
    seg = []
    for i, z in enumerate(rows["Temperature (K)"]):
        a, b = [float(v.strip(" .")) for v in z.split("to")]
        seg.append((a, b, [float(rows[k][i].replace("×10", "e")) for k in "ABCDEFGH"]))
    M = float(re.search(r'"molecularWeight"\s*:\s*"([\d.]+) amu"', s).group(1))
    return {"M": M, "seg": seg}


NIST = {k: _nist(ROOT / "zrodla" / "NIST_S17" / f"{k}_webbook.html") for k in ("N2", "O2", "Ar")}
SPEC = json.loads((FX / "T04" / "gaz_spec.json").read_text(encoding="utf-8"))
_x = SPEC["sklad_molowy"]
X = {k: v / sum(_x.values()) for k, v in _x.items()}
M_KG = sum(X[k] * NIST[k]["M"] for k in X) / 1000.0
R_REF = WZ["R_U"] / M_KG


def _cp_h(T: float) -> tuple[float, float]:
    cp = h = 0.0
    t = T / 1000.0
    for k, xi in X.items():
        c = next(c for a, b, c in NIST[k]["seg"] if a <= T <= b)      # segment niższy na granicy (konwencja karty)
        A, B, C, D, E, F, _, H = c
        cp += xi * (A + B * t + C * t ** 2 + D * t ** 3 + E / t ** 2)
        h += xi * (A * t + B * t ** 2 / 2 + C * t ** 3 / 3 + D * t ** 4 / 4 - E / t + F - H) * 1000.0
    return cp / M_KG, h / M_KG


def _rel(a, b):
    return abs(a - b) / abs(b)


def _karta(out: Path) -> dict:
    return json.loads((out / "T04" / "karta_gazu.json").read_text(encoding="utf-8"))


# ---------- parsery plików solverów ----------
def _dat(path: Path) -> dict:
    bloki, akt = {}, None
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        h = re.match(r"^\s*(.+?)\s*\([^)]*\)\s*for set\s+(\S+)\s+and time\s+(\S+)", ln)
        if h:
            akt = []
            bloki.setdefault((h.group(1).strip(), h.group(2)), []).append((float(h.group(3)), akt))
        elif akt is not None and ln.strip():
            try:
                akt.append([float(v) for v in ln.split()])
            except ValueError:            # wiersz tekstowy (np. "INCREMENT n") kończy blok liczb
                akt = None
    return bloki


def _inp_material(path: Path) -> dict:
    sek, cur = {}, None
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("**") or not ln.strip():
            continue
        if ln.startswith("*"):
            cur = ln.split(",")[0].strip().upper()
            sek[cur] = []
        else:
            sek[cur].append([float(v) for v in ln.split(",")])
    return sek


def _foam(path: Path, klucz: str) -> str:
    return re.search(rf"^\s*{klucz}\s+([^;]+);", path.read_text(encoding="utf-8"), re.M).group(1).strip()


# ---------- T04 ----------
def test_M1_T04_wezly_wobec_NIST(k054_run):
    out, r = k054_run
    k = _karta(out)
    T = k["tablica"]["T"]["wartosci"]
    assert len(T) == WZ["liczba_wezlow"] and [T[0], T[-1]] == WZ["zakres_T_K"]
    ref = [_cp_h(t) for t in T]
    h_skala = abs(ref[-1][1])
    for i, t in enumerate(T):
        assert _rel(k["tablica"]["cp"]["wartosci"][i], ref[i][0]) <= WZ["tol_wezly"], t
        assert abs(k["tablica"]["h"]["wartosci"][i] - ref[i][1]) <= WZ["tol_wezly"] * h_skala, t
        w = r["T04"]["wezly"][i]                                    # odczyt przez M05 = plik karty
        assert w["status"] == "OK" and w["T_K"] == t and _rel(w["cp"], ref[i][0]) <= WZ["tol_wezly"] and abs(w["h"] - ref[i][1]) <= WZ["tol_wezly"] * h_skala
    for t, v in WZ["cp_kontrolne"].items():
        assert _rel(_cp_h(float(t))[0], v) <= WZ["tol_wezly"]


def test_M2_T04_fizyka(k054_run):
    out, r = k054_run
    w = r["T04"]["wezly"]
    assert all(b["T_K"] > a["T_K"] for a, b in zip(w, w[1:]))
    R = r["T04"]["R_J_kgK"]
    for x in w:
        assert x["cp"] > 0 and x["cv"] > 0 and x["gamma"] > 1 and x["mu"] > 0 and x["k"] > 0
        assert abs(x["cv"] - (x["cp"] - R)) <= 1e-9 and _rel(x["k"], x["mu"] * x["cp"] / 0.7) <= 1e-12
    assert r["T04"]["braki"] == []


def test_M3_T04_brzegi_i_interpolacja(k054_run):
    out, r = k054_run
    k = _karta(out)
    T = np.array(k["tablica"]["T"]["wartosci"])
    for wlk in ("cp", "h"):
        y = np.array(k["tablica"][wlk]["wartosci"])
        pk = {p["T_K"]: p for p in r["T04"]["punkty"][wlk]}
        assert sorted(pk) == sorted(WZ["T_punkty"])
        for t, p in pk.items():
            assert p["status"] == "OK", (wlk, t)
            ocz = float(np.interp(t, T, y))
            tol = WZ["tol_dokladne"] if t in T else WZ["tol_interp"]
            assert abs(p["wartosc"] - ocz) <= tol * max(abs(ocz), 1.0), (wlk, t)
        for t in WZ["zakres_T_K"]:
            assert pk[t]["wartosc"] == y[list(T).index(t)]


def test_M4_T04_poza_zakresem(k054_run):
    _, r = k054_run
    p = r["T04"]["poza"]
    assert len(p) == len(WZ["T_poza"])
    for x in p:
        klucz = "NaN" if isinstance(x["T_K"], float) and math.isnan(x["T_K"]) else repr(float(x["T_K"]))
        assert x["status"] == "BLOCKED" and "wartosc" not in x and x["kod"] == WZ["T_poza"][klucz], x
        assert x["material"] == r["T04"]["material"] and x["wielkosc"] == "cp"
        if x["kod"] == "E_POZA_ZAKRESEM":
            assert x["zakres"] == WZ["zakres_T_K"]


# ---------- T38 ----------
def test_M5_T38_EOS(k054_run):
    _, r = k054_run
    assert _rel(r["T04"]["R_J_kgK"], R_REF) <= WZ["tol_dokladne"]
    assert _rel(r["T04"]["M_g_mol"], M_KG * 1000) <= WZ["tol_dokladne"]
    assert len(r["T38"]["EOS"]) == 3
    for s in r["T38"]["EOS"]:
        assert _rel(s["rho"], s["p_Pa"] / (R_REF * s["T_K"])) <= WZ["tol_dokladne"]
    for k, kod in WZ["EOS_bledne"].items():
        assert r["T38"]["EOS_bledne"][k]["odmowa"] is True and r["T38"]["EOS_bledne"][k]["kod"] == kod
    assert abs(r["T38"]["e_R_wobec_287"] - (R_REF / 287.0 - 1)) <= 1e-12


def test_M6_T38_karta_gazu_w_OpenFOAM(k054_run):
    out, r = k054_run
    f = r["T38"]["foam"]
    plik = out / f["plik"]
    cp300 = _cp_h(WZ["foam"]["T_ref_K"])[0]
    od = f["odczyt"]
    assert f["wsl"]["kod"] == 0
    # K06.6: eksport z polem konwencja = R_solvera ma molWeight = 1e3·R_u_solvera/R karty (R solvera = R karty); bez pola — kontrakt K05.4
    mw_ocz = (1e3 * f["eksport"]["R_u_J_molK"] / _karta(out)["R_J_kgK"] if f["eksport"].get("konwencja") == "R_solvera"
              else M_KG * 1000)
    for zrodlo in (lambda kl: od["mixture/" + kl], lambda kl: _foam(plik, kl.split("/")[-1])):
        assert _rel(float(zrodlo("thermodynamics/Cp")), cp300) <= WZ["tol_wezly"]
        assert _rel(float(zrodlo("specie/molWeight")), mw_ocz) <= WZ["tol_dokladne"]
        assert float(zrodlo("transport/mu")) == WZ["foam"]["mu"] and float(zrodlo("transport/Pr")) == WZ["foam"]["Pr"]
    karta_cp = _karta(out)["tablica"]["cp"]["wartosci"][0]
    assert _rel(float(od["mixture/thermodynamics/Cp"]), karta_cp) <= WZ["tol_dokladne"]   # solver czyta wartość karty
    assert _rel(float(_foam(plik, "Cp")), karta_cp) <= WZ["tol_dokladne"]
    assert od["thermoType/thermo"] == WZ["foam"]["thermo"] and od["thermoType/equationOfState"] == WZ["foam"]["equationOfState"]
    p = r["T38"]["foam_poza"]
    assert p["odmowa"] is True and p["kod"] == WZ["foam"]["poza_kod"] and p["plik_istnieje"] is False
    assert not (out / "T38" / "foam_poza" / "constant" / "thermophysicalProperties").exists()


def test_M7_T38_karta_stali_SI_i_INP(k054_run):
    out, r = k054_run
    s = r["T38"]["stal"]
    assert s["E_Pa"] == WZ["stal"]["E_Pa"] and s["nu"] == WZ["stal"]["nu"] and s["rho"] == WZ["stal"]["rho"] and s["braki"] == []
    assert s["krzywa_Pa"] == WZ["stal"]["krzywa_Pa"]
    for k in ("sprezysty", "plastyczny"):
        sek = _inp_material(out / r["T38"]["ccx"][k]["katalog"] / "material.inp")
        E, nu = sek["*ELASTIC"][0]
        assert _rel(E, WZ["stal"]["E_Pa"]) <= WZ["tol_dokladne"] and _rel(nu, WZ["stal"]["nu"]) <= WZ["tol_dokladne"]
        assert sek["*DENSITY"][0][0] == WZ["stal"]["rho"]
        pl = sek["*PLASTIC"]
        assert pl == WZ["stal"]["krzywa_Pa"] and pl[0][1] == 0.0      # kolumny: σ [Pa] | ε_pl [–]


def _ccx_dat(out: Path, kat: str, job: str) -> dict:
    b = _dat(out / kat / f"{job}.dat")
    czas, rf = b[("forces", "XL")][-1]
    _, uy = b[("displacements", "YL")][-1]
    _, st = b[("stresses", "EALL")][-1]
    pe = b[("equivalent plastic strain", "EALL")][-1][1] if ("equivalent plastic strain", "EALL") in b else None
    return {"czas": czas, "F": sum(w[1] for w in rf), "uy": [w[2] for w in uy], "sxx": [w[2] for w in st],
            "pe": [w[2] for w in pe] if pe else None}


def test_M8_T38_ccx_sprezysty(k054_run):
    out, r = k054_run
    c, w = r["T38"]["ccx"]["sprezysty"], WZ["ccx"]["sprezysty"]
    assert c["status"] == "OK" and c["wsl"]["kod"] == 0 and "2.22" in c["ccx"]
    d = _ccx_dat(out, c["katalog"], "sprez")
    A = WZ["ccx"]["L_m"] ** 2
    E_ef = d["F"] / (A * w["eps"])
    nu_ef = -np.mean(d["uy"]) / WZ["ccx"]["L_m"] / w["eps"]
    assert d["czas"] == 1.0
    assert _rel(E_ef, w["E_ef_Pa"]) <= WZ["tol_ccx"] and _rel(nu_ef, w["nu_ef"]) <= WZ["tol_ccx"]
    assert _rel(d["F"], w["F_x_N"]) <= WZ["tol_ccx"] and all(_rel(u, w["u_y_m"]) <= WZ["tol_ccx"] for u in d["uy"])
    assert _rel(c["E_ef_Pa"], E_ef) <= 1e-9 and _rel(c["nu_ef"], nu_ef) <= 1e-9


def test_M9_T38_ccx_plastyczny(k054_run):
    out, r = k054_run
    c, w = r["T38"]["ccx"]["plastyczny"], WZ["ccx"]["plastyczny"]
    assert c["status"] == "OK" and c["wsl"]["kod"] == 0
    d = _ccx_dat(out, c["katalog"], "plast")
    assert d["czas"] == 1.0 and len(d["sxx"]) == 8 and len(d["pe"]) == 8
    assert all(_rel(s, w["sigma_xx_Pa"]) <= WZ["tol_ccx"] for s in d["sxx"])
    assert all(_rel(p, w["eps_pl"]) <= WZ["tol_ccx"] for p in d["pe"])
    assert c["sigma_xx_Pa"] == d["sxx"] and c["pe"] == d["pe"]


@pytest.mark.parametrize("k", sorted(WZ["bledne"]))
def test_D_karty_bledne(k054_run, k):
    out, r = k054_run
    b = r["T38"]["bledne"][k]
    zrodlo = FX / ("T04" if k.startswith("G") else "T38") / "bledne" / f"{k}.json"
    nazwa = json.loads(zrodlo.read_text(encoding="utf-8"))["material"]
    assert sorted((x["wielkosc"], x["kod"]) for x in b["braki"]) == sorted(map(tuple, WZ["bledne"][k]))   # 100% braków
    assert all(x["material"] == nazwa and x["wielkosc"] for x in b["braki"])
    if k.startswith("G"):
        assert b["przyjeta"] is False and b["eksport_foam"] is None and not (out / "T38" / "bledne" / k).exists()
    elif k in WZ["sprezyste_wykonalne"]:
        assert b["przyjeta_sprezyscie"] is True
        assert b["plastycznosc"]["status"] == "BLOCKED" and b["plastycznosc"]["kod"] == WZ["sprezyste_wykonalne"][k]
        c = b["ccx_sprezysty"]
        assert c["status"] == "OK"
        sek = _inp_material(out / c["katalog"] / "material.inp")
        assert "*PLASTIC" not in sek and _rel(sek["*ELASTIC"][0][0], WZ["stal"]["E_Pa"]) <= WZ["tol_dokladne"]
        d = _ccx_dat(out, c["katalog"], "sprez")
        assert _rel(d["F"] / (WZ["ccx"]["L_m"] ** 2 * WZ["ccx"]["sprezysty"]["eps"]), WZ["stal"]["E_Pa"]) <= WZ["tol_ccx"]
    else:
        assert b["przyjeta_sprezyscie"] is False and b["ccx_sprezysty"] is None and not (out / "T38" / "bledne" / k).exists()


def test_wejscia_i_zrodla(k054_run):
    out, r = k054_run
    pliki = sorted(p for sub in ("T04", "T38") for p in (FX / sub).rglob("*.json"))
    assert sorted(r["wejscia_sha256"]) == sorted(p.relative_to(ROOT).as_posix() for p in pliki)
    for rel, h in r["wejscia_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel
        assert hashlib.sha256((out / "wejscia" / Path(rel).relative_to("inputs/fixture_TECH")).read_bytes()).hexdigest() == h
    for rel, h in r["zrodla_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel
    sh = json.loads((FX / "T04" / "shomate_S17.json").read_text(encoding="utf-8"))
    for k, v in sh["skladniki"].items():                         # współczynniki w wejściu = strona NIST
        assert v["M_g_mol"] == NIST[k]["M"]
        assert [[s["T_min_K"], s["T_max_K"]] + [s["wsp"][c] for c in "ABCDEFGH"] for s in v["segmenty"]] == \
               [[a, b] + c for a, b, c in NIST[k]["seg"]]
    assert r["rodzaj"] == "TECH" and r["kod_sha256"] and (out / "K05_4_przebieg.png").exists()
