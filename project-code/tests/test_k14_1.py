"""K14.1 — synchronizacja sond, pola i panelu na wspólnym zegarze z przebiegów TECH K06.1, K12.3, K13.4 (T48, T17 TECH częściowy).
Kryteria: raporty/K14_1_specyfikacja.md (z uzupełnieniem 1). Wzorce czytane wyłącznie tutaj: tests/fixtures/K14_1_wzorzec.json
(tools/wzorce_K14_1.py, bez importu arcflash). Odczyt niezależny: parsery testów K12.1/K12.3 (polyMesh, p, uniform/time, fvOptions,
surfaceFieldValue.dat, mesh_id polyMesh), K12.2 (sily.csv), K13.4 (.dat, VTU, PVD) i własne (CSV K14.1, treść INP).
Testy G, X i R wołają kod (arcflash.k14_1) na plikach zapisanych w przebiegu; pozostałe nie importują arcflash."""
import csv
import hashlib
import io
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from tests.test_k12_1 import plat_cfd
from tests.test_k12_2 import sily
from tests.test_k12_3 import calka_dat, czas_uniform, lista, mesh_id_cfd, pole_p, wlasciciele, znacznik
from tests.test_k13_4 import dat_bloki, pvd, vtu

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K14_1_wzorzec.json").read_text(encoding="utf-8"))
SPEC = "raporty/K14_1_specyfikacja.md"
KARTA = "inputs/fixture_TECH/K14_1/karta_K14_1.json"
K061, K123, K134 = "K06.1-20261207T151605-b6d7b003", "K12.3-20261209T124046-e56ebb1c", "K13.4-20261210T075146-22b5ab3a"
WIDOKI = ["POLE", "SONDA", "OBC_B", "OBC_S", "PANEL_U"]
WEZEL, P_XYZ, H = 300677, np.array([0.5, 0.25, 0.2]), 0.003
TOL_T = 1e-12
X_OCZEK = {  # spec.: zablokowane widoki → (kody, kontrole) i liczba klatek
    "X1": ({"OBC_S": ({"E_MESH_ID"}, {"deklaracja"})}, 26),
    "X2": ({"OBC_S": ({"E_MESH_ID"}, {"deklaracja", "tablica"}), "PANEL_U": ({"E_MESH_ID"}, {"deklaracja", "tablica"})}, 26),
    "X3": ({"POLE": ({"E_MESH_ID"}, {"deklaracja"})}, 26),
    "X4": ({"PANEL_U": ({"E_ZEGAR"}, {"siatka", "pvd", "wartosc"})}, 26),
    "X5": ({"OBC_B": ({"E_ZEGAR"}, {"wartosc"})}, 26),
    "X6": ({"OBC_B": ({"E_ZEGAR"}, {"znacznik"})}, 26),
    "X7": ({"OBC_B": ({"E_RUN_ID"}, {"results_run_id"})}, 26),
    "X8": ({"OBC_B": ({"E_RUN_ID"}, {"index"})}, 26),
    "X9": ({}, 27),
}


def ZR() -> Path:
    return Path(os.environ.get("ARCFLASH_RUNS") or (ROOT / "runs"))


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def csv_k14(path: Path) -> tuple[dict, list[dict]]:
    L = Path(path).read_text(encoding="utf-8").splitlines()
    assert L[0].startswith("# meta ")
    return json.loads(L[0][7:]), list(csv.DictReader(L[1:]))


def sciezka(s: str, out: Path) -> Path:
    return Path(s.replace("<korzen>", str(ZR())).replace("<przebieg>", str(out)))


CASE = ZR() / K061 / "cfd/case"
D_B, D_S = ZR() / K123 / "P_B", ZR() / K134 / "P"


# ---------- odczyt niezależny ----------
def chwile_pola() -> dict:
    """{chwila: t_solver} dla katalogów zapisu z uniform/time (i 0)."""
    out = {}
    for d in CASE.iterdir():
        try:
            float(d.name)
        except ValueError:
            continue
        out[d.name] = 0.0 if d.name == "0" else czas_uniform(CASE, d.name)
    return out


def pole_sciany() -> dict:
    """{t: (Δp̄ ściany, max Δp komórek)} z plików pól (komórki właścicieli, pola ścian |S_f|)."""
    S, _, _ = plat_cfd(CASE)
    A = np.linalg.norm(S, axis=1)
    own = wlasciciele(CASE)
    n = int(lista(CASE / "constant/polyMesh/owner").max()) + 1
    zn = znacznik(CASE)
    ch = chwile_pola()
    c0 = [c for c, t in ch.items() if abs(t - zn) <= TOL_T]
    assert len(c0) == 1
    p0 = pole_p(CASE, c0[0], n)
    pb0 = float(np.sum(p0[own] * A) / A.sum())
    out = {}
    for c, t in ch.items():
        p = pole_p(CASE, c, n)
        out[round(t - zn, 12)] = (float(np.sum(p[own] * A) / A.sum()) - pb0, float(np.max(p - p0)), c)
    return out


def sumy_sil(D: Path) -> dict:
    s = sily(D / "sily.csv")
    S = {}
    for c in s["w"]:
        S.setdefault(float(c[3]), 0.0)
        if int(c[2]) == 1:
            S[float(c[3])] += float(c[4])
    return S


def u_dat(D: Path) -> dict:
    B = dat_bloki(D / "stat.dat")[("U", "PUNKT")]
    return {t: float(sl[WEZEL][0]) for t, sl in B}


def zegar_ref() -> dict:
    """Funkcje solvera: t, Δp̄_ref = areaAverage − p̄(t₀), ∫p dA; t₀ z pola 0/p; A z nagłówka całki."""
    S, _, _ = plat_cfd(CASE)
    A_f = np.linalg.norm(S, axis=1)
    own = wlasciciele(CASE)
    n = int(lista(CASE / "constant/polyMesh/owner").max()) + 1
    p0 = pole_p(CASE, "0", n)[own]
    ts, av, _ = calka_dat(CASE / "postProcessing/panel_srednia/0/surfaceFieldValue.dat")
    tc, iv, A = calka_dat(CASE / "postProcessing/panel_calka/0/surfaceFieldValue.dat")
    assert np.array_equal(ts, tc)
    pb0 = float(np.sum(p0 * A_f) / A_f.sum())
    t = np.concatenate([[0.0], ts]) - znacznik(CASE)
    return {"t": t, "dp": np.concatenate([[pb0], av]) - pb0, "I": np.concatenate([[float(np.sum(p0 * A_f))], iv]), "A": A}


def inp_mesh(path: Path, prefiks: str | None = None) -> str:
    raw = Path(path).read_bytes()
    nl = raw.index(b"\n")
    nag = raw[:nl].decode()
    assert nag.startswith("** mesh_id = ")
    pre = prefiks or nag[len("** mesh_id = "):].strip().rsplit(":", 1)[0]
    return f"{pre}:{hashlib.sha256(raw[nl + 1:]).hexdigest()[:16]}"


def _wiersze(out: Path):
    return csv_k14(out / "synchronizacja.csv")


# ---------- W ----------
def test_W0_wzorce_rachunek_reczny():
    assert WZ["n_klatek"] == len(WZ["klatki_s"]) == 26 and WZ["n_ok"] == 94 and WZ["n_brak"] == 36
    assert WZ["brak"] == {"POLE": 10, "SONDA": 10, "OBC_B": 5, "OBC_S": 5, "PANEL_U": 6}
    assert WZ["nachylenie_dp_Pa_s"] == pytest.approx(2000.0, rel=1e-12) and WZ["F_konca_N"] == pytest.approx(40.0, rel=1e-12)
    assert WZ["w_na_q_m_Pa"] == pytest.approx(3.1201e-7, rel=1e-4)
    u = WZ["usterki"]
    assert u["X4_1ms_skali"] > 10 * WZ["tol_zegara_skali"] and u["X5_5ms_skali"] > 10 * WZ["tol_zegara_skali"] and u["X4_plateau_F_N"] == 0.0
    assert len(WZ["klatki_X9_s"]) == 27 and 0.0125 in WZ["klatki_X9_s"]


def test_W1_wejscia_specyfikacja_wersje(k141_run):
    out, r = k141_run
    assert r["spec"]["file"] == SPEC and r["spec"]["sha256"] == shaf(ROOT / SPEC)
    assert r["wejscia_sha256"] == {KARTA: shaf(ROOT / KARTA)} and shaf(out / "karta.json") == shaf(ROOT / KARTA)
    assert len(r["code_sha256"]) == 64 and r["run_id"].startswith("K14.1-") and r["run_id"].endswith(r["code_sha256"][:8])
    assert {"python", "numpy", "matplotlib"} <= set(r["env"])
    idx = {}
    for ln in (ZR() / "INDEX.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            idx[d["run_id"]] = d.get("status")
    assert set(r["zrodla"]) == {K061, K123, K134}
    for rid, z in r["zrodla"].items():
        assert str(idx.get(rid)).startswith("ODEBRANY") and z["status_index"] == idx[rid] and z["results_sha256"] == shaf(ZR() / rid / "results.json")


# ---------- S ----------
def test_S1_klatki_i_slad_zrodla(k141_run):
    out, _ = k141_run
    meta, R = _wiersze(out)
    zn = znacznik(CASE)
    t_pole = sorted(t - zn for t in chwile_pola().values())
    t_B, t_S = sorted(sumy_sil(D_B)), sorted(sumy_sil(D_S))
    t_U = sorted(t for _, t in pvd(D_S / "przebieg.pvd"))
    nat = {"POLE": t_pole, "SONDA": t_pole, "OBC_B": t_B, "OBC_S": t_S, "PANEL_U": t_U}
    suma = []
    for t in sorted(sum(nat.values(), [])):
        if not suma or t - suma[-1] > TOL_T:
            suma.append(t)
    kl = sorted({(int(w["klatka"]), float(w["t_s"])) for w in R})
    tk = [t for _, t in kl]
    assert [i for i, _ in kl] == list(range(len(kl))) and all(b > a for a, b in zip(tk, tk[1:]))
    assert len(tk) == len(suma) == WZ["n_klatek"] and np.max(np.abs(np.array(tk) - suma)) <= TOL_T
    assert np.max(np.abs(np.array(tk) - WZ["klatki_s"])) <= TOL_T
    assert len(R) == len(tk) * len(WIDOKI) and all({w["widok"] for w in R if float(w["t_s"]) == t} == set(WIDOKI) for t in tk)
    ile = {n: {s: sum(1 for w in R if w["widok"] == n and w["status"] == s) for s in ("OK", "BRAK_PROBKI", "BLOKADA")} for n in WIDOKI}
    assert {n: v["OK"] for n, v in ile.items()} == WZ["ok"] and {n: v["BRAK_PROBKI"] for n, v in ile.items()} == WZ["brak"]
    assert all(v["BLOKADA"] == 0 for v in ile.values())
    for w in R:
        assert w["zrodlo_run_id"] and w["widok"] and w["status"] in ("OK", "BRAK_PROBKI", "BLOKADA"), w
        tn = nat[w["widok"]]
        ma = any(abs(t - float(w["t_s"])) <= TOL_T for t in tn)
        if w["status"] == "OK":
            assert ma and abs(float(w["t_zrodla_s"]) - zn - float(w["t_s"])) <= TOL_T, w
            assert w["mesh_id"] and w["etykieta_zrodla"] and w["wartosc"] != "" and w["plik_klatki"] and w["plik_wartosci"], w
            assert shaf(sciezka(w["plik_klatki"], out)) == w["sha256_klatki"], w
        else:
            assert not ma and w["wartosc"] == "" and w["t_zrodla_s"] == "" and w["plik_klatki"] == "", w


def test_S2_mesh_id_z_plikow(k141_run):
    out, _ = k141_run
    _, R = _wiersze(out)
    karta = J(ROOT / KARTA)["widoki"]
    exp = {"POLE": mesh_id_cfd(CASE, karta["POLE"]["mesh_id"].rsplit(":", 1)[0]),
           "SONDA": mesh_id_cfd(CASE, karta["SONDA"]["mesh_id"].rsplit(":", 1)[0]),
           "OBC_B": inp_mesh(D_B / "fea.inp"), "OBC_S": inp_mesh(D_S / "fea.inp"), "PANEL_U": inp_mesh(D_S / "fea.inp")}
    for n in WIDOKI:
        assert exp[n] == karta[n]["mesh_id"], n
    for w in R:
        if w["status"] == "OK":
            assert w["mesh_id"] == exp[w["widok"]], w
    assert {c[0] for c in sily(D_S / "sily.csv")["w"]} == {exp["OBC_S"]} and {c[0] for c in sily(D_B / "sily.csv")["w"]} == {exp["OBC_B"]}


def test_S3_wartosci_wobec_odczytu_niezaleznego(k141_run):
    out, _ = k141_run
    _, R = _wiersze(out)
    pole = pole_sciany()
    zn = znacznik(CASE)
    FB, FS, U = sumy_sil(D_B), sumy_sil(D_S), u_dat(D_S)
    ix = {w[0]: w[1] for w in pvd(D_S / "przebieg.pvd")}

    def niez(n, t):
        if n in ("POLE", "SONDA"):
            k = [x for x in pole if abs(x - t) <= TOL_T]
            assert len(k) == 1, (n, t)
            return pole[k[0]][0 if n == "POLE" else 1]
        if n in ("OBC_B", "OBC_S"):
            S = FB if n == "OBC_B" else FS
            k = [x for x in S if abs(x - t) <= TOL_T]
            assert len(k) == 1, (n, t)
            return S[k[0]]
        k = [x for x in U if abs(x - (t + zn)) <= TOL_T]
        assert len(k) == 1, (n, t)
        return U[k[0]]

    for n in WIDOKI:
        ok = [w for w in R if w["widok"] == n and w["status"] == "OK"]
        x = np.array([float(w["wartosc"]) for w in ok])
        y = np.array([niez(n, float(w["t_s"])) for w in ok])
        skala = float(np.max(np.abs(y)))
        assert skala > 0 and np.max(np.abs(x - y)) <= 1e-9 * skala, (n, float(np.max(np.abs(x - y))), skala)
        if n == "PANEL_U":                               # wartość wobec VTU klatki (2 węzły rozwinięte przy P)
            for w in ok:
                v = vtu(sciezka(w["plik_klatki"], out))
                P = v["punkty"]
                m = (np.abs(P[:, 1] - P_XYZ[1]) <= 1e-6) & (np.abs(P[:, 2] - P_XYZ[2]) <= 1e-6) & (np.abs(P[:, 0] - P_XYZ[0]) <= H / 2 + 1e-6)
                assert m.sum() == 2, w
                assert abs(float(np.mean(v["PD"]["U"][m, 0])) - float(w["wartosc"])) <= 1e-3 * skala, w
                rel = w["plik_klatki"].split(f"{K134}/P/", 1)[1]
                assert abs(ix[rel] - float(w["t_s"])) <= TOL_T, w


def test_S4_zegar_wzorcowy(k141_run):
    out, _ = k141_run
    meta, R = csv_k14(out / "zegar_wzorcowy.csv")
    z = zegar_ref()
    p_dr = J(D_S / "druga.json")
    assert p_dr["typ"] == "absolutne" and p_dr["jednostka"] == "Pa" and meta["p_druga_Pa"] == p_dr["wartosc"] and meta["A_m2"] == z["A"]
    F = z["I"] - p_dr["wartosc"] * z["A"]
    t = np.array([float(w["t_s"]) for w in R])
    assert len(R) == len(z["t"]) == 1501 and np.max(np.abs(t - z["t"])) <= TOL_T
    for k, ref in (("dp_ref_Pa", z["dp"]), ("F_ref_N", F)):
        x = np.array([float(w[k]) for w in R])
        assert np.max(np.abs(x - ref)) <= 1e-9 * np.max(np.abs(ref)), k


def test_K_rachunek_reczny(k141_run):
    out, _ = k141_run
    _, R = _wiersze(out)
    a, te = WZ["nachylenie_dp_Pa_s"], WZ["t_konca_zrodla_s"]
    for w in R:
        if w["status"] != "OK":
            continue
        t, x = float(w["t_s"]), float(w["wartosc"])
        dp = a * min(t, te)
        if w["widok"] in ("POLE", "SONDA"):
            assert abs(x - dp) <= WZ["progi_K"]["dp"] * WZ["dp_konca_Pa"], w
        elif w["widok"] in ("OBC_B", "OBC_S"):
            assert abs(x - dp * WZ["A_m2"]) <= WZ["progi_K"]["F"] * WZ["F_konca_N"], w
        else:
            assert abs(x - WZ["w_na_q_m_Pa"] * dp) <= WZ["progi_K"]["u"] * WZ["u_konca_m"], w


# ---------- G ----------
def _linie(fig) -> dict:
    out = {}
    for ax in fig.axes:
        for ln in ax.get_lines():
            lab = ln.get_label()
            if lab.startswith("_"):
                continue
            out[lab.split()[0]] = (np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float))
    return out


def test_G_wykres_z_CSV(k141_run, tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from arcflash import k14_1
    out, r = k141_run
    png = out / "K14_1_wykres.png"
    assert r["wykres"]["sha256"] == shaf(png) and r["wykres"]["zrodla"] == ["synchronizacja.csv", "zegar_wzorcowy.csv"]
    k = tmp_path / "kopia"
    k.mkdir()
    for f in ("synchronizacja.csv", "zegar_wzorcowy.csv"):
        shutil.copyfile(out / f, k / f)
    monkeypatch.setenv("ARCFLASH_RUNS", str(tmp_path / "brak_przebiegow"))
    k14_1.wykres(k, png=tmp_path / "a.png")
    assert (tmp_path / "a.png").read_bytes() == png.read_bytes()
    meta, R = csv_k14(out / "synchronizacja.csv")
    _, Z = csv_k14(out / "zegar_wzorcowy.csv")
    fig = k14_1.rysuj(k / "synchronizacja.csv", k / "zegar_wzorcowy.csv")
    L = _linie(fig)
    assert set(L) == set(WIDOKI) | {"REF"}, sorted(L)
    for n in WIDOKI:
        ok = [w for w in R if w["widok"] == n and w["status"] == "OK"]
        x, y = L[n]
        mn = 1e3 if n == "PANEL_U" else 1.0
        yy = np.array([float(w["wartosc"]) * mn for w in ok])
        assert len(x) == len(ok) and np.max(np.abs(x - [float(w["t_s"]) * 1e3 for w in ok])) <= 1e-9, n
        assert np.max(np.abs(y - yy)) <= 1e-9 * np.max(np.abs(yy)), n
    refs = [ln for ax in fig.axes for ln in ax.get_lines() if ln.get_label().startswith("REF")]
    tz = np.array([float(w["t_s"]) for w in Z]) * 1e3
    assert len(refs) == 2
    for ln, kol in zip(refs, ("dp_ref_Pa", "F_ref_N")):
        v = np.array([float(w[kol]) for w in Z])
        assert np.max(np.abs(np.asarray(ln.get_xdata(), float) - tz)) <= 1e-9 and np.max(np.abs(np.asarray(ln.get_ydata(), float) - v)) <= 1e-9 * np.max(np.abs(v))
    tyt = fig._suptitle.get_text()
    assert r["run_id"] in tyt and all(x in tyt for x in (K061, K123, K134))
    for n in WIDOKI:
        lab = [ln.get_label() for ax in fig.axes for ln in ax.get_lines() if ln.get_label().startswith(n)][0]
        assert meta["widoki"][n]["mesh_id_z_plikow"].split(":")[-1] in lab and meta["widoki"][n]["run_id"][-8:] in lab
    plt.close(fig)
    L2 = (k / "synchronizacja.csv").read_text(encoding="utf-8").splitlines()
    i = next(j for j, ln in enumerate(L2) if ln.startswith("10,0.05,POLE,OK"))
    c = next(csv.reader([L2[i]]))
    c[12] = repr(float(c[12]) + 1.0)
    b = io.StringIO()
    csv.writer(b, lineterminator="").writerow(c)
    L2[i] = b.getvalue()
    (k / "synchronizacja.csv").write_text("\n".join(L2) + "\n", encoding="utf-8")
    k14_1.wykres(k, png=tmp_path / "b.png")
    assert (tmp_path / "b.png").read_bytes() != png.read_bytes()
    for x, zab in (("X4", "PANEL_U"), ("X1", "OBC_S")):           # uzupełnienie 2: widok zablokowany bez linii, pozostałe = CSV
        fx = k14_1.rysuj(out / f"bledne/{x}/synchronizacja.csv", out / f"bledne/{x}/zegar_wzorcowy.csv")
        Lx = _linie(fx)
        _, RX = csv_k14(out / f"bledne/{x}/synchronizacja.csv")
        assert zab not in Lx and set(Lx) == (set(WIDOKI) - {zab}) | {"REF"} and any(f"{zab}: BLOKADA" in t.get_text() for t in fx.texts), x
        for n in set(WIDOKI) - {zab}:
            ok = [w for w in RX if w["widok"] == n and w["status"] == "OK"]
            yy = np.array([float(w["wartosc"]) * (1e3 if n == "PANEL_U" else 1.0) for w in ok])
            assert len(Lx[n][1]) == len(ok) and np.max(np.abs(Lx[n][1] - yy)) <= 1e-9 * np.max(np.abs(yy)), (x, n)
        plt.close(fx)


# ---------- X ----------
@pytest.mark.parametrize("x", list(X_OCZEK))
def test_X_przypadki_bledne(k141_run, x):
    from arcflash import k14_1
    out, r = k141_run
    blok, nk = X_OCZEK[x]
    S = k14_1.synchronizuj(J(out / "bledne" / x / "karta.json"), out)
    ind = J(out / "bledne" / x / "indeks.json")
    for zrodlo in (S["widoki"], ind["widoki"], r["X"][x]["widoki"]):
        for n in WIDOKI:
            v = zrodlo[n]
            if n in blok:
                assert v["status"] == "BLOKADA" and set(v["kody"]) == blok[n][0] and set(v["kontrole"]) == blok[n][1], (n, v)
            else:
                assert v["status"] == "OK" and v["kody"] == [] and v["kontrole"] == [], (n, v)
    assert S["n_klatek"] == ind["n_klatek"] == r["X"][x]["n_klatek"] == nk
    _, RP = _wiersze(out)
    _, RX = csv_k14(out / "bledne" / x / "synchronizacja.csv")
    p = {(round(float(w["t_s"]), 12), w["widok"]): w for w in RP}
    for zbior in (RX, [{k: ("" if v is None else str(v)) for k, v in w.items()} for w in S["wiersze"]]):
        assert len(zbior) == nk * len(WIDOKI)
        for w in zbior:
            if w["widok"] in blok:
                assert w["status"] == "BLOKADA" and w["wartosc"] == "" and w["mesh_id"] == "", w
                continue
            key = (round(float(w["t_s"]), 12), w["widok"])
            if key in p:
                assert w["status"] == p[key]["status"] and (w["status"] != "OK" or float(w["wartosc"]) == float(p[key]["wartosc"])), w
            else:
                assert x == "X9" and abs(float(w["t_s"]) - 0.0125) <= TOL_T and w["status"] == "BRAK_PROBKI" and w["wartosc"] == "", w


# ---------- B, R, RAPORT ----------
def test_B_zakresy_zablokowane(k141_run):
    out, _ = k141_run
    z = {d["widok"]: d for d in J(out / "indeks.json")["zakresy_zablokowane"]}
    assert set(z) == {"KLAPA", "EXP"} and all(d["status"] == "BLOCKED" and d["powod"] and d["warunek"] for d in z.values())
    assert all(s in z["EXP"]["powod"] for s in ("T35", "D03", "T51", "T22", "T23")) and "K10" in z["KLAPA"]["powod"]
    meta, _ = _wiersze(out)
    assert {d["widok"]: d["status"] for d in meta["zakresy_zablokowane"]} == {"KLAPA": "BLOCKED", "EXP": "BLOCKED"}


def test_R_powtorzenie_bajtowe(k141_run, tmp_path):
    from arcflash import k14_1
    out, r = k141_run
    S = k14_1.synchronizuj(J(out / "karta.json"), out)
    k14_1.zapisz(S, tmp_path, r["run_id"])
    for f in ("synchronizacja.csv", "zegar_wzorcowy.csv", "indeks.json"):
        assert (tmp_path / f).read_bytes() == (out / f).read_bytes(), f
        assert r["P"]["pliki_sha256"][f] == shaf(out / f)


def test_RAPORT_liczby_results(k141_run):
    out, r = k141_run
    _, R = _wiersze(out)
    P = r["P"]
    assert (P["n_klatek"], P["n_ok"], P["n_brak"], P["n_blokada"]) == (len({w["t_s"] for w in R}), sum(w["status"] == "OK" for w in R),
                                                                       sum(w["status"] == "BRAK_PROBKI" for w in R), sum(w["status"] == "BLOKADA" for w in R))
    ind = J(out / "indeks.json")
    assert {n: v["status"] for n, v in P["widoki"].items()} == {n: v["status"] for n, v in ind["widoki"].items()} == {n: "OK" for n in WIDOKI}
    z = zegar_ref()
    m = (z["t"] >= -TOL_T) & (z["t"] <= 0.15 + TOL_T)
    sk_dp = float(np.max(np.abs(z["dp"][m])))
    sp = P["spojnosc"]
    assert sp["SONDA"] is None and abs(sp["POLE"]["skala"] - sk_dp) <= 1e-9 * sk_dp and abs(sp["POLE"]["tol"] - 1e-3 * sk_dp) <= 1e-12 * sk_dp

    def ref_w(t, v):
        i = int(np.argmin(np.abs(z["t"] - t)))
        assert abs(z["t"][i] - t) <= 1e-9
        return v[i]

    pole = pole_sciany()
    o = max(abs(pole[t][0] - ref_w(t, z["dp"])) for t in pole)
    assert abs(sp["POLE"]["max_odchylenie"] - o) <= 1e-9 * sk_dp
    for n, D, zbior in (("OBC_B", D_B, sumy_sil(D_B)), ("OBC_S", D_S, sumy_sil(D_S)),
                        ("PANEL_U", D_S, {float(w["t_s"]): float(w["F_zadana_N"]) for w in csv.DictReader((D_S / "indeks_czasu.csv").open(encoding="utf-8"))})):
        F = z["I"] - J(D / "druga.json")["wartosc"] * z["A"]
        sk = float(np.max(np.abs(F[m])))
        o = max(abs(v - ref_w(t, F)) for t, v in zbior.items())
        assert abs(sp[n]["skala"] - sk) <= 1e-9 * sk and abs(sp[n]["max_odchylenie"] - o) <= 1e-9 * sk, n
        assert sp[n]["max_odchylenie"] <= sp[n]["tol"]
    for x in X_OCZEK:
        ix = J(out / "bledne" / x / "indeks.json")
        assert r["X"][x]["n_klatek"] == ix["n_klatek"] and r["X"][x]["n_ok"] == ix["n_ok"] and r["X"][x]["n_brak"] == ix["n_brak"], x
