"""K13.1 — wspornik sprężysty w CCX (TECH V3, T14): ugięcie końca wobec FL³/(3EI) ≤2%, f₁ wobec wzoru belki ≤3%; M05 → M13 → CCX 2.22.
Kryteria: raporty/K13_1_specyfikacja.md. Wzorce czytane wyłącznie tutaj: tests/fixtures/K13_1_wzorzec.json (tools/wzorce_K13_1.py,
bez importu arcflash). Odczyt niezależny: własne parsery INP, tabeli sił, kart *CLOAD, materiału, decku, .dat i .frd CCX w tym pliku
(bez arcflash.encje/karty_ccx). Przypadki X i R wołają kod (arcflash.k13_1.wywolaj) na wejściach zapisanych w przebiegu, w kopii."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K13_1_wzorzec.json").read_text(encoding="utf-8"))
PR = WZ["progi"]
KARTA = ROOT / "inputs/fixture_TECH/K13_1/karta_K13_1.json"
STAL = ROOT / "inputs/fixture_TECH/T38/stal.json"
DELTA, F1, L = WZ["delta_m"], WZ["f1_Hz"], WZ["L_m"]
WYJSCIA_CCX = ("material.inp", "obciazenie.inp", "stat.inp", "freq.inp", "stat.dat", "freq.dat", "stat.frd", "freq.frd")


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ---------- parsery niezależne ----------
def inp(path: Path) -> dict:
    """INP: nagłówek mesh_id i skrót treści, węzły, elementy (typ), NSET-y."""
    raw = Path(path).read_bytes()
    nl = raw.find(b"\n")
    nag = raw[:nl].decode("utf-8")[len("** mesh_id = "):].strip()
    pref = nag.rsplit(":", 1)[0]
    W, E, NS, blok, typ, cel = {}, {}, {}, None, None, None
    for ln in raw.decode("utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            u = s.upper().replace(" ", "")
            blok = "N" if u == "*NODE" else "E" if u.startswith("*ELEMENT,") else "S" if u.startswith("*NSET,NSET=") else None
            if blok == "E":
                typ = u.split("TYPE=")[1].split(",")[0]
            if blok == "S":
                cel = u.split("NSET=")[1].split(",")[0]
                NS.setdefault(cel, [])
            continue
        c = [x.strip() for x in s.split(",") if x.strip()]
        if blok == "N":
            W[int(c[0])] = np.array([float(v) for v in c[1:4]])
        elif blok == "E":
            E[int(c[0])] = (typ, [int(v) for v in c[1:]])
        elif blok == "S":
            NS[cel] += [int(v) for v in c]
    return {"naglowek": nag, "mesh_id_tresci": f"{pref}:{hashlib.sha256(raw[nl + 1:]).hexdigest()[:16]}", "W": W, "E": E, "NS": NS}


def wezel_P(d: dict) -> int:
    k = [n for n, x in d["W"].items() if np.max(np.abs(x - np.array(WZ["P_xyz"]))) <= PR["P_xyz"]]
    assert len(k) == 1, k
    return k[0]


def cload(path: Path) -> list:
    out, w = [], False
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            w = s.upper().startswith("*CLOAD")
            continue
        if w:
            c = [x.strip() for x in s.split(",")]
            out.append((int(c[0]), int(c[1]), float(c[2])))
    return out


def slowa_kluczowe(path: Path) -> list:
    """[(słowo, {opcje}, [wiersze danych])] pliku CCX (deck lub materiał)."""
    out = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            p = [x.strip() for x in s.split(",")]
            out.append((p[0].upper(), {q.split("=")[0].strip().upper(): q.split("=", 1)[1].strip() for q in p[1:] if "=" in q}, []))
        elif out:
            out[-1][2].append([x.strip() for x in s.split(",")])
    return out


def dat_u(path: Path, nset: str) -> list:
    """Bloki displacements dla NSET: [(czas, numer postaci lub None, {węzeł: [ux, uy, uz]})]."""
    out, akt, post = [], None, None
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if "N U M B E R" in ln:
            post, akt = int(ln.split()[-1]), None
            continue
        if ln.strip().startswith("displacements"):
            akt = None
            c = ln.split()
            if c[c.index("set") + 1].upper() == nset.upper():
                out.append((float(c[-1]), post, {}))
                akt = out[-1][2]
            continue
        c = ln.split()
        if akt is None or not c:
            continue
        if len(c) == 4 and c[0].isdigit():
            akt[int(c[0])] = [float(v) for v in c[1:]]
        else:
            akt = None
    return out


def dat_rf_suma(path: Path) -> tuple:
    L_ = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    for i, ln in enumerate(L_):
        if ln.strip().startswith("total force"):
            return float(ln.split()[-1]), [float(v) for v in L_[i + 2].split()]
    raise AssertionError("brak total force w .dat")


def dat_f(path: Path) -> list:
    """Tabela postaci: [(nr, wartość własna, rad/s, Hz)]."""
    out, w = [], False
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if "O U T P U T" in ln and "E I G E N" in ln:
            w = True
            continue
        if w and "P A R T I C" in ln:
            break
        c = ln.split()
        if w and len(c) == 5 and c[0].isdigit():
            out.append((int(c[0]), float(c[1]), float(c[2]), float(c[3])))
    return out


def frd_disp(path: Path) -> list:
    """Bloki DISP .frd: [(wartość z wiersza 100CL (czas albo f [Hz]), {węzeł: [D1, D2, D3]})]; stałe pola: ' -1' I10 + E12.5."""
    out, val, akt = [], None, None
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("  100CL"):
            val = float(ln.split()[2])
            continue
        if ln.startswith(" -4  DISP"):
            out.append((val, {}))
            akt = out[-1][1]
            continue
        if ln.startswith(" -3"):
            akt = None
            continue
        if akt is not None and ln.startswith(" -1"):
            akt[int(ln[3:13])] = [float(ln[13 + 12 * i:25 + 12 * i]) for i in range(3)]
    return out


def e_rel(x, ref):
    return abs(x - ref) / abs(ref)


# ---------- W ----------
def test_W0_wzorce_rachunek_reczny():
    assert WZ["EI_Nm2"] == pytest.approx(4000.0, abs=1e-9) and WZ["Iy_m4"] == pytest.approx(2e-8, rel=1e-12)
    assert DELTA == pytest.approx(-1 / 120, abs=1e-15)
    assert F1 == pytest.approx(3.5160152685 / (2 * np.pi) * np.sqrt(4000 / 4.71), rel=1e-9)        # 16,3076 Hz; (β₁L)² = 1,8751040687²
    assert WZ["f2_Hz"] == pytest.approx(1.5 * F1, rel=1e-12)
    assert WZ["sigma_max_Pa"] == pytest.approx(50e6, rel=1e-12) and WZ["male_u"] < PR["U"]
    assert WZ["X3a"]["u_y_m"] == pytest.approx(-100 / 27000, rel=1e-12) and WZ["X1b"]["delta_m"] == pytest.approx(-1000 / 120, rel=1e-12)
    x = WZ["x_wezlow_m"]
    assert len(x) == 41 and x[0] == 0 and x[-1] == pytest.approx(1.0, abs=1e-15) and x[20] == pytest.approx(0.5 ** 1.2, abs=1e-15)


def test_W1_wejscia_specyfikacja_wersje(k131_run):
    out, r = k131_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K13" and r["wariant"] == "V3"
    assert r["spec"]["file"] == "raporty/K13_1_specyfikacja.md" and r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"])
    for rel, s in r["wejscia_sha256"].items():
        assert shaf(ROOT / rel) == s, rel
    assert {"inputs/fixture_TECH/K13_1/karta_K13_1.json", "inputs/fixture_TECH/T38/stal.json", "tools/wsl/k12_2_ccx.sh"} <= set(r["wejscia_sha256"])
    assert len(r["env"]["ccx"]) == 1 and "Version 2.22" in r["env"]["ccx"][0] and r["env"]["numpy"]
    assert r["P"]["ccx_statyka"]["status"] == "OK" and r["P"]["ccx_czestosc"]["status"] == "OK"


# ---------- K1, K2: wobec wzorów ----------
def test_K1_ugiecie_konca(k131_run):
    out, r = k131_run
    d = inp(out / "P" / "siatka.inp")
    n = wezel_P(d)
    bl = [b for b in dat_u(out / "P" / "stat.dat", "PUNKT") if b[1] is None]
    assert len(bl) == 1 and list(bl[0][2]) == [n]
    u = bl[0][2][n][2]
    assert e_rel(u, DELTA) <= PR["K1"], (u, e_rel(u, DELTA))
    assert r["P"]["przemieszczenie"]["wartosc_m"] == pytest.approx(u, rel=1e-15)
    a = r["P"]["analityka"]                     # raport kodu wobec odczytu niezależnego
    assert a["delta_m"] == pytest.approx(DELTA, rel=1e-12) and a["e_K1"] == pytest.approx((u - DELTA) / abs(DELTA), abs=1e-12)


def test_K2_pierwsza_czestosc(k131_run):
    out, r = k131_run
    tab = dat_f(out / "P" / "freq.dat")
    assert [t[0] for t in tab] == [1, 2, 3, 4] and all(np.diff([t[3] for t in tab]) > 0)
    f1 = tab[0][3]
    assert e_rel(f1, F1) <= PR["K2"], (f1, e_rel(f1, F1))
    assert tab[0][2] == pytest.approx(2 * np.pi * f1, rel=1e-6) and tab[0][1] == pytest.approx(tab[0][2] ** 2, rel=1e-6)
    n = wezel_P(inp(out / "P" / "siatka.inp"))
    ks = {b[1]: b[2][n] for b in dat_u(out / "P" / "freq.dat", "PUNKT") if b[1] is not None}
    ux, uy, uz = ks[1]
    assert abs(uz) >= PR["K2_dominacja"] * max(abs(ux), abs(uy)), ks[1]
    p = r["P"]["postacie"][0]
    assert p["nr"] == 1 and p["f_Hz"] == pytest.approx(f1, rel=1e-15) and p["skladowa_dominujaca"] == "u_z"
    assert r["P"]["analityka"]["f1_Hz"] == pytest.approx(F1, rel=1e-12)
    assert r["P"]["analityka"]["e_K2"] == pytest.approx((f1 - F1) / F1, abs=1e-12)
    assert tab[1][3] == pytest.approx(WZ["f2_Hz"], rel=0.03)            # informacyjnie: postać 2 = zginanie w y


# ---------- D, P: odczyt niezależny i rekord punktu, składowej i czasu ----------
def test_D_dat_frd_ten_sam_wezel_i_czas(k131_run):
    out, r = k131_run
    n = wezel_P(inp(out / "P" / "siatka.inp"))
    t_dat, _, U = [b for b in dat_u(out / "P" / "stat.dat", "PUNKT") if b[1] is None][0]
    fr = frd_disp(out / "P" / "stat.frd")
    assert len(fr) == 1 and fr[0][0] == pytest.approx(t_dat, abs=1e-12)
    assert abs(fr[0][1][n][2] - U[n][2]) <= PR["D_u_wzgl_delta"] * abs(DELTA), (fr[0][1][n], U[n])
    ff = frd_disp(out / "P" / "freq.frd")
    tab = dat_f(out / "P" / "freq.dat")
    assert len(ff) == len(tab) == 4
    for (f_frd, _), t in zip(ff, tab):
        assert e_rel(f_frd, t[3]) <= PR["D_f_wzgl"], (f_frd, t)


def test_P_rekord_punktu_skladowej_czasu(k131_run):
    out, r = k131_run
    d = inp(out / "P" / "siatka.inp")
    n = wezel_P(d)
    rec = r["P"]["przemieszczenie"]
    t_dat = [b for b in dat_u(out / "P" / "stat.dat", "PUNKT") if b[1] is None][0][0]
    assert rec["node_id"] == n and d["NS"]["PUNKT"] == [n]
    assert np.max(np.abs(np.array(rec["xyz_m"]) - np.array(WZ["P_xyz"]))) <= PR["P_xyz"]
    assert (rec["skladowa"], rec["dof"], rec["jednostka"], rec["krok"], rec["przyrost"]) == ("u_z", 3, "m", 1, 1)
    assert rec["czas_ccx"] == pytest.approx(1.0, abs=1e-12) and t_dat == pytest.approx(1.0, abs=1e-12)
    assert frd_disp(out / "P" / "stat.frd")[0][0] == pytest.approx(rec["czas_ccx"], abs=1e-12)
    assert rec["mesh_id"] == d["naglowek"] == d["mesh_id_tresci"] == r["P"]["mesh_id"]
    assert rec["skladowa_dominujaca"] == "u_z" and rec["plik"] == "stat.dat"


# ---------- R1, U ----------
def test_R1_bilans_reakcji(k131_run):
    out, r = k131_run
    t, rf = dat_rf_suma(out / "P" / "stat.dat")
    Fk = np.zeros(3)
    for n, dof, f in cload(out / "P" / "obciazenie.inp"):
        Fk[dof - 1] += f
    assert t == pytest.approx(1.0, abs=1e-12)
    assert np.max(np.abs(np.array(rf) + Fk)) <= PR["R1"] * abs(WZ["F_z_N"]), (rf, [float(v) for v in Fk])
    assert r["P"]["reakcje"]["RF_suma_N"] == pytest.approx(rf, abs=1e-12)


def test_U_male_u(k131_run):
    out, r = k131_run
    n = wezel_P(inp(out / "P" / "siatka.inp"))
    u = [b for b in dat_u(out / "P" / "stat.dat", "PUNKT") if b[1] is None][0][2][n]
    assert max(abs(v) for v in u) / L <= PR["U"]
    assert r["P"]["male_u"]["spelnione"] is True


# ---------- I: karty i deck ----------
def test_I_material_karty_deck(k131_run):
    out, r = k131_run
    P = out / "P"
    d = inp(P / "siatka.inp")
    m = slowa_kluczowe(P / "material.inp")
    kw = {k: (o, w) for k, o, w in m}
    assert set(kw) == {"*MATERIAL", "*ELASTIC", "*DENSITY"} and "*PLASTIC" not in (P / "material.inp").read_text(encoding="utf-8").upper()
    E, nu = (float(v) for v in kw["*ELASTIC"][1][0])
    assert E == pytest.approx(2e11, rel=PR["I"]) and nu == pytest.approx(0.3, rel=PR["I"])
    assert float(kw["*DENSITY"][1][0][0]) == pytest.approx(7850.0, rel=PR["I"])
    nazwa = kw["*MATERIAL"][0]["NAME"]
    assert len(d["E"]) == WZ["n_elementow"] == 160 and {t for t, _ in d["E"].values()} == {"C3D8I"} and len(d["W"]) == WZ["n_wezlow"]
    xs = sorted({round(float(x[0]), 12) for x in d["W"].values()})
    assert xs == pytest.approx(WZ["x_wezlow_m"], abs=PR["I"])
    korzen = {n for n, x in d["W"].items() if abs(x[0]) <= 1e-12}
    koniec = {n for n, x in d["W"].items() if abs(x[0] - L) <= 1e-12}
    for job, rodz in (("stat", "*STATIC"), ("freq", "*FREQUENCY")):
        k = slowa_kluczowe(P / f"{job}.inp")
        nazwy = [x[0] for x in k]
        assert rodz in nazwy and "*PLASTIC" not in nazwy
        inc = [o["INPUT"] for s, o, _ in k if s == "*INCLUDE"]
        assert inc[:2] == ["siatka.inp", "material.inp"] and (inc[2:] == ["obciazenie.inp"] if job == "stat" else inc[2:] == [])
        sec = [o for s, o, _ in k if s == "*SOLID SECTION"]
        assert sec == [{"ELSET": "BELKA", "MATERIAL": nazwa}]
        bc = [w for s, o, w in k if s == "*BOUNDARY"]
        assert bc == [[["UTWIERDZENIE", "1", "3"]]]
        assert set(d["NS"]["UTWIERDZENIE"]) == korzen and len(korzen) == WZ["n_wezlow_przekroju"]
    cl = cload(P / "obciazenie.inp")
    assert {n for n, _, _ in cl} == koniec and len(cl) == len(koniec) == 9 and {dof for _, dof, _ in cl} == {3}
    assert sum(f for _, _, f in cl) == pytest.approx(WZ["F_z_N"], abs=PR["I"])
    assert (P / "obciazenie.inp").read_text(encoding="utf-8").splitlines()[0] == f"** mesh_id = {d['mesh_id_tresci']}"
    assert d["naglowek"] == d["mesh_id_tresci"]


def test_U1_eksport_M05_parametr_plastycznosci(tmp_path):
    """M05: domyślnie *PLASTIC jak w K05.4; z_plastycznoscia=False — bez *PLASTIC, E i ν bez zmian."""
    from arcflash import material
    s, b = material.wczytaj_stal(J(STAL))
    assert s is not None and not [x for x in b if x["blokuje"] == "karta"]
    a = material.eksport_ccx(s, tmp_path / "a.inp")
    e = material.eksport_ccx(s, tmp_path / "e.inp", z_plastycznoscia=False)
    ta, te = (tmp_path / "a.inp").read_text(encoding="utf-8"), (tmp_path / "e.inp").read_text(encoding="utf-8")
    assert a["plastic"] is True and "*PLASTIC" in ta and e["plastic"] is False and "*PLASTIC" not in te
    assert ta.startswith(te)


# ---------- R: odtworzenie ----------
def test_R_odtworzenie_z_wejsc(k131_run, tmp_path):
    """Kod wywołany ponownie (bez CCX) na zapisanych wejściach daje bajtowo te same siatkę, tabelę, materiał, karty i decki."""
    from arcflash.k13_1 import wywolaj
    out, r = k131_run
    (tmp_path / "P").mkdir()
    shutil.copyfile(out / "P" / "wywolanie.json", tmp_path / "P" / "wywolanie.json")
    w = J(out / "P" / "wywolanie.json")
    v = wywolaj({**w, "ccx": False}, tmp_path)
    assert v["status"] == "PRZYJETY", v
    for f in ("siatka.inp", "sily.csv", "material.inp", "obciazenie.inp", "stat.inp", "freq.inp"):
        assert (tmp_path / "P" / f).read_bytes() == (out / "P" / f).read_bytes(), f


# ---------- X ----------
@pytest.mark.parametrize("x", list(WZ["X_kody"]))
def test_X_odmowa(k131_run, x, tmp_path):
    """Dokładny zbiór kodów i warstwa w przebiegu i przy ponownym wywołaniu kodu (kopia); brak materiału, kart, decków i biegu CCX."""
    from arcflash.k13_1 import wywolaj
    out, r = k131_run
    v = r["bledne"][x]
    assert v["status"] == "ODMOWA" and v["kody"] == WZ["X_kody"][x] and v["warstwa"] == WZ["X_warstwa"][x], v
    assert not any((out / "bledne" / x / f).exists() for f in WYJSCIA_CCX)
    d = tmp_path / "bledne" / x
    d.mkdir(parents=True)
    for f in ("wywolanie.json", "karta.json", "stal.json"):
        if (out / "bledne" / x / f).exists():
            shutil.copyfile(out / "bledne" / x / f, d / f)
    v2 = wywolaj(J(d / "wywolanie.json"), tmp_path)
    assert v2["status"] == "ODMOWA" and v2["kody"] == WZ["X_kody"][x] and v2["warstwa"] == WZ["X_warstwa"][x], v2
    assert not any((d / f).exists() for f in WYJSCIA_CCX)
    if x == "X1a":
        assert any(b["material"] == "stal_TECH" and b["wielkosc"] == "E" and b["kod"] == "E_JEDNOSTKA" for b in v2["bledy"]), v2["bledy"]


def test_X_wejscia_usterek(k131_run):
    """Usterki są tam, gdzie mają być (karty X różnią się od karty P tylko wskazanym polem)."""
    out, r = k131_run
    k, s = J(KARTA), J(STAL)
    B = out / "bledne"
    assert J(B / "X1a/stal.json")["E"] == {"wartosc": 200, "jednostka": "N/mm2"} and {**J(B / "X1a/stal.json"), "E": s["E"]} == s
    assert J(B / "X1b/stal.json")["E"] == {"wartosc": 200, "jednostka": "MPa"} and {**J(B / "X1b/stal.json"), "E": s["E"]} == s
    assert J(B / "X2a/karta.json") == {**k, "podpory": None}
    assert J(B / "X2b/karta.json") == {**k, "podpory": {"nset": "UTWIERDZENIE", "dof": [1]}}
    assert J(B / "X2c/karta.json") == {**k, "podpory": {"nset": "KONIEC", "dof": [1, 2, 3]}}
    assert J(B / "X3a/karta.json") == {**k, "obciazenie": {**k["obciazenie"], "dof": 2}}
    assert J(B / "X3b/karta.json") == {**k, "obciazenie": {**k["obciazenie"], "dof": 4}}


def test_X1b_zla_jednostka_E_bez_PASS(k131_run):
    """E = 200 MPa: przyjęte (jednostka dozwolona), CCX liczy; K1, K2 przekroczone wobec wzorca niezależnego, małe u naruszone,
    E w karcie CCX ≠ 2·10¹¹ Pa. Rachunek własny kodu (z tym samym E) tego nie widzi."""
    out, r = k131_run
    D = out / "bledne" / "X1b"
    v = r["bledne"]["X1b"]
    assert v["status"] == "PRZYJETY" and v["ccx_statyka"]["status"] == "OK" and v["ccx_czestosc"]["status"] == "OK"
    n = wezel_P(inp(D / "siatka.inp"))
    u = [b for b in dat_u(D / "stat.dat", "PUNKT") if b[1] is None][0][2][n]
    f1 = dat_f(D / "freq.dat")[0][3]
    assert e_rel(u[2], DELTA) > 100 * PR["K1"] and e_rel(f1, F1) > 10 * PR["K2"], (u, f1)
    assert max(abs(x) for x in u) / L > PR["U"] and v["male_u"]["spelnione"] is False
    E = float([w for s_, o, w in slowa_kluczowe(D / "material.inp") if s_ == "*ELASTIC"][0][0][0])
    assert E == pytest.approx(WZ["X1b"]["E_Pa"], rel=1e-12)
    assert u[2] == pytest.approx(WZ["X1b"]["delta_m"], rel=PR["K1"]) and f1 == pytest.approx(WZ["X1b"]["f1_Hz"], rel=PR["K2"])
    assert abs(v["analityka"]["e_K1"]) <= PR["K1"]          # własny rachunek kodu nie widzi złej jednostki (ten sam E)


def test_X3a_zly_DOF_bez_PASS(k131_run):
    """Obciążenie w DOF 2: przyjęte, CCX liczy; K1 przekroczone (u_z ≈ 0), składowa dominująca u_y; bilans R1 spełniony — R1 tego nie
    widzi; karty mają DOF 2 (test I by odrzucił)."""
    out, r = k131_run
    D = out / "bledne" / "X3a"
    v = r["bledne"]["X3a"]
    assert v["status"] == "PRZYJETY" and v["ccx_statyka"]["status"] == "OK" and "ccx_czestosc" not in v
    n = wezel_P(inp(D / "siatka.inp"))
    u = [b for b in dat_u(D / "stat.dat", "PUNKT") if b[1] is None][0][2][n]
    assert e_rel(u[2], DELTA) > 0.5 and int(np.argmax(np.abs(u))) == 1, u
    assert u[1] == pytest.approx(WZ["X3a"]["u_y_m"], rel=PR["K1"])
    assert {dof for _, dof, _ in cload(D / "obciazenie.inp")} == {2}
    _, rf = dat_rf_suma(D / "stat.dat")
    assert abs(rf[1] - abs(WZ["F_z_N"])) <= PR["R1"] * abs(WZ["F_z_N"]) and v["przemieszczenie"]["skladowa_dominujaca"] == "u_y"


def test_obraz(k131_run):
    out, r = k131_run
    p = out / "K13_1_przebieg.png"
    assert p.is_file() and p.stat().st_size > 50_000 and not (out / "wykres_blad.txt").exists()
