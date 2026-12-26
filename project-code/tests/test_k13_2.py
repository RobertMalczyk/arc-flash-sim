"""K13.2 — pręt idealnie sprężysto-plastyczny, pełen cykl w CCX (TECH V3, T15 i część V3 T38): ε_res = max(0, ε_max − σy/E) ≤2% skali
odkształcenia, powrót sprężysty, PEEQ, plateau σy ≤0,1%; stan odciążony z wyników; G (poniżej σy); X1–X5.
Kryteria: raporty/K13_2_specyfikacja.md (z uzupełnieniem 1). Wzorce czytane wyłącznie tutaj: tests/fixtures/K13_2_wzorzec.json
(tools/wzorce_K13_2.py, bez importu arcflash). Odczyt niezależny: własne parsery INP, decku, materiału, .dat, .sta i .frd CCX w tym pliku
(bez arcflash.encje/karty_ccx). Testy X, R, U wołają kod (arcflash.k13_2, karty_ccx, material) na wejściach z dysku."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
WZ = json.loads((ROOT / "tests/fixtures/K13_2_wzorzec.json").read_text(encoding="utf-8"))
PR = WZ["progi"]
KARTA = ROOT / "inputs/fixture_TECH/K13_2/karta_K13_2.json"
STAL = ROOT / "inputs/fixture_TECH/K13_2/stal_idealna.json"
STAL_T38 = ROOT / "inputs/fixture_TECH/T38/stal.json"
L, A0, E, SY = WZ["L_m"], WZ["A0_m2"], WZ["E_Pa"], WZ["sigma_y_Pa"]
KAT = {"P": "P", "G": "G", **{x: f"bledne/{x}" for x in ("X1", "X2", "X3", "X4", "X5")}}


def shaf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def J(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def wynik(r: dict, c: str) -> dict:
    return r[c] if c in ("P", "G") else r["bledne"][c]


# ---------- parsery niezależne ----------
def inp(path: Path) -> dict:
    """INP: nagłówek mesh_id i skrót treści, węzły, elementy (typ), NSET-y."""
    raw = Path(path).read_bytes()
    nl = raw.find(b"\n")
    nag = raw[:nl].decode("utf-8")[len("** mesh_id = "):].strip()
    pref = nag.rsplit(":", 1)[0]
    W, El, NS, blok, typ, cel = {}, {}, {}, None, None, None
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
            El[int(c[0])] = (typ, [int(v) for v in c[1:]])
        elif blok == "S":
            NS[cel] += [int(v) for v in c]
    return {"naglowek": nag, "mesh_id_tresci": f"{pref}:{hashlib.sha256(raw[nl + 1:]).hexdigest()[:16]}", "W": W, "E": El, "NS": NS}


def wezel_P(d: dict) -> int:
    k = [n for n, x in d["W"].items() if np.max(np.abs(x - np.array(WZ["P_xyz"]))) <= PR["P_xyz"]]
    assert len(k) == 1, k
    return k[0]


def slowa_kluczowe(path: Path) -> list:
    """[(słowo, {opcje z '='}, {flagi bez '='}, [wiersze danych])] pliku CCX."""
    out = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("**"):
            continue
        if s.startswith("*"):
            p = [x.strip() for x in s.split(",")]
            out.append((p[0].upper(), {q.split("=")[0].strip().upper(): q.split("=", 1)[1].strip() for q in p[1:] if "=" in q},
                        {q.upper() for q in p[1:] if "=" not in q}, []))
        elif out:
            out[-1][3].append([x.strip() for x in s.split(",")])
    return out


def kroki_decku(path: Path) -> list:
    """Deck podzielony na kroki: [(flagi *STEP, [(słowo, opcje, wiersze)…])]; część modelu przed pierwszym *STEP jako krok 0."""
    kroki, akt = [(set(), [])], None
    for s, o, f, w in slowa_kluczowe(path):
        if s == "*STEP":
            kroki.append((f, []))
            continue
        kroki[-1][1].append((s, o, w))
    return kroki


def dat_bloki(path: Path) -> dict:
    """Bloki .dat: {('U'|'RF'|'S'|'PEEQ', zbiór): [(czas, {klucz: [..]})]} — U i forces: klucz = węzeł; total force: klucz 'suma';
    stresses/PEEQ: klucz = (element, punkt całkowania)."""
    out, akt = {}, None
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        for pref, rodz in (("displacements", "U"), ("forces", "RF"), ("total force", "RFT"), ("stresses", "S"),
                           ("equivalent plastic strain", "PEEQ")):
            if s.startswith(pref) and "for set " in s:          # PEEQ: „(elem, integ.pnt.,pe)for set” — bez spacji przed „for”
                c = s.split()
                zb = c[c.index("set") + 1].upper()
                out.setdefault((rodz, zb), []).append((float(c[-1]), {}))
                akt = (rodz, out[(rodz, zb)][-1][1])
                break
        else:
            c = s.split()
            if akt is None or not c:
                continue
            try:
                v = [float(x) for x in c]
            except ValueError:
                akt = None
                continue
            rodz, slot = akt
            if rodz in ("U", "RF") and len(v) == 4:
                slot[int(v[0])] = v[1:]
            elif rodz == "RFT" and len(v) == 3:
                slot["suma"] = v
            elif rodz == "S" and len(v) == 8:
                slot[(int(v[0]), int(v[1]))] = v[2:]
            elif rodz == "PEEQ" and len(v) == 3:
                slot[(int(v[0]), int(v[1]))] = v[2:]
            else:
                akt = None
    return out


def sta(path: Path) -> list:
    """Przyrosty przyjęte z .sta: [(krok, przyrost, czas całkowity)] — wiersze z próbą zakończoną 'U' pominięte."""
    out = []
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        c = ln.split()
        if len(c) == 7 and all(x.isdigit() for x in c[:3]):
            out.append((int(c[0]), int(c[1]), float(c[4])))
    return out


def frd(path: Path, pole: str) -> list:
    """Bloki .frd pola (DISP, PE): [(czas z 100CL, {węzeł: [wartości]})]; stałe pola: ' -1' I10 + E12.5."""
    out, val, akt = [], None, None
    for ln in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("  100CL"):
            val = float(ln.split()[2])
            continue
        if ln.startswith(" -4"):
            akt = None
            if ln.split()[1] == pole:
                out.append((val, {}))
                akt = out[-1][1]
            continue
        if ln.startswith(" -3"):
            akt = None
            continue
        if akt is not None and ln.startswith(" -1"):
            n = (len(ln.rstrip()) - 13) // 12
            akt[int(ln[3:13])] = [float(ln[13 + 12 * i:25 + 12 * i]) for i in range(n)]
    return out


def historia(D: Path) -> dict:
    """Odczyt niezależny cyklu: czasy, u_x(P), F_x KONIEC i PODSTAWA, σ (wszystkie punkty), PEEQ (wszystkie punkty)."""
    n = wezel_P(inp(D / "siatka.inp"))
    b = dat_bloki(D / "cykl.dat")
    U = b[("U", "PUNKT")]
    t = [x[0] for x in U]
    fk = {x[0]: x[1]["suma"][0] for x in b[("RFT", "KONIEC")]}
    fp = {x[0]: x[1]["suma"][0] for x in b[("RFT", "PODSTAWA")]}
    S = {x[0]: x[1] for x in b.get(("S", "PRET"), [])}
    PE = {x[0]: x[1] for x in b.get(("PEEQ", "PRET"), [])}
    return {"n": n, "t": np.array(t), "u": np.array([x[1][n][0] for x in U]), "Fk": np.array([fk[x] for x in t]),
            "Fp": np.array([fp[x] for x in t]), "S": S, "PE": PE}


def stan_niezalezny(h: dict, F_skala: float) -> bool:
    i = int(np.argmax(np.abs(h["Fk"])))
    return i < len(h["t"]) - 1 and abs(h["Fk"][-1]) <= PR["O"] * F_skala


# ---------- W ----------
def test_W0_wzorce_rachunek_reczny():
    P, G = WZ["P"], WZ["G"]
    assert E == 2e11 and SY == 2.5e8 and A0 == pytest.approx(1.2e-4, rel=1e-12) and L == 0.2
    assert P["eps_max"] == pytest.approx(4.6e-3, rel=1e-12) and P["eps_y"] == pytest.approx(1.25e-3, rel=1e-12)
    assert P["eps_res"] == pytest.approx(3.35e-3, rel=1e-12) and P["d_eps_el"] == pytest.approx(1.25e-3, rel=1e-12)
    assert P["skala_eps"] == pytest.approx(4.6e-3, rel=1e-12) and P["F_skala_N"] == pytest.approx(30000.0, rel=1e-12)
    assert P["u_res_m"] == pytest.approx(6.7e-4, rel=1e-12)
    assert G["eps_max"] == pytest.approx(9.5e-4, rel=1e-12) and G["eps_res"] == 0.0 and G["d_eps_el"] == pytest.approx(9.5e-4, rel=1e-12)
    assert G["skala_eps"] == pytest.approx(1.25e-3, rel=1e-12) and G["F_skala_N"] == pytest.approx(22800.0, rel=1e-12)
    assert WZ["cofniecie_m"] == pytest.approx(2.5e-5, rel=1e-12)
    X4 = WZ["X4"]
    assert X4["H_Pa"] == pytest.approx(1e9, rel=1e-12) and X4["sigma_szczyt_Pa"] == pytest.approx(253.33333333333334e6, rel=1e-12)
    assert X4["S_wzgl"] > PR["S"] and abs(X4["K1_skali"]) < PR["K1"]     # wzmocnienie widzi S, nie K1 (specyfikacja)
    x = WZ["x_wezlow_m"]
    assert len(x) == 9 and x[0] == 0 and x[-1] == pytest.approx(0.2, abs=1e-15) and x[4] == pytest.approx(0.2 * 0.5 ** 1.2, abs=1e-15)


def test_W1_wejscia_specyfikacja_wersje(k132_run):
    out, r = k132_run
    assert r["rodzaj"] == "TECH" and r["stage"] == "K13" and r["wariant"] == "V3"
    assert r["spec"]["file"] == "raporty/K13_2_specyfikacja.md" and r["spec"]["sha256"] == shaf(ROOT / r["spec"]["file"])
    for rel, s in r["wejscia_sha256"].items():
        assert shaf(ROOT / rel) == s, rel
    assert {"inputs/fixture_TECH/K13_2/karta_K13_2.json", "inputs/fixture_TECH/K13_2/stal_idealna.json", "inputs/fixture_TECH/T38/stal.json",
            "tools/wsl/k12_2_ccx.sh"} <= set(r["wejscia_sha256"])
    assert len(r["env"]["ccx"]) == 1 and "Version 2.22" in r["env"]["ccx"][0] and r["env"]["numpy"]
    for c in KAT:
        assert wynik(r, c)["ccx"]["status"] == "OK" and wynik(r, c)["ccx"]["kod"] == 0, c


# ---------- O: stan odciążony z wyników ----------
@pytest.mark.parametrize("c", ["P", "G"])
def test_O_stan_odciazony(k132_run, c):
    out, r = k132_run
    h = historia(out / c)
    assert stan_niezalezny(h, WZ[c]["F_skala_N"]), ([float(v) for v in h["Fk"]])
    s = r[c]["stan"]
    assert s["odciazony"] is True and s["kod"] is None and s["F_skala_N"] == pytest.approx(WZ[c]["F_skala_N"], rel=1e-12)
    assert s["F_end_N"] == pytest.approx(float(h["Fk"][-1]), abs=1e-12) and r[c]["T15"]["status"] == "OCENIONY"


# ---------- K1, K2, K3: T15 wobec wzorca ----------
@pytest.mark.parametrize("c", ["P", "G"])
def test_K1_pozostalosc_trwala(k132_run, c):
    out, r = k132_run
    h = historia(out / c)
    e_res = h["u"][-1] / L
    W = WZ[c]
    e = abs(e_res - W["eps_res"]) / W["skala_eps"]
    assert e <= PR["K1"], (float(e_res), W["eps_res"], float(e))
    w = r[c]["T15"]["wynik"]
    assert w["eps_res"] == pytest.approx(float(e_res), rel=1e-12, abs=1e-30) and w["u_res_m"] == pytest.approx(float(h["u"][-1]), abs=1e-30)
    assert w["e_K1"] == pytest.approx((e_res - W["eps_res"]) / W["skala_eps"], abs=1e-12)


@pytest.mark.parametrize("c", ["P", "G"])
def test_K2_powrot_sprezysty(k132_run, c):
    out, r = k132_run
    h = historia(out / c)
    e_max = float(np.max(h["u"])) / L
    W = WZ[c]
    assert e_max == pytest.approx(W["eps_max"], rel=1e-6)                          # przemieszczenie wymuszone
    d_el = e_max - h["u"][-1] / L
    e = abs(d_el - W["d_eps_el"]) / W["skala_eps"]
    assert e <= PR["K2"], (float(d_el), W["d_eps_el"], float(e))
    assert r[c]["T15"]["wynik"]["d_eps_el"] == pytest.approx(float(d_el), rel=1e-9)


@pytest.mark.parametrize("c", ["P", "G"])
def test_K3_odksztalcenie_plastyczne_PEEQ(k132_run, c):
    out, r = k132_run
    h = historia(out / c)
    pe = h["PE"][h["t"][-1]]
    W = WZ[c]
    assert len(pe) == 8 * WZ["n_elementow"]
    worst = max(abs(v[0] - W["eps_res"]) for v in pe.values()) / W["skala_eps"]
    assert worst <= PR["K3"], worst
    assert r[c]["pomiar"]["peeq_end"] == pytest.approx(max(v[0] for v in pe.values()), abs=1e-15)


# ---------- S, S0: plateau σy i stan zerowy ----------
def test_S_plateau_idealnej_plastycznosci(k132_run):
    out, r = k132_run
    h = historia(out / "P")
    t_pk = float(h["t"][int(np.argmax(h["u"]))])
    S = h["S"][t_pk]
    assert t_pk == pytest.approx(1.0, abs=1e-12) and len(S) == 8 * WZ["n_elementow"]
    worst = max(abs(v[0] / SY - 1.0) for v in S.values())
    assert worst <= PR["S"], worst
    p = r["P"]["pomiar"]
    assert p["sxx_szczyt_max_Pa"] == pytest.approx(max(v[0] for v in S.values()), abs=1e-6)


@pytest.mark.parametrize("c", ["P", "G"])
def test_S0_naprezenia_po_odciazeniu(k132_run, c):
    out, r = k132_run
    h = historia(out / c)
    S = h["S"][h["t"][-1]]
    worst = max(max(abs(x) for x in v) for v in S.values())
    assert worst <= PR["S0"] * SY, worst


# ---------- E1: część sprężysta ----------
@pytest.mark.parametrize("c", ["G", "X1", "X2"])
def test_E1_czesc_sprezysta(k132_run, c):
    out, r = k132_run
    h = historia(out / KAT[c])
    i = int(np.argmax(h["u"]))
    e_max = h["u"][i] / L
    E_ef = h["Fk"][i] / (A0 * e_max)
    assert abs(E_ef - E) / E <= PR["E1"], float(E_ef)
    assert wynik(r, c)["pomiar"]["E_sieczny_Pa"] == pytest.approx(float(E_ef), rel=1e-9)


# ---------- R1, D, P ----------
@pytest.mark.parametrize("c", ["P", "G"])
def test_R1_rownowaga(k132_run, c):
    out, r = k132_run
    h = historia(out / c)
    assert np.max(np.abs(h["Fk"] + h["Fp"])) <= PR["R1"] * WZ[c]["F_skala_N"], [float(v) for v in h["Fk"] + h["Fp"]]


def test_D_dat_frd_ten_sam_wezel_i_czas(k132_run):
    out, r = k132_run
    D = out / "P"
    h = historia(D)
    n = h["n"]
    fd, fp = frd(D / "cykl.frd", "DISP"), frd(D / "cykl.frd", "PE")
    for t_dat, u_dat in ((1.0, float(h["u"][int(np.argmax(h["u"]))])), (float(h["t"][-1]), float(h["u"][-1]))):
        k = [b for b in fd if abs(b[0] - t_dat) <= 1e-5 * max(1.0, t_dat)]
        assert len(k) == 1, t_dat
        assert abs(k[0][1][n][0] - u_dat) <= PR["D_u_wzgl_umax"] * WZ["P"]["u_max_m"], (k[0][1][n], u_dat)
    # uzupełnienie 2: PE .frd ≠ PEEQ .dat (stała różnica −3,9e-5 wzgl., inna wielkość) → PE .frd wobec wzorca T15 progiem K3
    k = [b for b in fp if abs(b[0] - float(h["t"][-1])) <= 1e-5 * max(1.0, float(h["t"][-1]))]
    assert len(k) == 1 and abs(k[0][1][n][0] - WZ["P"]["eps_res"]) <= PR["K3"] * WZ["P"]["skala_eps"], k[0][1][n]
    assert r["P"]["koniec"]["wartosc_m"] == pytest.approx(float(h["u"][-1]), abs=1e-30)


@pytest.mark.parametrize("c", list(KAT))
def test_P_rekord_punktu_skladowej_czasu(k132_run, c):
    out, r = k132_run
    D = out / KAT[c]
    d = inp(D / "siatka.inp")
    h = historia(D)
    n = h["n"]
    v = wynik(r, c)
    assert np.all(np.diff(h["t"]) > 0) and len(set(h["t"].tolist())) == len(h["t"])      # chwile unikalne, w kolejności
    st = sta(D / "cykl.sta")
    for rec, t in ((v["szczyt"], float(h["t"][int(np.argmax(h["u"]))])), (v["koniec"], float(h["t"][-1]))):
        assert rec["node_id"] == n and d["NS"]["PUNKT"] == [n] and rec["mesh_id"] == d["naglowek"] == d["mesh_id_tresci"]
        assert np.max(np.abs(np.array(rec["xyz_m"]) - np.array(WZ["P_xyz"]))) <= PR["P_xyz"]
        assert (rec["skladowa"], rec["dof"], rec["jednostka"], rec["plik"]) == ("u_x", 1, "m", "cykl.dat")
        assert rec["czas_ccx"] == pytest.approx(t, abs=1e-12)
        k = [x for x in st if abs(x[2] - t) <= 1e-5 * max(1.0, t)]
        assert k and (rec["krok"], rec["przyrost"]) == (k[-1][0], k[-1][1]), (rec, k)
    assert v["szczyt"]["czas_ccx"] == pytest.approx(1.0, abs=1e-12) and v["szczyt"]["krok"] == 1
    assert v["koniec"]["czas_ccx"] == pytest.approx(WZ["t_end"][c], abs=1e-12) and v["koniec"]["krok"] == WZ["krok_end"][c]
    assert len(v["kroki_ccx"]) == WZ["krok_end"][c]


# ---------- I: karty i deck ----------
@pytest.mark.parametrize("c", ["P", "G"])
def test_I_material_deck(k132_run, c):
    out, r = k132_run
    D = out / c
    d = inp(D / "siatka.inp")
    m = {s: (o, w) for s, o, f, w in slowa_kluczowe(D / "material.inp")}
    assert set(m) == {"*MATERIAL", "*ELASTIC", "*DENSITY", "*PLASTIC"}
    E_, nu = (float(x) for x in m["*ELASTIC"][1][0])
    assert E_ == pytest.approx(E, rel=PR["I"]) and nu == pytest.approx(WZ["nu"], rel=PR["I"])
    assert m["*PLASTIC"][1] == [["250000000.0", "0.0"]]
    nazwa = m["*MATERIAL"][0]["NAME"]
    assert len(d["E"]) == WZ["n_elementow"] and {t for t, _ in d["E"].values()} == {"C3D8"} and len(d["W"]) == WZ["n_wezlow"]
    xs = sorted({round(float(x[0]), 12) for x in d["W"].values()})
    assert xs == pytest.approx(WZ["x_wezlow_m"], abs=PR["I"])
    pod = {n for n, x in d["W"].items() if abs(x[0]) <= 1e-12}
    kon = {n for n, x in d["W"].items() if abs(x[0] - L) <= 1e-12}
    assert set(d["NS"]["PODSTAWA"]) == pod and set(d["NS"]["KONIEC"]) == kon and len(kon) == 4
    for nz, xyz in (("O", (0, 0, 0)), ("OY", (0, WZ["b_m"], 0)), ("OZ", (0, 0, WZ["h_m"]))):
        assert len(d["NS"][nz]) == 1 and np.max(np.abs(d["W"][d["NS"][nz][0]] - np.array(xyz))) <= 1e-12
    kroki = kroki_decku(D / "cykl.inp")
    model, kr = kroki[0][1], kroki[1:]
    assert [o["INPUT"] for s, o, w in model if s == "*INCLUDE"] == ["siatka.inp", "material.inp"]
    assert [o for s, o, w in model if s == "*SOLID SECTION"] == [{"ELSET": "PRET", "MATERIAL": nazwa}]
    podp = [[nz, str(v), str(v)] for nz, v in WZ["podparcie"]]
    assert [w for s, o, w in model if s == "*BOUNDARY"] == [podp]
    assert len(kr) == 3 and all("NLGEOM" in f for f, _ in kr)
    u_max = WZ[c]["u_max_m"]
    bc = [[(o, w) for s, o, w in k if s == "*BOUNDARY"] for _, k in kr]
    assert bc[0] == [({}, [["KONIEC", "1", "1", repr(u_max)]])]
    assert len(bc[1]) == 1 and bc[1][0][1][0][:3] == ["KONIEC", "1", "1"]
    assert float(bc[1][0][1][0][3]) == pytest.approx(u_max - WZ["cofniecie_m"], rel=1e-12)
    assert bc[2] == [({"OP": "NEW"}, podp)]                                         # zwolnienie: tylko podparcie


# ---------- Q: raport kodu wobec wzorca niezależnego ----------
@pytest.mark.parametrize("c", ["P", "G"])
def test_Q_raport_kodu(k132_run, c):
    out, r = k132_run
    a, W = r[c]["analityka"], WZ[c]
    for k in ("eps_max", "eps_y", "eps_res", "d_eps_el", "skala_eps", "F_skala_N"):
        assert a[k] == pytest.approx(W[k], rel=PR["Q"], abs=1e-30), k


# ---------- U: jednostki kodu wołane wprost ----------
def test_U1_model_plastycznosci_M05():
    from arcflash import material
    s, _ = material.wczytaj_stal(J(STAL))
    assert material.model_plastycznosci(s) == {"rodzaj": "idealna", "sigma_y_Pa": SY, "n_punktow": 1}
    t, _ = material.wczytaj_stal(J(STAL_T38))
    assert material.model_plastycznosci(t)["rodzaj"] == "wzmocnienie"
    k = J(STAL)
    k.pop("krzywa_plastyczna")
    b, br = material.wczytaj_stal(k)
    assert b is not None and [x["kod"] for x in br] == ["E_BRAK"]
    with pytest.raises(material.MaterialError):
        material.model_plastycznosci(b)


def test_U2_stan_cyklu_z_historii():
    """M13 stan_cyklu na historiach syntetycznych: odciążony; urwany (koniec = szczyt); odciążenie do u = 0 (|F_end| ≈ F); kod ≠ 0."""
    from arcflash import karty_ccx as M13
    H = lambda F: [{"t_ccx": float(i + 1), "F_x_koniec_N": f} for i, f in enumerate(F)]
    assert M13.stan_cyklu(H([1e4, 3e4, 3e4, 1e-6]), 3e4, 0)["odciazony"] is True
    for F, kod in (([1e4, 3e4], 0), ([1e4, 2.9e4, -2.99e4], 0), ([1e4, 3e4, 4.0], 0), ([1e4, 3e4, 0.0], 201)):
        s = M13.stan_cyklu(H(F), 3e4, kod)
        assert s["odciazony"] is False and s["kod"] == "E_NIEODCIAZONY", (F, kod, s)


# ---------- R: odtworzenie ----------
def test_R_odtworzenie_z_wejsc(k132_run, tmp_path):
    """Kod wywołany ponownie (bez CCX) na zapisanych wejściach daje bajtowo te same siatkę, materiał i deck."""
    from arcflash.k13_2 import wywolaj
    out, r = k132_run
    for c in ("P", "G"):
        (tmp_path / c).mkdir()
        for f in ("wywolanie.json", "karta.json"):
            if (out / c / f).exists():
                shutil.copyfile(out / c / f, tmp_path / c / f)
        v = wywolaj({**J(out / c / "wywolanie.json"), "ccx": False}, tmp_path)
        assert v["status"] == "PRZYJETY", v
        for f in ("siatka.inp", "material.inp", "cykl.inp"):
            assert (tmp_path / c / f).read_bytes() == (out / c / f).read_bytes(), (c, f)


# ---------- X ----------
@pytest.mark.parametrize("x", list(WZ["X_T15"]))
def test_X_status_T15(k132_run, x):
    """Status u_res/T15 BLOCKED z kodem przypadku; CCX wykonany; u(t) i szczyt zapisane."""
    out, r = k132_run
    v = r["bledne"][x]
    t = v["T15"]
    assert v["status"] == "PRZYJETY" and t["status"] == "BLOCKED" and t["kod"] == WZ["X_T15"][x] and "wynik" not in t, t
    assert (out / "bledne" / x / "historia.csv").is_file() and v["szczyt"]["czas_ccx"] == pytest.approx(1.0, abs=1e-12)
    if x in ("X1", "X2"):
        assert t["material"] == "stal_idealna_TECH" and t["wielkosc"] == "krzywa_plastyczna"
        assert "*PLASTIC" not in (out / "bledne" / x / "material.inp").read_text(encoding="utf-8").upper()


def test_X3_X5_stan_nieodciazony_z_wynikow(k132_run):
    """Niezależny odczyt siły końca: X3 kończy się w szczycie (t = 1), X5 z |F_end| > 0,5·F_skala; oba nieodciążone."""
    out, r = k132_run
    F = WZ["P"]["F_skala_N"]
    h3, h5 = historia(out / "bledne/X3"), historia(out / "bledne/X5")
    # NLGEOM: siła maleje po uplastycznieniu (zwężenie przekroju), więc szczyt |F| nie musi być ostatnim zapisem — X3 widzi |F_end|
    assert not stan_niezalezny(h3, F) and h3["t"][-1] == pytest.approx(1.0, abs=1e-12) and abs(h3["Fk"][-1]) > PR["X5_F_end"] * F
    assert not stan_niezalezny(h5, F) and abs(h5["Fk"][-1]) > PR["X5_F_end"] * F
    assert r["bledne"]["X3"]["stan"]["odciazony"] is False and r["bledne"]["X5"]["stan"]["odciazony"] is False
    assert "NIEODCIĄŻONY" in r["bledne"]["X3"]["koniec"]["stan"]
    # bez kontroli O wzorzec T15 dałby wynik fałszywy (specyfikacja: „czy kryterium widzi wielkość”)
    assert abs(h3["u"][-1] / L - WZ["P"]["eps_res"]) / WZ["P"]["skala_eps"] > PR["K1"]


def test_X4_wzmocnienie_widzi_S_nie_K1(k132_run):
    out, r = k132_run
    h = historia(out / "bledne/X4")
    S = h["S"][float(h["t"][int(np.argmax(h["u"]))])]
    assert min(v[0] / SY - 1.0 for v in S.values()) > PR["S"]
    assert max(v[0] for v in S.values()) == pytest.approx(WZ["X4"]["sigma_szczyt_Pa"], rel=PR["S"])
    assert stan_niezalezny(h, WZ["P"]["F_skala_N"])
    assert abs(h["u"][-1] / L - WZ["P"]["eps_res"]) / WZ["P"]["skala_eps"] <= PR["K1"]   # K1 jest ślepy na wzmocnienie
    assert len(m := [w for s, o, f, w in slowa_kluczowe(out / "bledne/X4/material.inp") if s == "*PLASTIC"]) == 1 and len(m[0]) == 2


@pytest.mark.parametrize("x", ["X1", "X2"])
def test_X1_X2_wywolanie_kodu(k132_run, x, tmp_path):
    """Kod wołany ponownie (bez CCX) na zapisanej karcie: blokada plastyczności z nazwą materiału i wielkości, eksport bez *PLASTIC,
    deck bez kroku cofnięcia (σy nieznane)."""
    from arcflash.k13_2 import wywolaj
    out, r = k132_run
    d = tmp_path / "bledne" / x
    d.mkdir(parents=True)
    for f in ("wywolanie.json", "stal.json"):
        shutil.copyfile(out / "bledne" / x / f, d / f)
    v = wywolaj({**J(d / "wywolanie.json"), "ccx": False}, tmp_path)
    b = v["plastycznosc"]["blokada"]
    assert [(q["kod"], q["material"], q["wielkosc"]) for q in b] == [(WZ["X_T15"][x], "stal_idealna_TECH", "krzywa_plastyczna")]
    assert "*PLASTIC" not in (d / "material.inp").read_text(encoding="utf-8").upper()
    assert len(kroki_decku(d / "cykl.inp")) - 1 == 2


def test_X_wejscia_usterek(k132_run):
    """Usterki są tam, gdzie mają być (karty X różnią się od kart P tylko wskazanym polem)."""
    out, r = k132_run
    k, s = J(KARTA), J(STAL)
    B = out / "bledne"
    s1 = J(B / "X1/stal.json")
    assert "krzywa_plastyczna" not in s1 and {**s1, "krzywa_plastyczna": s["krzywa_plastyczna"]} == s
    s2 = J(B / "X2/stal.json")
    assert s2["krzywa_plastyczna"] == {**s["krzywa_plastyczna"], "punkty": [[0.0, 250]]} and {**s2, "krzywa_plastyczna": s["krzywa_plastyczna"]} == s
    assert J(B / "X3/karta.json") == {**k, "cykl": k["cykl"][:1]}
    assert J(B / "X3/wywolanie.json")["karta_stali"] == "inputs/fixture_TECH/K13_2/stal_idealna.json"
    assert J(B / "X4/wywolanie.json")["karta_stali"] == "inputs/fixture_TECH/T38/stal.json"
    assert J(B / "X4/wywolanie.json")["karta"] == "inputs/fixture_TECH/K13_2/karta_K13_2.json"
    assert J(B / "X5/karta.json") == {**k, "cykl": [k["cykl"][0], {"faza": "odciazenie", "sterowanie": "przemieszczenie", "nset": "KONIEC",
                                                                    "dof": 1, "u_m": 0.0, "przyrost": 0.25}]}
    g = J(out / "G/karta.json")
    assert g == {**k, "cykl": [{**k["cykl"][0], "u_m": k["granica"]["u_m"]}, k["cykl"][1]]}


def test_obraz(k132_run):
    out, r = k132_run
    p = out / "K13_2_przebieg.png"
    assert p.is_file() and p.stat().st_size > 50_000 and not (out / "wykres_blad.txt").exists()
