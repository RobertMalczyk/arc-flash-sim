"""Przebieg K08.1 — zamrożony model (kₚ_CAL z K07.2, bez strojenia) wobec pomiaru Li przez M18: EXP E1 (rys. 14, seria S5 kandydata
C005) i DEV E2 (rys. 11a, jeden bieg CFD B z rekordem mocy E2) — krok P8 planu v11.

Uruchomienie:  python -X utf8 -m arcflash.k08_1 --tryb=atrapa|cfd [--runs runs]
Kryteria: raporty/K08_1_specyfikacja.md (K1–K13, X1–X12, O1–O8). Etapy:
0. wejścia (SHA, manifest C005), zamrożenie P7, karty E2 (bramka przed biegiem), okna i zero E2 (K06.9), referencje, X_E, składniki
   modelu i T09 — zapis etap0.json przed biegiem E2,
1. model E2: tryb cfd — bieg B K06.8 z kartą CFD E2 na dysku WSL (tożsamość z C005, K4/K5 analizy); tryb atrapa — Δp 0D z kₚ_CAL,
2. porównanie (definicje P7): e, NRMSE, U95 porównania (K06.9 §6, MC ziarno 20261215), werdykty D02 metryk i strzałów,
3. M18: zamrożona prognoza, magazyn referencji (EXP E1, EXP E2, NUM E1), ocena (T51), przypadki błędne X1–X12, obraz.
Kod nie czyta wzorców (tests/, technical-oracles.json).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np

from . import cfd, k06_8, k06_9, k07_2, luk, ocena, siatka
from . import k06_7 as k7
from . import kalibracja as M16
from . import kalibracja_cfd as KC
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

K017 = "K01.7-20261211T080952-2edb5ae8"
K018 = "K01.8-20261211T100406-61b5eb1b"
K034 = "K03.4-20261211T131144-877b81b9"
K069 = "K06.9-20261213T184835-f6904152"
K072 = "K07.2-20261213T211533-0b1d495d"
C005 = "cal-C005-20261213T213004363493-470361fc-b6e0"
SPEC_REL = "raporty/K08_1_specyfikacja.md"
REJ_P7_REL = "inputs/przypadki/LI-CAL-E1/rejestr_P7.json"
E2_0D_REL = "inputs/przypadki/LI-CYL-0D-E2/case.json"
E2_CFD_REL = "inputs/przypadki/LI-CYL-CFD-E2/case.json"
WARIANTY_REL = "inputs/przypadki/LI-CYL-CFD-E1-U95/warianty.json"
ZAM_REL = f"runs/{K072}/zamrozenie_P7.json"
FREEZE_REL = f"runs/{K072}/cal/freeze.json"
C005_REL = f"runs/{K072}/cal/kandydaci/{C005}"
SHA_WEJSC = {   # spec. §3
    E2_0D_REL: "b2d4d42dc7f6e78ca2a7698fa2a79aa44f57da6bc9b14aa193fea894617f304c",
    E2_CFD_REL: "8a60fd8dcc6c16c26bd8ac1f12dd47cea6a0f13f6ff04716210320615003c243",
    WARIANTY_REL: "33a80913400fd8f453e6a40ec4b5fb3ab1232c09f33796e992a5a0b2a547ea6c",
    f"runs/{K034}/wejscie_P5/P_LI-E2.csv": "1877502a1ac3e64197bf4411bfc036133b435ac509edc947fef281197e76b58e",
    f"runs/{K034}/wejscie_P5/P_LI-E2.json": "6fbccc562d686029cd7543c2c261ed9be286d0bce6dce47c960940df36cc64ca",
    f"runs/{K034}/moc_LI-E2.csv": "b62c2ad2a89c8c6f5e534794bf31ef50e17bb198661a6b4f5d613ca029a79dc8",
    f"runs/{K034}/moc_LI-E1.csv": "408a7284eec93d6290f7afdd9c3d1e8a61459c7006ce880adb5be4ddcf133d62",
    f"runs/{K034}/results.json": "b62991ab27292b78ccfc2c9743a6569ad821e72d794bd6d273172839ab066628",
    ZAM_REL: "f916c85556307ecef05f7047bdec25854e1ff7bcb0cc060fe0b2c691fc1c7fd1",
    FREEZE_REL: "1a47ac7548bf8486ea42667b6505b9b8df4c7ee19079fb3e3ddfa00613302e7c",
    f"runs/{K072}/etap0.json": "f8db1c4303793d125e19d8d1bf206d81e3c34726ca91de8a7d8ef4a3cbf0033b",
    f"runs/{K072}/results.json": "876f5620e7990f25915bf36e08c06ee8912e9996ef00221f23478adeddda4171",
    f"{C005_REL}/seria_S5.csv": "8e97b1936d12f3a452c30d4157534b66cb56c8cbdba4696a81e98994ed2ec895",
    f"{C005_REL}/analiza.json": "fd06b418bd1fcda22d1c4a8e8978004f4f98f6e09c505f29c095f4a9fca800b5",
    f"runs/{K069}/results.json": "b148d94adbf72f49bec0d3c0d42bf05e345932982bf0c7451420e60dac686f45",
    f"runs/{K017}/kanaly/LI-E1-dp14_A.csv": "e6096d89750b0e214ed1828368559045dd17d4f8e3490b823033ca32494bc3c6",
    f"runs/{K017}/kanaly/LI-E1-dp14_B.csv": "376d29fcac128497226a278252cdf98f147e62e13483fb736ada8f5b4455ef73",
    f"runs/{K017}/kanaly/LI-E2-dp11a_A.csv": "829a48aeb9bc632695a9e7fa6c10af051f1bfe6f90686348dd65e1f5da990372",
    f"runs/{K017}/kanaly/LI-E2-dp11a_B.csv": "de4813653dbe194449954f211e1e8089facc89a0dcc0f8abfb8c1e40d60b3e75",
    f"runs/{K018}/kanaly/LI-E1-dp14-calc_A.csv": "5585950959aaf12119612148700358fc3d61e96ea9feeadef63d0d30cb18526a",
    REJ_P7_REL: "1ff4c6e5d46a2c2bdca62b4e711621abcd2acde2c0684c284885b77e4279e49b",
}
MANIFEST_C005 = "8ae26bdfa076a6ab51ec9d87698752a46984c20567ccfaa650b7e213d4cd11c3"   # spec. §3 (system/, constant/, 0/)
ZAM_HASH = "a4a8b05de5c7e85b3e09a4a64a579aaf47685c18456780de2d1b3479c504feaa"
T1_SPEC, T2_SPEC, ZERO_E2_SPEC = 0.059534706482714146, 0.05825, 0.10474445419626477    # spec. §2, §4 (= K06.9)
D_S = 1e-5
MC = {"N": 1_000_000, "ziarno": 20261215, "kwantyl": 0.95}
LIMIT = 0.15                   # D02 v1
E_PUB_J = k07_2.E_PUB_J
METRYKI = ("pik_Pa", "impuls_Pa_s", "krzywa")
STRZALY = ("E1", "E2")
REF_ID = {"E1": "E1-EXP", "E2": "E2-EXP"}
SONDA = "S5"
KANAL = {"E1": f"runs/{K017}/kanaly/LI-E1-dp14_A.csv", "E2": f"runs/{K017}/kanaly/LI-E2-dp11a_A.csv"}
NUM_A = f"runs/{K018}/kanaly/LI-E1-dp14-calc_A.csv"
SKALA_MIN = {"pik_dp": 1000.0, "impuls_dp": 10.0, "nrmse": 1000.0}          # spec. §8 (ustalone z góry)
M18_Q = {"pik_dp": "pik_Pa", "impuls_dp": "impuls_Pa_s", "nrmse": "krzywa"}
POLA_POCHODZENIA = (("fluid", "pochodzenie", "gamma"), ("fluid", "pochodzenie", "R_J_kgK"), ("fluid", "pochodzenie", "initial_p_abs_Pa"),
                    ("fluid", "pochodzenie", "initial_T_K"), ("source", "kp_pochodzenie"), ("source", "zamrozenie_P7"))
DOZWOLONE_ROZNICE = {"system/controlDict": r"^endTime\s", "constant/fvOptions": r"^\s*(duration|explicit\s+table)\s",
                     "constant/thermophysicalProperties": r"^// z karty LI-CYL-CFD-E[12]:"}
ETYKIETA = {"E1": "EXP — ta sama rodzina co CAL; jawne, bez powiernika",
            "E2": "DEV — ta sama rodzina, widoczne przed zamrożeniem; jawne, bez powiernika"}
WARIANT = {"E1": "Li E1 EXP (K08.1)", "E2": "Li E2 DEV (K08.1)", "T51": "Li E1/E2 M18 (K08.1)"}
T09_E2 = {"werdykt": "BLOCKED", "przyczyna": "brak serii zbieżności h2, h3, dt2, dt3 dla E2 (jeden bieg B)",
          "warunek_odblokowania": "4 biegi CFD E2 (h2, h3, dt2, dt3) poza budżetem CAL; próg bez zmian"}


class K081Error(ValueError):
    def __init__(self, kod: str, msg: str):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat()


def _jdump(o) -> str:
    return json.dumps(o, indent=2, ensure_ascii=False, default=KC._json)


def _zapisz_serie(p: Path, t, m) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(KC.NAGLOWEK_SERII + "\n" + "".join(f"{float(a)!r},{float(b)!r}\n" for a, b in zip(t, m)))


def _wjson(p: Path, o) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_jdump(o) + "\n")


# ======================= bramki (spec. §9, §11) =======================
def wczytaj_zamrozenie(p: Path) -> dict:
    """zamrozenie_P7.json: hash treści odtworzony = pole hash = ZAM_HASH (spec. §3); inaczej E_ZAMROZENIE."""
    z = json.loads(Path(p).read_text(encoding="utf-8"))
    h = M16.sha256_obj({k: v for k, v in z.items() if k != "hash"})
    if h != z.get("hash") or z.get("hash") != ZAM_HASH:
        raise K081Error("E_ZAMROZENIE", f"{Path(p).name}: hash odtworzony {h[:16]}…, zapisany {str(z.get('hash'))[:16]}…, spec. {ZAM_HASH[:16]}…")
    return z


def kontrola_karty_0D(k0: dict, zam: dict) -> None:
    """Karta 0D E2 przed biegiem: kₚ = kₚ_CAL (E_KP), przypięte zamrożenie (E_ZAMROZENIE), pochodzenie pól założonych (E_KARTA)."""
    kp = k0.get("source", {}).get("kp")
    if kp != zam["kp_CAL"]:
        raise K081Error("E_KP", f"kₚ karty {k0.get('case_id')} = {kp!r} ≠ kₚ_CAL {zam['kp_CAL']!r} zamrożenia P7")
    zp = k0["source"].get("zamrozenie_P7") or {}
    if zp.get("hash") != zam["hash"] or zp.get("sha256") != SHA_WEJSC[ZAM_REL]:
        raise K081Error("E_ZAMROZENIE", f"karta {k0.get('case_id')}: przypięte zamrożenie {zp} ≠ P7")
    brak = []
    for sc in POLA_POCHODZENIA:
        o = k0
        for k in sc:
            o = o.get(k) if isinstance(o, dict) else None
        if not o:
            brak.append(".".join(sc))
    if brak:
        raise K081Error("E_KARTA", f"karta {k0.get('case_id')}: brak pochodzenia pól {brak}")


def bramka_E2(karta_cfd: Path, karta_0d: Path, zam: dict) -> tuple[dict, dict]:
    """Przed biegiem (bez startu solvera): treść karty 0D (E_KP, E_ZAMROZENIE, E_KARTA), potem powiązanie CFD → 0D (E_WEJSCIE)."""
    k0 = json.loads(Path(karta_0d).read_text(encoding="utf-8"))
    kontrola_karty_0D(k0, zam)
    kc = json.loads(Path(karta_cfd).read_text(encoding="utf-8"))
    s0 = sha256_file(karta_0d)
    if kc.get("karta_0D", {}).get("sha256") != s0:
        raise K081Error("E_WEJSCIE", f"karta CFD wskazuje kartę 0D {str(kc.get('karta_0D', {}).get('sha256'))[:16]}…, plik ma {s0[:16]}…")
    return kc, k0


def okno_strzalu(r69: dict, strzal: str, zero: float | None = None) -> dict:
    """Okno W = (0; T] i zero osi referencji wg K06.9 (spec. §4); zero E2 inne niż K06.9 K3 (kółko) → E_ZEGAR."""
    T = float(r69["kontrole"]["K4"]["okna"][strzal]["T_s"])
    z69 = float(r69["kontrole"]["K3"]["zegar"][REF_ID[strzal]]["zero_s"])
    z = z69 if zero is None else float(zero)
    if z != z69:
        raise K081Error("E_ZEGAR", f"{strzal}: zero {z!r} s ≠ zero K06.9 {z69!r} s (kółko osi rys. 11a)")
    return {"T_s": T, "zero_s": z, "a_s": float(r69["kontrole"]["K3"]["zegar"][REF_ID[strzal]]["a_s"])}


def krzywa_ref(strzal: str, zero: float) -> k06_9.Krzywa:
    tv, yv = k06_9.czytaj_csv(ROOT / KANAL[strzal])
    if strzal == "E1":
        return k06_9.Krzywa(tv, yv, konwencja=True, nazwa="LI-E1-dp14 A")
    return k06_9.Krzywa(tv, yv, przes=-zero, nazwa="LI-E2-dp11a A (t − t_kółko)")


def seria_na_U(t, m, U) -> np.ndarray:
    """Próbki modelu na U(W): brak węzłów → E_POKRYCIE, chwile ≠ U(W) ponad 10⁻⁹ s → E_SIATKA."""
    t, m, U = (np.asarray(x, float) for x in (t, m, U))
    w = (t > 0.0) & (t <= U[-1] + KC.TOL_SIATKI_S)
    if int(w.sum()) != U.size:
        raise K081Error("E_POKRYCIE", f"seria modelu: {int(w.sum())} chwil w (0; {U[-1]}] s, U(W) ma {U.size}")
    if float(np.max(np.abs(t[w] - U))) > KC.TOL_SIATKI_S:
        raise K081Error("E_SIATKA", "chwile serii modelu ≠ U(W) ponad 10⁻⁹ s")
    return m[w]


# ======================= energia X_E (spec. §5) =======================
def rampa(U, z0: float, z1: float) -> np.ndarray:
    """g(t): 0 przed z0, liniowo do 1 w z1, potem 1 (obwiednia przedziałów ucięcia A, K07.2 §5)."""
    return np.clip((np.asarray(U, float) - z0) / (z1 - z0), 0.0, 1.0)


def polozenie_regula(c_E1: float, c_E2: float | None) -> float:
    """Składnik położenia E2 (spec. §6): max(E1; bieg E2); bez sond R biegu E2 (atrapa) = E1."""
    return float(c_E1) if c_E2 is None else max(float(c_E1), float(c_E2))


def x_e(strzal: str, U, r34: dict) -> dict:
    tp, P = np.loadtxt(ROOT / f"runs/{K034}/moc_LI-{strzal}.csv", delimiter=",", skiprows=1, unpack=True)
    Ec = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(tp))])
    Er = np.interp(U, tp, Ec)
    prz = r34["strzaly"][strzal]["uciecie"]["przedzialy_A_w_oknie_s"]
    z0, z1 = min(p[0] for p in prz), max(p[1] for p in prz)
    g = rampa(U, z0, z1)
    E_dol, E_gor = float(Ec[-1]), float(r34["strzaly"][strzal]["E_gor_J"])
    war = {"E_gor": E_gor - E_dol}
    if strzal == "E1":
        war["E_pub"] = E_PUB_J - E_dol
    xe = {nm: {**k07_2.proxy_xe(U, Er, Er + dE * g), "dE_J": dE} for nm, dE in war.items()}
    regula = "E_pub" if strzal == "E1" else "E_gor"
    return {"E_dol_J": E_dol, "E_gor_J": E_gor, "przedzial_uciecia_s": [z0, z1], "warianty": xe, "regula": regula,
            "X_E": {q: xe[regula][q] for q in METRYKI}, "n_probek_mocy": int(tp.size)}


# ======================= model E2 (spec. §9) =======================
def model_atrapa(kat: Path, k0: dict, U) -> np.ndarray:
    """Atrapa: Δp 0D = (γ − 1)·kₚ·E_E2(t)/V na U(W₂) (rekord Replay E2, trapezy)."""
    rm = k0["source"]["rekord_M07"]
    m07 = luk.replay(kat / "P_LI-E2.csv", rm["port"], (float(rm["okno_s"][0]), float(rm["okno_s"][1])))
    t, P = np.asarray(m07["t_s"], float), np.asarray(m07["P_W"], float)
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t))])
    g, V, kp = float(k0["fluid"]["gamma"]), float(k0["objetosc"]["V_m3"]), float(k0["source"]["kp"])
    return (g - 1.0) * kp * np.interp(U, t, E) / V


def bieg_E2(d: Path, kat: Path, kc: dict, k0: dict, U, siatki: Path) -> dict:
    """Bieg B K06.8 z kartą CFD E2 (k06_8._przygotuj_bieg i _analiza_biegu bez zmian), solver na dysku WSL; seria S5 na U(W₂)."""
    kw = json.loads((kat / "warianty.json").read_text(encoding="utf-8"))
    geo = k7.geometria(kc, k0)
    sciany = {s["nazwa"]: s for s in kc["sciany"]}
    b = dict(next(x for x in kw["biegi"] if x["id"] == "B"))
    zapis = k06_8.kontrola_wariantow(kw, kc)["zapis_co_krokow"]["B"]
    sl = list(kc["sondy"]["lista"]) + k06_8.obszar_czujnika(kw["obszar_czujnika"], geo, sciany)
    ids = [s["sensor_id"] for s in sl]
    rm = k0["source"]["rekord_M07"]
    m07 = luk.replay(kat / "P_LI-E2.csv", rm["port"], (float(rm["okno_s"][0]), float(rm["okno_s"][1])))
    sid = "LI-CYL-CFD-h040"
    kc_s = copy.deepcopy(kc)
    kc_s["strefa"]["bok_m"] = float(b["bok_m"])
    g = siatka.zbuduj_grupy(geo, {"id": sid, "h_m": float(b["h_m"])}, Path(siatki) / sid, kc["sciany"], strefa=k7.strefa_box(kc_s))
    sia = {"id": sid, "msh": g["msh"], "mapa": g["mapa"]}
    (d / "cfd").mkdir(parents=True)
    luk.zapisz(m07, d / "cfd", "LI-E2")
    bb = {**b, "id": "bieg"}
    pb = k06_8._przygotuj_bieg(d, bb, kc, k0, geo, sia, m07, {"zapis_co_krokow": {"bieg": zapis}}, sl)
    start = _now()
    solv = cfd.uruchom_wsl(pb["case"], f"K081_{os.getpid()}_{uuid.uuid4().hex[:8]}")
    if solv["kod"] != 0 or not solv["zakonczony"]:
        raise K081Error("E_SOLVER", f"rhoPimpleFoam kod {solv['kod']}, zakończony {solv['zakonczony']}")
    an = k06_8._analiza_biegu(d, bb, pb, solv, k0, np.asarray(m07["t_s"], float), np.asarray(m07["P_W"], float), ids, nazwa_mocy="LI-E2")
    met = an["met"]
    j = met["ids"].index(SONDA)
    t, f = np.asarray(met["t"], float), np.asarray(met["f"][:, j], float)
    w = (t > 0.0) & (t <= U[-1] + KC.TOL_SIATKI_S)
    return {"start": start, "t": t[w], "m": f[w], "ids": ids, "case": pb["case"], "solver": {k: solv.get(k) for k in
            ("polecenie", "kod", "czas_s", "zakonczony", "n_krokow", "katalog_biegu")},
            "analiza": {"atrapa": False, "kp": float(k0["source"]["kp"]), "sonda": SONDA, "K3_status": pb["K3"].get("status"),
                        "K4": an["K4"], "K5": an["K5"], "K12": an["K12"], "O3": an["O3"], "p0_Pa": met["p0_Pa"],
                        "chwile_zapisu": an["chwile_zapisu"], "import": pb["import"], "strefa": pb["strefa"], "n_komorek": pb["n"],
                        "case": "E2/cfd/bieg/case", "ids": ids}}


def manifest_case(case: Path) -> tuple[str, list[str]]:
    lines = sorted(f"{p.relative_to(case).as_posix()} {sha256_file(p)}" for sub in ("system", "constant", "0")
                   for p in (Path(case) / sub).rglob("*") if p.is_file())
    import hashlib
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest(), lines


def tozsamosc_C005(case_e2: Path, case_c5: Path) -> dict:
    """Pliki system/, constant/, 0/ przypadku E2 a C005: różne tylko pliki i linie z DOZWOLONE_ROZNICE (spec. §9)."""
    def pliki(c):
        return {p.relative_to(c).as_posix() for sub in ("system", "constant", "0") for p in (Path(c) / sub).rglob("*") if p.is_file()}
    a, b = pliki(case_e2), pliki(case_c5)
    rozne = {}
    for rel in sorted(a & b):
        ba, bb = (Path(case_e2) / rel).read_bytes(), (Path(case_c5) / rel).read_bytes()
        if ba == bb:
            continue
        la, lb = ba.decode("utf-8", "replace").splitlines(), bb.decode("utf-8", "replace").splitlines()
        if len(la) != len(lb):
            rozne[rel] = {"dozwolone": False, "powod": f"liczba linii {len(la)} ≠ {len(lb)}"}
            continue
        idx = [i for i in range(len(la)) if la[i] != lb[i]]
        wz = DOZWOLONE_ROZNICE.get(rel)
        rozne[rel] = {"linie": len(idx), "nr_linii": [i + 1 for i in idx],
                      "dozwolone": bool(wz) and all(re.match(wz, la[i]) and re.match(wz, lb[i]) for i in idx),
                      "przyklad": [la[idx[0]][:90], lb[idx[0]][:90]]}
    ok = (a == b and set(rozne) <= set(DOZWOLONE_ROZNICE) and all(v["dozwolone"] for v in rozne.values())
          and {"system/controlDict", "constant/fvOptions"} <= set(rozne))
    return {"pliki_E2": len(a), "pliki_C005": len(b), "brak_w_E2": sorted(b - a), "dodatkowe_w_E2": sorted(a - b), "rozne": rozne, "ok": ok}


def polozenie_E2(case: Path, ids: list[str], T: float) -> dict:
    """Składnik położenia z 35 punktów R biegu E2 (definicja K06.8, okno E2)."""
    ms = k06_8.metryki_sond(case, ids, (0.0, T))
    met, iR = ms["metryki"], [i for i in ids if i.startswith("R")]
    out = {}
    for q in ("pik_Pa", "impuls_Pa_s"):
        b0 = met[SONDA][q]
        poz = {p: abs(met[p][q] - b0) / b0 for p in iR}
        pm = max(poz, key=poz.get)
        out[q] = {"wartosc": poz[pm], "punkt": pm}
    jS = ids.index(SONDA)
    rp = {p: k06_8.przesuniecie(ms["t"], ms["f"][:, ids.index(p)], ms["t"], ms["f"][:, jS], (0.0, T)) for p in iR}
    pm = max(rp, key=rp.get)
    out["krzywa"] = {"wartosc": rp[pm], "punkt": pm}
    return out


# ======================= porównanie (spec. §4, §7) =======================
def metryki_strzalu(U, m, kr: k06_9.Krzywa, T: float) -> dict:
    Mm, Mr = k07_2.metryki_modelu(U, m), k06_9.metryki(kr, T, D_S)
    f = kr.f(U)
    e = {"pik_Pa": abs(Mm["pik_Pa"] - Mr["pik_Pa"]) / Mr["pik_Pa"], "impuls_Pa_s": abs(Mm["impuls_Pa_s"] - Mr["impuls_Pa_s"]) / Mr["impuls_Pa_s"],
         "krzywa": float(np.sqrt(np.mean((np.asarray(m) - f) ** 2)) / Mr["zakres_Pa"])}
    return {"Mm": Mm, "Mr": Mr, "e": e}


def u95_por(sk: dict, skl_ref: dict, xe: dict, Mm: dict, Mr: dict, mnoznik_mod: float = 1.0, dodatkowy: dict | None = None) -> dict:
    out = {}
    for q in METRYKI:
        skala = Mm["zakres_Pa"] / Mr["zakres_Pa"] if q == "krzywa" else Mm[q] / Mr[q]
        c_mod = [sk[q][s] * skala * mnoznik_mod for s in k06_8.SKLADNIKI]
        c_ref = [skl_ref[s][q] for s in k06_9.SKLADNIKI]
        c = c_mod + c_ref + [xe[q]] + ([dodatkowy[q]] if dodatkowy else [])
        u = k06_8.u95_mc(c, MC["N"], MC["ziarno"], MC["kwantyl"])
        out[q] = {"skala_modelu": skala, "c_model": dict(zip(k06_8.SKLADNIKI, c_mod)), "c_ref": dict(zip(k06_9.SKLADNIKI, c_ref)),
                  "c_X_E": xe[q], "kolejnosc": list(k06_8.SKLADNIKI) + list(k06_9.SKLADNIKI) + ["X_E"] + (["poziom"] if dodatkowy else []),
                  **u}
    return out


def werdykt_strzalu(ws: list[str]) -> str:
    """FAIL, gdy któraś metryka FAIL; PASS, gdy wszystkie PASS; inaczej BLOCKED (spec. §7, jak ocena.laczny)."""
    if "FAIL" in ws:
        return "FAIL"
    return "PASS" if ws and all(w == "PASS" for w in ws) else "BLOCKED"


def decyzje(e: dict, U: dict) -> dict:
    out = {}
    for q in METRYKI:
        lo, hi = ocena.przedzial(100.0 * e[q], 100.0 * U[q]["U95"])
        st, pw = ocena.decyzja(lo, hi, 100.0 * LIMIT)
        out[q] = {"e": e[q], "U95_por": U[q]["U95"], "e_lo_pp": lo, "e_hi_pp": hi, "werdykt": st, "powod": pw, "limit": LIMIT}
    return out


# ======================= M18 (spec. §8) =======================
def klucz(strzal: str, U_ost: float, xyz) -> dict:
    return {"rodzina": "Li2017", "przypadek": strzal, "sensor_id": "dp", "wielkosc": "p", "typ_cisnienia": "wzgledne_p_ref",
            "typ_obserwacji": "sonda_scienna", "odniesienie": "p_otoczenia (PX409-100G, względny)", "jednostka": "Pa",
            "frame_id": "rama_Li", "xyz_rama_m": [float(v) for v in xyz], "t_zaplonu_s": 0.0, "okno_s": [0.0, float(U_ost)]}


def _csv_rel(p: Path, t, v) -> str:
    txt = ocena.NAGLOWEK_REL + "\n" + "".join(f"{float(a)!r},{float(b)!r}\n" for a, b in zip(t, v))
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    return ocena.sha_bytes(txt.encode("utf-8"))


def _json_txt(p: Path, o: dict) -> str:
    txt = json.dumps(o, indent=2, ensure_ascii=False) + "\n"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    return ocena.sha_bytes(txt.encode("utf-8"))


def pakiet_prognozy(d: Path, serie: dict, klucze: dict) -> dict:
    """Prognoza M18: seria (0; 0) + m na U(W) (t_s,p_rel_Pa), prognoza.json, freeze.json z hash_freeze (jak K11.1)."""
    obs = []
    for s, (U, m) in serie.items():
        h = _csv_rel(d / f"{s}.csv", np.r_[0.0, U], np.r_[0.0, m])
        obs.append({"obs_id": s, "klucz": klucze[s], "plik": f"{s}.csv", "sha256": h})
    prog = {"schemat": "M18-prognoza-v1", "rodzina": "Li2017", "przypadek": "E1+E2",
            "opis": "K08.1: Δp sondy S5 zamrożonego modelu CFD B (kₚ_CAL K07.2); E1 = C005, E2 = bieg K08.1", "obserwacje": obs}
    hp = _json_txt(d / "prognoza.json", prog)
    body = {"schemat": "M18-freeze-prognozy-v1", "prognoza": "prognoza.json", "sha256_prognozy": hp,
            "pliki": {o["plik"]: o["sha256"] for o in obs}, "czas_zamrozenia": _now(), "zamrozil": "arcflash/k08_1.py"}
    body["hash_freeze"] = ocena.sha_bytes(ocena.kanon(body))
    _json_txt(d / "freeze.json", body)
    return body


def karta_ref(d: Path, rid: str, et: str, kl: dict, kr: k06_9.Krzywa, T: float, metryki: dict, zrodlo: str) -> dict:
    G = k06_9.zbior_oceny(kr, T, D_S)
    t, v = np.r_[0.0, G], np.r_[kr.f([0.0])[0], kr.f(G)]
    k = {"schemat": "M18-referencja-v2", "ref_id": rid, "etykieta": et, "klucz": kl, "metryki": metryki, "plik": f"{rid}.csv",
         "sha256": _csv_rel(d / f"{rid}.csv", t, v), "zrodlo": zrodlo,
         "uwaga": "seria = f na {0} ∪ G(W) (K06.9 §5); pik M18 nie widzi szczytów kolumn decymacji (spec. §2)"}
    _json_txt(d / f"{rid}.json", k)
    return k


# ======================= etap 0 =======================
def etap0(out: Path, res: dict, zero_E2: float = ZERO_E2_SPEC) -> dict:
    K = res["kontrole"]
    kat = out / "wejscia"
    kat.mkdir()
    przed = {rel: sha256_file(ROOT / rel) for rel in SHA_WEJSC}
    for rel in SHA_WEJSC:
        (kat / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, kat / rel)
    for nm, rel in (("case_CFD.json", E2_CFD_REL), ("case_0D.json", E2_0D_REL), ("warianty.json", WARIANTY_REL),
                    ("P_LI-E2.csv", f"runs/{K034}/wejscie_P5/P_LI-E2.csv"), ("P_LI-E2.json", f"runs/{K034}/wejscie_P5/P_LI-E2.json")):
        shutil.copyfile(ROOT / rel, kat / nm)
    kopie = {rel: sha256_file(kat / rel) for rel in SHA_WEJSC}
    man_c5, _ = manifest_case(ROOT / C005_REL / "cfd" / "bieg" / "case")
    # zamrożenie P7 i karty E2
    zam = wczytaj_zamrozenie(ROOT / ZAM_REL)
    fr = M16.sprawdz_freeze(ROOT / FREEZE_REL)
    an5 = json.loads((ROOT / C005_REL / "analiza.json").read_text(encoding="utf-8"))
    kc, k0 = bramka_E2(kat / "case_CFD.json", kat / "case_0D.json", zam)
    if sha256_file(kat / "P_LI-E2.csv") != k0["source"]["rekord_M07"]["sha256_csv"]:
        raise K081Error("E_WEJSCIE", "P_LI-E2.csv ≠ sha256_csv karty 0D E2")
    # okna, zero, referencje
    r69 = json.loads((ROOT / f"runs/{K069}/results.json").read_text(encoding="utf-8"))
    r34 = json.loads((ROOT / f"runs/{K034}/results.json").read_text(encoding="utf-8"))
    e072 = json.loads((ROOT / f"runs/{K072}/etap0.json").read_text(encoding="utf-8"))
    r072 = json.loads((ROOT / f"runs/{K072}/results.json").read_text(encoding="utf-8"))
    ok = {"E1": okno_strzalu(r69, "E1"), "E2": okno_strzalu(r69, "E2", zero_E2)}
    S = {}
    for s in STRZALY:
        U = k06_9.siatka_U(ok[s]["T_s"], D_S)
        kr = krzywa_ref(s, ok[s]["zero_s"])
        Mr = k06_9.metryki(kr, ok[s]["T_s"], D_S)
        nom = r69["referencje"][REF_ID[s]]["nominal"]
        S[s] = {"U": U, "T_s": ok[s]["T_s"], "kr": kr, "Mr": Mr, "nominal_K069": {k: nom[k] for k in ("pik_Pa", "impuls_Pa_s", "zakres_Pa", "min_Pa", "max_S_Pa",
                                                                                "t_max_S_s", "sigma_n_Pa")},
                "skl_ref": {sk: {q: r69["referencje"][REF_ID[s]]["skladniki"][sk][q] for q in METRYKI} for sk in k06_9.SKLADNIKI},
                "U95_ref": {q: r69["referencje"][REF_ID[s]]["U95"][q]["U95"] for q in METRYKI}, "xe": x_e(s, U, r34)}
    skE1 = {q: {sk: e072["skladniki_modelu"][q][sk] for sk in k06_8.SKLADNIKI} for q in METRYKI}
    T09 = e072["T09"]
    t09 = {"E1": {"okno": "P7 (= W₁)", "pik": {"h": T09["h"]["pik"]["werdykt"], "dt": T09["dt"]["pik"]["werdykt"]},
                  "impuls": {"h": T09["h"]["impuls"]["werdykt"], "dt": T09["dt"]["impuls"]["werdykt"]},
                  "krzywa": "nie dotyczy (T09: pik i impuls)", "przyczyna": T09["zapis"]["przyczyna"],
                  "warunek_odblokowania": T09["zapis"]["warunek_odblokowania"]},
           "E2": {"okno": "W₂", "pik": T09_E2["werdykt"], "impuls": T09_E2["werdykt"], "krzywa": "nie dotyczy (T09: pik i impuls)",
                  "przyczyna": T09_E2["przyczyna"], "warunek_odblokowania": T09_E2["warunek_odblokowania"]}}
    po = {rel: sha256_file(ROOT / rel) for rel in przed}
    E0 = {"okna": ok, "U_n": {s: int(S[s]["U"].size) for s in STRZALY}, "U_ostatni_s": {s: float(S[s]["U"][-1]) for s in STRZALY},
          "metryki_referencji": {s: S[s]["Mr"] for s in STRZALY}, "nominal_K069": {s: S[s]["nominal_K069"] for s in STRZALY},
          "skladniki_referencji": {s: S[s]["skl_ref"] for s in STRZALY}, "U95_referencji": {s: S[s]["U95_ref"] for s in STRZALY},
          "X_E": {s: S[s]["xe"] for s in STRZALY}, "X_E_E1_K072_O7": {q: r072["wynik"]["obserwacje"]["O7_X_E_EXP"]["E_pub"][q] for q in METRYKI},
          "skladniki_modelu_E1": skE1, "T09": t09, "kp_CAL": zam["kp_CAL"], "zamrozenie_hash": zam["hash"],
          "regula_E2": "h, Δt, strefa = E1 (okno P7, względne; założenie z etykietą); położenie = max(E1; 35 R biegu E2)",
          "zapisano": _now()}
    _wjson(out / "etap0.json", E0)
    K["K1"] = {"sha_przed": przed, "sha_po": po, "przed_rowne_po": przed == po, "zgodne_ze_spec": {r: przed[r] == SHA_WEJSC[r] for r in SHA_WEJSC},
               "kopie_rowne": {r: kopie[r] == przed[r] for r in SHA_WEJSC}, "manifest_C005": man_c5, "manifest_C005_spec": MANIFEST_C005}
    K["K2"] = {"hash_zamrozenia": zam["hash"], "hash_spec": ZAM_HASH, "sprawdz_freeze": fr, "kp_CAL": zam["kp_CAL"], "kp_C005": an5.get("kp"),
               "kp_karty_0D_E2": k0["source"]["kp"], "C005_atrapa": an5.get("atrapa"), "C005_K4": an5["K4"]["status"], "C005_K5": an5["K5"]["status"]}
    return {"S": S, "kat": kat, "kc": kc, "k0": k0, "zam": zam, "skE1": skE1, "E0": E0, "r69": r69, "e072": e072}


# ======================= przypadki błędne (spec. §11) =======================
def _proba(fn) -> dict:
    with luk.zapis_dostepu() as odczyty:
        try:
            w = fn()
            r = {"status": "BRAK_ODMOWY", "kod": None, "wynik": w if isinstance(w, (dict, str, int, float, type(None))) else repr(w)}
        except (K081Error, M16.KalibracjaError, ocena.OcenaError, k06_9.K069Error) as e:
            r = {"status": "ODMOWA", "kod": getattr(e, "kod", None), "opis": str(e),
                 "dziennik": ((getattr(e, "szczegoly", None) or {}).get("dziennik"))}
    r["odczyty"] = list(odczyty)
    return r


def przypadki_bledne(out: Path, s0: dict, prog: Path, mag: Path) -> dict:
    d = out / "bledne"
    d.mkdir()
    kat, zam, S, r69 = s0["kat"], s0["zam"], s0["S"], s0["r69"]
    X = {}
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    # X1: kₚ = 0,5 w kopii karty 0D
    k0 = json.loads((kat / "case_0D.json").read_text(encoding="utf-8"))
    k0["source"]["kp"] = 0.5
    _wjson(d / "X1_case_0D.json", k0)
    X["X1"] = {**_proba(lambda: bramka_E2(kat / "case_CFD.json", d / "X1_case_0D.json", zam)), "starty_solvera": len(cfd.WYWOLANIA_SOLVERA) - n0}
    # X2: hash zamrożenia z jednym znakiem zmienionym
    b = (ROOT / ZAM_REL).read_text(encoding="utf-8")
    i = b.index(ZAM_HASH)
    (d / "X2_zamrozenie_P7.json").write_text(b[:i] + ("b" if b[i] != "b" else "c") + b[i + 1:], encoding="utf-8", newline="\n")
    X["X2"] = _proba(lambda: wczytaj_zamrozenie(d / "X2_zamrozenie_P7.json"))
    # X3: zero E2 = krawędź prostokąta
    tpr = float(r69["kontrole"]["K3"]["zegar"]["E2-EXP"]["znaczniki"]["t_prostokat_s"])
    X["X3"] = {**_proba(lambda: okno_strzalu(r69, "E2", tpr)), "zero_s": tpr}
    # X4: okno E1 (0; 60,1 ms]
    X["X4"] = _proba(lambda: k06_9.metryki(S["E1"]["kr"], 0.0601, D_S))
    # X5: seria modelu E2 bez ostatnich 10 węzłów
    tE2, mE2 = KC.czytaj_serie(out / "E2" / KC.SERIA)
    X["X5"] = _proba(lambda: (seria_na_U(tE2[:-10], mE2[:-10], S["E2"]["U"]), None)[1])
    # X6: karta 0D bez pochodzenia p₀
    k6 = json.loads((kat / "case_0D.json").read_text(encoding="utf-8"))
    del k6["fluid"]["pochodzenie"]["initial_p_abs_Pa"]
    _wjson(d / "X6_case_0D.json", k6)
    X["X6"] = _proba(lambda: bramka_E2(kat / "case_CFD.json", d / "X6_case_0D.json", zam))
    # X7: karta CFD wskazująca kartę 0D o innym SHA
    kc7 = json.loads((kat / "case_CFD.json").read_text(encoding="utf-8"))
    kc7["karta_0D"]["sha256"] = "0" * 64
    _wjson(d / "X7_case_CFD.json", kc7)
    X["X7"] = {**_proba(lambda: bramka_E2(d / "X7_case_CFD.json", kat / "case_0D.json", zam)), "starty_solvera": len(cfd.WYWOLANIA_SOLVERA) - n0}
    # X8: M18, klucz referencji E1 ze zmienionym polem
    X["X8"] = {}
    for pole, wart in (("sensor_id", "dp_x"), ("typ_cisnienia", "wzrost_od_zaplonu"), ("rodzina", "Li2017x"), ("t_zaplonu_s", 0.001)):
        m8 = d / f"X8_{pole}" / "magazyn"
        shutil.copytree(mag, m8)
        kk = json.loads((m8 / "R_E1_EXP.json").read_text(encoding="utf-8"))
        kk["klucz"][pole] = wart
        _json_txt(m8 / "R_E1_EXP.json", kk)
        w = ocena.ocen(prog, m8, d / f"X8_{pole}" / "wynik", ocena.METRYKI_T22)
        X["X8"][pole] = sorted({r["kod"] for r in w["rekordy"] if r["obs_id"] == "E1" and r["etykieta"] == "EXP"}, key=str)
    # X9: magazyn E2 tylko z kartą NUM
    m9 = d / "X9" / "magazyn"
    m9.mkdir(parents=True)
    k9 = json.loads((mag / "R_E2_EXP.json").read_text(encoding="utf-8"))
    shutil.copyfile(mag / "R_E2_EXP.csv", m9 / "R_E2_NUM.csv")
    k9.update(ref_id="R_E2_NUM", etykieta="NUM", plik="R_E2_NUM.csv", metryki={"pik_dp": k9["metryki"]["pik_dp"]})
    _json_txt(m9 / "R_E2_NUM.json", k9)
    w = ocena.ocen(prog, m9, d / "X9" / "wynik", ocena.METRYKI_T22)
    X["X9"] = sorted({r["kod"] for r in w["rekordy"] if r["obs_id"] == "E2" and r["etykieta"] == "EXP"}, key=str)
    # X10: seria prognozy E1 zmieniona po zamrożeniu
    p10 = d / "X10" / "prognoza"
    shutil.copytree(prog, p10)
    L = (p10 / "E1.csv").read_text(encoding="utf-8").split("\n")
    a, v = L[100].split(",")
    L[100] = f"{a},{float(v) + 1.0!r}"
    with open(p10 / "E1.csv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    w = ocena.ocen(p10, mag, d / "X10" / "wynik", ocena.METRYKI_T22)
    X["X10"] = sorted({r["kod"] for r in w["rekordy"]}, key=str)
    # X11: katalog wyjścia w raporty/
    w11 = ROOT / "raporty" / "K08_1_X11_wynik"
    X["X11"] = {**_proba(lambda: ocena.ocen(prog, mag, w11, ocena.METRYKI_T22)), "katalog_powstal": w11.exists()}
    # X12: strojenie kₚ na E2 przez bramkę P7
    X["X12"] = _proba(lambda: KC.wczytaj_ref(ROOT / REJ_P7_REL, ROOT / "runs", "E2-EXP", "NUM", S["E2"]["U"]))
    ocz = {"X1": "E_KP", "X2": "E_ZAMROZENIE", "X3": "E_ZEGAR", "X4": "E_DZIEDZINA", "X5": "E_POKRYCIE", "X6": "E_KARTA", "X7": "E_WEJSCIE",
           "X11": "E_ZAPIS", "X12": "E_DOSTEP_ROLA"}
    ok = {k: X[k].get("kod") == v for k, v in ocz.items()}
    ok["X1"] = ok["X1"] and X["X1"]["starty_solvera"] == 0
    ok["X7"] = ok["X7"] and X["X7"]["starty_solvera"] == 0
    ok["X8"] = all(v == ["E_NIEZGODNA_OBSERWACJA"] for v in X["X8"].values()) and len(X["X8"]) == 4
    ok["X9"] = X["X9"] == ["E_ZAMIENNIK"]
    ok["X10"] = X["X10"] == ["E_PROGNOZA"]
    ok["X11"] = ok["X11"] and not X["X11"]["katalog_powstal"]
    ok["X12"] = ok["X12"] and not any(x.get("decyzja") == "ODCZYT" for x in (X["X12"].get("dziennik") or []))
    return {"przypadki": X, "oczekiwane": ocz, "zgodne": ok}


# ======================= przebieg =======================
def _przebieg(out: Path, res: dict, tryb: str) -> None:
    K = res["kontrole"]
    kand0 = k07_2.biegi_cfd_wczesniej(ROOT / "runs", out)          # biegi CFD CAL K07.2 (D04)
    s0 = etap0(out, res)
    S, kat, kc, k0, zam, skE1 = s0["S"], s0["kat"], s0["kc"], s0["k0"], s0["zam"], s0["skE1"]
    res["etap0"] = {"plik": "etap0.json", "zapisano": s0["E0"]["zapisano"]}
    # etap 1: model E1 (C005) i E2
    tC, mC = KC.czytaj_serie(ROOT / C005_REL / KC.SERIA)
    m = {"E1": seria_na_U(tC, mC, S["E1"]["U"])}
    d2 = out / "E2"
    d2.mkdir()
    n_solv0 = len(cfd.WYWOLANIA_SOLVERA)
    poz2, toz, sw = None, None, None
    if tryb == "cfd":
        bg = bieg_E2(d2, kat, kc, k0, S["E2"]["U"], out / "siatki")
        start = bg["start"]
        _zapisz_serie(d2 / KC.SERIA, bg["t"], bg["m"])
        an = {**bg["analiza"], "solver": bg["solver"]}
        toz = tozsamosc_C005(bg["case"], ROOT / C005_REL / "cfd" / "bieg" / "case")
        poz2 = polozenie_E2(bg["case"], bg["ids"], S["E2"]["T_s"])
        sw = k07_2.stan_wsl()
    else:
        start = _now()
        mA = model_atrapa(kat, k0, S["E2"]["U"])
        _zapisz_serie(d2 / KC.SERIA, S["E2"]["U"], mA)
        an = {"atrapa": True, "kp": float(k0["source"]["kp"]), "sonda": SONDA, "model": "Δp 0D = (γ − 1)·kₚ·E_E2(t)/V",
              "K4": {"status": "NIE_DOTYCZY"}, "K5": {"status": "NIE_DOTYCZY"}}
    _wjson(d2 / KC.ANALIZA, an)
    res["E2"] = {"start": start, "tryb": tryb, "wywolania_solvera": len(cfd.WYWOLANIA_SOLVERA) - n_solv0, "analiza": "E2/analiza.json",
                 "seria": f"E2/{KC.SERIA}", "solver": an.get("solver")}
    tE, mE = KC.czytaj_serie(d2 / KC.SERIA)
    m["E2"] = seria_na_U(tE, mE, S["E2"]["U"])
    # składniki modelu E2 (spec. §6)
    skE2 = {q: dict(skE1[q]) for q in METRYKI}
    for q in METRYKI:
        skE2[q]["polozenie"] = polozenie_regula(skE1[q]["polozenie"], poz2[q]["wartosc"] if poz2 else None)
    sk = {"E1": skE1, "E2": skE2}
    # etap 2: porównanie
    wyn = {}
    for s in STRZALY:
        ms = metryki_strzalu(S[s]["U"], m[s], S[s]["kr"], S[s]["T_s"])
        Up = u95_por(sk[s], S[s]["skl_ref"], S[s]["xe"]["X_E"], ms["Mm"], ms["Mr"])
        dec = decyzje(ms["e"], Up)
        Up10 = u95_por(sk[s], S[s]["skl_ref"], S[s]["xe"]["X_E"], ms["Mm"], ms["Mr"], mnoznik_mod=10.0)
        wyn[s] = {"etykieta": ETYKIETA[s], "metryki_modelu": ms["Mm"], "metryki_referencji": ms["Mr"], "e": ms["e"], "U95_por": Up,
                  "decyzje": dec, "werdykt_strzalu": werdykt_strzalu([dec[q]["werdykt"] for q in METRYKI]), "skladniki_modelu": sk[s],
                  "O3_model_x10": {q: {"U95": Up10[q]["U95"], **dict(zip(("e_lo_pp", "e_hi_pp"), ocena.przedzial(100 * ms["e"][q], 100 * Up10[q]["U95"]))),
                                       "werdykt": ocena.decyzja(*ocena.przedzial(100 * ms["e"][q], 100 * Up10[q]["U95"]), 100 * LIMIT)[0]}
                                   for q in METRYKI}}
    # O2: poziom energii E2 (wariant poza werdyktem)
    x1, x2 = S["E1"]["xe"], S["E2"]["xe"]
    q1, q2 = E_PUB_J / x1["E_dol_J"], x2["E_gor_J"] / x2["E_dol_J"]
    lvl = (1.0 / q1 - 1.0, q2 / q1 - 1.0)
    c_l = max(abs(lvl[0]), abs(lvl[1]))
    MrE2 = wyn["E2"]["metryki_referencji"]
    dod = {"pik_Pa": c_l, "impuls_Pa_s": c_l, "krzywa": c_l * float(np.sqrt(np.mean(m["E2"] ** 2))) / MrE2["zakres_Pa"]}
    UpL = u95_por(skE2, S["E2"]["skl_ref"], x2["X_E"], wyn["E2"]["metryki_modelu"], MrE2, dodatkowy=dod)
    O2 = {"przedzial_poziomu": list(lvl), "c_poziom": dod,
          "U95": {q: UpL[q]["U95"] for q in METRYKI},
          "werdykt": {q: ocena.decyzja(*ocena.przedzial(100 * wyn["E2"]["e"][q], 100 * UpL[q]["U95"]), 100 * LIMIT)[0] for q in METRYKI}}
    # etap 3: M18
    xyz = next(s_["slad_m"] for s_ in kc["sondy"]["lista"] if s_["sensor_id"] == SONDA)
    kl = {s: klucz(s, S[s]["U"][-1], xyz) for s in STRZALY}
    md = out / "m18"
    fr = pakiet_prognozy(md / "prognoza", {s: (S[s]["U"], m[s]) for s in STRZALY}, kl)
    t_freeze = _now()
    mag = md / "magazyn"
    kart = {}
    for s in STRZALY:
        mt = {k: {"U95_pp": 100.0 * wyn[s]["U95_por"][q]["U95"], "skala_min": SKALA_MIN[k]} for k, q in M18_Q.items()}
        kart[s] = karta_ref(mag, f"R_{s}_EXP", "EXP", kl[s], S[s]["kr"], s0["E0"]["okna"][s]["T_s"], mt,
                            f"K06.9 ścieżka A {Path(KANAL[s]).name} (K01.7), jawne, bez powiernika")
    tvN, yvN = k06_9.czytaj_csv(ROOT / NUM_A)
    krN = k06_9.Krzywa(tvN, yvN, konwencja=True, nazwa="LI-E1-dp14-calc A")
    kart["E1_NUM"] = karta_ref(mag, "R_E1_NUM", "NUM", kl["E1"], krN, s0["E0"]["okna"]["E1"]["T_s"],
                               {"pik_dp": {"U95_pp": 100.0 * zam["U95_por"]["pik_Pa"], "skala_min": SKALA_MIN["pik_dp"]}},
                               "K01.8 krzywa autorów (Calculated), kalibracja, nie walidacja")
    t_mag = _now()
    w18 = ocena.ocen(md / "prognoza", mag, md / "wynik", ocena.METRYKI_T22)
    spr = ocena.sprawdz_prognoze(md / "prognoza")
    rek = w18["rekordy"]
    O1 = {f"{r['obs_id']}/{r['etykieta']}/{r['metryka']}": {k: r.get(k) for k in ("werdykt", "kod", "e_pp", "U95_pp", "przedzial_pp",
                                                                                    "wart_pred", "wart_ref", "mianownik")} for r in rek}
    # przypadki błędne
    pb = przypadki_bledne(out, s0, md / "prognoza", mag)
    res["bledne"] = pb
    # obserwacje
    nom = s0["E0"]["nominal_K069"]
    O4 = {s: {"t_piku_modelu_s": wyn[s]["metryki_modelu"]["t_piku_s"], "t_piku_ref_s": wyn[s]["metryki_referencji"]["t_piku_s"],
              "max_S_ref_Pa": nom[s]["max_S_Pa"], "t_max_S_s": nom[s]["t_max_S_s"],
              "e_pik_wobec_max_S": abs(wyn[s]["metryki_modelu"]["pik_Pa"] - nom[s]["max_S_Pa"]) / nom[s]["max_S_Pa"]} for s in STRZALY}
    O8 = {s: {"NRMSE": wyn[s]["e"]["krzywa"], "sigma_n_do_zakresu": s0["r69"]["obserwacje"]["O2_szum_do_zakresu"][REF_ID[s]]} for s in STRZALY}
    res["wynik"] = {"tryb": tryb, "kp_CAL": zam["kp_CAL"], "strzaly": wyn,
                    "M18": {"tabela": w18["tabela"], "liczba_porownan": w18["liczba_porownan"], "polaczone": w18["polaczone"],
                            "hash_freeze": fr["hash_freeze"], "czas_zamrozenia": fr["czas_zamrozenia"], "magazyn_utworzony": t_mag,
                            "prognoza_ok": spr["ok"], "karty": {k: {"ref_id": v["ref_id"], "sha256": v["sha256"], "metryki": v["metryki"]}
                                                                for k, v in kart.items()}},
                    "obserwacje": {"O1_M18": O1, "O2_poziom_E2": O2, "O3_model_x10": {s: wyn[s]["O3_model_x10"] for s in STRZALY},
                                   "O4_piki": O4, "O5_X_E_E1_E_gor": x1["warianty"]["E_gor"],
                                   "O6_czas_solvera_s": (an.get("solver") or {}).get("czas_s"),
                                   "O7_polozenie_E2": {"bieg_E2": poz2, "E1": {q: skE1[q]["polozenie"] for q in METRYKI}},
                                   "O8_NRMSE_a_szum": O8}}
    res["_wykres"] = {"S": S, "m": m, "krN": krN}
    # ---------- kryteria ----------
    K1 = K["K1"]
    praca = [json.loads(ln) for ln in (ROOT / "rejestr/praca_ai.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    spec_sha = res["spec"]["sha256"]
    rej = [r for r in praca if r.get("zadanie") == "K08.1" and r.get("rodzaj") == "zamrozenie_przed_odczytem"
           and (r.get("sha256") or {}).get(SPEC_REL) == spec_sha and r["sha256"].get(E2_0D_REL) == SHA_WEJSC[E2_0D_REL]
           and r["sha256"].get(E2_CFD_REL) == SHA_WEJSC[E2_CFD_REL]]
    tz = dt.datetime.fromisoformat
    spec_przed = bool(rej) and tz(rej[0]["czas"]) < tz(start)
    K1.update(wpis_praca=rej[0] if rej else None, start_E2=start, spec_zarejestrowana_przed_E2=spec_przed,
              etap0_przed_E2=tz(s0["E0"]["zapisano"]) < tz(start))
    K1["status"] = _status(K1["przed_rowne_po"] and all(K1["zgodne_ze_spec"].values()) and all(K1["kopie_rowne"].values())
                           and K1["manifest_C005"] == MANIFEST_C005 and spec_przed and K1["etap0_przed_E2"])
    K2 = K["K2"]
    K2["kp_analizy_E2"] = an["kp"]
    kpz = zam["kp_CAL"]
    K2["status"] = _status(K2["hash_zamrozenia"] == ZAM_HASH and bool(K2["sprawdz_freeze"].get("ok")) and K2["kp_C005"] == kpz
                           and K2["kp_karty_0D_E2"] == kpz and an["kp"] == kpz and K2["C005_atrapa"] is False
                           and K2["C005_K4"] == "PASS" and K2["C005_K5"] == "PASS")
    if tryb == "cfd":
        K["K3"] = {"tozsamosc_C005": toz, "K4_analizy": an["K4"]["status"], "K5_analizy": an["K5"]["status"],
                   "status": _status(toz["ok"] and an["K4"]["status"] == "PASS" and an["K5"]["status"] == "PASS")}
    else:
        K["K3"] = {"status": "NIE_DOTYCZY", "uwaga": "tryb atrapa (przebieg roboczy bez CFD)"}
    E0 = s0["E0"]
    dref = {s: {k: abs(E0["metryki_referencji"][s][k] - E0["nominal_K069"][s][k]) / abs(E0["nominal_K069"][s][k])
                for k in ("pik_Pa", "impuls_Pa_s", "zakres_Pa", "min_Pa")} for s in STRZALY}
    okn = {"T1": E0["okna"]["E1"]["T_s"] == T1_SPEC, "T2": E0["okna"]["E2"]["T_s"] == T2_SPEC, "zero_E2": E0["okna"]["E2"]["zero_s"] == ZERO_E2_SPEC}
    K["K4"] = {"roznice_ref_K069": dref, "okna_zgodne_ze_spec": okn, "n_modelu": {s: int(m[s].size) for s in STRZALY},
               "status": _status(all(v <= 1e-12 for s in STRZALY for v in dref[s].values()) and all(okn.values())
                                 and all(m[s].size == S[s]["U"].size for s in STRZALY))}
    # K5: metryki z plików wyjścia (seria z dysku, ponowne liczenie) = wartości w pamięci
    k5 = {}
    for s, p in (("E1", ROOT / C005_REL / KC.SERIA), ("E2", d2 / KC.SERIA)):
        t_, m_ = KC.czytaj_serie(p)
        ms_ = metryki_strzalu(S[s]["U"], seria_na_U(t_, m_, S[s]["U"]), S[s]["kr"], E0["okna"][s]["T_s"])
        k5[s] = {q: abs(ms_["e"][q] - wyn[s]["e"][q]) / max(abs(wyn[s]["e"][q]), 1e-300) for q in METRYKI}
    K["K5"] = {"roznice_wzgl": k5, "uwaga": "odtworzenie niezależnym kodem: tests/test_k08_1.py",
               "status": _status(all(v <= 1e-9 for s in STRZALY for v in k5[s].values()))}
    dxe = {q: abs(S["E1"]["xe"]["X_E"][q] - E0["X_E_E1_K072_O7"][q]) / E0["X_E_E1_K072_O7"][q] for q in METRYKI}
    K["K6"] = {"X_E_E1_wobec_K072_O7": dxe, "X_E": {s: S[s]["xe"]["X_E"] for s in STRZALY},
               "status": _status(all(v <= 1e-12 for v in dxe.values()) and all(np.isfinite(v) and v > 0 for s in STRZALY
                                                                                for v in S[s]["xe"]["X_E"].values())
                                 and K1["etap0_przed_E2"])}
    okc = all(len(wyn[s]["U95_por"][q]["kolejnosc"]) == 9 and len(wyn[s]["U95_por"][q]["skladniki"]) == 9
              and all(np.isfinite(wyn[s]["U95_por"][q]["skladniki"])) and min(wyn[s]["U95_por"][q]["skladniki"]) >= 0
              and np.isfinite(wyn[s]["U95_por"][q]["U95"]) and wyn[s]["U95_por"][q]["ziarno"] == MC["ziarno"] for s in STRZALY for q in METRYKI)
    K["K7"] = {"U95_por": {s: {q: wyn[s]["U95_por"][q]["U95"] for q in METRYKI} for s in STRZALY}, "ziarno": MC["ziarno"], "status": _status(okc)}
    zg8 = all(wyn[s]["decyzje"][q]["werdykt"] == ocena.decyzja(*ocena.przedzial(100 * wyn[s]["e"][q], 100 * wyn[s]["U95_por"][q]["U95"]),
                                                                100 * LIMIT)[0] for s in STRZALY for q in METRYKI)
    K["K8"] = {"werdykty": {s: {"metryki": {q: wyn[s]["decyzje"][q]["werdykt"] for q in METRYKI}, "strzal": wyn[s]["werdykt_strzalu"]}
                            for s in STRZALY}, "status": _status(zg8)}
    tab = w18["tabela"]
    polacz = sorted((r["obs_id"], r["etykieta"], r["metryka"]) for r in rek if r["polaczenie"])
    ocz_p = sorted([("E1", "EXP", q) for q in ("impuls_dp", "nrmse", "pik_dp")] + [("E1", "NUM", "pik_dp")]
                   + [("E2", "EXP", q) for q in ("impuls_dp", "nrmse", "pik_dp")])
    e2num = [r["kod"] for r in rek if r["obs_id"] == "E2" and r["etykieta"] == "NUM"]
    niezg = [r for r in rek if r.get("kod") == "E_NIEZGODNA_OBSERWACJA"]
    rp = md / "wynik" / "rejestr_porownan.jsonl"
    K["K9"] = {"prognoza_ok": spr["ok"], "freeze_przed_magazynem": tz(fr["czas_zamrozenia"]) < tz(t_mag), "polaczone": polacz,
               "polaczone_oczekiwane": ocz_p, "E2_NUM": e2num, "niezgodne_kluczem": len(niezg), "rejestr_wierszy": len(rp.read_text(encoding="utf-8").splitlines()),
               "zapis_w_runs": str(md / "wynik"),
               "status": _status(spr["ok"] and tz(fr["czas_zamrozenia"]) < tz(t_mag) and polacz == ocz_p and e2num == ["E_BRAK_REFERENCJI"]
                                 and not niezg and len(rp.read_text(encoding="utf-8").splitlines()) == len(rek) == 8
                                 and all(r["sha256_serii_prognozy"] and (not r["polaczenie"] or r["sha256_serii_ref"]) for r in rek))}
    K["K10"] = {"zgodne": pb["zgodne"], "status": _status(all(pb["zgodne"].values()) and len(pb["zgodne"]) == 12)}
    k11 = all(skE2[q][x] == skE1[q][x] for q in METRYKI for x in ("h", "dt", "strefa"))
    k11 = k11 and all(skE2[q]["polozenie"] == (max(skE1[q]["polozenie"], poz2[q]["wartosc"]) if poz2 else skE1[q]["polozenie"])
                      and skE2[q]["polozenie"] >= skE1[q]["polozenie"] for q in METRYKI)
    t09 = E0["T09"]
    K["K11"] = {"regula_E2": E0["regula_E2"], "T09": t09,
                "status": _status(k11 and all(t09[s]["przyczyna"] and t09[s]["warunek_odblokowania"] for s in STRZALY))}
    K["K12"] = {"stan_wsl": sw if tryb == "cfd" else "NIE_DOTYCZY (atrapa)"}       # uzupełnia run() po audycie i obrazie
    kand1 = k07_2.biegi_cfd_wczesniej(ROOT / "runs", out)
    K["K13"] = {"wywolania_solvera": res["E2"]["wywolania_solvera"], "oczekiwane": 1 if tryb == "cfd" else 0, "biegi_CAL_K072_przed": len(kand0),
                "biegi_CAL_K072_po": len(kand1), "biegi_CAL": kand1, "kp_E2": an["kp"], "katalog_cal_w_przebiegu": (out / "cal").exists(),
                "status": _status(res["E2"]["wywolania_solvera"] == (1 if tryb == "cfd" else 0) and kand0 == kand1 and len(kand1) == 8
                                  and an["kp"] == kpz and not (out / "cal").exists())}


def run(runs: Path, tryb: str, run_id: str | None = None) -> Path:
    import matplotlib
    import scipy
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K08.1-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    env = env_versions() | {"matplotlib": matplotlib.__version__, "scipy": scipy.__version__}
    res = {"run_id": run_id, "stage": "K08", "increment": "K08.1 zamrożony model wobec pomiaru Li przez M18: EXP E1 i DEV E2 (P8)",
           "tryb": tryb, "rodzaj": "EXP E1 i DEV E2, bez strojenia; jawne, bez powiernika (D03 v4)", "runs": str(Path(runs)),
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env, "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k08_1"] + sys.argv[1:]),
           "parametry": {"D_S": D_S, "MC": MC, "limit": LIMIT, "E_pub_J": E_PUB_J, "skala_min_M18": SKALA_MIN, "T1": T1_SPEC, "T2": T2_SPEC,
                         "zero_E2": ZERO_E2_SPEC}, "kontrole": {}, "blad": None}
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res, tryb)
        except Exception as e:  # błąd łańcucha: zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_slad"] = traceback.format_exc()[-3000:]
    wyk = res.pop("_wykres", None)
    pl = list(audyt)
    res["audyt_otwarc"] = {"n": len(pl), "pod_tests": [p for p in pl if p.startswith("tests/")],
                           "oracle": [p for p in pl if "technical-oracles" in p], "pliki": pl}
    if wyk is not None:
        try:
            _plot(out, res, wyk)
        except Exception as e:  # brak obrazu wykrywa K12 i test
            (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    K = res["kontrole"]
    if tryb == "cfd":
        lg = out / "E2" / "cfd" / "bieg" / "case" / "log.rhoPimpleFoam"
        mo = re.search(r"OPENFOAM=(\d+)", lg.read_text(encoding="utf-8", errors="replace")) if lg.exists() else None
        env["openfoam"] = mo.group(1) if mo else None
    wer = ("python", "numpy", "scipy", "gmsh", "matplotlib") + (("openfoam",) if tryb == "cfd" else ())
    K12 = K.get("K12") or {}
    sw = K12.get("stan_wsl") if isinstance(K12.get("stan_wsl"), dict) else {}
    K["K12"] = {**K12, "audyt": {k: res["audyt_otwarc"][k] for k in ("pod_tests", "oracle")}, "wersje": {k: env.get(k) for k in wer},
                "obraz": (out / "K08_1.png").exists(),
                "status": _status(not res["audyt_otwarc"]["pod_tests"] and not res["audyt_otwarc"]["oracle"] and all(env.get(k) for k in wer)
                                  and (out / "K08_1.png").exists()
                                  and (tryb != "cfd" or (sw.get("wpisy_arcflash_cfd") == 0 and sw.get("procesy_rhoPimpleFoam") == 0)))}
    ok = lambda k: (K.get(k) or {}).get("status") in ("PASS", "NIE_DOTYCZY")
    wsz = res["blad"] is None and all(ok(f"K{i}") for i in range(1, 14))
    st = (res.get("wynik") or {}).get("strzaly") or {}
    T22 = {s: (st[s]["werdykt_strzalu"] if wsz and s in st else "FAIL") for s in STRZALY}
    T51 = _status(res["blad"] is None and all(ok(k) for k in ("K1", "K9", "K10", "K12")))
    res["odbior"] = {"T22_E1": T22["E1"], "T22_E2": T22["E2"], "T51": T51, "warianty": WARIANT,
                     "uwaga": "tryb atrapa = przebieg roboczy (bez CFD), nie do odbioru" if tryb != "cfd" else None}
    ws = [T22["E1"], T22["E2"], T51]
    res["status"] = werdykt_strzalu(ws)
    res["finished"] = _now()
    res["czas_przebiegu_s"] = (dt.datetime.fromisoformat(res["finished"]) - t0).total_seconds()
    (out / "results.json").write_text(_jdump(res), encoding="utf-8")
    return out


def _plot(out: Path, res: dict, d: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S, m, krN = d["S"], d["m"], d["krN"]
    wy = res.get("wynik") or {}
    st = wy.get("strzaly") or {}
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
    for i, s in enumerate(STRZALY):
        a = ax[i]
        U = S[s]["U"]
        G = k06_9.zbior_oceny(S[s]["kr"], float(U[-1]), D_S)
        a.plot(G * 1e3, S[s]["kr"].f(G) / 1e3, color="k", lw=0.8, label=f"pomiar Li ({Path(KANAL[s]).stem}, ścieżka A)")
        if s == "E1":
            a.plot(U * 1e3, krN.f(U) / 1e3, color="#7f7f7f", lw=0.9, ls="--", label="krzywa autorów (NUM, CAL)")
        a.plot(U * 1e3, m[s] / 1e3, color="#d62728", lw=1.1, label=f"model S5, kₚ_CAL = {wy.get('kp_CAL', float('nan')):.4f}"
               + (" (C005)" if s == "E1" else f" (bieg E2, {res['tryb']})"))
        a.set_xlabel("t [ms]")
        a.set_ylabel("Δp [kPa]")
        a.set_title(f"{s}: {ETYKIETA[s].split(';')[0]}", fontsize=9)
        a.legend(fontsize=8, loc="upper left")
        a.grid(alpha=0.3)
    a = ax[2]
    nm = {"pik_Pa": "pik", "impuls_Pa_s": "impuls", "krzywa": "NRMSE"}
    kol = {"E1": "#1f77b4", "E2": "#ff7f0e"}
    for j, s in enumerate(STRZALY):
        if s not in st:
            continue
        for i, q in enumerate(METRYKI):
            dq = st[s]["decyzje"][q]
            x = i + (j - 0.5) * 0.25
            a.errorbar([x], [dq["e"] * 100], yerr=[[dq["U95_por"] * 100], [dq["U95_por"] * 100]], fmt="o", color=kol[s], capsize=4,
                       label=f"{s} ({'EXP' if s == 'E1' else 'DEV'})" if i == 0 else None)
            a.annotate(dq["werdykt"], (x, dq["e"] * 100 + dq["U95_por"] * 100), fontsize=7, xytext=(3, 2), textcoords="offset points")
    a.axhline(LIMIT * 100, color="#d62728", ls="--", lw=1, label="limit D02: 15%")
    a.set_xticks(range(3))
    a.set_xticklabels([nm[q] for q in METRYKI])
    a.set_ylabel("błąd e ± U95 porównania [%]")
    a.set_title("D02 v1: PASS gdy e + U95 ≤ 15%, FAIL gdy e − U95 > 15%", fontsize=9)
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    fig.suptitle(f"{res['run_id']} (tryb {res['tryb']}) — zamrożony model (kₚ_CAL K07.2) wobec pomiaru Li, sonda S5", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K08_1.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--tryb", choices=("atrapa", "cfd"), required=True)
    a = ap.parse_args(argv)
    out = run(Path(a.runs), a.tryb)
    r = json.loads((out / "results.json").read_text(encoding="utf-8"))
    print(out, r["status"], r.get("odbior"), r.get("blad"))
    return 0 if r.get("blad") is None else 1


if __name__ == "__main__":
    sys.exit(main())
