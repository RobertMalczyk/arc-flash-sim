"""Przebieg K07.2 — kalibracja kₚ na Li E1 (CAL, NUM) w CFD, sonda S5, odniesienie: krzywa autorów (krok P7 planu v10).

Uruchomienie:  python -X utf8 -m arcflash.k07_2 --tryb=atrapa|cfd [--budzet-serii=N] [--runs runs]
Kryteria: raporty/K07_2_specyfikacja.md (K1–K14, X1–X10, O1–O8). Etapy:
0. wejścia (SHA), okno T₁ (K06.9), referencja przez bramkę P7, energie i X_E (R9.3), T09 S5 dla okna P7, składniki U95 — przed serią,
1. atrapa (m = (kₚ/0,5)·m_B): odzysk kₚ = 0,42, przypadki błędne X1–X10, W2 (kₚ + f_P), struktura źródła CFD,
2. seria CAL (tryb cfd: bieg B K06.8 z kₚ kandydata na dysku WSL; tryb atrapa: przebieg roboczy bez CFD), zamrożenie,
3. ocena z plików: J, kₚ_lin, e i U95 porównania NUM (zapis „kalibracja, nie walidacja”), obserwacje, zamrozenie_P7.json, obraz.
Kod nie czyta wzorców (tests/, technical-oracles.json) ani plików EXP (pomiar E1, E2).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import cfd, energia, k06_8, k06_9, luk, ocena, partition
from . import kalibracja as M16
from . import kalibracja_cfd as KC
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

K068 = "K06.8-20261211T214052-a2bfb141"
K069 = "K06.9-20261213T184835-f6904152"
K018 = "K01.8-20261211T100406-61b5eb1b"
K017 = "K01.7-20261211T080952-2edb5ae8"
K034 = "K03.4-20261211T131144-877b81b9"
SPEC_REL = "raporty/K07_2_specyfikacja.md"
REJ_P7_REL = "inputs/przypadki/LI-CAL-E1/rejestr_P7.json"
BIEGI_K068 = ("B", "h2", "h3", "dt2", "dt3", "a030")
OSIE = {"h": ("B", "h2", "h3"), "dt": ("B", "dt2", "dt3")}
CASE_B_REL = f"runs/{K068}/cfd/B/case"
SHA_WEJSC = {   # spec. §3
    "inputs/przypadki/LI-CYL-CFD-E1/case.json": "6cb1db02a05386ac398027a1e6948f75732d3d04eaa7e87d90416f80355ad0c3",
    "inputs/przypadki/LI-CYL-CFD-E1-U95/warianty.json": "33a80913400fd8f453e6a40ec4b5fb3ab1232c09f33796e992a5a0b2a547ea6c",
    "inputs/przypadki/LI-CYL-0D-E1/case.json": "e8db35fb243c490cd214eaa0d26401d09f127cef0d4e489ddf8127d4b9b36032",
    f"runs/{K034}/moc_LI-E1.csv": "408a7284eec93d6290f7afdd9c3d1e8a61459c7006ce880adb5be4ddcf133d62",
    f"runs/{K034}/moc_LI-E1.json": "682aa1400deafa8c70a66585f16594af3ed19487f8de992449833b710c9c6358",
    f"runs/{K018}/kanaly/LI-E1-dp14-calc_A.csv": "5585950959aaf12119612148700358fc3d61e96ea9feeadef63d0d30cb18526a",
    f"runs/{K018}/kanaly/LI-E1-dp14-calc_B.csv": "f13a116060b74647a0c82ae7feed4235f7846c8c87ca3ad4f2542aa27d282695",
    f"runs/{K018}/results.json": "f168e755f1038d3046ca960dfaf813b63de280a458384cef6d148a166ab7e97d",
    f"runs/{K017}/kanaly/LI-E1-i_A.csv": "62840b958a8501c8c58b803e0bda053cbcb1a426f8529f40ab64a659ef3d0b96",
    f"runs/{K068}/results.json": "449b9c9aa9b9a3cadd9cdf1a4fc560f177220065332259b8b40a77cc8926a361",
    f"runs/{K068}/cfd/B/case/postProcessing/sondy/0/p": "86e795e4329f6d3d7eb332393585c905769e85a03ef7f3ed435ab60d3eef19c2",
    f"runs/{K068}/cfd/h2/case/postProcessing/sondy/0/p": "40657d2978b505afc06a1de469b4e08a2f8110e5347431a57c993f2f3a20a3ab",
    f"runs/{K068}/cfd/h3/case/postProcessing/sondy/0/p": "f67e4686d3897283486577259c1dd76f4f913e028df3cf003df52833fc30fe02",
    f"runs/{K068}/cfd/dt2/case/postProcessing/sondy/0/p": "a75d72db1e88178b00142db7e2a5e94fb8097ac9f2428646e83e2b94d495d3c9",
    f"runs/{K068}/cfd/dt3/case/postProcessing/sondy/0/p": "db9257e90e762b41629b245eac92cf4d1f05ecf434934c0ec0755975844857c2",
    f"runs/{K068}/cfd/a030/case/postProcessing/sondy/0/p": "49611b45e43bb6899c0226b3003a825618a41b5e9e731528e7238c479eec5902",
    f"runs/{K069}/results.json": "b148d94adbf72f49bec0d3c0d42bf05e345932982bf0c7451420e60dac686f45",
    "zrodla/rejestr_rodzin.json": "30688571e6046b3045b0edbf6112342c789618a176e228d0d3ed78e19371bde6",
}
DODATKOWE = ([f"runs/{K034}/results.json"] + [f"runs/{K068}/cfd/{b}/case/{p}" for b in BIEGI_K068
                                             for p in ("0/p", "system/controlDict", "constant/polyMesh/owner")])
PLIKI_EXP = ("LI-E1-dp14_", "LI-E2-", "LI-E1-u_", "LI-E1-dp11b")
D_S = 1e-5                     # siatka Δ (K06.9)
M_WYGL = 100                   # wygładzanie K06.9 (2 ms)
MC_POR = {"N": 1_000_000, "ziarno": 20261214, "kwantyl": 0.95}
MC_MOD = {"N": 1_000_000, "ziarno": 20261211, "kwantyl": 0.95}
LIMIT_NUM = 0.15               # D02 v1 (T25 NUM)
KP_AUT = 0.51                  # Li 2017, równanie (8)
E_PUB_J = 27488.0              # Li 2017, s. 12
N_POLOKRESOW = 6
POLOKRES_S = 0.01
KP_SYN, KP_G, W3_OKNO = 0.42, 1.25, 0.005
BUDZET_D04 = 20
TOL_GRANICA = 1e-3
LIMIT_KP = 0.01                # Katalog T21: błąd ≤0,01 kₚ bezwzgl.
METRYKI = ("pik_Pa", "impuls_Pa_s", "krzywa")
ETYKIETA = "kalibracja, nie walidacja"


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat()


def _jdump(o) -> str:
    return json.dumps(o, indent=2, ensure_ascii=False, default=KC._json)


def _trapz0(t, y) -> float:
    """Trapezy max(y, 0) na {0} ∪ t z wartością 0 w t = 0 (konwencja E1 dla modelu)."""
    g = np.maximum(np.r_[0.0, np.asarray(y, float)], 0.0)
    return float(np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(np.r_[0.0, np.asarray(t, float)])))


def metryki_modelu(t, m) -> dict:
    m = np.asarray(m, float)
    i = int(np.argmax(m))
    return {"pik_Pa": float(m[i]), "t_piku_s": float(np.asarray(t)[i]), "impuls_Pa_s": _trapz0(t, m), "zakres_Pa": float(m.max() - m.min())}


# ======================= energia (spec. §5) =======================
def e_sin(t, Pm) -> np.ndarray:
    """Energia skumulowana mocy autorów (12): P = P_max,k·|sin(100πt)| w półokresach [0,01k; 0,01(k+1)]."""
    t = np.asarray(t, float)
    Pm = np.asarray(Pm, float)
    j = np.minimum((t // POLOKRES_S).astype(int), Pm.size - 1)
    E0 = np.concatenate([[0.0], np.cumsum(Pm * 2 * POLOKRES_S / np.pi)])
    return E0[j] + Pm[j] / (100 * np.pi) * (1 - np.cos(100 * np.pi * (t - POLOKRES_S * j)))


def proxy_xe(t, m, r) -> dict:
    """Model zastępczy 0D (Δp ∝ E): s = MNK m → r; c_pik, c_imp (trapezy {0} ∪ t), ρ = RMS(s·m − r)/(max r − min(min r; 0))."""
    t, m, r = (np.asarray(x, float) for x in (t, m, r))
    s = float(np.sum(m * r) / np.sum(m * m))
    sm = s * m
    d = sm - r
    return {"s": s, "pik_Pa": abs(float(sm.max()) - float(r.max())) / float(r.max()),
            "impuls_Pa_s": abs(_trapz0(t, sm) - _trapz0(t, r)) / _trapz0(t, r),
            "krzywa": float(np.sqrt(np.mean(d * d)) / (r.max() - min(r.min(), 0.0)))}


def energia_P7(U, T1) -> dict:
    tp, P = np.loadtxt(ROOT / f"runs/{K034}/moc_LI-E1.csv", delimiter=",", skiprows=1, unpack=True)
    Ec = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(tp))])
    ti, yi = k06_9.czytaj_csv(ROOT / f"runs/{K017}/kanaly/LI-E1-i_A.csv")
    o = np.argsort(ti, kind="stable")
    ts, ys = ti[o], yi[o]
    Pa, Pb, tb = [], [], []
    for k in range(N_POLOKRESOW):
        a, b = POLOKRES_S * k, POLOKRES_S * (k + 1)
        w = (tp > a) & (tp < b)
        Pa.append(float(P[w].max()))
        wi = (ts > a) & (ts < b)
        tk = float(ts[wi][int(np.argmax(np.abs(ys[wi])))])
        tb.append(tk)
        Pb.append(float(np.interp(tk, tp, P)))
    E_dol, E_T1 = float(Ec[-1]), float(np.interp(T1, tp, Ec))
    Es = {"a": float(sum(Pa) * 2 * POLOKRES_S / np.pi), "b": float(sum(Pb) * 2 * POLOKRES_S / np.pi)}
    Er = np.interp(U, tp, Ec)
    xe = {w: proxy_xe(U, Er, e_sin(U, Pm)) for w, Pm in (("a", Pa), ("b", Pb))}
    xe_num = {q: max(xe["a"][q], xe["b"][q]) for q in METRYKI}
    r34 = json.loads((ROOT / f"runs/{K034}/results.json").read_text(encoding="utf-8"))["strzaly"]["E1"]
    prz = r34["uciecie"]["przedzialy_A_w_oknie_s"]
    z0, z1 = min(p[0] for p in prz), max(p[1] for p in prz)
    g = np.clip((U - z0) / (z1 - z0), 0.0, 1.0)
    E_gor = float(r34["E_gor_J"])
    xe_exp = {nm: {**proxy_xe(U, Er, Er + dE * g), "dE_J": dE} for nm, dE in (("E_pub", E_PUB_J - E_dol), ("E_gor", E_gor - E_dol))}
    Eaut = {"E_sin(b)": Es["b"], "E_sin(a)": Es["a"], "E_pub": E_PUB_J}
    return {"E_dol_J": E_dol, "E_rek_T1_J": E_T1, "E_pub_J": E_PUB_J, "E_gor_J": E_gor, "E_sin_J": Es,
            "Pmax_W": {"a": Pa, "b": Pb}, "t_szczytu_i_s": tb, "X_E_warianty": xe, "X_E_NUM": xe_num,
            "X_E_EXP": {"przedzial_uciecia_s": [z0, z1], **xe_exp},
            "kp_rownowazne": {**{k: KP_AUT * v / E_dol for k, v in Eaut.items()}, **{f"0,51·s({w})": KP_AUT * xe[w]["s"] for w in ("a", "b")}},
            "Q_aut_J": {k: KP_AUT * v for k, v in Eaut.items()}, "kp_aut": KP_AUT}


# ======================= etap 0 =======================
def etap0(out: Path, res: dict) -> dict:
    K = res["kontrole"]
    (out / "wejscia").mkdir()
    przed = {rel: sha256_file(ROOT / rel) for rel in list(SHA_WEJSC) + DODATKOWE}
    kw = json.loads((ROOT / k06_8.CARD_REL).read_text(encoding="utf-8"))
    K1a, _, _, k0 = k06_8.wejscia(out, kw)                 # kopie wejść CFD jak K06.8 (warianty, karta CFD, karta 0D, P(t))
    kat = out / "wejscia"
    pliki = {"karta_CFD": kat / "case_CFD.json", "warianty": kat / "warianty.json", "karta_0D": kat / "case_0D.json",
             "moc": kat / "P_LI-E1.csv"}
    sha_pl = {k: sha256_file(p) for k, p in pliki.items()}
    ocz_pl = {"karta_CFD": SHA_WEJSC["inputs/przypadki/LI-CYL-CFD-E1/case.json"],
              "warianty": SHA_WEJSC["inputs/przypadki/LI-CYL-CFD-E1-U95/warianty.json"],
              "karta_0D": SHA_WEJSC["inputs/przypadki/LI-CYL-0D-E1/case.json"], "moc": k0["source"]["rekord_M07"]["sha256_csv"]}
    r69 = json.loads((ROOT / f"runs/{K069}/results.json").read_text(encoding="utf-8"))
    ok69 = r69["kontrole"]["K4"]["okna"]["E1"]
    T1, a = float(ok69["T_s"]), float(r69["kontrole"]["K3"]["zegar"]["E1-NUM"]["a_s"])
    U = k06_9.siatka_U(T1, D_S)
    cal = KC.wczytaj_ref(ROOT / REJ_P7_REL, ROOT / "runs", "E1-NUM", "NUM", U)
    Mr = k06_9.metryki(cal["krzywe"]["A"], T1, D_S)
    # T09 i składniki modelu (serie K06.8, okno P7)
    r68 = json.loads((ROOT / f"runs/{K068}/results.json").read_text(encoding="utf-8"))
    ids = r68["wynik"]["ids"]
    ids_R = [i for i in ids if i.startswith("R")]
    met, serie = {}, {}
    for b in BIEGI_K068:
        m = k06_8.metryki_sond(ROOT / f"runs/{K068}/cfd/{b}/case", ids, (0.0, T1))
        met[b], serie[b] = m["metryki"], {"t": m["t"], "f": m["f"], "ids": m["ids"]}
    T09 = {}
    for os_, lst in OSIE.items():
        lim = k06_8.LIMIT_H if os_ == "h" else k06_8.LIMIT_DT
        o = k06_8.ocena_osi_sondy(os_, [(b, ROOT / f"runs/{K068}/cfd/{b}/case") for b in lst], met, "S5", lim)
        o["werdykt"] = k06_8.ocena_t09([o["pik"]["werdykt"], o["impuls"]["werdykt"]])
        o["wartosci"] = {q: [met[b]["S5"][q] for b in lst] for q in ("pik_Pa", "impuls_Pa_s", "t_piku_s")}
        T09[os_] = o
    T09["werdykt"] = k06_8.ocena_t09([T09["h"]["werdykt"], T09["dt"]["werdykt"]])
    sk = k06_8.skladniki(met, serie, ids_R, (0.0, T1), "S5")
    korekty = []
    for os_, lst in OSIE.items():
        for q, mk in (("pik", "pik_Pa"), ("impuls", "impuls_Pa_s")):
            if not T09[os_][q].get("uporzadkowana"):
                b0 = met["B"]["S5"][mk]
                nowa = max(abs(met[p]["S5"][mk] - b0) / b0 for p in lst[1:])
                korekty.append({"os": os_, "metryka": mk, "przed": sk[mk][os_], "po": nowa,
                                "regula": "oś nieuporządkowana: max po poziomach |M(poziom) − M(B)|/M(B) (spec. §6)"})
                sk[mk][os_] = nowa
    blok = [{"os": os_, "metryka": q, "werdykt": T09[os_][q]["werdykt"]} for os_ in OSIE for q in ("pik", "impuls")
            if T09[os_][q]["werdykt"] != "PASS"]
    T09["zapis"] = {"zablokowane": blok, "przyczyna": "pik S5 na końcu okna P7 (59,53 ms), na grzbiecie oscylacji; zmiana Δt przesuwa fazę "
                    "(zmiany ≤0,106% ≪ limit 3%)", "warunek_odblokowania": "poziom dt4 osi Δt (bieg CFD poza budżetem CAL) albo okno, "
                    "w którym pik nie leży na końcu", "t_piku_B_s": met["B"]["S5"]["t_piku_s"], "U_ostatni_s": float(U[-1])}
    Umod = {q: k06_8.u95_mc([sk[q][s] for s in k06_8.SKLADNIKI], MC_MOD["N"], MC_MOD["ziarno"], MC_MOD["kwantyl"]) for q in METRYKI}
    jS5 = serie["B"]["ids"].index("S5")
    tB, fB = serie["B"]["t"], serie["B"]["f"][:, jS5]
    wB = (tB > 0.0) & (tB <= U[-1] + KC.TOL_SIATKI_S)
    mB = fB[wB]
    siatka_ok = bool(mB.size == U.size and np.max(np.abs(tB[wB] - U)) <= KC.TOL_SIATKI_S)
    # składniki referencji NUM (okno P7)
    kal = json.loads((ROOT / f"runs/{K018}/results.json").read_text(encoding="utf-8"))["kanaly"]["LI-E1-dp14-calc"]
    R = k06_9.referencja("E1-NUM", cal["krzywe"], kal, a, T1, D_S, M_WYGL, None)
    en = energia_P7(U, T1)
    po = {rel: sha256_file(ROOT / rel) for rel in przed}
    E0 = {"okno": {"T1_s": T1, "a_s": a, "K06_9_okno": ok69, "regula": "K06.9 §5: T = min(t_k,moc; t_kon,ref − a)", "U_n": int(U.size),
                   "U_ostatni_s": float(U[-1]), "delta_s": D_S, "odcinek_po_zgasnieciu": "nie przycinany; dla E1 pusty (T1 < 60 ms)"},
          "referencja": {k: cal[k] for k in ("exp_id", "rodzina", "rola", "typ", "plik", "plik_B", "sha256", "sha256_B", "rejestr",
                                             "sha256_rejestru", "reads", "dziennik")},
          "metryki_referencji": Mr, "T09": T09, "skladniki_modelu": sk, "korekty_skladnikow": korekty, "U95_modelu": Umod,
          "skladniki_referencji": {s: {q: R["skladniki"][s][q] for q in METRYKI} for s in k06_9.SKLADNIKI},
          "U95_referencji": {q: R["U95"][q] for q in METRYKI}, "nominal_referencji": R["nominal"], "energia": en,
          "seria_B_S5": {"n": int(mB.size), "siatka_U": siatka_ok, "metryki_U": metryki_modelu(U, mB)},
          "metryki_S5_K068": {b: met[b]["S5"] for b in BIEGI_K068}, "zapisano": _now()}
    (out / "etap0.json").write_text(_jdump(E0), encoding="utf-8")
    K["K1"] = {"wejscia_K068": K1a.get("status"), "sha_przed": przed, "sha_po": po, "przed_rowne_po": przed == po,
               "zgodne_ze_spec": {rel: przed[rel] == SHA_WEJSC[rel] for rel in SHA_WEJSC}, "pliki_modelu": sha_pl,
               "pliki_modelu_ocz": ocz_pl}
    return {"U": U, "T1": T1, "cal": cal, "Mr": Mr, "mB": mB, "pliki": pliki, "sha_pl": sha_pl, "sk": sk, "R": R, "en": en, "E0": E0,
            "kat": kat, "ids": ids, "k0": k0}


# ======================= atrapa: odzysk, przypadki błędne, W2 (etap 1) =======================
def _rejestr_syn(d: Path, U, mB) -> Path:
    mag = d / "magazyn"
    mag.mkdir(parents=True)
    eks = []
    for nm, kp in (("SYN-042", KP_SYN), ("SYN-G", KP_G)):
        p = mag / f"{nm}.csv"
        p.write_text(KC.NAGLOWEK_REF + "\n" + "".join(f"{float(t)!r},{float(v)!r}\n" for t, v in zip(U, (kp / KC.KP_B) * mB)),
                     encoding="utf-8", newline="\n")
        s = sha256_file(p)
        eks.append({"exp_id": nm, "rola": "CAL", "typ": "NUM", "plik_A": p.name, "sha256_A": s, "plik_B": p.name, "sha256_B": s,
                    "kp_syntetyczne": kp})
    reg = {"wersja": 1, "opis": "Rejestr syntetyczny K07.2 (atrapa): (kₚ/0,5)·m_B S5 biegu B K06.8 na U(W)",
           "rodziny": [{"family_id": "SYN-Li", "rodzic": None, "publikacje": [], "eksperymenty": eks}]}
    p = d / "rejestr_syn.json"
    p.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    return p


def _kal(d: Path, wariant: str, prot: dict, cal: dict, model, zamroz: bool = True, po_starcie=None) -> tuple[dict, KC.MenedzerCFD]:
    m = KC.MenedzerCFD(d / wariant, wariant, prot, cal, model, po_starcie=po_starcie)
    w = m.kalibruj()
    w["cal"] = {k: cal[k] for k in ("exp_id", "rodzina", "rola", "typ", "plik", "sha256", "rejestr", "sha256_rejestru", "reads", "dziennik")}
    if zamroz:
        try:
            fr = m.zamroz(w)
            w["freeze"] = {"status": "ZAPISANY", "plik": f"{wariant}/freeze.json", "hash_freeze": fr["hash_freeze"],
                           "sha256_protokolu": fr["sha256"]["protokol"]}
        except M16.KalibracjaError as e:
            w["freeze"] = {"status": "ODMOWA", "kod": e.kod, "opis": str(e)}
    return w, m


def _odmowa(fn) -> dict:
    try:
        w = fn()
        w = w if isinstance(w, dict) else {}         # brak odmowy: zapis faktycznych odczytów (dziennik bramki), nie samego statusu
        return {"status": "BRAK_ODMOWY", "kod": None, "dziennik": w.get("dziennik"), "reads": w.get("reads")}
    except M16.KalibracjaError as e:
        return {"status": "ODMOWA", "kod": e.kod, "opis": str(e), "dziennik": (e.szczegoly or {}).get("dziennik"),
                "reads": (e.szczegoly or {}).get("reads")}


def atrapa(d: Path, U, mB, pliki: dict, wejscia_sha: dict) -> dict:
    """Etap 1 (spec. §10 K7, K9, K10; §11): atrapa Li przez tę samą bramkę i ten sam menedżer co seria CFD."""
    d.mkdir(parents=True)
    rs = _rejestr_syn(d, U, mB)
    mag = d / "magazyn"
    prot = KC.protokol_P7(pliki["karta_0D"], BUDZET_D04, wejscia_sha, exp_id="SYN-042")
    prot["model"] = "atrapa"
    cal42 = KC.wczytaj_ref(rs, mag, "SYN-042", "NUM", U)
    out = {}
    # K7: odzysk znanego kₚ (próba kontrolna)
    w7, m7 = _kal(d, "K7", prot, cal42, KC.ModelAtrapa(U, mB, pliki))
    try:
        m7.zamroz(w7)
        x9 = {"status": "ZAPISANY_DRUGI_RAZ"}
    except M16.KalibracjaError as e:
        x9 = {"status": "ODMOWA", "kod": e.kod}
    w7["sprawdz_freeze"] = M16.sprawdz_freeze(d / "K7" / "freeze.json") if (d / "K7" / "freeze.json").exists() else None
    out["K7"] = w7
    # X1–X3: bramka P7 (odmowy przed odczytem)
    rej, runs = ROOT / REJ_P7_REL, ROOT / "runs"
    out["X1"] = _odmowa(lambda: KC.wczytaj_ref(rej, runs, "E2-EXP", "NUM", U))
    out["X2"] = _odmowa(lambda: KC.wczytaj_ref(rej, runs, "E1-EXP", "NUM", U))
    out["X3"] = {e: _odmowa(lambda e=e: KC.wczytaj_ref(rej, runs, e, "NUM", U)) for e in ("E3", "HOLD")}
    # X4: budżet 3
    p4 = json.loads(json.dumps(prot))
    p4["budzet_biegow"] = 3
    w4, _ = _kal(d, "X4", p4, cal42, KC.ModelAtrapa(U, mB, pliki))
    out["X4"] = w4
    # X5: kₚ 1,2 (bieg ręczny) i X6: karta CFD z jednym zmienionym bajtem
    m5 = KC.MenedzerCFD(d / "X5", "X5", prot, cal42, KC.ModelAtrapa(U, mB, pliki))
    out["X5"] = {**_odmowa(lambda: m5._bieg({"kp": 1.2}, "C")), "licznik": m5.licznik,
                 "katalogi": sum(1 for p in m5.mgr.root.iterdir() if p.is_dir())}
    zm = d / "X6_wejscia"
    zm.mkdir()
    for k, p in pliki.items():
        shutil.copyfile(p, zm / p.name)
    b = (zm / "case_CFD.json").read_bytes()
    i = b.index(b'"case_id"')
    (zm / "case_CFD.json").write_bytes(b[:i + 1] + (b"C" if b[i + 1:i + 2] != b"C" else b"D") + b[i + 2:])
    m6 = KC.MenedzerCFD(d / "X6", "X6", prot, cal42, KC.ModelAtrapa(U, mB, {k: zm / p.name for k, p in pliki.items()}))
    out["X6"] = {**_odmowa(lambda: m6._bieg({"kp": 0.5}, "C")), "licznik": m6.licznik,
                 "katalogi": sum(1 for p in m6.mgr.root.iterdir() if p.is_dir()), "sha256_karty": sha256_file(zm / "case_CFD.json")}
    # X7: kandydat najbliższy optimum z K4 FAIL (oraz X7b: K5 FAIL)
    for nm, wada in (("X7", "K4"), ("X7b", "K5")):
        w, _ = _kal(d, nm, prot, cal42, KC.ModelAtrapa(U, mB, pliki, wada=lambda th, wada=wada: wada if abs(th["kp"] - KP_SYN) <= W3_OKNO
                                                       else None), zamroz=False)
        out[nm] = w
    # X8: optimum za granicą
    calG = KC.wczytaj_ref(rs, mag, "SYN-G", "NUM", U)
    pG = json.loads(json.dumps(prot))
    pG["exp_id"] = "SYN-G"
    out["X8"], _ = _kal(d, "X8", pG, calG, KC.ModelAtrapa(U, mB, pliki))
    out["X9"] = x9
    # X10: seria z przesuniętą chwilą (C001)
    out["X10"], _ = _kal(d, "X10", prot, cal42, KC.ModelAtrapa(U, mB, pliki, wada=lambda th: "SIATKA" if th["kp"] == KC.KP_B else None),
                         zamroz=False)
    # W2: kₚ + f_P (współliniowe) na atrapie
    p2 = json.loads(json.dumps(prot))
    p2["parametry"] = [{"nazwa": "kp", "start": prot["parametry"][0]["start"], "granice": [0.0, 1.0]},
                       {"nazwa": "f_P", "start": 1.0, "granice": [0.5, 2.0]}]
    p2["zamrozone"] = {}
    out["W2"], _ = _kal(d, "W2", p2, cal42, KC.ModelAtrapa(U, mB, pliki), zamroz=False)
    return out


def struktura_zrodla(kat: Path, k0: dict) -> dict:
    """K9a: źródło CFD (rozdziel + normalizuj) dla (kₚ, f_P) = (0,5; 1,06) i (0,53; 1) — iloczyn f_P·kₚ·P wchodzi jednakowo."""
    rm = k0["source"]["rekord_M07"]
    m07 = luk.replay(kat / "P_LI-E1.csv", rm["port"], (float(rm["okno_s"][0]), float(rm["okno_s"][1])))
    r68 = json.loads((ROOT / f"runs/{K068}/results.json").read_text(encoding="utf-8"))
    st = r68["siatki"]["B"]["strefa"]
    m07b = {**m07, "P_W": (1.06 * np.asarray(m07["P_W"], float)).tolist()}
    qa = energia.normalizuj(energia.rozdziel(m07b, 0.5, st["nazwa"], "K07.2 K9a"), st)["q_v"]
    qb = energia.normalizuj(energia.rozdziel(m07, 0.53, st["nazwa"], "K07.2 K9a"), st)["q_v"]
    e = float(np.max(np.abs(qa - qb)) / np.max(np.abs(qb)))
    return {"punkt_a": {"kp": 0.5, "f_P": 1.06}, "punkt_b": {"kp": 0.53, "f_P": 1.0}, "max_roznica_wzgl": e, "strefa": st,
            "status": _status(e <= 1e-15)}


# ======================= seria CAL (etap 2) =======================
def biegi_cfd_wczesniej(runs: Path, ten: Path) -> list[str]:
    """START kandydatów CFD Li E1 w poprzednich przebiegach K07.2 (protokół z model = CFD) — n_rob do budżetu D04."""
    out = []
    for d in sorted(Path(runs).glob("K07.2-*")):
        if d.resolve() == Path(ten).resolve():
            continue
        p, idx = d / "cal" / "protokol.json", d / "cal" / "kandydaci" / "index.jsonl"
        if p.exists() and json.loads(p.read_text(encoding="utf-8")).get("model") == "CFD" and idx.exists():
            out += [f"{d.name}/{json.loads(l)['run_id']}" for l in idx.read_text(encoding="utf-8").splitlines()
                    if l.strip() and json.loads(l)["status"] == "START"]
    return out


def stan_wsl() -> dict:
    try:
        r = subprocess.run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-c",
                            "ls -A ~/arcflash_cfd 2>/dev/null | wc -l; pgrep -c rhoPimpleFoam || true"],
                           capture_output=True, text=True, timeout=120)
        a = r.stdout.split()
        return {"wpisy_arcflash_cfd": int(a[0]), "procesy_rhoPimpleFoam": int(a[1]), "kod": r.returncode}
    except Exception as e:  # zapis zamiast wywrócenia; K14 FAIL
        return {"blad": repr(e)}


# ======================= ocena z plików (etap 3) =======================
def ocena_serii(out: Path, w: dict, s0: dict) -> dict:
    U, f, Mr = s0["U"], s0["cal"]["p_abs_Pa"], s0["Mr"]
    root = out / "cal" / "kandydaci"
    kand = []
    for h in w["historia"]:
        r = {k: h.get(k) for k in ("n", "kandydat_id", "run_id", "theta", "status", "kod", "J_Pa2")}
        if h["status"] == "DOPUSZCZONY":
            t, m = KC.czytaj_serie(root / h["run_id"] / KC.SERIA)
            J2 = float(np.mean((m - f) ** 2))
            M = metryki_modelu(t, m)
            r.update(J_plik_Pa2=J2, e_J_wzgl=abs(J2 - h["J_Pa2"]) / max(abs(h["J_Pa2"]), 1e-300), NRMSE=float(np.sqrt(J2) / Mr["zakres_Pa"]),
                     e_pik=abs(M["pik_Pa"] - Mr["pik_Pa"]) / Mr["pik_Pa"], e_imp=abs(M["impuls_Pa_s"] - Mr["impuls_Pa_s"]) / Mr["impuls_Pa_s"],
                     metryki=M)
            an = json.loads((root / h["run_id"] / KC.ANALIZA).read_text(encoding="utf-8"))
            r["czas_solvera_s"] = (an.get("solver") or {}).get("czas_s")
        kand.append(r)
    return {"kandydaci": kand}


def u95_porownania(s0: dict, Mm: dict, Mr: dict) -> dict:
    sk, R, xe = s0["sk"], s0["R"], s0["en"]["X_E_NUM"]
    out = {}
    for q in METRYKI:
        skala = Mm["zakres_Pa"] / Mr["zakres_Pa"] if q == "krzywa" else Mm[q] / Mr[q]
        c_mod = [sk[q][s] * skala for s in k06_8.SKLADNIKI]
        c_ref = [R["skladniki"][s][q] for s in k06_9.SKLADNIKI]
        c = c_mod + c_ref + [xe[q]]
        u = k06_8.u95_mc(c, MC_POR["N"], MC_POR["ziarno"], MC_POR["kwantyl"])
        out[q] = {"skala_modelu": skala, "c_model": dict(zip(k06_8.SKLADNIKI, c_mod)), "c_ref": dict(zip(k06_9.SKLADNIKI, c_ref)),
                  "c_X_E": xe[q], "kolejnosc": list(k06_8.SKLADNIKI) + list(k06_9.SKLADNIKI) + ["X_E"], **u}
    return out


def zapisz_zamrozenie(out: Path, res: dict, s0: dict, kp: float, fr: dict) -> dict:
    body = {"schemat": "zamrozenie-P7-v1", "tryb": res["tryb"], "run_id": res["run_id"], "kp_CAL": kp, "exp_id": "E1-NUM",
            "freeze": {"plik": "cal/freeze.json", "hash_freeze": fr["hash_freeze"]}, "code_sha256": code_hash(),
            "okno": {k: s0["E0"]["okno"][k] for k in ("T1_s", "regula", "U_n", "delta_s", "odcinek_po_zgasnieciu")},
            "definicje": "spec. §4: m = próbki S5 (p − p₀) na U(W); f = Krzywa calc A (konwencja E1); J = średnia (m − f)²; "
                         "pik/impuls modelu z próbek, referencji wg K06.9 §5; NRMSE = RMS/zakres_ref",
            "U95_por": {q: res["wynik"]["U95_por"][q]["U95"] for q in METRYKI}, "skladniki_U95_por": res["wynik"]["U95_por"],
            "spec": res["spec"], "rejestr_P7": {"plik": REJ_P7_REL, "sha256": sha256_file(ROOT / REJ_P7_REL)},
            "wejscia_sha256": SHA_WEJSC, "pliki_modelu_sha256": s0["sha_pl"]}
    body["hash"] = M16.sha256_obj(body)
    with open(out / "zamrozenie_P7.json", "x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(body, indent=2, ensure_ascii=False, default=KC._json) + "\n")
    return body


def _przebieg(out: Path, res: dict, tryb: str, budzet_arg: int | None) -> None:
    K = res["kontrole"]
    s0 = etap0(out, res)
    U, cal, Mr, mB, pliki = s0["U"], s0["cal"], s0["Mr"], s0["mB"], s0["pliki"]
    res["etap0"] = {"plik": "etap0.json", "zapisano": s0["E0"]["zapisano"]}
    # etap 1: atrapa
    at = atrapa(out / "atrapa", U, mB, pliki, s0["sha_pl"])
    res["atrapa"] = at
    K9a = struktura_zrodla(s0["kat"], s0["k0"])
    # etap 2: seria CAL
    n_rob = biegi_cfd_wczesniej(Path(res["runs"]), out) if tryb == "cfd" else []
    budzet = BUDZET_D04 - len(n_rob) if tryb == "cfd" else BUDZET_D04
    if budzet_arg is not None:
        budzet = min(budzet, int(budzet_arg))
    prot = KC.protokol_P7(pliki["karta_0D"], budzet, s0["sha_pl"])
    prot["model"] = "CFD" if tryb == "cfd" else "atrapa"
    prot["n_rob"] = n_rob
    if tryb == "cfd":
        model = KC.ModelCFD(s0["kat"], out / "siatki", U, pliki)
        case_B = ROOT / CASE_B_REL

        def po_starcie(r0, d):
            c = d / "cfd" / "bieg" / "case"
            return k06_8.tozsamosc(c, case_B, 41) if c.exists() else {"ok": False, "brak": "case C001"}
    else:
        model, po_starcie = KC.ModelAtrapa(U, mB, pliki), None
    n_solv0 = len(cfd.WYWOLANIA_SOLVERA)
    t_s = _now()
    w, m = _kal(out, "cal", prot, cal, model, po_starcie=po_starcie)
    res["seria"] = {"start": t_s, "koniec": _now(), "budzet": budzet, "n_rob": n_rob, "wywolania_solvera": len(cfd.WYWOLANIA_SOLVERA) - n_solv0,
                    "wynik": {k: v for k, v in w.items() if k != "historia"}}
    res["stan_wsl"] = stan_wsl() if tryb == "cfd" else None
    # etap 3: ocena z plików
    oc = ocena_serii(out, w, s0)
    res["ocena"] = oc
    wyb = w.get("wybrany")
    hist = w["historia"]
    dop = [h for h in hist if h["status"] == "DOPUSZCZONY"]
    c001 = next((h for h in hist if h["kandydat_id"] == "C001"), None)
    kp_lin = None
    if c001 is not None and c001["status"] == "DOPUSZCZONY":
        _, m1 = KC.czytaj_serie(out / "cal" / "kandydaci" / c001["run_id"] / KC.SERIA)
        kp_lin = float(c001["theta"]["kp"] * np.sum(m1 * cal["p_abs_Pa"]) / np.sum(m1 * m1))
    wynik = {"tryb": tryb, "kp_lin": kp_lin, "etykieta": ETYKIETA}
    if wyb is not None:
        t, mw = KC.czytaj_serie(out / "cal" / "kandydaci" / wyb["run_id"] / KC.SERIA)
        Mm = metryki_modelu(t, mw)
        e = {"pik_Pa": abs(Mm["pik_Pa"] - Mr["pik_Pa"]) / Mr["pik_Pa"], "impuls_Pa_s": abs(Mm["impuls_Pa_s"] - Mr["impuls_Pa_s"]) / Mr["impuls_Pa_s"],
             "krzywa": float(np.sqrt(np.mean((mw - cal["p_abs_Pa"]) ** 2)) / Mr["zakres_Pa"])}
        Up = u95_porownania(s0, Mm, Mr)
        dec = {}
        for q in METRYKI:
            lo, hi = ocena.przedzial(e[q] * 100, Up[q]["U95"] * 100)
            st, pow_ = ocena.decyzja(lo, hi, LIMIT_NUM * 100)
            dec[q] = {"e": e[q], "U95_por": Up[q]["U95"], "e_lo_pp": lo, "e_hi_pp": hi, "werdykt_zapis": st, "powod": pow_,
                      "limit": LIMIT_NUM, "etykieta": ETYKIETA}
        kp = float(wyb["theta"]["kp"])
        wynik.update(kp_CAL=kp, kandydat=wyb["kandydat_id"], run_id_kandydata=wyb["run_id"], J_Pa2=wyb["J_Pa2"], metryki_modelu=Mm,
                     metryki_referencji=Mr, e=e, U95_por=Up, werdykt_T25_podobny=dec,
                     tabela_energii={"Q_CAL_J": kp * s0["en"]["E_dol_J"], "Q_aut_J": s0["en"]["Q_aut_J"],
                                     "kp_rownowazne": s0["en"]["kp_rownowazne"],
                                     "roznica_kp_CAL": {k: kp - v for k, v in s0["en"]["kp_rownowazne"].items()}})
        # O1 liniowość, O3 M18, O2 położenie (CFD)
        _, m0 = KC.czytaj_serie(out / "cal" / "kandydaci" / c001["run_id"] / KC.SERIA) if c001 and c001["status"] == "DOPUSZCZONY" else (None, None)
        O1 = {}
        if m0 is not None:
            n0 = m0 / c001["theta"]["kp"]
            for h in dop:
                _, mk = KC.czytaj_serie(out / "cal" / "kandydaci" / h["run_id"] / KC.SERIA)
                O1[h["kandydat_id"]] = {"kp": h["theta"]["kp"], "max_wzgl": float(np.max(np.abs(mk / h["theta"]["kp"] - n0)) / np.max(np.abs(n0))),
                                         "pik_na_kp": float(mk.max() / h["theta"]["kp"])}
        G = k06_9.zbior_oceny(cal["krzywe"]["A"], s0["T1"], D_S)
        Gw = G[G <= U[-1] + 1e-12]
        tp_, pp_ = [0.0] + list(map(float, t)), [0.0] + list(map(float, mw))
        tr_, pr_ = [0.0] + list(map(float, Gw)), [0.0] + list(map(float, cal["krzywe"]["A"].f(Gw)))
        O3 = {}
        for mt in ("pik_dp", "impuls_dp", "nrmse"):
            try:
                v = ocena.wartosci(mt, tp_, pp_, tr_, pr_, 0.0, [0.0, float(U[-1])], 0.0)
                O3[mt] = {"model": v[0], "referencja": v[1], "mianownik": v[2], "blad_bezwzgl": v[3],
                          "wzgl": abs(v[3]) / v[2] if v[2] else None}
            except Exception as ex:  # obserwacja: zapis zamiast wywrócenia
                O3[mt] = {"blad": repr(ex)}
        O3["uwaga"] = "M18 na (0; U_ostatni], model z (0, 0), referencja K06.9 na G(W); porównanie z §4"
        O2 = None
        if tryb == "cfd":
            c = out / "cal" / "kandydaci" / wyb["run_id"] / "cfd" / "bieg" / "case"
            ms = k06_8.metryki_sond(c, s0["ids"], (0.0, s0["T1"]))["metryki"]
            O2 = {}
            for mk_ in ("pik_Pa", "impuls_Pa_s"):
                b0 = ms["S5"][mk_]
                poz = {p: abs(ms[p][mk_] - b0) / b0 for p in s0["ids"] if p.startswith("R")}
                pm = max(poz, key=poz.get)
                O2[mk_] = {"wartosc": poz[pm], "punkt": pm, "K068_okno_P7": s0["sk"][mk_]["polozenie"]}
        wynik["obserwacje"] = {"O1_liniowosc": O1, "O2_polozenie_kpCAL": O2, "O3_M18": O3, "O4_energia": "tabela_energii",
                               "O5_kandydaci": "ocena.kandydaci", "O6_werdykt_T25_podobny": "werdykt_T25_podobny",
                               "O7_X_E_EXP": s0["en"]["X_E_EXP"],
                               "O8_czas_solvera_s": [k.get("czas_solvera_s") for k in oc["kandydaci"]]}
        if (w.get("freeze") or {}).get("status") == "ZAPISANY":
            fr = json.loads((out / "cal" / "freeze.json").read_text(encoding="utf-8"))
            res["wynik"] = wynik
            zz = zapisz_zamrozenie(out, res, s0, kp, fr)
            wynik["zamrozenie"] = {"plik": "zamrozenie_P7.json", "hash": zz["hash"], "sprawdz_freeze": M16.sprawdz_freeze(out / "cal" / "freeze.json")}
    res["wynik"] = wynik
    res["_wykres"] = {"s0": s0, "w": w, "oc": oc}

    # ---------- kryteria ----------
    K1 = K["K1"]
    praca = [json.loads(l) for l in (ROOT / "rejestr/praca_ai.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    spec_sha = res["spec"]["sha256"]
    rej = [r for r in praca if r.get("zadanie") == "K07.2" and r.get("rodzaj") == "zamrozenie_przed_odczytem"
           and (r.get("sha256") or {}).get(SPEC_REL) == spec_sha]
    idx = m.mgr.history()
    t_first = min((r["czas"] for r in idx if r["status"] == "START"), default=None)
    spec_przed = bool(rej) and t_first is not None and dt.datetime.fromisoformat(rej[0]["czas"]) < dt.datetime.fromisoformat(t_first)
    rej_sha_ok = bool(rej) and (rej[0].get("sha256") or {}).get(REJ_P7_REL) == sha256_file(ROOT / REJ_P7_REL)
    K1.update(spec_zarejestrowana_przed_seria=spec_przed, wpis_praca=rej[0] if rej else None, pierwszy_START=t_first,
              karta_rejestru_zgodna=rej_sha_ok,
              etap0_przed_seria=t_first is not None and dt.datetime.fromisoformat(s0["E0"]["zapisano"]) < dt.datetime.fromisoformat(t_first))
    K1["status"] = _status(K1["wejscia_K068"] == "PASS" and K1["przed_rowne_po"] and all(K1["zgodne_ze_spec"].values())
                           and K1["pliki_modelu"] == K1["pliki_modelu_ocz"] and spec_przed and rej_sha_ok and K1["etap0_przed_seria"])
    part = partition.check_partition(partition.load_registry(ROOT / REJ_P7_REL))
    dz = list(cal["dziennik"]) + [x for k in ("X1", "X2") for x in (at[k].get("dziennik") or [])] + \
        [x for e in ("E3", "HOLD") for x in (at["X3"][e].get("dziennik") or [])]
    odczyty = [x for x in dz if x.get("decyzja") == "ODCZYT"]
    K["K2"] = {"kolizje": part["kolizje"], "ostrzezenia_CAL_DEV": part["wspolna_rodzina_CAL_DEV"], "odczyty": odczyty,
               "odmowy": {"X1": at["X1"].get("kod"), "X2": at["X2"].get("kod"), "X3": {e: at["X3"][e].get("kod") for e in ("E3", "HOLD")}},
               "status": _status(not part["kolizje"] and len(odczyty) == 2 and all(x["exp_id"] == "E1-NUM" for x in odczyty)
                                 and at["X1"].get("kod") == "E_DOSTEP_ROLA" and at["X2"].get("kod") == "E_TYP_REFERENCJI"
                                 and all(at["X3"][e].get("kod") == "E_DOSTEP" for e in ("E3", "HOLD")))}
    st0 = (w.get("start") or {}).get("kontrola")
    K["K3"] = {"status": "NIE_DOTYCZY", "uwaga": "tryb atrapa (przebieg roboczy bez CFD)"} if tryb != "cfd" else \
        {"tozsamosc": st0, "referencja": CASE_B_REL, "status": _status(bool(st0 and st0.get("ok") and st0.get("wiersze_sond", 0) > 0))}
    kk = oc["kandydaci"]
    K["K4"] = {"n": len(kk), "dopuszczone": len(dop), "fail": [k for k in kk if k["status"] != "DOPUSZCZONY"],
               "max_e_J_wzgl": max((k["e_J_wzgl"] for k in kk if "e_J_wzgl" in k), default=None),
               "status": _status(len(kk) > 0 and all(k["status"] in ("DOPUSZCZONY", "FAIL") for k in kk)
                                 and all(k.get("kod") for k in kk if k["status"] == "FAIL")
                                 and all(k["e_J_wzgl"] <= 1e-12 for k in kk if "e_J_wzgl" in k) and len(dop) > 0)}
    L = w["liczniki"]
    opt = w.get("optymalizator") or {}
    zgodne = L["menedzer"] == L["index_START"] == L["katalogi"] == len(hist)
    if opt.get("nfev") is not None:
        zgodne = zgodne and L["menedzer"] == opt["nfev"] + 1
    if tryb == "cfd":
        zgodne = zgodne and res["seria"]["wywolania_solvera"] == L["menedzer"]
    K["K5"] = {"liczniki": L, "nfev": opt.get("nfev"), "wywolania_solvera": res["seria"]["wywolania_solvera"], "n_rob": len(n_rob),
               "budzet_serii": budzet, "status": _status(zgodne and L["menedzer"] <= budzet and budzet + len(n_rob) <= BUDZET_D04)}
    jmin = min(dop, key=lambda h: (h["J_Pa2"], h["n"])) if dop else None
    kp = wynik.get("kp_CAL")
    K["K6"] = {"kp_CAL": kp, "argmin_historii": jmin["kandydat_id"] if jmin else None, "success": opt.get("success"),
               "odleglosc_od_granicy": min(kp, 1.0 - kp) if kp is not None else None, "tol": TOL_GRANICA, "freeze": w.get("freeze"),
               "status": _status(bool(wyb and jmin and wyb["kandydat_id"] == jmin["kandydat_id"] and opt.get("success")
                                      and min(kp, 1.0 - kp) > TOL_GRANICA and (w.get("freeze") or {}).get("status") == "ZAPISANY"))}
    k7 = at["K7"]
    kp7 = (k7.get("wybrany") or {}).get("theta", {}).get("kp")
    K["K7"] = {"kp_syntetyczne": KP_SYN, "kp_odzyskane": kp7, "blad": abs(kp7 - KP_SYN) if kp7 is not None else None,
               "biegi": k7["liczniki"]["menedzer"], "freeze": k7.get("freeze"), "limit": LIMIT_KP,
               "status": _status(kp7 is not None and abs(kp7 - KP_SYN) <= LIMIT_KP and k7["liczniki"]["menedzer"] <= BUDZET_D04
                                 and (k7.get("freeze") or {}).get("status") == "ZAPISANY")}
    K["K8"] = {"kp_CAL": kp, "kp_lin": kp_lin, "roznica": abs(kp - kp_lin) if kp is not None and kp_lin is not None else None,
               "limit": LIMIT_KP, "status": _status(kp is not None and kp_lin is not None and abs(kp - kp_lin) <= LIMIT_KP)}
    w2 = at["W2"]
    cz = w2.get("czulosc") or {}
    K["K9"] = {"a_zrodlo": K9a, "b_W2": {"blad": w2.get("blad"), "rzad": cz.get("rzad"), "sigma_wzgl": cz.get("sigma_wzgl"),
                                         "biegi_S": sum(h["kandydat_id"].startswith("S") for h in w2["historia"]),
                                         "biegi_C": sum(h["kandydat_id"].startswith("C") for h in w2["historia"])}}
    K["K9"]["status"] = _status(K9a["status"] == "PASS" and (w2.get("blad") or {}).get("kod") == "E_NIEIDENTYFIKOWALNE" and cz.get("rzad") == 1
                                and K["K9"]["b_W2"]["biegi_C"] == 0)
    X = {"X1": at["X1"].get("kod") == "E_DOSTEP_ROLA", "X2": at["X2"].get("kod") == "E_TYP_REFERENCJI",
         "X3": all(at["X3"][e].get("kod") == "E_DOSTEP" and not any(x.get("decyzja") == "ODCZYT" for x in at["X3"][e].get("dziennik") or [])
                   for e in ("E3", "HOLD")),
         "X4": at["X4"]["liczniki"]["menedzer"] == 3 and at["X4"]["liczniki"]["katalogi"] == 3
         and (at["X4"].get("optymalizator") or {}).get("przerwane") == "E_BUDZET" and (at["X4"].get("freeze") or {}).get("kod") == "E_BUDZET",
         "X5": at["X5"].get("kod") == "E_PARAMETR" and at["X5"]["licznik"] == 0 and at["X5"]["katalogi"] == 0,
         "X6": at["X6"].get("kod") == "E_WEJSCIE" and at["X6"]["licznik"] == 0 and at["X6"]["katalogi"] == 0,
         "X7": all(at[n].get("wybrany") is not None and abs(at[n]["wybrany"]["theta"]["kp"] - KP_SYN) > W3_OKNO
                   and at[n]["wybrany"]["J_Pa2"] > 0 and any(h["kod"] == "E_ANALIZA" for h in at[n]["historia"]) for n in ("X7", "X7b")),
         "X8": (at["X8"].get("freeze") or {}).get("kod") == "E_NA_GRANICY",
         "X9": at["X9"].get("kod") == "E_ZAMROZONY",
         "X10": any(h["kandydat_id"] == "C001" and h["kod"] == "E_SIATKA" for h in at["X10"]["historia"])}
    K["K10"] = {"przypadki": X, "status": _status(all(X.values()))}
    zf = (wynik.get("zamrozenie") or {})
    K["K11"] = {"sprawdz_freeze": zf.get("sprawdz_freeze"), "hash_zamrozenia": zf.get("hash"), "X9": at["X9"],
                "status": _status(bool(zf.get("sprawdz_freeze") and zf["sprawdz_freeze"]["ok"] and zf.get("hash")) and X["X9"])}
    Up = wynik.get("U95_por") or {}
    okc = bool(Up) and all(len(Up[q]["kolejnosc"]) == 9 and all(np.isfinite(Up[q]["skladniki"])) and min(Up[q]["skladniki"]) >= 0
                           and np.isfinite(Up[q]["U95"]) for q in METRYKI)
    K["K12"] = {"U95_por": {q: Up[q]["U95"] for q in Up}, "ziarno": MC_POR["ziarno"], "status": _status(okc)}
    T09 = s0["E0"]["T09"]
    K["K13"] = {"T09_okno_P7": T09["werdykt"], "zablokowane": T09["zapis"]["zablokowane"], "korekty": s0["E0"]["korekty_skladnikow"],
                "status": _status(all(np.isfinite(v) for os_ in OSIE for q in ("pik_Pa", "impuls_Pa_s") for v in T09[os_]["wartosci"][q])
                                  and bool(T09["zapis"]["przyczyna"]) and bool(T09["zapis"]["warunek_odblokowania"]))}


def run(runs: Path, tryb: str, budzet: int | None = None, run_id: str | None = None) -> Path:
    import matplotlib
    import scipy
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K07.2-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    env = env_versions() | {"matplotlib": matplotlib.__version__, "scipy": scipy.__version__}
    res = {"run_id": run_id, "stage": "K07", "increment": "K07.2 kalibracja kₚ na Li E1 (CAL, NUM) w CFD, sonda S5 (P7)", "tryb": tryb,
           "rodzaj": f"CAL (strojenie kₚ) na krzywej autorów — {ETYKIETA}; jawne, bez powiernika (D03 v4)", "runs": str(Path(runs)),
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env,
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k07_2"] + sys.argv[1:]),
           "parametry": {"D_S": D_S, "MC_POR": MC_POR, "MC_MOD": MC_MOD, "limit_NUM": LIMIT_NUM, "kp_aut": KP_AUT, "E_pub_J": E_PUB_J,
                         "kp_syn": KP_SYN, "kp_G": KP_G, "W3_okno": W3_OKNO, "budzet_D04": BUDZET_D04, "tol_granica": TOL_GRANICA,
                         "limit_kp": LIMIT_KP}, "kontrole": {}, "blad": None}
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res, tryb, budzet)
        except Exception as e:  # błąd łańcucha: zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_slad"] = traceback.format_exc()[-3000:]
    wyk = res.pop("_wykres", None)
    pl = list(audyt)
    res["audyt_otwarc"] = {"n": len(pl), "pod_tests": [p for p in pl if p.startswith("tests/")],
                           "oracle": [p for p in pl if "technical-oracles" in p], "pliki_EXP": [p for p in pl if any(x in p for x in PLIKI_EXP)],
                           "pliki": pl}
    if wyk is not None:
        try:
            _plot(out, res, wyk)
        except Exception as e:  # brak obrazu wykrywa K14 i test
            (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    K = res["kontrole"]
    if tryb == "cfd":
        logi = sorted((out / "cal" / "kandydaci").glob("*/cfd/bieg/case/log.rhoPimpleFoam"))
        import re
        mo = re.search(r"OPENFOAM=(\d+)", logi[0].read_text(encoding="utf-8", errors="replace")) if logi else None
        env["openfoam"] = mo.group(1) if mo else None
    wer = ("python", "numpy", "scipy", "gmsh", "matplotlib") + (("openfoam",) if tryb == "cfd" else ())
    sw = res.get("stan_wsl") or {}
    K["K14"] = {"audyt": {k: res["audyt_otwarc"][k] for k in ("pod_tests", "oracle", "pliki_EXP")}, "wersje": {k: env.get(k) for k in wer},
                "obraz": (out / "K07_2.png").exists(), "stan_wsl": sw if tryb == "cfd" else "NIE_DOTYCZY (atrapa)",
                "status": _status(not res["audyt_otwarc"]["pod_tests"] and not res["audyt_otwarc"]["oracle"] and not res["audyt_otwarc"]["pliki_EXP"]
                                  and all(env.get(k) for k in wer) and (out / "K07_2.png").exists()
                                  and (tryb != "cfd" or (sw.get("wpisy_arcflash_cfd") == 0 and sw.get("procesy_rhoPimpleFoam") == 0)))}
    ok = lambda k: (K.get(k) or {}).get("status") in ("PASS", "NIE_DOTYCZY")
    T49 = _status(res["blad"] is None and all(ok(k) for k in ("K1", "K2", "K4", "K5", "K7", "K10", "K11", "K14")))
    opt = (((res.get("seria") or {}).get("wynik") or {}).get("optymalizator") or {})
    if res["blad"] is not None:
        T21 = "FAIL"
    elif opt.get("przerwane") == "E_BUDZET":
        T21 = "BLOCKED"
    else:
        T21 = _status(T49 == "PASS" and all(ok(k) for k in ("K3", "K6", "K8", "K9", "K12", "K13")))
    res["odbior"] = {"T49": T49, "T21": T21, "wariant": "Li E1 CAL NUM (K07.2)",
                     "uwaga": "tryb atrapa = przebieg roboczy (bez CFD), nie do odbioru" if tryb != "cfd" else None}
    res["status"] = T21
    res["finished"] = _now()
    res["czas_przebiegu_s"] = (dt.datetime.fromisoformat(res["finished"]) - t0).total_seconds()
    (out / "results.json").write_text(_jdump(res), encoding="utf-8")
    return out


def _plot(out: Path, res: dict, d: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s0, oc = d["s0"], d["oc"]
    U, f = s0["U"], s0["cal"]["p_abs_Pa"]
    wy = res.get("wynik") or {}
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    kk = [k for k in oc["kandydaci"] if k["status"] == "DOPUSZCZONY"]
    a = ax[0]
    a.plot([k["theta"]["kp"] for k in kk], [k["NRMSE"] * 100 for k in kk], "o", color="#1f77b4", label="kandydaci dopuszczeni")
    for k in kk:
        a.annotate(k["kandydat_id"], (k["theta"]["kp"], k["NRMSE"] * 100), fontsize=7, xytext=(3, 3), textcoords="offset points")
    if wy.get("kp_CAL") is not None:
        a.axvline(wy["kp_CAL"], color="#d62728", lw=1, label=f"kₚ_CAL = {wy['kp_CAL']:.4f}")
    if wy.get("kp_lin") is not None:
        a.axvline(wy["kp_lin"], color="#2ca02c", lw=1, ls="--", label=f"kₚ_lin (C001) = {wy['kp_lin']:.4f}")
    a.set_xlabel("kₚ [-]")
    a.set_ylabel("NRMSE wobec krzywej autorów [%]")
    a.set_title(f"Funkcja celu CAL ({res['tryb']}), okno (0; {s0['T1'] * 1e3:.3f}] ms")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    a = ax[1]
    a.plot(U * 1e3, f / 1e3, color="k", lw=1.2, label="referencja NUM: LI-E1-dp14-calc (A)")
    root = Path(res["runs"]) / res["run_id"] / "cal" / "kandydaci"
    c1 = next((k for k in oc["kandydaci"] if k["kandydat_id"] == "C001" and k["status"] == "DOPUSZCZONY"), None)
    if c1:
        t, m = KC.czytaj_serie(root / c1["run_id"] / KC.SERIA)
        a.plot(t * 1e3, m / 1e3, color="#7f7f7f", lw=0.8, ls="--", label=f"model S5, kₚ = {c1['theta']['kp']}")
    if wy.get("run_id_kandydata"):
        t, m = KC.czytaj_serie(root / wy["run_id_kandydata"] / KC.SERIA)
        a.plot(t * 1e3, m / 1e3, color="#d62728", lw=1.0, label=f"model S5, kₚ_CAL = {wy['kp_CAL']:.4f}")
    a.set_xlabel("t [ms]")
    a.set_ylabel("Δp [kPa]")
    a.set_title("Sonda S5 a krzywa autorów (Li E1)")
    a.legend(fontsize=8, loc="upper left")
    a.grid(alpha=0.3)
    a = ax[2]
    dec = wy.get("werdykt_T25_podobny") or {}
    nm = {"pik_Pa": "pik", "impuls_Pa_s": "impuls", "krzywa": "NRMSE"}
    for i, q in enumerate(METRYKI):
        if q in dec:
            a.errorbar([i], [dec[q]["e"] * 100], yerr=[[dec[q]["U95_por"] * 100], [dec[q]["U95_por"] * 100]], fmt="o", color="#1f77b4", capsize=5)
            a.annotate(dec[q]["werdykt_zapis"], (i, dec[q]["e"] * 100 + dec[q]["U95_por"] * 100), fontsize=8, xytext=(6, 2),
                       textcoords="offset points")
    a.axhline(LIMIT_NUM * 100, color="#d62728", ls="--", lw=1, label="limit D02: 15%")
    a.set_xticks(range(3))
    a.set_xticklabels([nm[q] for q in METRYKI])
    a.set_ylabel("błąd e ± U95 porównania [%]")
    a.set_title(f"NUM po kalibracji — {ETYKIETA}")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    fig.suptitle(f"{res['run_id']} (tryb {res['tryb']}) — CAL kₚ na krzywej autorów Li E1, sonda S5", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "K07_2.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--tryb", choices=("atrapa", "cfd"), required=True)
    ap.add_argument("--budzet-serii", type=int, default=None)
    a = ap.parse_args(argv)
    out = run(Path(a.runs), a.tryb, a.budzet_serii)
    r = json.loads((out / "results.json").read_text(encoding="utf-8"))
    print(out, r["status"], r.get("odbior"), r.get("blad"))
    return 0 if r.get("blad") is None else 1


if __name__ == "__main__":
    sys.exit(main())
