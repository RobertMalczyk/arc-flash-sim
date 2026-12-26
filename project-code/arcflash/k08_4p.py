"""K08.4 etap P (krok P11 planu v18): predykcja Δp czujnika Tanaki E3 zamrożonym modelem — CFD konfiguracji B′ (B K06.8: h 0,040 m,
Δt 10 µs, schematy C005; zmiana K08.4a: div(phi,e) Gauss upwind, interpolate(rho) upwind phi — zamrożenie E3 v3), kₚ_CAL z K07.2
bez strojenia, strefa R-E3-4 v2 (bok 0,35 m), Replay `moc_TANAKA-E3` z K08.3d — i zapis predykcji skrótem (manifest predykcji)
PRZED digitalizacją ΔPRE (spec. raporty/K08_4_specyfikacja.md §4–§6, v1.1).

Uruchomienie:  python -X utf8 -m arcflash.k08_4p --tryb=cfd|atrapa [--runs runs]
Tryb atrapa (testy, mutacje, przebieg roboczy): siatka, import i przypadek jak w trybie cfd, bez solvera; seria = Δp 0D z kₚ_CAL.
Moduł nie czyta rys. 2 ani PDF S07 (panel ΔPRE), wzorców (tests/, technical-oracles.json) ani wyników oceny.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np

from . import cfd, encje, energia, k06_8, k07_2, k08_1, k08_2, k08_4a, luk, ocena, oss, siatka
from . import k06_7 as k7
from . import k08_3b as KB
from . import kalibracja as M16
from . import kalibracja_cfd as KC
from .k00 import ROOT, code_hash, env_versions
from .manifest import sha256_file

SPEC_REL = "raporty/K08_4_specyfikacja.md"
E3_REL = "inputs/przypadki/TANAKA-E3/karta.json"
CFD_REL = "inputs/przypadki/TANAKA-E3-CFD/case.json"
D0_REL = "inputs/przypadki/TANAKA-E3-0D/case.json"
K083D = "K08.3d-20261214T103458-fac60042"
REK_CSV = f"runs/{K083D}/wejscie_P11/P_TANAKA-E3.csv"
REK_JSON = f"runs/{K083D}/wejscie_P11/P_TANAKA-E3.json"
K083D_RES = f"runs/{K083D}/results.json"
ZAM_E3_REL = "runs/ZAMROZENIE-E3-20261214T065508-035d5a14/zamrozenie_E3.json"
ZAM_V2_REL = "runs/ZAMROZENIE-E3-v2-20261214T090642/zamrozenie_E3_v2.json"
HASH_E3_V1 = "e58d01282e02a6226b1161532912abd6a8e1f5096be33f8ca83675dd5c9f7ea4"
HASH_E3_V2 = "2fbf1afc4491222885c023ae745aad02a7907e999b7178b9545996d8683a6f13"
SHA_WEJSC = {   # spec. §3
    E3_REL: "d1677a141e0319c4c2d0303e222c02b8bb5612b7846c8dc666fa53dbc3d92c21",
    CFD_REL: "6050299307658a00df3aee1b0bcc55fdd8dd11867dc73efd98bab1af06d0eeeb",   # B′ (K08.4a, v1.1 spec. K08.4)
    D0_REL: "06f4f4af7563941939edfb0b6335f6b53676c96b0b30f1ece0fc9bb5052f840e",
    REK_CSV: "4dbcb1f3529a2e33cd6c8ff671f25d26ae4a5b93158ba59175990c8c6b8613e2",
    REK_JSON: "1e52f3c9e5a07194d999a960f7543b3eab7df99f58e8fa52f5cf62e42b9f2da0",
    K083D_RES: "a037561b6918a202820af4b9fbeda1177c49994c7d940f4360a1f666fed66697",
    k08_1.ZAM_REL: "f916c85556307ecef05f7047bdec25854e1ff7bcb0cc060fe0b2c691fc1c7fd1",
    ZAM_E3_REL: "a45aaa4af03b5e1719f772dfe501b39dfcbe545fc32d940a6e6aa5315dd5b7f6",
    ZAM_V2_REL: "44f3875c47056267bc8b44e566b131116aebe7aa10ff662468944d90b754318c",
}
MANIFEST_LI_E2 = "4dfa58b94c0505463fbe29054d5d51cae570479b24cdd142f1fea849c88b0801"   # K08.1 E2 (system/, constant/, 0/)
K081_E2_CASE = "runs/K08.1-20261213T225537-035d5a14/E2/cfd/bieg/case"
DOZWOLONE_ZMIANY = ("arcflash/siatka.py",)    # R-E3-1: gałąź dwa_walce (dowód: P3)
ZAM_V3 = {"zadanie": "K08.4a", "rodzaj": "zamrozenie_przed_E3_v3"}   # kotwica v3: wpis append-only (hash nie w kodzie)
SONDA = "S_E3"
H_B, DT_B, ZAPIS_B, BOK_V2 = 0.04, 1e-5, 1000, 0.35   # R-E3-2 (konfiguracja B K06.8), R-E3-4 v2
T_REK = 0.1401                                        # koniec rekordu moc_TANAKA-E3 (K08.3d K13)
D_S = 1e-5
TOL_PLASZCZYZNY = 1e-9
ETYKIETY = (   # spec. K08.4 „Etykiety” (każdy raport i wiersz macierzy); czwarta od v1.1 (K08.4a, zamrożenie E3 v3)
    "jawne, bez powiernika (D03 v4); agent widział dane wejściowe i referencję w tej samej publikacji",
    "zmiana R-E3-4 po ujawnieniu danych wejściowych (rys. 2: U, I, PWR, ENG), przed odczytem ΔPRE",
    "predykcja — ekstrapolacja kₚ_CAL poza zakres energii Li (ok. 268 kJ wobec ok. 26 kJ) i lokalnie poza kartą gazu",
    "zmiana schematu po ujawnieniu danych wejściowych E3, przed odczytem ΔPRE",
)
KLUCZ_E3 = {"rodzina": "Tanaka2008", "przypadek": "E3", "sensor_id": "PRE", "wielkosc": "p", "typ_cisnienia": "wzgledne_p_ref",
            "typ_obserwacji": "sonda_scienna", "odniesienie": "przyrost od ciśnienia przed łukiem (ΔPRE, przetwornik tensometryczny 200 kPa)",
            "jednostka": "Pa", "frame_id": "rama_E3", "xyz_rama_m": [0.55, 0.0, 0.0], "t_zaplonu_s": 0.0}


class K084Error(ValueError):
    def __init__(self, kod: str, msg: str, szczegoly: dict | None = None):
        super().__init__(f"{kod}: {msg}")
        self.kod = kod
        self.szczegoly = szczegoly or {}


def _status(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat()


def _json(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _wjson(p: Path, o) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(o, indent=2, ensure_ascii=False, default=KC._json) + "\n")


# ======================= bramki (spec. §4, §9) =======================
def zamrozenia(praca: Path, root: Path = ROOT) -> dict:
    """P7 (hash a4a8b05d…), E3 v1 (hash e58d0128…, wpis w praca_ai; zmienione pliki ścieżki predykcji ⊆ DOZWOLONE_ZMIANY), E3 v2."""
    z7 = k08_1.wczytaj_zamrozenie(root / k08_1.ZAM_REL)
    m = _json(root / ZAM_E3_REL)
    h = M16.sha256_obj({k: v for k, v in m.items() if k != "hash"})
    wp = [json.loads(x) for x in Path(praca).read_text(encoding="utf-8").splitlines() if x.strip()]
    wp = [w for w in wp if w.get("zadanie") == "K08.2" and w.get("rodzaj") == "zamrozenie_przed_E3"]
    if h != m.get("hash") or h != HASH_E3_V1 or len(wp) != 1 or wp[0].get("hash_manifestu") != h:
        raise K084Error("E_ZAMROZENIE", f"zamrożenie E3 v1: hash {h[:16]}…, pole {str(m.get('hash'))[:16]}…, wpisy {len(wp)}")
    zm = sorted(f for f in m["kod_sha256"] if (root / f).exists() and sha256_file(root / f) != m["kod_sha256"][f])
    brak = sorted(f for f in m["kod_sha256"] if not (root / f).exists())
    dok = sorted(f for f, s in m["dokumenty_sha256"].items() if "plan_wariant1" not in f and sha256_file(root / f) != s)
    if set(zm) - set(DOZWOLONE_ZMIANY) or brak or dok:
        raise K084Error("E_ZAMROZENIE", f"pliki zamrożone E3 v1 zmienione poza dozwolonymi: {sorted(set(zm) - set(DOZWOLONE_ZMIANY))}, "
                        f"brak {brak}, dokumenty {dok}")
    v2 = KB.sprawdz_zamrozenie_v2(root / ZAM_V2_REL, praca, root)
    v3 = sprawdz_zamrozenie_v3(praca, root)
    return {"P7": {"hash": z7["hash"], "kp_CAL": z7["kp_CAL"]}, "E3_v1": {"hash": h, "wpis_czas": wp[0]["czas"], "zmienione": zm,
            "dozwolone": list(DOZWOLONE_ZMIANY), "dokumenty_zmienione": dok}, "E3_v2": v2, "E3_v3": v3, "kp_CAL": z7["kp_CAL"], "_z7": z7}


def sprawdz_zamrozenie_v3(praca: Path, root: Path = ROOT) -> dict:
    """E3 v3 (K08.4a, konfiguracja B′): dokładnie jeden wpis `praca_ai` (ZAM_V3) z polami plik, hash_manifestu, sha256; hash
    kanoniczny odtworzony = pole manifestu = wpis; SHA pliku = wpis; pliki przypięte w manifeście bez zmian; poprzednie = v2
    (HASH_E3_V2); kₚ_CAL = P7; zmiana = B → B′ z k08_4a. Hash v3 nie jest wpisany w kod: kotwicą jest wpis append-only."""
    wp = [json.loads(x) for x in Path(praca).read_text(encoding="utf-8").splitlines() if x.strip()]
    wp = [w for w in wp if w.get("zadanie") == ZAM_V3["zadanie"] and w.get("rodzaj") == ZAM_V3["rodzaj"]]
    if len(wp) != 1:
        raise K084Error("E_ZAMROZENIE", f"zamrożenie E3 v3: {len(wp)} wpisów {ZAM_V3['rodzaj']} w praca_ai (wymagany 1)")
    w = wp[0]
    p = root / w["plik"]
    m = _json(p)
    h = M16.sha256_obj({k: v for k, v in m.items() if k != "hash"})
    od = {"plik": w["plik"], "hash_odtworzony": h, "wpis_czas": w["czas"], "etykieta": m.get("etykieta")}
    if h != m.get("hash") or h != w.get("hash_manifestu") or sha256_file(p) != w.get("sha256"):
        raise K084Error("E_ZAMROZENIE", f"zamrożenie E3 v3: hash {h[:16]}… ≠ pole/wpis albo SHA pliku ≠ wpis")
    zm = sorted(f for f, s in m["pliki_sha256"].items() if not (root / f).is_file() or sha256_file(root / f) != s)
    zgodne = {"pliki": not zm, "poprzednie_v2": m["zamrozenie_poprzednie"]["hash"] == HASH_E3_V2,
              "kp_CAL": m["kp_CAL"] == k08_2.KP_CAL, "zmiana": m["zmiana"] == {**k08_4a.ZMIANA_DIV, **k08_4a.ZMIANA_INTERP},
              "karta_CFD": m["pliki_sha256"].get(CFD_REL) == SHA_WEJSC[CFD_REL]}
    od |= {"zmienione": zm, "zgodne": zgodne, "zmiana": m["zmiana"], "wynik_K08_4a": m["wynik_K08_4a"]["run_id"],
           "skladnik_U95_schemat": m["skladnik_U95_schemat"]}
    if not all(zgodne.values()):
        raise K084Error("E_ZAMROZENIE", f"zamrożenie E3 v3: {[k for k, v in zgodne.items() if not v]} niezgodne (zmienione {zm})")
    return od


def wczytaj_karty(kc_p: Path, k0_p: Path, z7: dict, bok_v2: float, ke3: dict) -> tuple[dict, dict]:
    """Karta 0D: kₚ = kₚ_CAL, przypięte P7, pochodzenie pól (k08_1.kontrola_karty_0D: E_KP, E_ZAMROZENIE, E_KARTA); karta CFD → 0D
    (E_WEJSCIE); konfiguracja B′: h, Δt, zapis B K06.8 i schematy = B ⊕ zmiana K08.4a (k08_4a.kontrola_karty) (E_KONFIG); strefa
    R-E3-4 v2 (E_STREFA). Przed siatką i solverem."""
    k0 = _json(k0_p)
    k08_1.kontrola_karty_0D(k0, z7)
    kc = _json(kc_p)
    s0 = sha256_file(k0_p)
    if kc.get("karta_0D", {}).get("sha256") != s0:
        raise K084Error("E_WEJSCIE", f"karta CFD wskazuje kartę 0D {str(kc.get('karta_0D', {}).get('sha256'))[:16]}…, plik ma {s0[:16]}…")
    konf = {"h_m": float(kc["siatka"]["h_m"]), "dt_s": float(kc["cfd"]["dt_s"]), "zapis": int(kc["cfd"]["zapis_co_krokow"])}
    if konf != {"h_m": H_B, "dt_s": DT_B, "zapis": ZAPIS_B}:
        raise K084Error("E_KONFIG", f"konfiguracja {konf} ≠ B K06.8 (h {H_B}, Δt {DT_B}, zapis {ZAPIS_B})")
    try:
        k08_4a.kontrola_karty(kc)
    except k08_4a.K084aError as e:
        raise K084Error("E_KONFIG", f"schematy karty ≠ B′ (K08.4a, zamrożenie E3 v3): {e}") from e
    st = kc["strefa"]
    if float(st["bok_m"]) != float(bok_v2) or [float(v) for v in st["srodek_m"]] != [float(v) for v in ke3["elektrody"]["srodek_przerwy_m"]["wartosc"]]:
        raise K084Error("E_STREFA", f"strefa bok {st['bok_m']} m, środek {st['srodek_m']} ≠ R-E3-4 v2 ({bok_v2} m) i środek przerwy karty E3")
    if [float(v) for v in kc["sondy"]["lista"][0]["slad_m"]] != [float(v) for v in ke3["czujnik"]["punkt_m"]["wartosc"]]:
        raise K084Error("E_SONDA", "ślad sondy S_E3 ≠ czujnik.punkt_m karty E3")
    return kc, k0


def geometria(ke3: dict) -> dict:
    g = k08_2.geometria(ke3)
    return {"ksztalt": "dwa_walce", "r": float(g["r"]), "L1": float(g["L1"]), "L2": float(g["L2"])}


def strefa_w_domenie(box: dict, geo: dict) -> bool:
    o, d = np.asarray(box["origin_m"], float), np.asarray(box["dims_m"], float)
    return all(k08_2.w_domenie(o + d * np.array([(i >> k) & 1 for k in range(3)], float), geo) for i in range(8))


def kontrola_strefy(box: dict, geo: dict) -> None:
    if not strefa_w_domenie(box, geo):
        raise K084Error("E_STREFA", f"sześcian {box['dims_m'][0]} m poza domeną")


def na_scianie(slad, sciana: dict, geo: dict) -> bool:
    """Ślad na kołnierzu (płaszczyzna ściany, w kole o promieniu r wokół osi walca) — tylko ściany płaskie (spec. §4)."""
    x = np.asarray(slad, float)
    pl = sciana.get("plaszczyzna")
    if pl is None:
        return False
    i = "xyz".index(pl["os"])
    inne = [x[j] for j in range(3) if j != i]
    return abs(x[i] - float(pl["wartosc_m"])) <= TOL_PLASZCZYZNY and float(np.hypot(*inne)) <= geo["r"] + TOL_PLASZCZYZNY


def sondy_lista(kc: dict, geo: dict) -> list[dict]:
    """S_E3 + punkty R obszaru czujnika (R-E3-6: siatka dy × dz wokół czujnika na kołnierzu); ślad poza ścianą → E_SONDA."""
    sc = {s["nazwa"]: s for s in kc["sciany"]}
    ob = kc["obszar_czujnika"]
    s0 = kc["sondy"]["lista"][0]
    lst = [dict(s0)]
    for dy in ob["dy_m"]:
        for dz in ob["dz_m"]:
            lst.append({"sensor_id": f"R{round(dy * 100):+03d}_{round(dz * 100):+03d}",
                        "slad_m": [float(ob["x_m"]), float(s0["slad_m"][1]) + float(dy), float(s0["slad_m"][2]) + float(dz)],
                        "sciana": ob["sciana"]})
    for s in lst:
        if s["sciana"] not in sc or not na_scianie(s["slad_m"], sc[s["sciana"]], geo):
            raise K084Error("E_SONDA", f"{s['sensor_id']}: ślad {s['slad_m']} nie leży na ścianie {s['sciana']!r}")
    return lst


def kontrola_siatki(case: Path, kc: dict, geo: dict, box: dict, imp: dict) -> dict:
    """T02/T37 dla E3: V komórek i pola patchy wobec wzorca bicylindra (k08_2.wzorzec) ≤1%; ściany brzegowe skierowane na zewnątrz
    (S·(c_ściany − C_właściciela) > 0); normalne kołnierzy = deklarowane; V strefy po imporcie = a³; checkMesh."""
    wz = k08_2.wzorzec(geo["r"], geo["L1"], geo["L2"])
    A_wz = {"kolnierz_x_max": wz["kolnierz_x_max"], "kolnierz_x_min": wz["kolnierz_x_min"], "kolnierz_z_max": wz["kolnierz_z_max"],
            "kolnierz_z_min": wz["kolnierz_z_min"], "plaszcz": wz["plaszcz_x"] + wz["plaszcz_z"]}
    pm = encje.czytaj_polymesh(case)
    V = oss.read_foam_scalar_field(case / "0" / "V")
    n = int(V.size)
    from . import sondy as SD
    C = SD.srodki_komorek(case, n)
    pola, orient = {}, {}
    dekl = {s["nazwa"]: s for s in kc["sciany"]}
    for nazwa, b in pm["boundary"].items():
        if nazwa not in dekl:
            continue
        idx = np.arange(b["startFace"], b["startFace"] + b["nFaces"])
        S, c = encje.geometria_scian(pm["points"], [pm["faces"][i] for i in idx])
        A = float(np.sum(np.linalg.norm(S, axis=1)))
        wyj = np.einsum("ij,ij->i", S, c - C[np.asarray(pm["owner"])[idx]])
        nd = dekl[nazwa]["normalna"]
        cos = None
        if isinstance(nd, list):
            cos = float(np.min(S @ np.asarray(nd, float) / np.linalg.norm(S, axis=1)))
        pola[nazwa] = {"A_m2": A, "A_wz_m2": A_wz[nazwa], "e": abs(A / A_wz[nazwa] - 1.0), "n_scian": int(idx.size)}
        orient[nazwa] = {"n_na_zewnatrz": int(np.sum(wyj > 0)), "n_scian": int(idx.size), "cos_min_deklarowana": cos}
    st = cfd.strefa_po_imporcie(case, box["nazwa"], box["V_m3"])
    e_st = abs(st["V_m3"] / box["V_m3"] - 1.0)
    V_h = float(np.sum(V))
    cm = imp["checkMesh"]
    ok = (cm["mesh_ok"] and set(pola) == set(A_wz) and abs(V_h / wz["V_m3"] - 1.0) <= k7.LIMIT_V
          and all(p["e"] <= k7.LIMIT_A for p in pola.values())
          and all(o["n_na_zewnatrz"] == o["n_scian"] > 0 for o in orient.values())
          and all(o["cos_min_deklarowana"] is None or o["cos_min_deklarowana"] >= 1.0 - 1e-9 for o in orient.values())
          and e_st <= k7.TOL_STREFY and strefa_w_domenie(box, geo))
    return {"V_siatki_m3": V_h, "V_wz_m3": wz["V_m3"], "e_V": abs(V_h / wz["V_m3"] - 1.0), "limit_V": k7.LIMIT_V, "pola": pola,
            "limit_A": k7.LIMIT_A, "orientacja": orient, "strefa": {k: v for k, v in st.items() if k != "komorki"}, "e_V_strefy": e_st,
            "strefa_w_domenie": strefa_w_domenie(box, geo), "n_komorek": n,
            "checkMesh": {k: cm[k] for k in ("mesh_ok", "n_komorek", "n_bledow_gwiazdka", "n_nieudanych", "strefy")}, "status": _status(ok)}


# ======================= przypadek E3 (spec. §5) =======================
def przygotuj(d: Path, kc: dict, k0: dict, geo: dict, m07: dict, sl: list[dict], siatki: Path) -> dict:
    """Jak k06_8._przygotuj_bieg (import, strefa, źródło kₚ·P, system, schematy, sondy przyścienne, blok probes K06.8), z kontrolą
    siatki E3 (kontrola_siatki) zamiast kontroli walca Li."""
    box = k7.strefa_box(kc)
    kontrola_strefy(box, geo)
    sid = kc["siatka"]["id"]
    g = siatka.zbuduj_grupy(geo, {"id": sid, "h_m": float(kc["siatka"]["h_m"])}, Path(siatki) / sid, kc["sciany"], strefa=box)
    case = d / "cfd" / "bieg" / "case"
    patche = [s["nazwa"] for s in kc["sciany"]]
    imp = cfd.importuj_nazwane(g["msh"], case, patche)
    if imp["kod"] != 0 or not imp["checkMesh"]["mesh_ok"]:
        raise K084Error("E_IMPORT", f"import kod {imp['kod']}, mesh_ok {imp['checkMesh']['mesh_ok']}")
    ks = kontrola_siatki(case, kc, geo, box, imp)
    n = int(oss.read_foam_scalar_field(case / "0" / "V").size)
    st = cfd.strefa_po_imporcie(case, box["nazwa"], box["V_m3"])
    rm = k0["source"]["rekord_M07"]
    okno = (float(rm["okno_s"][0]), float(rm["okno_s"][1]))
    rozd = energia.rozdziel(m07, float(k0["source"]["kp"]), box["nazwa"],
                            f"{k0['case_id']}/case.json: source.kp ({k0['source'].get('kp_pochodzenie')})")
    zr = energia.normalizuj(rozd, st)
    karta_s = {"case_id": kc["case_id"], "fluid": k0["fluid"], "cfd": {"dt_s": float(kc["cfd"]["dt_s"]),
                                                                        "zapis_co_krokow": int(kc["cfd"]["zapis_co_krokow"])}}
    cfd.zapisz_system(case, karta_s, okno)
    sch = k7._schematy(case, kc["cfd"]["schematy"])
    sch_i = k08_4a.zastosuj_interpolacje(case, kc["cfd"].get("interpolacja", {}))   # B′ (K08.4a); karta bez pola → B
    sc = k7.sondy_scienne(case, {"sondy": {"lista": sl}}, n)
    cdict = case / "system" / "controlDict"
    cdict.write_text(cdict.read_text(encoding="utf-8") + k06_8.FUNKCJE.format(
        polozenia=" ".join("(" + " ".join(repr(float(v)) for v in s["punkt_m"]) + ")" for s in sc)), encoding="utf-8", newline="\n")
    prep = cfd.przygotuj(case, karta_s, zr, patche=patche)
    return {"case": case, "import": {k: imp[k] for k in ("kod", "czas_s", "checkMesh")}, "kontrola_siatki": ks, "n": n, "box": box,
            "strefa": {k: v for k, v in st.items() if k != "komorki"}, "sondy": sc, "prep": prep, "schematy": sch, "interpolacja": sch_i,
            "karta_s": karta_s, "mapa_gmsh": g["mapa"]}


def dowod_li(d: Path) -> dict:
    """R-E3-1: suche przygotowanie przypadku Li E2 (ścieżka k08_1.bieg_E2 bez solvera) po zmianie siatka.py; manifest = K08.1 E2,
    polyMesh = C005 bajtowo, tożsamość z C005 (k08_1.tozsamosc_C005)."""
    kat = d / "wejscia_li"
    kat.mkdir(parents=True)
    for nm, rel in (("case_CFD.json", k08_1.E2_CFD_REL), ("case_0D.json", k08_1.E2_0D_REL), ("warianty.json", k08_1.WARIANTY_REL),
                    ("P_LI-E2.csv", f"runs/{k08_1.K034}/wejscie_P5/P_LI-E2.csv"),
                    ("P_LI-E2.json", f"runs/{k08_1.K034}/wejscie_P5/P_LI-E2.json")):
        shutil.copyfile(ROOT / rel, kat / nm)
    kc, k0, kw = (_json(kat / x) for x in ("case_CFD.json", "case_0D.json", "warianty.json"))
    geo = k7.geometria(kc, k0)
    sciany = {s["nazwa"]: s for s in kc["sciany"]}
    b = dict(next(x for x in kw["biegi"] if x["id"] == "B"))
    zapis = k06_8.kontrola_wariantow(kw, kc)["zapis_co_krokow"]["B"]
    sl = list(kc["sondy"]["lista"]) + k06_8.obszar_czujnika(kw["obszar_czujnika"], geo, sciany)
    rm = k0["source"]["rekord_M07"]
    m07 = luk.replay(kat / "P_LI-E2.csv", rm["port"], (float(rm["okno_s"][0]), float(rm["okno_s"][1])))
    sid = "LI-CYL-CFD-h040"
    kc_s = copy.deepcopy(kc)
    kc_s["strefa"]["bok_m"] = float(b["bok_m"])
    g = siatka.zbuduj_grupy(geo, {"id": sid, "h_m": float(b["h_m"])}, d / "siatki" / sid, kc["sciany"], strefa=k7.strefa_box(kc_s))
    (d / "cfd").mkdir(parents=True)
    luk.zapisz(m07, d / "cfd", "LI-E2")
    pb = k06_8._przygotuj_bieg(d, {**b, "id": "bieg"}, kc, k0, geo, {"id": sid, "msh": g["msh"], "mapa": g["mapa"]}, m07,
                               {"zapis_co_krokow": {"bieg": zapis}}, sl)
    case, c5 = pb["case"], ROOT / k08_1.C005_REL / "cfd" / "bieg" / "case"
    man, _ = k08_1.manifest_case(case)
    toz = k08_1.tozsamosc_C005(case, c5)
    pmc5 = sorted(p.relative_to(c5).as_posix() for p in (c5 / "constant" / "polyMesh").rglob("*") if p.is_file())
    pm_rozne = [r for r in pmc5 if (case / r).read_bytes() != (c5 / r).read_bytes()]
    ok = man == MANIFEST_LI_E2 and toz["ok"] and not pm_rozne and len(pmc5) > 0
    return {"manifest": man, "manifest_K081_E2": MANIFEST_LI_E2, "tozsamosc_C005_ok": toz["ok"], "rozne_C005": sorted(toz["rozne"]),
            "polyMesh_plikow": len(pmc5), "polyMesh_rozne": pm_rozne, "status": _status(ok)}


def model_atrapa(U, k0: dict, t_p, P) -> np.ndarray:
    """Atrapa: Δp 0D = (γ − 1)·kₚ·E(t)/V (rekord Replay E3, trapezy) na U."""
    t_p, P = np.asarray(t_p, float), np.asarray(P, float)
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * np.diff(t_p))])
    g, V, kp = float(k0["fluid"]["gamma"]), float(k0["objetosc"]["V_m3"]), float(k0["source"]["kp"])
    return (g - 1.0) * kp * np.interp(U, t_p, E) / V


def polozenie(t, f, ids: list[str], T: float) -> dict:
    """Składnik położenia (definicja K06.8, R-E3-6): max po R |M(R) − M(S_E3)|/M(S_E3) dla piku i impulsu, ρ(R, S_E3) dla krzywej;
    okno (0; T]; t, f = chwile i Δp sond (kolumny wg ids)."""
    t, f = np.asarray(t, float), np.asarray(f, float)
    from . import zbieznosc
    M = {s: zbieznosc.pik_impuls(t, f[:, j], (0.0, T)) for j, s in enumerate(ids)}
    iR = [s for s in ids if s.startswith("R")]
    out = {}
    for q in ("pik_Pa", "impuls_Pa_s"):
        b0 = M[SONDA][q]
        poz = {p: abs(M[p][q] - b0) / b0 for p in iR}
        pm = max(poz, key=poz.get)
        out[q] = {"wartosc": poz[pm], "punkt": pm}
    jS = ids.index(SONDA)
    rp = {p: k06_8.przesuniecie(t, f[:, ids.index(p)], t, f[:, jS], (0.0, T)) for p in iR}
    pm = max(rp, key=rp.get)
    out["krzywa"] = {"wartosc": rp[pm], "punkt": pm}
    return out


# ======================= zapis predykcji (spec. §6) =======================
def _csv(p: Path, naglowek: str, t, v) -> str:
    txt = naglowek + "\n" + "".join(f"{float(a)!r},{float(b)!r}\n" for a, b in zip(t, v))
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    return ocena.sha_bytes(txt.encode("utf-8"))


def pakiet_prognozy(d: Path, U, m) -> dict:
    """M18: seria (0; 0) + m na U(T_REK) (t_s,p_rel_Pa), prognoza.json, freeze.json z hash_freeze (jak K08.1/K11.1)."""
    h = _csv(d / "E3.csv", ocena.NAGLOWEK_REL, np.r_[0.0, U], np.r_[0.0, m])
    obs = [{"obs_id": "E3", "klucz": {**KLUCZ_E3, "okno_s": [0.0, float(U[-1])]}, "plik": "E3.csv", "sha256": h}]
    prog = {"schemat": "M18-prognoza-v1", "rodzina": "Tanaka2008", "przypadek": "E3",
            "opis": "K08.4: Δp sondy S_E3 (kołnierz x_max) zamrożonego modelu CFD B′ (K08.4a, zamrożenie E3 v3; kₚ_CAL K07.2, "
                    "R-E3-4 v2, Replay moc_TANAKA-E3)",
            "obserwacje": obs}
    txt = json.dumps(prog, indent=2, ensure_ascii=False) + "\n"
    with open(d / "prognoza.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(txt)
    body = {"schemat": "M18-freeze-prognozy-v1", "prognoza": "prognoza.json", "sha256_prognozy": ocena.sha_bytes(txt.encode("utf-8")),
            "pliki": {"E3.csv": h}, "czas_zamrozenia": _now(), "zamrozil": "arcflash/k08_4p.py"}
    body["hash_freeze"] = ocena.sha_bytes(ocena.kanon(body))
    with open(d / "freeze.json", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(body, indent=2, ensure_ascii=False) + "\n")
    return body


PLIKI_MANIFESTU = ("seria_S_E3.csv", "sondy_E3.csv", "analiza.json", "prognoza/E3.csv", "prognoza/prognoza.json", "prognoza/freeze.json",
                   "wejscia/case_CFD.json", "wejscia/case_0D.json")


def manifest_predykcji(out: Path, res: dict) -> dict:
    """Manifest predykcji: SHA plików wyniku, kodu k08_4p.py i siatka.py, code_hash, kₚ; hash kanoniczny (sha256_obj bez pola hash)."""
    body = {"schemat": "K08.4-manifest-predykcji-v1", "run_id": res["run_id"], "tryb": res["tryb"],
            "pliki": {p: sha256_file(out / p) for p in PLIKI_MANIFESTU},
            "kod": {f: sha256_file(ROOT / f) for f in ("arcflash/k08_4p.py", "arcflash/siatka.py")}, "code_sha256": res["code_sha256"],
            "kp": res["kontrole"]["P2"]["kp_CAL"], "sonda": SONDA, "okno_rekordu_s": [0.0, T_REK],
            "zasada": "ΔPRE (rys. 2, wiersze obrazu ≥ 990) czytane dopiero po wpisie predykcja_zamrozona w rejestr/praca_ai.jsonl z tym hashem",
            "utworzono": _now()}
    body["hash"] = M16.sha256_obj(body)
    _wjson(out / "manifest_predykcji.json", body)
    return body


# ======================= przypadki błędne (spec. §9) =======================
def _proba(fn) -> dict:
    with luk.zapis_dostepu() as odczyty:
        try:
            fn()
            r = {"status": "BRAK_ODMOWY", "kod": None}
        except (K084Error, k08_1.K081Error, M16.KalibracjaError) as e:
            r = {"status": "ODMOWA", "kod": getattr(e, "kod", None), "opis": str(e)}
    r["odczyty"] = list(odczyty)
    return r


def przypadki_bledne(out: Path, kat: Path, z7: dict, bok: float, ke3: dict, geo: dict) -> dict:
    d = out / "bledne"
    d.mkdir()
    X = {}
    n0 = len(cfd.WYWOLANIA_SOLVERA)
    k0 = _json(kat / "case_0D.json")
    k0["source"]["kp"] = 0.5
    _wjson(d / "X1_case_0D.json", k0)
    X["X1"] = _proba(lambda: wczytaj_karty(kat / "case_CFD.json", d / "X1_case_0D.json", z7, bok, ke3))
    kc = _json(kat / "case_CFD.json")
    kc["strefa"]["bok_m"] = 0.27
    _wjson(d / "X2_case_CFD.json", kc)
    X["X2"] = _proba(lambda: wczytaj_karty(d / "X2_case_CFD.json", kat / "case_0D.json", z7, bok, ke3))
    kc = _json(kat / "case_CFD.json")
    kc["siatka"]["h_m"] = 0.03
    _wjson(d / "X3_case_CFD.json", kc)
    X["X3"] = _proba(lambda: wczytaj_karty(d / "X3_case_CFD.json", kat / "case_0D.json", z7, bok, ke3))
    kc = _json(kat / "case_CFD.json")
    kc["karta_0D"]["sha256"] = "0" * 64
    _wjson(d / "X4_case_CFD.json", kc)
    X["X4"] = _proba(lambda: wczytaj_karty(d / "X4_case_CFD.json", kat / "case_0D.json", z7, bok, ke3))
    kc = _json(kat / "case_CFD.json")
    kc["obszar_czujnika"]["dz_m"] = list(kc["obszar_czujnika"]["dz_m"]) + [0.3]
    X["X5"] = _proba(lambda: sondy_lista(kc, geo))
    kc = _json(kat / "case_CFD.json")
    kc["strefa"]["bok_m"] = 0.40
    X["X6"] = _proba(lambda: kontrola_strefy(k7.strefa_box(kc), geo))
    kc = k08_4a.karta_B(_json(kat / "case_CFD.json"))      # X7 (v1.1): karta ze schematami B, bez interpolacji (wada K08.4a)
    _wjson(d / "X7_case_CFD.json", kc)
    X["X7"] = _proba(lambda: wczytaj_karty(d / "X7_case_CFD.json", kat / "case_0D.json", z7, bok, ke3))
    X["starty_solvera"] = len(cfd.WYWOLANIA_SOLVERA) - n0
    ocz = {"X1": "E_KP", "X2": "E_STREFA", "X3": "E_KONFIG", "X4": "E_WEJSCIE", "X5": "E_SONDA", "X6": "E_STREFA", "X7": "E_KONFIG"}
    ok = {k: X[k].get("kod") == v for k, v in ocz.items()}
    return {"przypadki": X, "oczekiwane": ocz, "zgodne": ok, "status": _status(all(ok.values()) and X["starty_solvera"] == 0)}


# ======================= przebieg =======================
def _przebieg(out: Path, res: dict, tryb: str) -> None:
    K = res["kontrole"]
    kat = out / "wejscia"
    kat.mkdir()
    przed = {rel: sha256_file(ROOT / rel) for rel in SHA_WEJSC}
    for nm, rel in (("karta_E3.json", E3_REL), ("case_CFD.json", CFD_REL), ("case_0D.json", D0_REL), ("P_TANAKA-E3.csv", REK_CSV),
                    ("P_TANAKA-E3.json", REK_JSON)):
        shutil.copyfile(ROOT / rel, kat / nm)
    zam = zamrozenia(ROOT / "rejestr" / "praca_ai.jsonl")
    z7 = zam.pop("_z7")
    r3d = _json(ROOT / K083D_RES)
    bok = float(r3d["strefa_R_E3_4_v2"]["bok_m"])
    ke3 = _json(kat / "karta_E3.json")
    kc, k0 = wczytaj_karty(kat / "case_CFD.json", kat / "case_0D.json", z7, bok, ke3)
    if sha256_file(kat / "P_TANAKA-E3.csv") != k0["source"]["rekord_M07"]["sha256_csv"]:
        raise K084Error("E_WEJSCIE", "P_TANAKA-E3.csv ≠ sha256_csv karty 0D E3")
    geo = geometria(ke3)
    sl = sondy_lista(kc, geo)
    ids = [s["sensor_id"] for s in sl]
    K["P1"] = {"sha_przed": przed, "zgodne_ze_spec": {r: przed[r] == SHA_WEJSC[r] for r in SHA_WEJSC},
               "kopie": {nm: sha256_file(kat / nm) for nm in ("karta_E3.json", "case_CFD.json", "case_0D.json", "P_TANAKA-E3.csv")}}
    K["P2"] = {**zam, "bok_R_E3_4_v2_m": bok, "kp_karty_0D": k0["source"]["kp"], "status": _status(
        zam["kp_CAL"] == k0["source"]["kp"] == k08_2.KP_CAL and bok == BOK_V2)}
    K["P3"] = dowod_li(out / "dowod_R-E3-1")
    rm = k0["source"]["rekord_M07"]
    m07 = luk.replay(kat / "P_TANAKA-E3.csv", rm["port"], (float(rm["okno_s"][0]), float(rm["okno_s"][1])))
    t_p, P = np.asarray(m07["t_s"], float), np.asarray(m07["P_W"], float)
    (out / "cfd").mkdir()
    luk.zapisz(m07, out / "cfd", "TANAKA-E3")
    pb = przygotuj(out, kc, k0, geo, m07, sl, out / "siatki")
    K["P4"] = pb["kontrola_siatki"]
    sc = pb["sondy"]
    d_max = max(s["d_slad_sciana_m"] for s in sc)
    K["P5"] = {"n_sond": len(sc), "ids": ids, "S_E3": next(s for s in sc if s["sensor_id"] == SONDA), "max_d_slad_sciana_m": d_max,
               "limit_m": H_B, "status": _status(len(sc) == 36 and d_max <= H_B and ids[0] == SONDA)}
    U = k06_9_U(T_REK)
    n_s0 = len(cfd.WYWOLANIA_SOLVERA)
    res["bieg"] = {"tryb": tryb, "start": _now()}
    if tryb == "cfd":
        solv = cfd.uruchom_wsl(pb["case"], f"K084_{os.getpid()}_{uuid.uuid4().hex[:8]}")
        if solv["kod"] != 0 or not solv["zakonczony"]:
            raise K084Error("E_SOLVER", f"rhoPimpleFoam kod {solv['kod']}, zakończony {solv['zakonczony']}")
        an = k06_8._analiza_biegu(out, {"id": "bieg", "dt_s": DT_B}, pb, solv, k0, t_p, P, ids, nazwa_mocy="TANAKA-E3")
        met = an["met"]
        t, f = np.asarray(met["t"], float), np.asarray(met["f"], float)
        analiza = {"atrapa": False, "kp": float(k0["source"]["kp"]), "sonda": SONDA, "K4": an["K4"], "K5": an["K5"], "K12": an["K12"],
                   "O3": an["O3"], "p0_Pa": met["p0_Pa"], "chwile_zapisu": an["chwile_zapisu"], "n_komorek": pb["n"],
                   "strefa": pb["strefa"], "solver": {k: solv.get(k) for k in ("polecenie", "kod", "czas_s", "zakonczony", "n_krokow",
                                                                               "katalog_biegu")}}
        res["bieg"]["stan_wsl"] = k07_2.stan_wsl()
    else:
        m0 = model_atrapa(U, k0, t_p, P)
        t, f = U, np.tile(m0[:, None], (1, len(ids)))
        analiza = {"atrapa": True, "kp": float(k0["source"]["kp"]), "sonda": SONDA, "model": "Δp 0D = (γ − 1)·kₚ·E(t)/V",
                   "K4": {"status": "NIE_DOTYCZY"}, "K5": {"status": "NIE_DOTYCZY"}, "n_komorek": pb["n"]}
    res["bieg"]["wywolania_solvera"] = len(cfd.WYWOLANIA_SOLVERA) - n_s0
    _wjson(out / "analiza.json", analiza)
    w = (t > 0.0) & (t <= T_REK + KC.TOL_SIATKI_S)
    tw, fw = t[w], f[w]
    if tw.size != U.size or float(np.max(np.abs(tw - U))) > KC.TOL_SIATKI_S:
        raise K084Error("E_POKRYCIE", f"seria sond: {tw.size} chwil w (0; {T_REK}] s, U ma {U.size}")
    jS = ids.index(SONDA)
    _csv(out / "seria_S_E3.csv", KC.NAGLOWEK_SERII, U, fw[:, jS])
    with open(out / "sondy_E3.csv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("t_s," + ",".join(ids) + "\n" + "".join(f"{float(a)!r}," + ",".join(repr(float(x)) for x in row) + "\n"
                                                        for a, row in zip(U, fw)))
    K["P6"] = {"K4": analiza["K4"].get("status"), "K5": analiza["K5"].get("status"), "atrapa": analiza["atrapa"],
               "status": "NIE_DOTYCZY" if analiza["atrapa"] else _status(analiza["K4"]["status"] == analiza["K5"]["status"] == "PASS")}
    fr = pakiet_prognozy(out / "prognoza", U, fw[:, jS])
    spr = ocena.sprawdz_prognoze(out / "prognoza")
    Mm = k07_2.metryki_modelu(U, fw[:, jS])
    poz = polozenie(U, fw, ids, T_REK)
    K["P7"] = {"n_U": int(U.size), "U_ostatni_s": float(U[-1]), "skonczone": bool(np.all(np.isfinite(fw))), "hash_freeze": fr["hash_freeze"],
               "sprawdz_prognoze": spr, "status": _status(U.size == round(T_REK / D_S) and bool(np.all(np.isfinite(fw))))}
    K["P8"] = {"wywolania_solvera": res["bieg"]["wywolania_solvera"], "oczekiwane": 1 if tryb == "cfd" else 0,
               "kp_analizy": analiza["kp"], "kp_CAL": zam["kp_CAL"],
               "status": _status(res["bieg"]["wywolania_solvera"] == (1 if tryb == "cfd" else 0) and analiza["kp"] == zam["kp_CAL"])}
    K["P10"] = przypadki_bledne(out, kat, z7, bok, ke3, geo)
    po = {rel: sha256_file(ROOT / rel) for rel in przed}
    K["P1"].update(przed_rowne_po=przed == po, status=_status(przed == po and all(K["P1"]["zgodne_ze_spec"].values())
                                                              and all(K["P1"]["kopie"][nm] == przed[rel] for nm, rel in (
                                                                  ("karta_E3.json", E3_REL), ("case_CFD.json", CFD_REL),
                                                                  ("case_0D.json", D0_REL), ("P_TANAKA-E3.csv", REK_CSV)))))
    res["predykcja"] = {"sonda": SONDA, "metryki_okno_rekordu": Mm, "polozenie_okno_rekordu": poz,
                        "uwaga": "metryki na oknie rekordu (0; 0,1401] s — obserwacja; ocena w oknie W z reguły R-E3-9 (etap O)"}
    res["_wykres"] = {"U": U, "m": fw[:, jS], "t_p": t_p, "P": P, "geo": geo, "case": pb["case"], "box": pb["box"], "sondy": sc}


def k06_9_U(T: float) -> np.ndarray:
    from . import k06_9
    return k06_9.siatka_U(T, D_S)


def _plot(out: Path, res: dict, w: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(w["U"] * 1e3, w["m"] / 1e3, color="#1f4e79", lw=1.2, label=f"predykcja Δp sondy {SONDA} (CFD B′, kₚ_CAL)")
    ax[0].set_xlabel("t [ms] (zero = początek przepływu prądu)")
    ax[0].set_ylabel("Δp [kPa]")
    ax[0].grid(alpha=0.3)
    a2 = ax[0].twinx()
    a2.plot(w["t_p"] * 1e3, w["P"] / 1e6, color="#c55a11", lw=0.6, alpha=0.6, label="moc rekordu P [MW]")
    a2.set_ylabel("P [MW]")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[0].set_title(f"K08.4 etap P — predykcja zamrożona przed ΔPRE ({res['tryb']})", fontsize=9)
    g = w["geo"]
    th = np.linspace(0, 2 * np.pi, 100)
    ax[1].plot([-g["L1"] / 2, g["L1"] / 2, g["L1"] / 2, -g["L1"] / 2, -g["L1"] / 2], [-g["r"], -g["r"], g["r"], g["r"], -g["r"]], "k-", lw=1)
    ax[1].plot([-g["r"], g["r"], g["r"], -g["r"], -g["r"]], [-g["L2"] / 2, -g["L2"] / 2, g["L2"] / 2, g["L2"] / 2, -g["L2"] / 2], "k-", lw=1)
    b = w["box"]
    ax[1].add_patch(matplotlib.patches.Rectangle((b["origin_m"][0], b["origin_m"][2]), b["dims_m"][0], b["dims_m"][2], fill=False,
                                                 ec="#c55a11", label=f"strefa źródła {b['dims_m'][0]} m (R-E3-4 v2)"))
    for s in w["sondy"]:
        ax[1].plot(s["punkt_m"][0], s["punkt_m"][2], "o", ms=3 if s["sensor_id"] != SONDA else 6,
                   color="#1f4e79" if s["sensor_id"] == SONDA else "#7f7f7f")
    ax[1].annotate(f"{SONDA} (kołnierz x_max)", (0.55, 0.0), xytext=(0.15, 0.35), fontsize=8, arrowprops={"arrowstyle": "->"})
    ax[1].set_aspect("equal")
    ax[1].set_xlabel("x [m] (oś walca czujnika)")
    ax[1].set_ylabel("z [m] (oś walca elektrod)")
    ax[1].legend(fontsize=8, loc="lower left")
    ax[1].set_title("rama_E3, przekrój y = 0: komora, strefa, sondy S_E3 i R", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "K08_4P.png", dpi=130)
    plt.close(fig)


def run(runs: Path, tryb: str, run_id: str | None = None) -> Path:
    t0 = dt.datetime.now().astimezone()
    run_id = run_id or f"K08.4p-{t0:%Y%m%dT%H%M%S}-{code_hash()[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    import scipy
    res = {"run_id": run_id, "stage": "K08", "increment": "K08.4 etap P: predykcja E3 Tanaki zamrożonym modelem (P11)", "tryb": tryb,
           "rodzaj": "predykcja jawna (D03 v4); jawne, bez powiernika; agent widział dane wejściowe i referencję w tej samej publikacji",
           "etykiety": list(ETYKIETY),
           "started": t0.isoformat(), "code_sha256": code_hash(), "env": env_versions() | {"scipy": scipy.__version__},
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k08_4p"] + sys.argv[1:]), "kontrole": {}, "blad": None}
    K = res["kontrole"]
    with luk.zapis_dostepu() as audyt:
        try:
            _przebieg(out, res, tryb)
        except Exception as e:  # zapis zamiast wywrócenia
            import traceback
            res["blad"] = f"{type(e).__name__}: {e}"
            res["blad_kod"] = getattr(e, "kod", None)
            res["blad_slad"] = traceback.format_exc()[-3000:]
    wyk = res.pop("_wykres", None)
    pl = list(audyt)
    zakazane = [p for p in pl if p.startswith("tests/") or "technical-oracles" in p or p.startswith("inputs/S07/")
                or "rys2_karta" in p or "/kanaly/" in p]
    res["audyt_otwarc"] = {"n": len(pl), "zakazane": zakazane, "pliki": pl}
    try:
        if wyk is not None:
            _plot(out, res, wyk)
    except Exception as e:  # brak obrazu wykrywa P9
        (out / "wykres_blad.txt").write_text(repr(e), encoding="utf-8")
    sw = res.get("bieg", {}).get("stan_wsl")
    K["P9"] = {"zakazane_otwarcia": zakazane, "obraz": (out / "K08_4P.png").is_file(), "stan_wsl": sw,
               "status": _status(not zakazane and (out / "K08_4P.png").is_file() and res["blad"] is None
                                 and (sw is None or (sw.get("wpisy_arcflash_cfd") == 0 and sw.get("procesy_rhoPimpleFoam") == 0)))}
    wymagane = ("P1", "P2", "P3", "P4", "P5", "P7", "P8", "P9", "P10") + (("P6",) if tryb == "cfd" else ())
    ok = res["blad"] is None and all(K.get(x, {}).get("status") == "PASS" for x in wymagane)
    res["odbior"] = {"przebieg_P": _status(ok), "wymagane": list(wymagane)}
    res["finished"] = _now()
    _wjson(out / "results.json", res)
    if res["blad"] is None:
        res["manifest_predykcji"] = manifest_predykcji(out, res)
        _wjson(out / "results.json", res)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tryb", choices=("cfd", "atrapa"), required=True)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    out = run(Path(a.runs), a.tryb)
    r = _json(out / "results.json")
    print(json.dumps({"run": str(out), "odbior": r["odbior"], "blad": r["blad"], "manifest": (r.get("manifest_predykcji") or {}).get("hash"),
                      "kontrole": {k: v.get("status") for k, v in r["kontrole"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
