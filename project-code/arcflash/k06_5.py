"""Przebieg K06.5 — T08 bilans masy i energii przez cały bieg CFD (TECH, V1), zamknięcie etapu K06.

Uruchomienie:  python -X utf8 -m arcflash.k06_5 [--runs runs] [--dev]
Kryteria: raporty/K06_5_specyfikacja.md. Bez biegu solvera: 7 zapisanych biegów (K06.1 + 6 × K06.2) czytanych z `runs/`
(tylko odczyt; skróty SHA256 każdego czytanego pliku w results.json). Moduł arcflash/bilans_cfd.py liczy rₘ i rₑ w każdym kroku
z serii volIntegrate(ρ) i volAverage(p) solvera. Przypadki błędne X1–X6 na kopiach K06.1 w katalogu tymczasowym; w `bledne/`
zostają wyniki i zmienione pliki.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import bilans_cfd, verify
from .k00 import ROOT, code_hash, env_versions
from .k05_1 import _jsonable
from .manifest import sha256_file

SPEC_REL = "raporty/K06_5_specyfikacja.md"
OWNER_REL = "inputs/startowe/models/REF-BOX/case.json"
PRZEBIEG_K061 = "K06.1-20261207T151605-b6d7b003"
PRZEBIEG_K062 = "K06.2-20261207T171917-67aaa76f"
BIEGI = [{"id": "K06.1", "przebieg": PRZEBIEG_K061, "case": "cfd/case", "karta": None}] + [
    {"id": f"K06.2/{b}", "przebieg": PRZEBIEG_K062, "case": f"cfd/{b}/case", "karta": "karta_mocy/case.json"}
    for b in ("h1_dt3", "h2_dt3", "h3_dt1", "h3_dt2", "h3_dt3", "h3_dt4")]
KOL = ("bieg", "krok", "t_s", "m_kg", "Rm_kg", "rm", "E_w_J", "Q_in_J", "Q_b_J", "Re_J", "re")


def katalog_przebiegu(out: Path, przebieg: str) -> Path:
    """Przebieg źródłowy: obok przebiegu K06.5 (runs/), inaczej ROOT/runs (kopie przebiegu poza runs/, np. mutacje)."""
    for d in (Path(out).parent / przebieg, ROOT / "runs" / przebieg):
        if d.is_dir():
            return d
    raise FileNotFoundError(f"brak przebiegu źródłowego {przebieg}")


def karta_biegu(src: Path, b: dict) -> dict:
    return bilans_cfd.karta_gazu(ROOT / OWNER_REL if b["karta"] is None else src / b["karta"])


def _rel_runs(p: Path) -> str:
    p = Path(p).resolve()
    for base in (ROOT / "runs", ROOT):
        try:
            return p.relative_to(base.resolve()).as_posix()
        except ValueError:
            pass
    return p.as_posix()


# ======================= przypadki błędne (kopie K06.1) =======================
PLIKI_KOPII = ("system/controlDict", "constant/polyMesh/boundary", bilans_cfd.SERIA_MASY, bilans_cfd.SERIA_SREDNICH)


def kopia_przypadku(src: Path, dst: Path) -> Path:
    """Kopia plików czytanych przez bilans (bez siatki i logów)."""
    for rel in PLIKI_KOPII + tuple(f"0/{f}" for f in ("V", "p", "T", "U")):
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, dst / rel)
    for c in bilans_cfd._chwile(src):
        if float(c) == 0.0:
            continue
        for f in ("p", "T", "U", "rho", "phi"):
            if (src / c / f).exists():
                (dst / c).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / c / f, dst / c / f)
    return dst


def _zmien_wiersz(path: Path, fn) -> None:
    """fn(t, kolumny) → nowe kolumny albo None (usuń wiersz); komentarze bez zmian."""
    L = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("#") or not ln.strip():
            L.append(ln)
            continue
        k = ln.split()
        w = fn(float(k[0]), [float(x) for x in k[1:]])
        if w is not None:
            L.append("\t".join([k[0]] + [repr(float(x)) for x in w]))
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def _x1(c: Path) -> str:
    _zmien_wiersz(c / bilans_cfd.SERIA_SREDNICH, lambda t, w: [w[0] + 10.0] + w[1:] if abs(t - 0.0555) < 1e-9 else w)
    return bilans_cfd.SERIA_SREDNICH


def _x2(c: Path) -> str:
    _zmien_wiersz(c / bilans_cfd.SERIA_MASY, lambda t, w: [w[0] * 1.01] if t >= 0.07 - 1e-9 else w)
    return bilans_cfd.SERIA_MASY


def _x3(c: Path) -> str:
    import re
    f = c / "0.05" / "phi"
    nf = bilans_cfd.czytaj_boundary(c / "constant/polyMesh/boundary")["panel_x_max"]["nFaces"]
    s = f.read_text(encoding="utf-8")
    m = re.search(r"(panel_x_max\s*\{[^{}]*?value\s+)uniform\s+[^;\s]+(\s*;)", s)
    f.write_text(s[:m.start()] + m.group(1) + f"uniform {0.2 / nf!r}" + m.group(2) + s[m.end():], encoding="utf-8", newline="\n")
    return "0.05/phi"


def _x4(c: Path) -> str:
    import re
    f = c / "0.05" / "T"
    s = f.read_text(encoding="utf-8")
    m = re.search(r"panel_x_max\s*\{[^{}]*\}", s)
    f.write_text(s[:m.start()] + "panel_x_max\n    {\n        type            fixedValue;\n        value           uniform 300;\n    }" + s[m.end():],
                 encoding="utf-8", newline="\n")
    return "0.05/T"


def _x5(c: Path) -> str:
    _zmien_wiersz(c / bilans_cfd.SERIA_MASY, lambda t, w: None if 0.0500 + 1e-9 < t < 0.0510 + 1e-9 else w)
    return bilans_cfd.SERIA_MASY


def _x6(c: Path) -> str:
    (c / bilans_cfd.SERIA_SREDNICH).unlink()
    return bilans_cfd.SERIA_SREDNICH


PRZYPADKI = {
    "X1": ("skok +10 Pa w volAverage(p) w t = 0,0555 s (między zapisami)", _x1, "FAIL", "E_BILANS"),
    "X2": ("masa ×1,01 od t = 0,07 s", _x2, "FAIL", "E_BILANS_MASY"),
    "X3": ("φ na panel_x_max, Σ 0,2 kg/s w chwili 0,05 s", _x3, "FAIL", "E_BILANS_MASY"),
    "X4": ("T na panel_x_max fixedValue 300 K w chwili 0,05 s", _x4, "BLOCKED", "E_STRUMIEN_NIEZNANY"),
    "X5": ("usunięte 10 wierszy serii masy (0,0501–0,051 s)", _x5, "BLOCKED", "E_CIAGLOSC"),
    "X6": ("brak serii srednie (volAverage)", _x6, "BLOCKED", "E_BRAK_DANYCH"),
}


def przypadki_bledne(out: Path | None, src_case: Path, karta: dict) -> dict:
    """X1–X6 na kopiach K06.1 w katalogu tymczasowym; gdy out podany, zmienione pliki i wyniki trafiają do out/bledne/Xk/."""
    wyn = {}
    for x, (opis, fn, ocz_status, ocz_kod) in PRZYPADKI.items():
        with tempfile.TemporaryDirectory() as td:
            c = kopia_przypadku(src_case, Path(td) / "case")
            rel = fn(c)
            r = bilans_cfd.bilans(c, karta)
            w = {"opis": opis, "plik": rel, "status": r["status"], "kod": r["kod"], "powod": r.get("powod"),
                 "oczekiwane": {"status": ocz_status, "kod": ocz_kod}, "max_rm": r.get("max_rm"), "t_max_rm_s": r.get("t_max_rm_s"),
                 "max_re": r.get("max_re"), "t_max_re_s": r.get("t_max_re_s")}
            if x == "X1":
                chw = [f"{0.01 * k:.2f}".rstrip("0").rstrip(".") for k in range(1, 11)]
                ep = verify.energia_pol(c, karta["gamma"], karta["R"], karta["power_csv"], karta["kp"], chw, limit_e=bilans_cfd.LIMIT_E)
                w["tylko_zapisy"] = {"funkcja": "verify.energia_pol", "chwile": chw, "status": ep["status"], "e_max": ep["e_max"]}
                i = int(np.argmin(np.abs(r["serie"]["t_s"] - 0.0555)))
                w["re_w_0_0555"] = float(r["serie"]["re"][i])
            if out is not None:
                d = Path(out) / "bledne" / x
                d.mkdir(parents=True, exist_ok=True)
                if (c / rel).exists():
                    shutil.copyfile(c / rel, d / Path(rel).name)
                (d / "wynik.json").write_text(json.dumps(_jsonable(w), indent=1, ensure_ascii=False), encoding="utf-8")
            wyn[x] = w
    return wyn


# ======================= przebieg =======================
def _bez_serii(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("serie", "pliki")}


def run(runs: Path, run_id: str | None = None, dev: bool = False) -> Path:
    t0 = dt.datetime.now().astimezone()
    kod = code_hash()
    run_id = run_id or f"K06.5{'-DEV' if dev else ''}-{t0:%Y%m%dT%H%M%S}-{kod[:8]}"
    out = Path(runs) / run_id
    out.mkdir(parents=True, exist_ok=False)
    res = {"run_id": run_id, "stage": "K06", "increment": "K06.5 T08 bilans masy i energii przez cały bieg CFD (TECH, V1)",
           "rodzaj": "DEV" if dev else "TECH", "started": t0.isoformat(), "code_sha256": kod, "env": env_versions(),
           "spec": {"file": SPEC_REL, "sha256": sha256_file(ROOT / SPEC_REL)},
           "wejscia_sha256": {OWNER_REL: sha256_file(ROOT / OWNER_REL),
                              "inputs/startowe/models/REF-BOX/power.csv": sha256_file(ROOT / "inputs/startowe/models/REF-BOX/power.csv")},
           "command": " ".join([Path(sys.executable).name, "-X utf8 -m arcflash.k06_5"] + sys.argv[1:]),
           "limity": {"rm": bilans_cfd.LIMIT_M, "re": bilans_cfd.LIMIT_E}, "przebiegi_zrodlowe": [PRZEBIEG_K061, PRZEBIEG_K062]}
    biegi, zrodla, wiersze = {}, {}, []
    for b in BIEGI:
        src = katalog_przebiegu(out, b["przebieg"])
        case = src / b["case"]
        karta = karta_biegu(src, b)
        r = bilans_cfd.bilans(case, karta)
        for p in r.get("pliki", []):
            zrodla[_rel_runs(p)] = sha256_file(Path(p))
        biegi[b["id"]] = {"przebieg": b["przebieg"], "case": b["case"], "karta": b["karta"] or OWNER_REL, **_bez_serii(r)}
        if "serie" in r:
            s = r["serie"]
            for i in range(len(s["t_s"])):
                wiersze.append([b["id"], i + 1] + [float(s[k][i]) for k in ("t_s", "m_kg", "Rm_kg", "rm", "E_w_J", "Q_in_J", "Q_b_J", "Re_J", "re")])
    res["biegi"] = biegi
    res["zrodla_sha256"] = zrodla
    with open(out / "bilans.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# run_id={run_id};nosnik=serie co krok solvera (volIntegrate rho, volAverage p) + pola chwil zapisu;rm=|Rm|/m0;re=|Re|/E_skala\n")
        f.write(",".join(KOL) + "\n")
        for w in wiersze:
            f.write(",".join([w[0], str(w[1])] + [repr(x) for x in w[2:]]) + "\n")
    # W: skróty plików czytanych teraz = manifest przebiegu źródłowego (pliki_sha256), jeżeli plik tam jest
    zgod = {"zgodne": 0, "rozne": [], "poza_manifestem": 0}
    for przebieg in (PRZEBIEG_K061, PRZEBIEG_K062):
        man = json.loads((katalog_przebiegu(out, przebieg) / "results.json").read_text(encoding="utf-8")).get("pliki_sha256", {})
        for k, h in zrodla.items():
            if k.startswith(przebieg + "/"):
                rel = k[len(przebieg) + 1:]
                if rel not in man:
                    zgod["poza_manifestem"] += 1
                elif man[rel] == h:
                    zgod["zgodne"] += 1
                else:
                    zgod["rozne"].append(k)
    res["manifesty_zrodel"] = zgod
    if not dev:
        res["bledne"] = przypadki_bledne(out, katalog_przebiegu(out, PRZEBIEG_K061) / "cfd/case", karta_biegu(None, BIEGI[0]))
    st = [v["status"] for v in biegi.values()]
    res["ocena_biegow"] = "FAIL" if "FAIL" in st else ("BLOCKED" if "BLOCKED" in st else "PASS")
    try:
        _plot(out, biegi, wiersze)
    except Exception as ex:  # wykres nie jest kryterium
        res["wykres_blad"] = repr(ex)
    res["pliki_sha256"] = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
    res["finished"] = dt.datetime.now().astimezone().isoformat()
    (out / "results.json").write_text(json.dumps(_jsonable(res), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def _plot(out: Path, biegi: dict, wiersze: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    for bid in biegi:
        w = [x for x in wiersze if x[0] == bid]
        if not w:
            continue
        t = np.array([x[2] for x in w])
        sk = 1e3 if bid.startswith("K06.2") else 1.0
        a = ax[0] if bid == "K06.1" else ax[1]
        a.semilogy(t * sk, np.maximum([x[5] for x in w], 1e-18), label=f"{bid} rₘ")
        a.semilogy(t * sk, np.maximum([x[10] for x in w], 1e-18), "--", label=f"{bid} rₑ")
    for a, xl in ((ax[0], "t [s]"), (ax[1], "t [ms]")):
        a.axhline(bilans_cfd.LIMIT_M, color="k", lw=0.8, ls=":")
        a.axhline(bilans_cfd.LIMIT_E, color="r", lw=0.8, ls=":")
        a.set_xlabel(xl)
        a.set_ylabel("reszta względna")
        a.legend(fontsize=6, loc="lower right", ncol=2)
        a.grid(alpha=0.3)
    ax[0].set_title("K06.1 (1000 W 0–0,1 s, potem bez źródła); limity 0,5% / 2%")
    ax[1].set_title("K06.2 impuls 0–2 ms, 7 biegów co krok")
    h3 = [(b, v) for b, v in biegi.items() if b.startswith("K06.2/h3") and "max_re" in v]
    if h3:
        dts = np.array([v["dt_s"] for _, v in h3])
        re_ = np.array([v["max_re"] for _, v in h3])
        ax[2].loglog(dts * 1e6, re_, "o-", label="max rₑ (h3)")
        ax[2].loglog(dts * 1e6, re_[0] * dts / dts[0], "k:", label="rząd 1")
        ax[2].axhline(bilans_cfd.LIMIT_E, color="r", lw=0.8, ls=":", label="limit 2%")
        ax[2].set_xlabel("Δt [µs]")
        ax[2].set_ylabel("max rₑ")
        ax[2].legend(fontsize=7)
        ax[2].grid(alpha=0.3, which="both")
        ax[2].set_title("rₑ w szczycie impulsu a krok czasu")
    fig.suptitle("K06.5 T08: bilans masy i energii co krok solvera (TECH, niewalidowany, V1)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "K06_5_bilans.png", dpi=110)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args(argv)
    print(run(Path(a.runs), dev=a.dev))
    return 0


if __name__ == "__main__":
    sys.exit(main())
