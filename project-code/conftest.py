import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs" / "startowe"


def pytest_addoption(parser):
    parser.addoption("--run-dir", default=None, help="ocenić istniejący przebieg K00 zamiast uruchamiać nowy")
    _k01_addoption(parser)


@pytest.fixture(scope="session")
def oracles():
    # Warstwa testowa: jedyne miejsce odczytu jawnych wzorców.
    return json.loads((INPUTS / "reference" / "technical-oracles.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k00_run(request, tmp_path_factory):
    rd = request.config.getoption("--run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k00 import run
        out = run(INPUTS, "models/REF-BOX/case.json", tmp_path_factory.mktemp("runs"))
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    return out, res


def _k01_addoption(parser):
    parser.addoption("--k01-run-dir", default=None, help="ocenić istniejący przebieg K01 zamiast uruchamiać nowy")
    parser.addoption("--k013-run-dir", default=None, help="ocenić istniejący przebieg K01.3")
    parser.addoption("--k014-run-dir", default=None, help="ocenić istniejący przebieg K01.4")
    parser.addoption("--k021-run-dir", default=None, help="ocenić istniejący przebieg K02.1")
    parser.addoption("--k022-run-dir", default=None, help="ocenić istniejący przebieg K02.2")
    parser.addoption("--k023-run-dir", default=None, help="ocenić istniejący przebieg K02.3")
    parser.addoption("--k024-run-dir", default=None, help="ocenić istniejący przebieg K02.4")
    parser.addoption("--k025-run-dir", default=None, help="ocenić istniejący przebieg K02.5")
    parser.addoption("--k026-run-dir", default=None, help="ocenić istniejący przebieg K02.6")
    parser.addoption("--k027-run-dir", default=None, help="ocenić istniejący przebieg K02.7")
    parser.addoption("--k028-run-dir", default=None, help="ocenić istniejący przebieg K02.8 (T29, wymaga WSL przy świeżym)")
    parser.addoption("--k031-run-dir", default=None, help="ocenić istniejący przebieg K03.1 (T33)")
    parser.addoption("--k032-run-dir", default=None, help="ocenić istniejący przebieg K03.2 (T05)")
    parser.addoption("--k033-run-dir", default=None, help="ocenić istniejący przebieg K03.3 (T40)")
    parser.addoption("--k041-run-dir", default=None, help="ocenić istniejący przebieg K04.1 (T03, T39)")
    parser.addoption("--k042-run-dir", default=None, help="ocenić istniejący przebieg K04.2 (T07, T54 0D, T08, T19, T18)")
    parser.addoption("--k043-run-dir", default=None, help="ocenić istniejący przebieg K04.3 (T42 REF-PAIR)")
    parser.addoption("--k051-run-dir", default=None, help="ocenić istniejący przebieg K05.1 (T41; świeży wymaga WSL z OpenFOAM)")
    parser.addoption("--k052-run-dir", default=None, help="ocenić istniejący przebieg K05.2 (T06; świeży wymaga WSL z OpenFOAM)")
    parser.addoption("--k053-run-dir", default=None, help="ocenić istniejący przebieg K05.3 (T02, T37, U6; świeży wymaga WSL z OpenFOAM)")
    parser.addoption("--k054-run-dir", default=None, help="ocenić istniejący przebieg K05.4 (T04, T38; świeży wymaga WSL z OpenFOAM i ccx)")
    parser.addoption("--k061-run-dir", default=None, help="ocenić istniejący przebieg K06.1 (T43, T07, T54, T32; świeży wymaga WSL z OpenFOAM)")
    parser.addoption("--k062-run-dir", default=None, help="ocenić istniejący przebieg K06.2 (T09; świeży wymaga WSL z OpenFOAM, ok. 25 min)")
    parser.addoption("--k063-run-dir", default=None, help="ocenić istniejący przebieg K06.3 (T30; świeży wymaga WSL z OpenFOAM, ok. 3 min)")
    parser.addoption("--k064-run-dir", default=None, help="ocenić istniejący przebieg K06.4 (T16, T47; świeży wymaga WSL z VTK oraz zapisanych przebiegów K06.3 i K04.2)")
    parser.addoption("--k065-run-dir", default=None, help="ocenić istniejący przebieg K06.5 (T08; świeży wymaga zapisanych przebiegów K06.1 i K06.2, ok. 10 s)")
    parser.addoption("--k066-run-dir", default=None, help="ocenić istniejący przebieg K06.6 (stała gazowa solvera, energia_pol; świeży: 2 krótkie biegi solvera, ok. 15 s)")
    parser.addoption("--k071-run-dir", default=None, help="ocenić istniejący przebieg K07.1 (T21, T49 TECH: menedżer kalibracji M16 na syntetycznym CAL; świeży ok. 15 s)")
    parser.addoption("--k111-run-dir", default=None, help="ocenić istniejący przebieg K11.1 (T51 TECH: rama oceny M18, tablica werdyktów z U95, etykieta NUM; świeży ok. 2 s)")
    parser.addoption("--k112-run-dir", default=None, help="ocenić istniejący przebieg K11.2 (T22 TECH: metryki M18 pik, impuls, NRMSE osobno z U95 i skalą ≈0; świeży ok. 5 s)")
    parser.addoption("--k113-run-dir", default=None, help="ocenić istniejący przebieg K11.3 (T23 TECH: czas pierwszego przekroczenia kąta w M18, max(2 ms, 2 okresy), U95; świeży ok. 5 s)")
    parser.addoption("--k015-run-dir", default=None, help="ocenić istniejący przebieg K01.5 (T35 TECH: narzędzie digitalizacji krzywych z PDF, A wektor i B raster, wzorzec syntetyczny; świeży ok. 15 s)")
    parser.addoption("--k016-run-dir", default=None, help="ocenić istniejący przebieg K01.6 (T35 TECH: rozszerzenia narzędzia digitalizacji dla struktury rysunków Li, wzorzec L1/L2; świeży ok. 30 s)")
    parser.addoption("--k017-run-dir", default=None, help="ocenić istniejący przebieg K01.7 (T35: kanały Li E1/E2 z PDF publikacji; świeży ok. 3 min)")
    parser.addoption("--k018-run-dir", default=None, help="ocenić istniejący przebieg K01.8 (T35: krzywa 'Calculated' rys. 14 Li, symulacja autorów; świeży ok. 10 s)")
    parser.addoption("--k034-run-dir", default=None, help="ocenić istniejący przebieg K03.4 (T35 diagnoza T05/T33: moc i energia łuku Li E1/E2; świeży ok. 5 s)")
    parser.addoption("--k044-run-dir", default=None, help="ocenić istniejący przebieg K04.4 (T07: 0D zbiornika Li E1 z mocy K03.4; świeży ok. 6 s)")
    parser.addoption("--k067-run-dir", default=None, help="ocenić istniejący przebieg K06.7 (T07+T16+T47: CFD zbiornika Li E1 z mocy K03.4; świeży ok. 11 min)")
    parser.addoption("--k068-run-dir", default=None, help="ocenić istniejący przebieg K06.8 (T09 sondy Li E1 + składniki U95 modelu; świeży ok. 30 min)")
    parser.addoption("--k069-run-dir", default=None, help="ocenić istniejący przebieg K06.9 (składniki U95 referencji Li E1 NUM/EXP, E2 EXP; świeży ok. 5 s)")
    parser.addoption("--k072-run-dir", default=None, help="ocenić istniejący przebieg K07.2 (T21, T49: CAL kₚ na Li E1 NUM w CFD, sonda S5; świeży = tryb atrapy bez CFD, ok. 1 min)")
    parser.addoption("--k083-run-dir", default=None, help="ocenić istniejący przebieg K08.3 (T35: rekord mocy E3 Tanaka rys. 2, reguła strefy R-E3-4; świeży ok. 1 min)")
    parser.addoption("--k083b-run-dir", default=None, help="ocenić istniejący przebieg K08.3b (T35: naprawa ekstrakcji rys. 2, R-E3-4 v2; świeży ok. 20 s)")
    parser.addoption("--k083d-run-dir", default=None, help="ocenić istniejący przebieg K08.3d (T35: kreski linii zera w B, rekord na pełnym oknie; świeży ok. 20 s)")
    parser.addoption("--k151-run-dir", default=None, help="ocenić istniejący przebieg K15.1 (T35, A03: kwalifikacja źródeł V3 S08 i S04; świeży ok. 30 s)")
    parser.addoption("--k152a-run-dir", default=None, help="ocenić istniejący przebieg K15.2a (T36: karta demo V3, geometria OCC; świeży ok. 15 s)")
    parser.addoption("--k152b-run-dir", default=None, help="ocenić istniejący przebieg K15.2b (T02, T37: siatki CFD i FEA V3 z mesh_id; świeży wymaga WSL OpenFOAM)")
    parser.addoption("--k153a-run-dir", default=None, help="ocenić istniejący przebieg K15.3a (T08: CFD V3 ze scenariuszem mocy, klapa zamknięta; wymagany — przebieg CFD ok. 15 min, bez trybu świeżego)")
    parser.addoption("--k153b-run-dir", default=None, help="ocenić istniejący przebieg K15.3b (T12, T08: klapa M11/M12 w CFD V3; wymagany — przebieg CFD ok. 3,6 h, bez trybu świeżego)")
    parser.addoption("--k153cs-run-dir", default=None, help="ocenić istniejący przebieg K15.3cs (siatki i biegi T09 V3; wymagany — biegi CFD ok. 4,2 h, roboczy ok. 0,6 h, bez trybu świeżego)")
    parser.addoption("--k153c-run-dir", default=None, help="ocenić istniejący przebieg K15.3c (T16, T47, T09 V3: ocena bez solvera na K15.3b i K15.3cs; wymagany razem z --k153cs-run-dir)")
    parser.addoption("--k154a-run-dir", default=None, help="ocenić istniejący przebieg K15.4a (T45, T13, T46 V3: panel w CCX dynamicznie; wymagany — biegi CCX ok. 20 min, roboczy ok. 5 min, bez trybu świeżego)")
    parser.addoption("--k154b-run-dir", default=None, help="ocenić istniejący przebieg K15.4b (T09 u_max panelu V3 po siatce FEA i kroku czasu, H2 ΔV/V; wymagany — 5 biegów CCX ok. 1,3 h, roboczy ok. 0,2 h, bez trybu świeżego)")
    parser.addoption("--k155-run-dir", default=None, help="ocenić istniejący przebieg K15.5 (T22, T24, T25 V3 przez M18 jako BLOCKED z przyczyną, T51 V3; bez solvera; świeży w katalogu tymczasowym ok. 5 s)")
    parser.addoption("--k171-run-dir", default=None, help="ocenić istniejący przebieg K17.1 (C4: T19, T28, T53, raport pracy AI; bez solvera; świeży ok. 1 min)")
    parser.addoption("--k156a-run-dir", default=None, help="ocenić istniejący przebieg K15.6a (C5: geometria i siatki, T02, T37; świeży ok. 70 s, wymaga WSL OpenFOAM)")
    parser.addoption("--k156a2-run-dir", default=None, help="ocenić istniejący przebieg K15.6a2 (C5: siatka S2, krok 5 µs; T02, T37; świeży ok. 100 s, wymaga WSL OpenFOAM)")
    parser.addoption("--k156bs-run-dir", default=None, help="przebieg K15.6bs (C5: bieg CFD z polami co 1 ms; kilka godzin, bez trybu świeżego)")
    parser.addoption("--k156b-run-dir", default=None, help="ocenić istniejący przebieg K15.6b (C5: T08, T16; świeży = ponowna ocena K15.6bs bez solvera)")
    parser.addoption("--k156d-run-dir", default=None, help="ocenić istniejący przebieg K15.6d (C5: film; świeży = render i MP4 z --k156b-run-dir i --k156c-run-dir, na danych próby 10 ms ok. 7 min)")
    parser.addoption("--k156c-run-dir",default=None, help="ocenić istniejący przebieg K15.6c (C5: panel plastycznie; świeży = CalculiX ok. 15 min od --k156b-run-dir)")
    parser.addoption("--k172-run-dir", default=None, help="ocenić istniejący przebieg K17.2 (C4: końcowe wydanie raportu wyników; bez solvera; świeży ok. 15 s)")
    parser.addoption("--k145-run-dir", default=None, help="ocenić istniejący przebieg K14.5 (film 3D V3 albo C5; świeży = skrót 8 chwil przypadku --k145-przypadek)")
    parser.addoption("--k145-V3-run-dir", default=None, help="K14.5: zapisany film 3D V3 (regresja; razem z --k145-C5-run-dir testy biegną na obu)")
    parser.addoption("--k145-C5-run-dir", default=None, help="K14.5: zapisany film 3D C5")
    parser.addoption("--k145-przypadek", default="C5", help="K14.5: przypadek świeżego skrótu (V3 albo C5)")
    parser.addoption("--k144-run-dir", default=None, help="ocenić istniejący przebieg K14.4 (C3: raport wyników, T52, T28; bez solvera; świeży ok. 5 s)")
    parser.addoption("--k155b-run-dir", default=None, help="ocenić istniejący przebieg K15.5b (bramka C2: plik blokad v2, klasyfikacja pól kart, dane sceny V3, audyt; bez solvera; świeży w katalogu tymczasowym ok. 30 s)")
    parser.addoption("--k084p-run-dir", default=None, help="ocenić istniejący przebieg K08.4p (P11 etap P: predykcja E3 zamrożonym modelem; świeży = atrapa bez solvera, ok. 1,5 min)")
    parser.addoption("--k084a-run-dir", default=None, help="ocenić istniejący przebieg K08.4a (P11a, T08: zmiana konfiguracji CFD B → B′ i detektor niedobić; wymagany — przebieg CFD ok. 10 min, bez trybu świeżego)")
    parser.addoption("--k084-run-dir", default=None, help="ocenić istniejący przebieg K08.4 (P11 etap O: digitalizacja ΔPRE i ocena T22/T51; świeży wymaga --k084p-run-dir)")
    parser.addoption("--k082-run-dir", default=None, help="ocenić istniejący przebieg K08.2 (T35, T02: zamrożenie przed E3, S07, karta E3 Tanaka i geometria; świeży ok. 10 s)")
    parser.addoption("--k081-run-dir", default=None, help="ocenić istniejący przebieg K08.1 (T22, T51: zamrożony model wobec pomiaru Li E1 EXP i E2 DEV przez M18; świeży = tryb atrapy bez CFD, ok. 25 s)")
    parser.addoption("--k114-run-dir",default=None, help="ocenić istniejący przebieg K11.4 (T22 TECH, czujnik względny: Δp = p − p_ref(t) w M18; świeży ok. 15 s)")
    parser.addoption("--k091-run-dir", default=None, help="ocenić istniejący przebieg K09.1 (T10, T31 0D, T42 V2, T08 V2 0D; świeży ok. 10 s)")
    parser.addoption("--k092-run-dir", default=None, help="ocenić istniejący przebieg K09.2 (T43 V2, T31 CFD, T08 CFD; świeży: 7 biegów sprzężonych OpenFOAM w WSL, ok. 15 min)")
    parser.addoption("--k101-run-dir", default=None, help="ocenić istniejący przebieg K10.1 (T11, T44, T45 V2, T12 V2 0D; świeży ok. 25 s)")
    parser.addoption("--k102-run-dir", default=None, help="ocenić istniejący przebieg K10.2 (T12 V2 CFD: klapa M11 w sprzężeniu z OpenFOAM; świeży ok. 20 min)")
    parser.addoption("--k121-run-dir", default=None, help="ocenić istniejący przebieg K12.1 (T45 V3, T13 przestrzenne: mapowanie M12 → *CLOAD M13; świeży ok. 10 s)")
    parser.addoption("--k122-run-dir", default=None, help="ocenić istniejący przebieg K12.2 (T13 impuls, T45 V3 czas i CCX: historia M12 → *AMPLITUDE M13 → CCX 2.22 w WSL; świeży ok. 30 s)")
    parser.addoption("--k123-run-dir", default=None, help="ocenić istniejący przebieg K12.3 (T54 V3 pełny transfer z pola K06.1, T39 w K12: para M04 → M10 → M12 → M13 → CCX 2.22 w WSL; świeży ok. 45 s)")
    parser.addoption("--k131-run-dir", default=None, help="ocenić istniejący przebieg K13.1 (T14 wspornik sprężysty: M05 → M13 → CCX 2.22 w WSL, statyka i częstość; świeży ok. 20 s)")
    parser.addoption("--k132-run-dir", default=None, help="ocenić istniejący przebieg K13.2 (T15 pręt idealnie sprężysto-plastyczny, pełen cykl: M05 *PLASTIC → M13 → CCX 2.22 w WSL; świeży ok. 30 s)")
    parser.addoption("--k133-run-dir", default=None, help="ocenić istniejący przebieg K13.3 (T46 adapter konstrukcji: dwie fazy CCX z restartem, FRD → VTU/PVD z indeksem, VTK; świeży ok. 5 min)")
    parser.addoption("--k134-run-dir", default=None, help="ocenić istniejący przebieg K13.4 (T14 panel, T46 panel: płyta S4 FEA_S pod obciążeniem T54 z K06.1, CCX 2.22 statyka w krokach i częstość, eksport VTU/PVD; świeży ok. 1,5 min)")
    parser.addoption("--k142-run-dir", default=None, help="ocenić istniejący przebieg K14.2 (T48, T16, T47 V3: synchronizacja widoków K15.3b P1, K15.3c, K15.4a na wspólnym zegarze, wykres z CSV; świeży ok. 0,5–2 min, ok. 217 MB, czyta odebrane przebiegi z ARCFLASH_RUNS albo runs/)")
    parser.addoption("--k143a-run-dir", default=None, help="ocenić istniejący przebieg K14.3a (C2a: bieg P1 V3 z polami co 1 ms po regule narzutu, T19 P1; świeży: okno robocze 1 ms w WSL, ok. 3 min, czyta odebrany K15.3b z runs/)")
    parser.addoption("--k143b-run-dir", default=None, help="ocenić istniejący przebieg K14.3b (C2b: klatka statyczna sceny V3 z kompletem wykresów, T17/T48; świeży: run(dev=True) do katalogu tymczasowego, ok. 30–60 min z przypadkami X i T48-P, pvbatch w WSL, czyta odebrane przebiegi z runs/)")
    parser.addoption("--k143c-run-dir", default=None, help="ocenić istniejący przebieg K14.3c (moduł zmieniony w C2d/K14.3d: film końcowy V3, plansze 1–4, ujęcia przekrój/ukos/góra, teksty EN, A1–A4, trzy MP4, PVSM/VTU, T17/T48; świeży: run(dev=True, test=True) — okno 0,049–0,051 s, plansze 0,2 s, z przypadkami X i T48-P, pvbatch i ffprobe w WSL, ffmpeg Windows, czyta odebrane przebiegi z runs/)")
    parser.addoption("--k141-run-dir", default=None, help="ocenić istniejący przebieg K14.1 (T48, T17 TECH: synchronizacja widoków K06.1, K12.3, K13.4 na wspólnym zegarze, wykres z CSV; świeży ok. 40 s, czyta odebrane przebiegi z ARCFLASH_RUNS albo runs/)")
    parser.addoption("--wiz010-run-dir", default=None, help="ocenić istniejący przebieg WIZ-01.0 (świeży wymaga WSL z ParaView 6.2.1 i ffmpeg)")
    parser.addoption("--wiz011-run-dir", default=None, help="ocenić istniejący przebieg WIZ-01.1 (świeży wymaga WSL z ParaView 6.2.1 i zapisanego przebiegu K06.2, ok. 1 min)")
    parser.addoption("--wiz012c-run-dir", default=None, help="ocenić istniejący przebieg WIZ-01.2c (świeży wymaga WSL z ParaView 6.2.1 i odebranego przebiegu WIZ-01.2b, ok. 3 min)")
    parser.addoption("--wiz012b-run-dir", default=None, help="ocenić istniejący przebieg WIZ-01.2b (świeży: bieg OpenFOAM w WSL z gęstym zapisem, ok. 5 min, 1,1 GB)")
    parser.addoption("--wiz012-run-dir", default=None, help="ocenić istniejący przebieg WIZ-01.2 (świeży wymaga WSL z ParaView 6.2.1, zapisanych przebiegów K06.2 i WIZ-01.1, ok. 1 min)")


@pytest.fixture(scope="session")
def k01_run(request, tmp_path_factory):
    rd = request.config.getoption("--k01-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k01 import run
        out = run(INPUTS, tmp_path_factory.mktemp("runs"))
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    return out, res


@pytest.fixture(scope="session")
def k013_run(request, tmp_path_factory):
    rd = request.config.getoption("--k013-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k01_3 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k014_run(request, tmp_path_factory):
    rd = request.config.getoption("--k014-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k01_4 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k021_run(request, tmp_path_factory):
    rd = request.config.getoption("--k021-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k02_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k022_run(request, tmp_path_factory):
    rd = request.config.getoption("--k022-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k02_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k023_run(request, tmp_path_factory):
    rd = request.config.getoption("--k023-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k02_3 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k024_run(request, tmp_path_factory):
    rd = request.config.getoption("--k024-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k02_4 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k025_run(request, tmp_path_factory):
    rd = request.config.getoption("--k025-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k02_5 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k026_run(request, tmp_path_factory):
    rd = request.config.getoption("--k026-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k02_6 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k027_run(request, tmp_path_factory):
    rd = request.config.getoption("--k027-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k02_7 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k028_run(request, tmp_path_factory):
    rd = request.config.getoption("--k028-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k02_8 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k031_run(request, tmp_path_factory):
    rd = request.config.getoption("--k031-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k03_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k032_run(request, tmp_path_factory):
    rd = request.config.getoption("--k032-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k03_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k033_run(request, tmp_path_factory):
    rd = request.config.getoption("--k033-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k03_3 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k041_run(request, tmp_path_factory):
    rd = request.config.getoption("--k041-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k04_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k042_run(request, tmp_path_factory):
    rd = request.config.getoption("--k042-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k04_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k043_run(request, tmp_path_factory):
    rd = request.config.getoption("--k043-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k04_3 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k051_run(request, tmp_path_factory):
    rd = request.config.getoption("--k051-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k05_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k052_run(request, tmp_path_factory):
    rd = request.config.getoption("--k052-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k05_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k053_run(request, tmp_path_factory):
    rd = request.config.getoption("--k053-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k05_3 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k054_run(request, tmp_path_factory):
    rd = request.config.getoption("--k054-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k05_4 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k061_run(request, tmp_path_factory):
    rd = request.config.getoption("--k061-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k06_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def wiz010_run(request, tmp_path_factory):
    rd = request.config.getoption("--wiz010-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.wiz01_0 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k062_run(request, tmp_path_factory):
    rd = request.config.getoption("--k062-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k06_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k063_run(request, tmp_path_factory):
    rd = request.config.getoption("--k063-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k06_3 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k064_run(request, tmp_path_factory):
    rd = request.config.getoption("--k064-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k06_4 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k065_run(request, tmp_path_factory):
    rd = request.config.getoption("--k065-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k06_5 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k066_run(request, tmp_path_factory):
    rd = request.config.getoption("--k066-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k06_6 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k091_run(request, tmp_path_factory):
    rd = request.config.getoption("--k091-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k09_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k071_run(request, tmp_path_factory):
    rd = request.config.getoption("--k071-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K07.1: {out}")
    else:
        from arcflash.k07_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k111_run(request, tmp_path_factory):
    rd = request.config.getoption("--k111-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K11.1: {out}")
    else:
        from arcflash.k11_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k112_run(request, tmp_path_factory):
    rd = request.config.getoption("--k112-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K11.2: {out}")
    else:
        from arcflash.k11_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k113_run(request, tmp_path_factory):
    rd = request.config.getoption("--k113-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K11.3: {out}")
    else:
        from arcflash.k11_3 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k015_run(request, tmp_path_factory):
    rd = request.config.getoption("--k015-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K01.5: {out}")
    else:
        from arcflash.k01_5 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k016_run(request, tmp_path_factory):
    rd = request.config.getoption("--k016-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K01.6: {out}")
    else:
        from arcflash.k01_6 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k017_run(request, tmp_path_factory):
    rd = request.config.getoption("--k017-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K01.7: {out}")
    else:
        from arcflash.k01_7 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k018_run(request, tmp_path_factory):
    rd = request.config.getoption("--k018-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K01.8: {out}")
    else:
        from arcflash.k01_8 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k034_run(request, tmp_path_factory):
    rd = request.config.getoption("--k034-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K03.4: {out}")
    else:
        from arcflash.k03_4 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k044_run(request, tmp_path_factory):
    rd = request.config.getoption("--k044-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K04.4: {out}")
    else:
        from arcflash.k04_4 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k067_run(request, tmp_path_factory):
    rd = request.config.getoption("--k067-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K06.7: {out}")
    else:
        from arcflash.k06_7 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k068_run(request, tmp_path_factory):
    rd = request.config.getoption("--k068-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K06.8: {out}")
    else:
        from arcflash.k06_8 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k069_run(request, tmp_path_factory):
    rd = request.config.getoption("--k069-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K06.9: {out}")
    else:
        from arcflash.k06_9 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k072_run(request, tmp_path_factory):
    rd = request.config.getoption("--k072-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K07.2: {out}")
    else:
        from arcflash.k07_2 import run
        out = run(tmp_path_factory.mktemp("runs"), "atrapa")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k081_run(request, tmp_path_factory):
    rd = request.config.getoption("--k081-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K08.1: {out}")
    else:
        from arcflash.k08_1 import run
        out = run(tmp_path_factory.mktemp("runs"), "atrapa")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k082_run(request, tmp_path_factory):
    rd = request.config.getoption("--k082-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K08.2: {out}")
    else:
        from arcflash.k08_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k083_run(request, tmp_path_factory):
    rd = request.config.getoption("--k083-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K08.3: {out}")
    else:
        from arcflash.k08_3 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k083b_run(request, tmp_path_factory):
    rd = request.config.getoption("--k083b-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K08.3b: {out}")
    else:
        from arcflash.k08_3b import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k151_run(request, tmp_path_factory):
    rd = request.config.getoption("--k151-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K15.1: {out}")
    else:
        from arcflash.k15_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k152a_run(request, tmp_path_factory):
    rd = request.config.getoption("--k152a-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K15.2a: {out}")
    else:
        from arcflash.k15_2a import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k152b_run(request, tmp_path_factory):
    rd = request.config.getoption("--k152b-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K15.2b: {out}")
    else:
        from arcflash.k15_2b import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k084p_run(request, tmp_path_factory):
    rd = request.config.getoption("--k084p-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K08.4p: {out}")
    else:
        from arcflash.k08_4p import run
        out = run(tmp_path_factory.mktemp("runs"), "atrapa")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k153a_run(request):
    rd = request.config.getoption("--k153a-run-dir")
    if not rd:
        pytest.fail("K15.3a: podaj --k153a-run-dir (przebieg CFD V3: B′ 0–0,1 s i detektor B 0–0,02 s; ok. 15 min solvera)")
    out = Path(rd)
    if not (out / "results.json").is_file():
        pytest.fail(f"brak przebiegu K15.3a: {out}")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k153b_run(request):
    rd = request.config.getoption("--k153b-run-dir")
    if not rd:
        pytest.fail("K15.3b: podaj --k153b-run-dir (przebieg CFD V3 z klapą: P1, P2, P1s; ok. 3,6 h solvera)")
    out = Path(rd)
    if not (out / "results.json").is_file():
        pytest.fail(f"brak przebiegu K15.3b: {out}")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k153cs_run(request):
    rd = request.config.getoption("--k153cs-run-dir")
    if not rd:
        pytest.fail("K15.3cs: podaj --k153cs-run-dir (siatki h0113, h008, h0057 i biegi H1, H3, T1, T3, H1p, H3p; ok. 4,2 h solvera)")
    out = Path(rd)
    if not (out / "results.json").is_file():
        pytest.fail(f"brak przebiegu K15.3cs: {out}")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k153c_run(request):
    rd = request.config.getoption("--k153c-run-dir")
    if not rd:
        pytest.fail("K15.3c: podaj --k153c-run-dir (ocena T16, T47, T09 na K15.3b i K15.3cs; bez solvera)")
    out = Path(rd)
    if not (out / "results.json").is_file():
        pytest.fail(f"brak przebiegu K15.3c: {out}")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k154a_run(request):
    rd = request.config.getoption("--k154a-run-dir")
    if not rd:
        pytest.fail("K15.4a: podaj --k154a-run-dir (panel V3 w CCX: M1, M2, R1, dynamika NLGEOM, X3; ok. 20 min CCX, roboczy ok. 5 min)")
    out = Path(rd)
    if not (out / "results.json").is_file():
        pytest.fail(f"brak przebiegu K15.4a: {out}")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k154b_run(request):
    rd = request.config.getoption("--k154b-run-dir")
    if not rd:
        pytest.fail("K15.4b: podaj --k154b-run-dir (T09 u_max panelu V3: 5 biegów CCX ok. 1,3 h, roboczy ok. 0,2 h; H2 ΔV/V)")
    out = Path(rd)
    if not (out / "results.json").is_file():
        pytest.fail(f"brak przebiegu K15.4b: {out}")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k155_run(request, tmp_path_factory):
    """K15.5: zapisany przebieg (--k155-run-dir) albo świeży w katalogu tymczasowym poza projektem (bez solvera, ok. 5 s)."""
    rd = request.config.getoption("--k155-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K15.5: {out}")
    else:
        from arcflash import k15_5
        out = k15_5.run(tmp_path_factory.mktemp("k155_zapis"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k155_swiezy(tmp_path_factory):
    """K15.5: zawsze świeży przebieg (test P: porównanie z zapisanym; przy mutacjach kodu wykonuje zmieniony kod)."""
    from arcflash import k15_5
    out = k15_5.run(tmp_path_factory.mktemp("k155_swiezy"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k155b_run(request, tmp_path_factory):
    """K15.5b: zapisany przebieg (--k155b-run-dir) albo świeży w katalogu tymczasowym poza projektem (bez solvera, ok. 30 s)."""
    rd = request.config.getoption("--k155b-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K15.5b: {out}")
    else:
        from arcflash import k15_5b
        out = k15_5b.run(tmp_path_factory.mktemp("k155b_zapis"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k155b_swiezy(tmp_path_factory):
    """K15.5b: zawsze świeży przebieg (test P; przy mutacjach kodu wykonuje zmieniony kod)."""
    from arcflash import k15_5b
    out = k15_5b.run(tmp_path_factory.mktemp("k155b_swiezy"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


def pytest_report_header(config):
    """Pochodzenie raportu testów K15.4b (uzupełnienie 1 spec. K15.4, U4 pkt 6) i K15.5: polecenie, run_id oraz sha256 kodu, testu
    i conftest. Nagłówek pytest jest drukowany bez -q."""
    import hashlib
    import sys
    linie = []
    for opt, etap, pliki in (("--k154b-run-dir", "K15.4b", ("arcflash/k15_4b.py", "tests/test_k15_4b.py", "conftest.py")),
                             ("--k155-run-dir", "K15.5", ("arcflash/k15_5.py", "tests/test_k15_5.py", "conftest.py")),
                             ("--k155b-run-dir", "K15.5b", ("arcflash/k15_5b.py", "arcflash/k15_5.py", "tests/test_k15_5b.py",
                                                            "conftest.py")),
                             ("--k142-run-dir", "K14.2", ("arcflash/k14_2.py", "tests/test_k14_2.py", "conftest.py")),
                             ("--k143b-run-dir", "K14.3b", ("arcflash/k14_3b.py", "arcflash/pv_k14_3b.py", "tests/test_k14_3b.py",
                                                            "conftest.py")),
                             ("--k143c-run-dir", "K14.3c", ("arcflash/k14_3c.py", "arcflash/pv_k14_3c.py", "arcflash/k14_3b.py",
                                                            "arcflash/pv_k14_3b.py", "tests/test_k14_3c.py", "conftest.py"))):
        rd = config.getoption(opt, default=None)
        if not rd:
            continue
        cmd = [Path(sys.executable).name] + (["-X", "utf8"] if sys.flags.utf8_mode else []) + ["-m", "pytest"] + list(config.invocation_params.args)
        linie += ([f"{etap} polecenie: {' '.join(cmd)}", f"{etap} run_id: {Path(rd).name}"]
                  + [f"{etap} sha256 {p}: {hashlib.sha256((ROOT / p).read_bytes()).hexdigest()}" for p in pliki])
    return linie or None


@pytest.fixture(scope="session")
def k084a_run(request):
    rd = request.config.getoption("--k084a-run-dir")
    if not rd:
        pytest.fail("K08.4a: podaj --k084a-run-dir (przebieg CFD: E3 B′ pełny, E3 B do 0,01 s, Li E1/E2 B′; ok. 10 min solvera)")
    out = Path(rd)
    if not (out / "results.json").is_file():
        pytest.fail(f"brak przebiegu K08.4a: {out}")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k084_run(request, tmp_path_factory):
    """K08.4 etap O: zapisany (--k084-run-dir) albo świeży na odebranym przebiegu P (--k084p-run-dir, tryb cfd); etap O czyta panel
    ΔPRE wyłącznie po wpisie predykcja_zamrozona (bramka w module). Dodane w sesji e5e66d4b."""
    rd = request.config.getoption("--k084-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K08.4: {out}")
    else:
        pr = request.config.getoption("--k084p-run-dir")
        if not pr:
            pytest.fail("K08.4 etap O: podaj --k084-run-dir albo --k084p-run-dir (świeży przebieg O wymaga odebranego przebiegu P, tryb cfd)")
        from arcflash.k08_4 import run
        out = run(tmp_path_factory.mktemp("runs"), Path(pr).resolve())
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def dowod_R_E3_1(tmp_path_factory):
    """R-E3-1 (zamrożenie E3 v1, raporty/K08_2_zamrozenie_E3.md): plik ścieżki predykcji może się zmienić tylko jako dodanie gałęzi
    siatki dla nowego kształtu, z dowodem — przypadek Li przygotowany po zmianie = przypadek zamrożony bajtowo. Dowód liczy
    k08_4p.dowod_li (suche przygotowanie Li E2, gmshToFoam w WSL); fixture sprawdza go własnym odczytem: system/, constant/, 0/
    = przypadek K08.1 E2, constant/polyMesh = C005. Liczony raz na sesję pytest i tylko w testach, które go zażądają (gdy plik
    ścieżki predykcji się zmienił). Dodane w sesji 95324b61 (regresja po K08.4a; zmiana siatka.py z sesji 2c34085c, P11)."""
    from arcflash import k08_4p
    E2 = ROOT / "runs/K08.1-20261213T225537-035d5a14/E2/cfd/bieg/case"
    C5 = ROOT / "runs/K07.2-20261213T211533-0b1d495d/cal/kandydaci/cal-C005-20261213T213004363493-470361fc-b6e0/cfd/bieg/case"
    for p in (E2, C5):
        if not p.is_dir():
            pytest.fail(f"brak przypadku źródłowego dowodu R-E3-1: {p}")
    d = tmp_path_factory.mktemp("dowod_R_E3_1")
    w = k08_4p.dowod_li(d)
    case = d / "cfd" / "bieg" / "case"
    if not case.is_dir():
        pytest.fail(f"dowód R-E3-1: brak przygotowanego przypadku {case}")
    pl = lambda c, ks: sorted(p.relative_to(c).as_posix() for k in ks for p in (c / k).rglob("*") if p.is_file())
    a, b = pl(case, ("system", "constant", "0")), pl(E2, ("system", "constant", "0"))
    rowne_E2 = bool(b) and a == b and all((case / x).read_bytes() == (E2 / x).read_bytes() for x in b)
    pm = pl(C5, ("constant/polyMesh",))
    rowne_pm = bool(pm) and all((case / x).read_bytes() == (C5 / x).read_bytes() for x in pm)
    return {"ok": w["status"] == "PASS" and rowne_E2 and rowne_pm, "modul": w["status"], "rowne_K081_E2": rowne_E2,
            "polyMesh_C005": rowne_pm, "plikow_E2": len(b), "plikow_polyMesh": len(pm)}


@pytest.fixture(scope="session")
def k083d_run(request, tmp_path_factory):
    rd = request.config.getoption("--k083d-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K08.3d: {out}")
    else:
        from arcflash.k08_3d import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k114_run(request, tmp_path_factory):
    rd = request.config.getoption("--k114-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K11.4: {out}")
    else:
        from arcflash.k11_4 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k101_run(request, tmp_path_factory):
    rd = request.config.getoption("--k101-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K10.1: {out}")
    else:
        from arcflash.k10_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k102_run(request, tmp_path_factory):
    rd = request.config.getoption("--k102-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K10.2: {out}")
    else:
        from arcflash.k10_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k092_run(request, tmp_path_factory):
    rd = request.config.getoption("--k092-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.k09_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def wiz011_run(request, tmp_path_factory):
    rd = request.config.getoption("--wiz011-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.wiz01_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def wiz012_run(request, tmp_path_factory):
    rd = request.config.getoption("--wiz012-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.wiz01_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def wiz012b_run(request, tmp_path_factory):
    rd = request.config.getoption("--wiz012b-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.wiz01_2b import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def wiz012c_run(request, tmp_path_factory):
    rd = request.config.getoption("--wiz012c-run-dir")
    if rd:
        out = Path(rd)
    else:
        from arcflash.wiz01_2 import run
        out = run(tmp_path_factory.mktemp("runs"), konf_path=Path(__file__).parent / "inputs/fixture_TECH/WIZ01_2c/konfiguracja.json",
                  prefiks="WIZ-01.2c", spec_rel="raporty/WIZ01_2c_specyfikacja.md")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k121_run(request, tmp_path_factory):
    rd = request.config.getoption("--k121-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K12.1: {out}")
    else:
        from arcflash.k12_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k122_run(request, tmp_path_factory):
    rd = request.config.getoption("--k122-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K12.2: {out}")
    else:
        from arcflash.k12_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k123_run(request, tmp_path_factory):
    rd = request.config.getoption("--k123-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K12.3: {out}")
    else:
        from arcflash.k12_3 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k131_run(request, tmp_path_factory):
    rd = request.config.getoption("--k131-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K13.1: {out}")
    else:
        from arcflash.k13_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k132_run(request, tmp_path_factory):
    rd = request.config.getoption("--k132-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K13.2: {out}")
    else:
        from arcflash.k13_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k133_run(request, tmp_path_factory):
    rd = request.config.getoption("--k133-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K13.3: {out}")
    else:
        from arcflash.k13_3 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k134_run(request, tmp_path_factory):
    rd = request.config.getoption("--k134-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K13.4: {out}")
    else:
        from arcflash.k13_4 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k141_run(request, tmp_path_factory):
    rd = request.config.getoption("--k141-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K14.1: {out}")
    else:
        from arcflash.k14_1 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k142_run(request, tmp_path_factory):
    rd = request.config.getoption("--k142-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K14.2: {out}")
    else:
        from arcflash.k14_2 import run
        out = run(tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k143b_run(request, tmp_path_factory):
    """K14.3b: zapisany przebieg (--k143b-run-dir) albo świeży run(dev=True) do katalogu tymczasowego (test P, R27.2)."""
    rd = request.config.getoption("--k143b-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K14.3b: {out}")
    else:
        from arcflash.k14_3b import run
        out = run(dev=True, wyjscie=tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k143c_run(request, tmp_path_factory):
    """K14.3c: zapisany przebieg (--k143c-run-dir; pełny film) albo świeży run(dev=True, test=True) do katalogu tymczasowego (test P)."""
    rd = request.config.getoption("--k143c-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K14.3c: {out}")
    else:
        from arcflash.k14_3c import run
        out = run(dev=True, test=True, wyjscie=tmp_path_factory.mktemp("runs"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k143a_run(request, tmp_path_factory):
    """K14.3a: zapisany przebieg (--k143a-run-dir; bieg pełny 0–0,1 s) albo świeży z oknem roboczym 1 ms (test P, R27.2)."""
    rd = request.config.getoption("--k143a-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K14.3a: {out}")
    else:
        from arcflash.k14_3a import run
        out = run(tmp_path_factory.mktemp("runs"), koniec=0.001, dev=True)
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k144_swiezy(tmp_path_factory):
    """K14.4: zawsze świeży przebieg (test P; przy mutacjach kodu wykonuje zmieniony kod), ok. 5 s, bez solvera."""
    from arcflash.k14_4 import run
    out = run(tmp_path_factory.mktemp("k144_swiezy"), dev=True)
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k171_run(request, tmp_path_factory):
    """K17.1: zapisany przebieg (--k171-run-dir) albo świeży (ocena zapisanych startów i regresji), ok. 1 min, bez solvera."""
    rd = request.config.getoption("--k171-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K17.1: {out}")
    else:
        from arcflash.k17_1 import run
        out = run(tmp_path_factory.mktemp("k171"), dev=True)
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k172_run(request, tmp_path_factory):
    """K17.2: zapisany przebieg (--k172-run-dir) albo świeży, ok. 15 s, bez solvera."""
    rd = request.config.getoption("--k172-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K17.2: {out}")
    else:
        from arcflash.k17_2 import run
        out = run(tmp_path_factory.mktemp("k172"), dev=True)
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k156a_run(request, tmp_path_factory):
    """K15.6a: zapisany przebieg (--k156a-run-dir) albo świeży, ok. 70 s (Gmsh i import OpenFOAM w WSL)."""
    rd = request.config.getoption("--k156a-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K15.6a: {out}")
    else:
        from arcflash.k15_6a import run
        out = run(tmp_path_factory.mktemp("k156a"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k156a2_run(request, tmp_path_factory):
    """K15.6a2: zapisany przebieg (--k156a2-run-dir) albo świeży, ok. 100 s (siatka S2)."""
    rd = request.config.getoption("--k156a2-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K15.6a2: {out}")
    else:
        from arcflash.k15_6a2 import run
        out = run(tmp_path_factory.mktemp("k156a2"))
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k156bs_dir(request):
    """K15.6bs: bieg CFD C5 (wymagany; kilka godzin solvera)."""
    rd = request.config.getoption("--k156bs-run-dir")
    if not rd or not (Path(rd) / "results.json").is_file():
        pytest.fail("K15.6bs: podaj --k156bs-run-dir (bieg CFD C5)")
    return Path(rd)


@pytest.fixture(scope="session")
def k156c_run(request, tmp_path_factory):
    """K15.6c: zapisany przebieg (--k156c-run-dir) albo świeży (CalculiX) z zapisanej oceny --k156b-run-dir."""
    rd = request.config.getoption("--k156c-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K15.6c: {out}")
    else:
        from arcflash.k15_6c import run
        ob = request.config.getoption("--k156b-run-dir")
        if not ob:
            pytest.fail("K15.6c świeży: podaj --k156b-run-dir (ocena biegu CFD C5)")
        out = run(tmp_path_factory.mktemp("k156c"), Path(ob).name)
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k145_run(request, tmp_path_factory):
    """K14.5: zapisany film 3D (--k145-run-dir) albo świeży skrót 8 chwil (--k145-przypadek V3|C5), bez solvera."""
    rd = request.param
    if rd != "swiezy":
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K14.5: {out}")
    else:
        from arcflash.k14_5 import run
        out = run(request.config.getoption("--k145-przypadek"), tmp_path_factory.mktemp("k145"), skrot=True)
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k156d_run(request, tmp_path_factory):
    """K15.6d: zapisany przebieg (--k156d-run-dir) albo świeży film z zapisanych ocen --k156b-run-dir i --k156c-run-dir."""
    rd = request.config.getoption("--k156d-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K15.6d: {out}")
    else:
        from arcflash.k15_6d import run
        ob, oc = (request.config.getoption(f"--k156{x}-run-dir") for x in "bc")
        if not (ob and oc):
            pytest.fail("K15.6d świeży: podaj --k156b-run-dir i --k156c-run-dir")
        out = run(tmp_path_factory.mktemp("k156d"), Path(ob).name, Path(oc).name)
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k156b_run(request, tmp_path_factory):
    """K15.6b: zapisana ocena (--k156b-run-dir) albo świeża ocena biegu --k156bs-run-dir, bez solvera."""
    rd = request.config.getoption("--k156b-run-dir")
    if rd:
        out = Path(rd)
        if not (out / "results.json").is_file():
            pytest.fail(f"brak przebiegu K15.6b: {out}")
    else:
        from arcflash.k15_6b import run_ocena
        out = run_ocena(tmp_path_factory.mktemp("k156b"), request.getfixturevalue("k156bs_dir").name)
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def k144_run(request):
    """K14.4: zapisany przebieg (--k144-run-dir) albo świeży."""
    rd = request.config.getoption("--k144-run-dir")
    if not rd:
        return request.getfixturevalue("k144_swiezy")
    out = Path(rd)
    if not (out / "results.json").is_file():
        pytest.fail(f"brak przebiegu K14.4: {out}")
    return out, json.loads((out / "results.json").read_text(encoding="utf-8"))
