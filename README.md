# arc-flash-sim

Pressure rise from an electric arc inside a closed metal enclosure, simulated with open tools and checked against published experiments.
Part of the [Open EMC](https://openemc.dev) project. The code was written by AI (Claude Code); a person set the goals, the limits and the go/no-go decisions.

> **Not a safety tool.** This is a demonstration of a method. It does not certify switchgear, does not replace an internal arc test
> (IEC 62271-200) and must not be used to decide whether people are safe.

## The result in one table

One number was tuned: `kp`, the share of the arc energy that heats the gas. It was tuned on one paper and then used **unchanged** on another
laboratory, another chamber shape and about ten times more energy.

| | Tuning: Li et al. 2017 | Test: Tanaka et al. 2008 |
|---|---|---|
| Chamber | cylinder, 0.308 m³ | two crossed cylinders, 0.329 m³ |
| Arc energy | 26 kJ | 268 kJ |
| Compared with | calculation by the authors | **measurement** |
| kp | 0.533 (tuned) | 0.533 (unchanged) |
| Peak pressure rise | 18.0 vs 18.1 kPa, 0.6 % | 174.3 vs 169.0 kPa, **3.1 %** |
| Pressure impulse | 0.2 % | **6.4 %** |
| Whole curve (NRMSE) | 0.8 % | **4.5 %** |

The acceptance limit, 15 %, was fixed before the comparison. With the reading uncertainty of the published plot the difference can reach 11 %.

What this does **not** show:

- It is one test in one closed chamber. The one-line formula with the same `kp` also gives 173 kPa, so the test checks mainly energy and pressure level.
- After the arc ends the measured pressure falls and the model stays flat: there is no heat loss to the walls.
- The Li sensor peaks at 22 kPa and the model at 18 kPa. The signal is noisy and its average follows the model, but the peak itself is unresolved.
- The vented cabinet shown in the video has no measurement behind it, so it is a demonstration, not a validation.

## Run it

Check the stored results without OpenFOAM (Python 3 and numpy):

```bash
python tools/arcsim.py compare examples/tanaka-2008 --shipped
python tools/arcsim.py formula examples/tanaka-2008
```

Run the full simulation (Linux or WSL, [OpenFOAM v2312](https://www.openfoam.com)):

```bash
source /usr/lib/openfoam/openfoam2312/etc/bashrc
./run_example.sh li-2017        # about 5 minutes on a laptop, one core
./run_example.sh tanaka-2008    # about 12 minutes
```

Try your own guess for the tuned number: `python tools/arcsim.py prepare examples/li-2017 --kp 0.6`, then run `rhoPimpleFoam` in `case/`.

## What is inside

| Path | Contents |
|---|---|
| `examples/li-2017`, `examples/tanaka-2008` | OpenFOAM case with mesh, arc power over time, reference curves, our result |
| `tools/arcsim.py` | writes the heat source, compares curves, one-line formula |
| `docs/PROCESS.md` | how the project was split, tested and reviewed, with a task card you can copy |
| `docs/DATA.md` | where every number comes from, and licences |
| `project-code/` | snapshot of the whole project code and tests, including the cabinet with a vent flap and the bending panel |

`project-code/` is published for reading. Its comments are in Polish, and many tests need run archives and paper PDFs that are not in this repository.
The two examples are the part meant to be run.

## A bug worth knowing

The first Tanaka run stopped at a gas temperature of −16.5 K. The usual second-order energy scheme let cold gas next to the arc drop below what physics
allows. Two settings in `system/fvSchemes` fixed it:

```
div(phi,e)          Gauss upwind;
interpolate(rho)    upwind phi;
```

The same error was hiding in earlier Li results that had already passed, because their tests looked at pressure and not at temperature. Pressure changed by about 0.1 %.

## Licence

Code: Apache-2.0. Reference data: see [docs/DATA.md](docs/DATA.md).
