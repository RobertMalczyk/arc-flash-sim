#!/usr/bin/env bash
# Usage: ./run_example.sh li-2017 | tanaka-2008     (needs OpenFOAM v2312 from openfoam.com and Python with numpy)
set -euo pipefail; PY="${PYTHON:-python3}"
cd "$(dirname "$0")"; ex="examples/${1:?name of the example: li-2017 or tanaka-2008}"
[ -d "$ex/case" ] || { echo "no such example: $ex"; exit 1; }
command -v rhoPimpleFoam >/dev/null || { echo "rhoPimpleFoam not found: load the OpenFOAM environment first"; exit 1; }
"$PY" tools/arcsim.py prepare "$ex"
rm -rf "$ex"/case/postProcessing "$ex"/case/0.[0-9]*
(cd "$ex/case" && checkMesh > log.checkMesh && rhoPimpleFoam > log.rhoPimpleFoam)
"$PY" tools/arcsim.py compare "$ex"
