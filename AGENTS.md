# AGENTS.md

## Cursor Cloud specific instructions

### What this repo is
A small scientific-computing project (no services, no ports, no web app). The core
product is `prepare_gfile_for_hydro.pyw`, a one-shot Python batch script that reads an
EFIT tokamak equilibrium "gfile" (`gfile.txt`) and writes two raw little-endian
`float32` binary outputs (`bfield.bin`, `flowfield.bin`) for a downstream hydro/MHD
solver. `hello.f90` is an unrelated trivial Fortran stub.

### Dependencies
- Python 3 with `numpy` and `scipy` (installed by the update script). There is no
  dependency manifest in the repo; deps are implicit from the script's imports.
- `gfortran` is a system package needed only to build the trivial `hello.f90` stub
  (not part of the core product). It is intentionally NOT in the update script; install
  with `sudo apt-get update && sudo apt-get install -y gfortran` if you need it.

### Run / build / test
- Run the main app from the repo root (it reads `./gfile.txt` and writes outputs to the
  CWD). The file extension is `.pyw`, so invoke explicitly:
  `python3 prepare_gfile_for_hydro.pyw`
- GOTCHA: this run is slow — it does ~6M nested-loop interpolations (Z=600 × X=100 ×
  Y=100) and takes ~6 minutes. It is not hung; it prints `处理 Z 层 N/600` progress.
- Outputs: `bfield.bin` (72,000,000 bytes) and `flowfield.bin` (192,000,000 bytes).
  These are generated artifacts — do not commit them.
- Fortran stub: `gfortran -o hello hello.f90 && ./hello` prints `Hello World!`.
- There is no test suite, linter config, or CI in this repo.
