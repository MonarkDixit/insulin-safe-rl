# Safe and Offline RL for Automated Insulin Dosing

This project uses two Python 3.10 environments:

- `.venv` for simglucose, Stable-Baselines3, d3rlpy, and experiment tracking.
- `.venv-safe` for OmniSafe and Safety-Gymnasium.

## Main environment

Install simglucose first so that its non-conflicting runtime dependencies are
installed, then install the project's pinned package set. The second command
intentionally replaces simglucose's declared Gym versions.

### Windows

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install simglucose==0.2.11
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` installs the CPU build of PyTorch on Windows from the
official PyTorch CPU wheel index.

### macOS

```bash
python3.10 -m venv .venv
./.venv/bin/python -m pip install simglucose==0.2.11
./.venv/bin/python -m pip install -r requirements.txt
```

The macOS marker in `requirements.txt` installs the matching PyTorch version
from PyPI. macOS PyTorch wheels do not use the Windows `+cpu` version suffix.

### Linux

```bash
python3.10 -m venv .venv
./.venv/bin/python -m pip install simglucose==0.2.11
./.venv/bin/python -m pip install -r requirements.txt
```

The Linux marker in `requirements.txt` installs the `+cpu` PyTorch wheel from
the official CPU wheel index.

## OmniSafe environment

simglucose must be installed without dependencies in this environment so that
it cannot replace the versions selected by OmniSafe and Safety-Gymnasium.

### Windows

```powershell
py -3.10 -m venv .venv-safe
.\.venv-safe\Scripts\python.exe -m pip install -r requirements-safe.txt
.\.venv-safe\Scripts\python.exe -m pip install simglucose==0.2.11 --no-deps
```

### macOS

```bash
python3.10 -m venv .venv-safe
./.venv-safe/bin/python -m pip install -r requirements-safe.txt
./.venv-safe/bin/python -m pip install simglucose==0.2.11 --no-deps
```

### Linux

```bash
python3.10 -m venv .venv-safe
./.venv-safe/bin/python -m pip install -r requirements-safe.txt
./.venv-safe/bin/python -m pip install simglucose==0.2.11 --no-deps
```

The safe environment uses its pinned CPU-only PyTorch installation on Linux.

The safe environment's installed PyTorch reports no CUDA runtime and therefore
runs on the CPU.

## Known issues

### simglucose dependency declarations

simglucose 0.2.11 declares `gym==0.9.4` and `gymnasium~=0.29.1`. The main
environment instead uses Gym 0.26.2 and Gymnasium 1.0.0 because d3rlpy requires
Gymnasium 1.0.0. This produces two expected `pip check` errors.

The project accepts these metadata conflicts because its custom wrapper uses
simglucose's patient, sensor, pump, scenario, controller, and simulation-engine
classes rather than simglucose's bundled Gym environments. The 30-patient
main-environment smoke test completed without exceptions or non-finite values.

The safe environment has additional expected `pip check` differences:
OmniSafe selects Gymnasium 0.28.1 and NumPy 1.23.5, while simglucose declares
Gymnasium 0.29.x and NumPy 1.25 or newer. `pathos` is also absent because it is
not required by the tested single-process simulation path.

### Legacy Gym notice

Importing any `simglucose.*` module first executes `simglucose/__init__.py`,
which imports legacy Gym. Gym 0.26.2 prints a notice claiming that it does not
support NumPy 2.x. The tested simulation core works with the main environment's
NumPy 2.2.6; the bundled Gym environments remain unsupported by this project.

### setuptools and pkg_resources

simglucose imports `pkg_resources` to locate parameter files. Newer setuptools
releases may no longer provide that module, so both environments pin
setuptools 78.1.0. `pkg_resources` is deprecated but still imports at this
version.
