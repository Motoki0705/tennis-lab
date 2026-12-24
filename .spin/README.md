# Development CLI

The project uses [Scientific Python `spin`](https://github.com/scientific-python/spin) for development commands.
Local development and GitHub Actions use the same entry points for Ruff, mypy and pytest.

## Setup and diagnostics

```bash
bash .spin/bootstrap.sh --profile dev-cpu
.venv/bin/python -m spin setup
.venv/bin/python -B -m spin doctor
```

Follow the installation guide for prerequisites, the scene asset list and sample execution.
[English](../docs/installation/README.md) · [日本語](../docs/installation/README.ja.md) · [简体中文](../docs/installation/README.zh-CN.md)

`bootstrap.sh` works before Spin or `.venv` exists. Both setup commands require a profile on first use and save the
verified selection in `.venv/.tennis-lab-profile`. Subsequent calls use that profile. To switch, specify `--profile`
explicitly. The `scene` selection is saved after dependency checks and before the scene-specific steps, so you can
rerun after resolving a setup failure. Use `.venv/bin/python -m spin …` after setup. An unqualified `uv run`
can resynchronize a CPU environment with the default GPU groups.

| Option | Behavior |
|---|---|
| `--profile dev-cpu` | Locked `dev` and `cpu` groups, with CPU PyTorch |
| `--profile dev-gpu` | Locked `dev` and `gpu` groups, with CUDA PyTorch, a driver check and Torch device enumeration |
| `--profile scene` | GPU environment with the `rfdetr` and `tensorrt` extras, pinned submodules, CUDA extensions, verified assets, local TensorRT engine preparation and sample preflight |
| `--no-hooks` | Skip installing the pre-commit hook |
| `--allow-shared` | Permit setup through symlinked paths, including `.venv`, `ckpt`, `data`, `outputs` and the `.spin` directory. Setup reports the resolved destinations before writing |
| `--assets-from DIR` | Scene only. Read user-acquired assets below `DIR`, using their paths relative to `ckpt/` |
| `--cuda-home DIR`, `--cuda-arch ARCH` | Scene only. Select the CUDA toolkit and generic numeric architecture list, for example `8.6;12.0` or `8.6+PTX` |

Setup logs are under `outputs/spin-setup/`. On failure, correct the indicated dependency, asset or toolchain and rerun.
The repository's provisioned worktrees use symlinked paths and require explicit `--allow-shared` for setup.
Scene setup keeps matching files and build outputs, and reports conflicting files so you can move them explicitly.
A successful run creates `.spin/scene.env` for preflight and the pipeline in a new shell.

`doctor` uses the saved profile unless you pass `--profile`. It checks the Torch backend and verifies `uv.lock`
against `pyproject.toml` offline. GPU profiles require at least one CUDA device visible to Torch. An empty
`CUDA_VISIBLE_DEVICES` hides all devices. Scene diagnostics also check the pinned submodules and their working trees,
the matching extension and preflight. Pass the same
`--cuda-home` and `--cuda-arch` values to diagnose a scene installation that requires explicit selection. Use `-B`
to suppress Python bytecode writes during the invocation. Missing optional NHT tools are warnings in every profile.
`--strict` treats optional-tool warnings as failures.

For the synthetic scene pipeline, install NHT the first time and after its submodule changes.

```bash
.venv/bin/python -m spin setup-nht
```

This checks out the pinned `third_party/nht` commit and installs NHT in editable mode with gsplat in a dedicated
`uv tool` environment. Use `spin setup-nht --with-sfm-learned` to include the optional SfM retry backend.
Use `spin setup-nht --render-only` for the renderer, gsplat and tiny-cuda-nn without the trainer. These two options
are mutually exclusive. The command reports the directory to add to `PATH` if the `uv tool` executables cannot be found.
It builds gsplat against the pinned Torch in that tool environment with build isolation disabled and verifies imports
of the native extension and shaders.

For operational units, use `spin ops install` and then `spin ops on <target>` with the units you want to enable.

## Commands

| Command | Purpose |
|---|---|
| `spin doctor [--profile PROFILE] [--strict]` | Diagnose the selected profile without synchronization or installation |
| `spin ops status\|install\|on\|off\|run\|logs [target]` | Manage operational units. See [ops_control](../.agents/ops/ops_control/README.md) |
| `spin setup-nht [--with-sfm-learned \| --render-only]` | Set up the pinned NHT submodule and its isolated `uv tool` environment |
| `spin lint [--fix] [PATHS...]` | Run Ruff on `src/`, `tests/`, `scripts/`, `.agents/` and `.spin/`. Select changed files with `--changed --base <ref>` |
| `spin typecheck [PATHS...]` | Run mypy on changes from `origin/main` by default. Use `--all` to check the entire project, or `--cross-module` for the check that CI runs on `src/` and `tests/` |
| `spin test [PYTEST_ARGS...]` | Run pytest with `local_data`, `cuda` and `postgres` markers excluded. Use `--unit-ci` for the audited CPU Unit selection. Other options include `--all`, `--coverage` and `--serial` |
| `spin setup [OPTIONS]` | Update the checkout using the same options and steps as `bootstrap.sh` |
| `spin worktrees scan\|cleanup [--dry-run]` | Check or enforce the retention limit for registered worktrees. See [worktree cleanup](../.agents/ops/worktree_cleanup/README.md) |

```bash
.venv/bin/python -m spin lint --changed
.venv/bin/python -m spin lint --fix src/utils
.venv/bin/python -m spin typecheck src/utils/geometry
.venv/bin/python -m spin typecheck --cross-module
.venv/bin/python -m spin test tests/unit/utils -q
.venv/bin/python -m spin test --all -m cuda
```

## CI

The [CI workflow](../.github/workflows/ci.yml) installs CPU PyTorch from the same `uv.lock` as the GPU profiles.
To reproduce the CI dependency groups directly, run the following command.

```bash
uv sync --locked --no-group gpu --group cpu
```

See the [test policy](../tests/README.md#ci-とローカル実行) for selection and
[CI measurements](../scripts/ci_metrics/README.md) for collection and execution checks.
The workflow sets worker counts and timeouts.

`spin typecheck --cross-module` follows imports and fails on attributes, arguments and names that do not match their
definition, such as a caller left behind by a rename. `CROSS_MODULE_ERROR_CODES` in `.spin/cmds.py` lists the mypy
error codes, and `[tool.mypy]` in `pyproject.toml` lists the files it leaves out. The result depends on the installed
library versions, so synchronize the environment with `uv.lock` before comparing it with CI. The first run takes a few
minutes and repeated runs take seconds.

Without that option, `spin typecheck` checks changed files, because the complete tree still has other mypy errors. If
the base ref is missing, fetch it with `git fetch origin main` or select an existing ref with `--base <ref>`.

Keep shared development commands in `.spin/cmds.py`. After dependency sync, bootstrap calls
`src.tennis_scene.scripts.setup_installation` to validate its paths and finish setup.
Training and inference use their task-level Hydra entry points
and READMEs. For the periodic checkout update, locks and status, see the [git-sync reference](../.agents/ops/git_sync/README.md).
