# AGENTS.md

Instructions for AI coding agents working in `pyurbanair`. Keep this file lean:
it loads into every session. It holds the stable conventions and a map to the
docs; detail lives in `docs/`.

## Principles

- **Simplicity first.** Prefer the smallest change that solves the problem.
  Delete dead code rather than deprecate it; no compatibility shims, no new
  abstractions, configs knobs or files unless they remove real duplication.
  One obvious place for each thing.
- **Portable: clone, install, run.** Anyone must be able to clone the repo,
  install the pixi environments and run all the code on Linux or macOS. Nothing
  may depend on one machine: no absolute paths, user names, preinstalled
  system tools or local edits. Snellius and DelftBlue specifics are the only
  exception, and they live in `activation_scripts/`, `job_scripts/` and the
  per-machine entries of `configs/common.yaml`.
- **Reuse before adding.** Extend the existing scripts, configs, helpers and
  tests in their own style before creating new ones.
- **Match the surrounding code**: comment density, naming, idioms.
- **Ask before** anything hard to reverse or outside the task: deleting data or
  results, force-pushing, editing vendored code, large restructures.

## Layout

```text
configs/    Hydra configs: forward.yaml, assimilation.yaml (entry points);
            groups case/, model/, params/, assimilation_settings/; surrogate/
scripts/    the scripts you run (run_*, compute_metrics, visualize_*, comparison/,
            surrogate/, surrogate_comparison/, tools/); shared helpers only in
            scripts/utils/
workflows/  shell pipelines: a run followed by its post-processing
geometries/ case inputs: one folder per case (STL, namoptions, _p3d), urbantales/
src/        pyurbanair: base classes every backend inherits
libs/       pylbm, pyudales, pypalm, scales, neural-surrogate-baselines,
            data-assimilation, evaluation, visualization, mcp-server, pycity4cfd,
            user-interface (each an editable package)
tests/      one folder per package; tests/scripts/ for scripts, configs, workflows
docs/       reference docs; plans/, research/, archive/ are working notes
archive/    the retired setup: dead code, never edit, import or run it
```

All public I/O is `xarray.Dataset`, NetCDF on disk. Data assimilation (ESMDA,
EnKF, hybrid) is in JAX and never depends on a specific solver: backends plug
in through `BaseForwardModel` / `BaseEnsembleForwardModel`.

Vendored code (`libs/pyudales/u-dales/`, `libs/pypalm/palm_model_system/`,
`libs/pylbm/LBM/`, `libs/scales/src/scales/architectures/_tadpole/`,
`libs/neural-surrogate-baselines/src/neural_surrogate_baselines/_upt/`,
`libs/visualization/src/visualization/web/vendor/`) is upstream: don't edit it.

## Read the right doc first

Before editing, read the doc for the area you touch, and only that one.

| If the task touches… | Read first |
|---|---|
| Anything non-trivial (orientation, "add a new X" recipes) | [docs/codebase_guide.md](docs/codebase_guide.md) |
| `configs/`, `scripts/`, `workflows/`, `geometries/` | [docs/scripts_and_configs.md](docs/scripts_and_configs.md), [configs/README.md](configs/README.md), [geometries/README.md](geometries/README.md) |
| LBM (`libs/pylbm`) | [docs/pylbm.md](docs/pylbm.md) |
| uDALES (`libs/pyudales`) | [docs/pyudales.md](docs/pyudales.md) |
| PALM (`libs/pypalm`) | [docs/pypalm.md](docs/pypalm.md) |
| Data assimilation (`libs/data-assimilation`) | [docs/data_assimilation.md](docs/data_assimilation.md) |
| SCALES neural surrogate (`libs/scales`, `scripts/surrogate/`) | [docs/scales.md](docs/scales.md) |
| Published baselines (`libs/neural-surrogate-baselines`, `configs/surrogate/baselines/`) | [docs/neural_surrogate_baselines.md](docs/neural_surrogate_baselines.md) |
| Metrics and figures (`libs/evaluation`) | [docs/evaluation.md](docs/evaluation.md) |
| MCP server (`libs/mcp-server`) | [docs/mcp.md](docs/mcp.md) |
| Map area -> case (`libs/pycity4cfd`, City4CFD) | [docs/pycity4cfd.md](docs/pycity4cfd.md) |
| HTML forward-run viewer (`libs/visualization`) | [docs/visualization.md](docs/visualization.md) |
| Browser app (`libs/user-interface`) | [docs/user_interface.md](docs/user_interface.md) |
| HPC jobs (`job_scripts/`) | [docs/job_scripts.md](docs/job_scripts.md) |
| Tests | [tests/README.md](tests/README.md) |

Only the top-level `docs/*.md` are maintained references. `docs/plans/` holds
open plans (finished ones move to `plans/implemented/` or `plans/rejected/`);
`docs/research/` and `docs/archive/` are notes and history. Verify any of these
against the code before relying on them.

## Commands

Everything runs through [Pixi](https://pixi.sh) in the `dev` environment.
Always go through `pixi run` (or `pixi shell`): calling `.pixi/envs/*/bin/python`
directly skips the activation that sets up the compilers for the solver builds.

```bash
pixi run setup-dev                                   # one-time install
pixi run -e dev py.test                              # all tests without compiled solvers
pixi run -e dev python -m pytest tests/<package>     # one package
pixi run -e dev test-integration                     # tiny real-solver runs
pixi run -e dev pre-commit                           # black, isort, mypy on staged files

pixi run -e dev python scripts/run_forward.py model=pylbm forward.ensemble=true
bash workflows/assimilation_workflow.sh smoother     # run + metrics + figures
# a tiny run for quick manual checks (the test overlays):
pixi run -e dev python scripts/run_forward.py --config-dir tests/configs +test=forward
```

Each script's module docstring lists its options and outputs.

## Rules

- **Branch first, from `dev`.** Never commit to `main` or `dev`; branch from
  `dev`, commit, open a PR into `dev`. `main` only receives releases from
  `scripts/tools/release_to_main.sh` (README, Development). This file and the
  other `.devonly` paths exist only on `dev`.
- **Run `pixi run -e dev pre-commit` before committing.** Use
  `# type: ignore[...]` only for checks you deliberately don't satisfy.
- **Scripts:** `def run(cfg)` plus a thin `@hydra.main` wrapper (so tests can
  call `run`), `check_config(cfg, ...)` from
  `scripts/utils/inconsistency_check.py` first, outputs under
  `cfg.paths.results_dir`. Shared helpers go in `scripts/utils/`.
- **No-op when absent.** A new parameter or knob must leave default runs
  byte-identical: read it, and skip its write site when it isn't set (recipe in
  `docs/codebase_guide.md`).
- **Tests use their own configs.** Compose the real configs made tiny by an
  overlay from `tests/configs/` (`compose("forward", "+test=forward",
  root=tmp_path)`), and set every value a test depends on there. Never rely on
  the current values in `configs/`, which change between runs. Mark tests that
  run a compiled solver `integration`.
- **Parallel ensembles use `forkserver`, not `fork`** (JAX threads + fork
  deadlock). Don't change the multiprocessing context.
- **Don't scale parallelism blindly.** The hardware is DRAM-bandwidth-bound
  past ~4–8 workers; benchmark before raising `ensemble.num_parallel_processes`.
- **No large artifacts in git**: `.temp/`, ground truths, model weights, SLURM
  logs, generated figures stay out.
- **Keep docs in sync.** If a change moves files, renames configs or alters a
  documented contract, update the doc in the same PR. Record durable,
  non-obvious findings in the matching doc, not in this file.

## Before you finish

- Run the tests of every package you touched, plus `tests/scripts` if you
  touched `scripts/`, `configs/` or `workflows/`. Run `pre-commit`.
- Run the relevant `integration` tests if you changed solver orchestration;
  otherwise say they weren't run.
- Report what you changed, what you verified, and what you couldn't verify.

## Environment notes

- Linux (linux-64) and macOS (osx-arm64) are supported and both run in CI;
  macOS also needs Xcode's command line tools. Setup per platform is in
  `README.md` and the backend docs.
- Solver processes go through `pyurbanair.utils.solver_process.run_solver`, so
  none outlives its Python owner; launch new ones through it too.
