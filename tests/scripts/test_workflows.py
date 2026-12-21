"""The shell workflows in workflows/, run on the tiny surrogate."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
from typing import Any

from tests.conftest import REPO, TEST_CONFIGS, surrogate


def _workflow(script: str, *args: str) -> None:
    # The workflows call `python`: make it this interpreter.
    env = {
        **os.environ,
        "PATH": f"{pathlib.Path(sys.executable).parent}:{os.environ['PATH']}",
    }
    subprocess.run(
        ["bash", str(REPO / "workflows" / script), *args], env=env, check=True
    )


def _overrides(root: pathlib.Path, session_root: pathlib.Path) -> list[str]:
    return [
        "--config-dir",
        str(TEST_CONFIGS),
        "paths.machine=local",
        f"paths.results_root={root}",
        f"paths.scratch.local={root / 'scratch'}",
        *surrogate(session_root),
    ]


def test_forward_workflow(
    tmp_path: pathlib.Path, session_root: pathlib.Path, trained: Any
) -> None:
    _workflow(
        "forward_workflow.sh",
        *_overrides(tmp_path, session_root),
        "+test=forward",
        "model=neural_surrogate_tiny",
    )
    assert (tmp_path / "neural_surrogate" / "figures" / "parameters.png").exists()


def test_surrogate_forward_workflow(
    tmp_path: pathlib.Path, session_root: pathlib.Path, trained: Any
) -> None:
    """The tiny DFT stepper, cold-started by the tiny generator on the case STL."""
    weights = session_root / "weights"
    # Overrides only: the workflow puts its own before them, so a flag such as
    # --config-dir would end Hydra's override list early.
    overrides = _overrides(tmp_path, session_root)[2:]
    _workflow(
        "surrogate_forward_workflow.sh",
        f"hydra.searchpath=[file://{TEST_CONFIGS}]",
        *overrides,
        "+test=forward",
        f"model.stepper_dir={weights / 'dft'}",
        f"model.generator_dir={weights / 'latent_generator'}",
        "model.forward_model.device=cpu",
        # The tiny artifacts' own grid and step, from their training data.
        "model.forward_model.trained_domain=null",
        "model.forward_model.trained_output_frequency=null",
        "time.output_frequency=1.0",
        "model.forward_model.generative_spinup.num_sampling_steps=2",
    )
    assert (tmp_path / "neural_surrogate" / "figures" / "parameters.png").exists()


def test_assimilation_workflow(
    tmp_path: pathlib.Path, session_root: pathlib.Path, trained: Any
) -> None:
    _workflow(
        "assimilation_workflow.sh",
        "smoother",
        *_overrides(tmp_path, session_root),
        "+test=assimilation",
        "model@truth_model=neural_surrogate_tiny",
        "model@assim_model=neural_surrogate_tiny",
    )
    run_dir = tmp_path / "neural_surrogate_to_neural_surrogate" / "smoother"
    assert (run_dir / "metrics.yaml").exists()
    assert (run_dir / "figures" / "parameter_evolution.png").exists()


def test_field_analysis_workflow(
    tmp_path: pathlib.Path, session_root: pathlib.Path, trained: Any
) -> None:
    """A finished smoother run corrected afterwards, then scored again."""
    overrides = [
        *_overrides(tmp_path, session_root),
        "+test=assimilation",
        "model@truth_model=neural_surrogate_tiny",
        "model@assim_model=neural_surrogate_tiny",
        "ensemble.ensemble_size=12",
    ]
    _workflow("assimilation_workflow.sh", "smoother", *overrides)
    _workflow(
        "assimilation_workflow.sh",
        "field_analysis",
        *overrides,
        "field_analysis=${field_analysis_settings.local}",
    )
    windows = tmp_path / "neural_surrogate_to_neural_surrogate/smoother/windows"
    assert (windows / "window_1_posterior_forecast_state.nc").exists()
    assert (windows / "window_1_field_obs.nc").exists()


def test_compare_surrogates_workflow(
    tmp_path: pathlib.Path, session_root: pathlib.Path, trained: Any
) -> None:
    run_dir = tmp_path / "comparison"
    _workflow(
        "compare_surrogates.sh",
        *_overrides(tmp_path, session_root),
        f"models=[{session_root / 'weights' / 'dft'}]",
        "model_defaults=null",  # the tiny corpus has no inlet turbulence
        "device=cpu",
        f"paths.results_dir={run_dir}",
    )
    assert (run_dir / "rollouts" / "dft" / "sample_0000.nc").exists()
    assert (run_dir / "metrics.yaml").exists()
    assert (run_dir / "rmse.png").exists()


def test_compare_models_workflow(
    tmp_path: pathlib.Path, session_root: pathlib.Path, trained: Any
) -> None:
    run_dir = tmp_path / "model_comparison"
    _workflow(
        "compare_models.sh",
        *_overrides(tmp_path, session_root),
        "+test=tiny",
        "models=[a:neural_surrogate_tiny,b:neural_surrogate_tiny]",
        "replicas=2",
    )
    assert (run_dir / "fields" / "b" / "replica_1.nc").exists()
    assert (run_dir / "metrics.csv").exists()
    assert (run_dir / "difference_noise.png").exists()
