"""Legacy ``neural_surrogates`` checkpoint compatibility tests.

Verifies that:
1. :func:`scales.migrate_checkpoint_config` rewrites legacy ``_target_`` strings
   while preserving OmegaConf interpolations and LoRA preset names.
2. Saved ``Autoencoder``, ``TimeStepper``, and ``SpinupGenerator`` artifacts
   rewritten to legacy ``neural_surrogates.Tadpole*`` config targets load
   strictly and run through ``eval_common.load_model``,
   :class:`scales.ScalesForwardModel`, and :class:`scales.GenerativeSpinup`.
3. The real checkpoint ``model_weights/dft_s_realistic`` (if present) loads
   strictly as a :class:`scales.TimeStepper`, accepts its LoRA adapter via
   :func:`scales.finetuning.load_adapter`, and completes a CPU forward pass.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
from omegaconf import DictConfig, OmegaConf

from tests.conftest import load_script

torch = pytest.importorskip("torch")

import scales
from scales.checkpoint import (
    LEGACY_TARGET_MAP,
    load_checkpoint_config,
    migrate_checkpoint_config,
)

REPO = Path(__file__).resolve().parents[2]
REAL_CHECKPOINT = REPO / "model_weights" / "dft_s_realistic"


def test_migrate_checkpoint_config_rewrites_all_legacy_targets() -> None:
    expected_baselines = {
        "neural_surrogates.P3D": "neural_surrogate_baselines.P3D",
        "neural_surrogates.architectures.p3d.P3D": "neural_surrogate_baselines.P3D",
        "neural_surrogates.UNetConvNeXt": "neural_surrogate_baselines.UNetConvNeXt",
        "neural_surrogates.architectures.unet_convnext.UNetConvNeXt": "neural_surrogate_baselines.UNetConvNeXt",
        "neural_surrogates.UPT": "neural_surrogate_baselines.UPT",
        "neural_surrogates.architectures.upt.UPT": "neural_surrogate_baselines.UPT",
    }
    for legacy_key, new_target in expected_baselines.items():
        assert LEGACY_TARGET_MAP[legacy_key] == new_target
    for legacy_key, new_target in LEGACY_TARGET_MAP.items():
        if any(name in legacy_key.lower() for name in ("p3d", "unet_convnext", "upt")):
            assert new_target.startswith("neural_surrogate_baselines."), (
                legacy_key,
                new_target,
            )

    all_map_entries = {
        f"entry_{i}": {"_target_": key} for i, key in enumerate(LEGACY_TARGET_MAP)
    }
    cfg = OmegaConf.create(
        {
            "architecture": {
                "_target_": "neural_surrogates.TadpoleTimeStepper",
                "sdf_features": "${dataset.sdf_features}",
            },
            "all_map_entries": all_map_entries,
            "fallback": {"_target_": "neural_surrogates.some_future_helper"},
            "dataset": {"sdf_features": "both"},
            "lora": {"target_preset": "tadpole_encdec+subnetwork"},
        }
    )

    migrated = migrate_checkpoint_config(cfg)
    assert migrated.architecture._target_ == "scales.TimeStepper"
    # Interpolation preserved verbatim (not resolved).
    raw_arch = OmegaConf.to_container(migrated.architecture, resolve=False)
    assert isinstance(raw_arch, dict)
    assert raw_arch["sdf_features"] == "${dataset.sdf_features}"
    # LoRA preset left untouched (targets.py accepts legacy aliases).
    assert migrated.lora.target_preset == "tadpole_encdec+subnetwork"

    for i, (legacy_key, expected_target) in enumerate(LEGACY_TARGET_MAP.items()):
        assert (
            migrated.all_map_entries[f"entry_{i}"]._target_ == expected_target
        ), legacy_key

    assert migrated.fallback._target_ == "scales.some_future_helper"

    # Dict input returns a dict.
    d_out = migrate_checkpoint_config({"_target_": "neural_surrogates.TadpoleAE"})
    assert isinstance(d_out, dict)
    assert d_out["_target_"] == "scales.Autoencoder"


def test_load_checkpoint_config(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.yaml").write_text(
        "architecture:\n"
        "  _target_: neural_surrogates.TadpoleTimeStepper\n"
        "  sdf_features: ${dataset.sdf_features}\n"
        "dataset:\n"
        "  _target_: neural_surrogates.TransitionDataset\n"
        "  sdf_features: both\n"
    )
    loaded = load_checkpoint_config(model_dir)
    assert isinstance(loaded, DictConfig)
    assert loaded.architecture._target_ == "scales.TimeStepper"
    assert loaded.dataset._target_ == "scales.TransitionDataset"
    raw_arch = OmegaConf.to_container(loaded.architecture, resolve=False)
    assert isinstance(raw_arch, dict)
    assert raw_arch["sdf_features"] == "${dataset.sdf_features}"

    list_dir = tmp_path / "list_model"
    list_dir.mkdir()
    (list_dir / "config.yaml").write_text("- item1\n- item2\n")
    with pytest.raises(ValueError):
        load_checkpoint_config(list_dir)


def test_mcp_legacy_targets_match_scales_checkpoint() -> None:
    prep_path = (
        REPO / "libs" / "mcp-server" / "src" / "mcp_server" / "jobs" / "preparation.py"
    )
    tree = ast.parse(prep_path.read_text())
    mcp_targets: dict[str, str] | None = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "_LEGACY_TARGETS" and node.value is not None:
                mcp_targets = ast.literal_eval(node.value)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_LEGACY_TARGETS":
                    mcp_targets = ast.literal_eval(node.value)
    assert isinstance(mcp_targets, dict) and mcp_targets
    shared = set(mcp_targets) & set(LEGACY_TARGET_MAP)
    assert shared
    for key in sorted(shared):
        assert mcp_targets[key] == LEGACY_TARGET_MAP[key], key


def test_legacy_tadpole_artifacts_round_trip(tmp_path: Path) -> None:
    pytest.importorskip("diffusers")
    pytest.importorskip("timm")
    pytest.importorskip("einops")
    from scales import (
        Autoencoder,
        GenerativeSpinup,
        ScalesForwardModel,
        SpinupGenerator,
        TimeStepper,
    )

    eval_common = load_script("scripts/utils/eval_common.py")
    state_vars = ["u", "v", "w"]
    param_vars = ["inflow_angle", "velocity_magnitude"]
    grid = (16, 16, 16)
    bounds = [[0.0, 16.0], [0.0, 16.0], [0.0, 16.0]]

    training_dir = tmp_path / "training"
    training_dir.mkdir()
    OmegaConf.save(
        {
            "domain": {
                "nx": grid[2],
                "ny": grid[1],
                "nz": grid[0],
                "bounds": bounds,
            },
            "time": {"output_frequency": 1.0},
        },
        training_dir / "config.yaml",
    )

    # 1. Autoencoder saved under legacy _target_
    ae_kwargs: dict[str, Any] = {
        "size": "S",
        "encoder_crop_size": 16,
        "latent_type": "mode",
        "normalize": True,
        "sdf_clamp_cells": 8.0,
        "spatial_mode": "global",
        "halo_size": 16,
        "encode_geometry": False,
        "sdf_features": "sdf",
        "geometry_branch": {"width": 8},
    }
    ae = Autoencoder(n_state_channels=len(state_vars), **ae_kwargs)
    ae.set_normalization([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    ae_dir = tmp_path / "ae"
    ae_dir.mkdir()
    torch.save(ae.state_dict(), ae_dir / "weights.pt")
    OmegaConf.save(
        {
            "architecture": {
                "_target_": "neural_surrogates.TadpoleAE",
                **ae_kwargs,
            },
            "dataset": {
                "_target_": "neural_surrogates.SnapshotDataset",
                "root_dir": str(training_dir),
                "state_vars": state_vars,
            },
        },
        ae_dir / "config.yaml",
    )
    loaded_ae, _ = eval_common.load_model(ae_dir, torch.device("cpu"))
    assert isinstance(loaded_ae, Autoencoder)
    with torch.no_grad():
        ae_out = loaded_ae(
            torch.zeros(1, len(state_vars), *grid),
            torch.ones(1, *grid),
        )
    assert ae_out.shape == (1, len(state_vars), *grid)
    assert torch.isfinite(ae_out).all()

    # 2. TimeStepper saved under legacy _target_
    stepper_kwargs: dict[str, Any] = {
        "size": "S",
        "encoder_crop_size": 16,
        "spatial_mode": "global",
        "sdf_features": "sdf",
        "subnetwork_cfg": {"n_layers": 1, "hidden_size": 32, "num_heads": 2},
    }
    stepper = TimeStepper(
        n_state_channels=len(state_vars),
        n_params=len(param_vars),
        **stepper_kwargs,
    ).eval()
    stepper_dir = tmp_path / "stepper"
    stepper_dir.mkdir()
    torch.save(stepper.state_dict(), stepper_dir / "weights.pt")
    OmegaConf.save(
        {
            "architecture": {
                "_target_": "neural_surrogates.TadpoleTimeStepper",
                **stepper_kwargs,
            },
            "dataset": {
                "_target_": "neural_surrogates.TransitionDataset",
                "root_dir": str(training_dir),
                "state_vars": state_vars,
                "param_vars": param_vars,
            },
        },
        stepper_dir / "config.yaml",
    )
    loaded_stepper, _ = eval_common.load_model(stepper_dir, torch.device("cpu"))
    assert isinstance(loaded_stepper, TimeStepper)

    # 3. SpinupGenerator saved under legacy _target_
    gen_kwargs: dict[str, Any] = {
        "pretrained_ae_dir": str(ae_dir),
        "param_history_steps": 1,
        "n_layers": 1,
        "num_heads": 2,
        "film_hidden": 8,
        "time_embed_dim": 8,
        "max_latent_tokens": None,
        "num_sampling_steps": 2,
    }
    gen = SpinupGenerator(
        n_state_channels=len(state_vars),
        n_params=len(param_vars),
        **gen_kwargs,
    ).eval()
    latent_dim = gen.working_latent_dim
    gen.set_latent_normalization(torch.zeros(latent_dim), torch.ones(latent_dim))
    gen.set_normalization(None, None, [0.0, 0.0], [1.0, 1.0])
    from scales.generative_spinup import MASK_CONVENTION, geometry_fingerprint

    fluid_mask = np.ones(grid, dtype=np.float32)
    gen_dir = tmp_path / "gen"
    gen_dir.mkdir()
    torch.save(gen.state_dict(), gen_dir / "weights.pt")
    OmegaConf.save(
        {
            "architecture": {
                "_target_": "neural_surrogates.TadpoleLatentGenerator",
                "param_history_steps": 1,
                "skip_pretrained_load": True,
                "pretrained_ae_dir": None,
                "ae_kwargs": gen.ae_kwargs,
                "n_layers": 1,
                "num_heads": 2,
                "film_hidden": 8,
                "time_embed_dim": 8,
                "max_latent_tokens": None,
                "num_sampling_steps": 2,
            },
            "dataset": {
                "_target_": "neural_surrogates.SnapshotHistoryDataset",
                "root_dir": str(training_dir),
                "state_vars": state_vars,
                "param_vars": param_vars,
            },
            "generator": {
                "physical_schema": {
                    "state_vars": state_vars,
                    "param_vars": param_vars,
                    "param_history_steps": 1,
                    "history_dt_seconds": 1.0,
                    "units": {
                        "u": "m/s",
                        "v": "m/s",
                        "w": "m/s",
                        "inflow_angle": "deg",
                        "velocity_magnitude": "m/s",
                    },
                    "geometry_mask_convention": MASK_CONVENTION,
                    "coordinate_order": ["z", "y", "x"],
                    "grid": {
                        "nz": grid[0],
                        "ny": grid[1],
                        "nx": grid[2],
                        "dz": 1.0,
                        "dy": 1.0,
                        "dx": 1.0,
                        "bounds": bounds,
                    },
                    "supported_geometries": [
                        {
                            "shape": list(grid),
                            "fluid_cells": int(fluid_mask.sum()),
                            "mask_sha256": geometry_fingerprint(fluid_mask),
                        }
                    ],
                },
                "sampling": {"num_steps": 2},
            },
        },
        gen_dir / "config.yaml",
    )
    loaded_gen, _ = eval_common.load_model(gen_dir, torch.device("cpu"))
    assert isinstance(loaded_gen, SpinupGenerator)

    # Round-trip through GenerativeSpinup + ScalesForwardModel.
    template = xr.Dataset(
        {
            **{
                v: (("z", "y", "x"), np.zeros(grid, dtype=np.float32))
                for v in state_vars
            },
            "blanking": (("z", "y", "x"), np.zeros(grid, dtype=np.float32)),
        },
        coords={
            "z": np.arange(grid[0]) + 0.5,
            "y": np.arange(grid[1]) + 0.5,
            "x": np.arange(grid[2]) + 0.5,
        },
    )
    gs = GenerativeSpinup(
        model_dir=gen_dir,
        template=template,
        num_sampling_steps=2,
        seed=0,
    )
    params = xr.Dataset(
        {
            "inflow_angle": ("time", [0.0, 0.0]),
            "velocity_magnitude": ("time", [1.0, 1.0]),
        },
        coords={"time": [0.0, 1.0]},
    )
    samples = gs.generate([params], [0])
    assert len(samples) == 1
    assert set(state_vars) <= set(samples[0].data_vars)

    fm = ScalesForwardModel(
        model_dir=stepper_dir,
        spinup_forward_model=None,
        spinup_source="training_data",
        nx=grid[2],
        ny=grid[1],
        nz=grid[0],
        bounds=bounds,
        simulation_time=2.0,
        output_frequency=1.0,
        device="cpu",
    )
    assert isinstance(fm.model, TimeStepper)
    out = fm(state=samples[0], params=params)
    assert out is not None
    assert out.sizes["time"] == 2
    assert np.all(np.isfinite(out["u"].values))


def test_lora_preset_aliases_match_on_time_stepper() -> None:
    pytest.importorskip("diffusers")
    pytest.importorskip("timm")
    pytest.importorskip("einops")
    from scales import TimeStepper
    from scales.finetuning import resolve_target_modules

    stepper = TimeStepper(
        n_state_channels=3,
        n_params=2,
        size="S",
        encoder_crop_size=16,
        spatial_mode="global",
        sdf_features="sdf",
        subnetwork_cfg={"n_layers": 1, "hidden_size": 32, "num_heads": 2},
    ).eval()
    for new_preset, legacy_preset in (
        ("encdec", "tadpole_encdec"),
        ("subnetwork", "tadpole_subnetwork"),
        ("encdec+subnetwork", "tadpole_encdec+subnetwork"),
    ):
        new_modules = resolve_target_modules(stepper, preset=new_preset)
        legacy_modules = resolve_target_modules(stepper, preset=legacy_preset)
        assert isinstance(new_modules, list) and new_modules
        assert new_modules == legacy_modules


@pytest.mark.skipif(
    not REAL_CHECKPOINT.is_dir(),
    reason="model_weights/dft_s_realistic not present",
)
def test_real_dft_s_realistic_checkpoint_loads_and_runs() -> None:
    pytest.importorskip("diffusers")
    pytest.importorskip("timm")
    pytest.importorskip("einops")
    pytest.importorskip("peft")
    from scales.finetuning import load_adapter

    eval_common = load_script("scripts/utils/eval_common.py")
    model, _ = eval_common.load_model(REAL_CHECKPOINT, torch.device("cpu"))
    assert isinstance(model, scales.TimeStepper)

    # Load the adapter directory (PeftModel.from_pretrained does not
    # strict-check missing/unexpected keys).
    peft_model = load_adapter(model, REAL_CHECKPOINT / "adapter")
    peft_model.eval()

    torch.manual_seed(0)
    state = torch.randn(1, 3, 16, 16, 16)
    params = torch.tensor([[10.0, 7.0, 0.004]])
    geometry = torch.ones(1, 16, 16, 16)
    geometry[:, 0, :, :] = 0.0
    with torch.no_grad():
        out = peft_model(state, params, geometry)
    assert out.shape == (1, 3, 16, 16, 16)
    assert torch.isfinite(out).all()
