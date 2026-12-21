"""Neural surrogates: training, evaluation and data generation."""

from __future__ import annotations

import csv
import json
import pathlib
import shutil
from typing import Any

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from tests.conftest import (
    CONFIGS,
    TRAIN_ORDER,
    compose,
    inlet_turbulence_corpus,
    load_script,
)


@pytest.mark.parametrize("name", TRAIN_ORDER)  # type: ignore[misc]
def test_train_writes_a_rebuildable_model(name: str, trained: dict[str, Any]) -> None:
    eval_common = load_script("scripts/utils/eval_common.py")
    cfg = trained[name]
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    assert (model_dir / "config.yaml").exists()
    model, _ = eval_common.load_model(model_dir, torch.device("cpu"))
    assert sum(p.numel() for p in model.parameters()) > 0


def test_autoencoder_exports_encoder_and_decoder(trained: dict[str, Any]) -> None:
    eval_common = load_script("scripts/utils/eval_common.py")
    cfg = trained["train_autoencoder"]
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    model, _ = eval_common.load_model(model_dir, torch.device("cpu"))  # weights.pt
    parts = {"encoder.pt": model.ae.encoder, "decoder.pt": model.ae.decoder}
    if model.geometry_branch is not None:
        parts["geometry_branch.pt"] = model.geometry_branch
    for file, module in parts.items():
        exported = torch.load(model_dir / file)
        expected = module.state_dict()
        assert exported.keys() == expected.keys(), file
        assert all(torch.equal(exported[k], expected[k]) for k in expected), file


def test_prechunk_prepare_only(
    tmp_path: pathlib.Path, training_data: pathlib.Path
) -> None:
    prepared = tmp_path / "prechunked"
    cfg = compose(
        "surrogate/train_autoencoder",
        "+test=train_autoencoder",
        f"paths.data_dir={training_data}",
        f"prechunk.output_root={prepared}",
        "prechunk.prepare_only=true",
        root=tmp_path,
    )
    load_script("scripts/surrogate/train.py").run(cfg)
    sources = sorted(
        p.relative_to(training_data) for p in training_data.glob("state/*/sample_*.nc")
    )
    assert sources
    assert sorted(p.relative_to(prepared) for p in prepared.glob("state/*/*.nc")) == (
        sources
    )
    manifest = json.loads((prepared / ".rechunk-manifest.json").read_text())
    assert manifest["complete"]
    assert sorted(manifest["files"]) == [str(p) for p in sources]
    assert not pathlib.Path(cfg.paths.weights_dir).exists()


def test_prechunked_training_keeps_the_source_root(
    tmp_path: pathlib.Path, training_data: pathlib.Path
) -> None:
    prepared = tmp_path / "prechunked"
    cfg = compose(
        "surrogate/train_autoencoder",
        "+test=train_autoencoder",
        f"paths.data_dir={training_data}",
        f"prechunk.output_root={prepared}",
        root=tmp_path,
    )
    load_script("scripts/surrogate/train.py").run(cfg)
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    saved = OmegaConf.load(model_dir / "config.yaml")
    assert saved.dataset.root_dir == str(training_data)
    assert (prepared / "normalization_stats" / "train.npz").exists()
    assert (model_dir / "weights.pt").exists()


def test_prechunked_stepper_reads_source_params_and_stats(
    tmp_path: pathlib.Path,
    training_data: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neural_surrogates.training import data_utils

    compute = data_utils._compute_normalization_stats
    streamed: list[Any] = []

    def spy(train_ds: Any, source_root: Any = None) -> Any:
        streamed.append(source_root)
        return compute(train_ds, source_root=source_root)

    monkeypatch.setattr(data_utils, "_compute_normalization_stats", spy)
    eval_common = load_script("scripts/utils/eval_common.py")
    prepared = tmp_path / "prechunked"
    cfg = compose(
        "surrogate/train_stepper",
        "+test=train_stepper",
        f"paths.data_dir={training_data}",
        f"prechunk.output_root={prepared}",
        "prechunk.spatial_chunks=null",
        root=tmp_path,
    )
    load_script("scripts/surrogate/train.py").run(cfg)
    assert not (prepared / "param").exists()  # params come from the source
    # The state stats stream from the source and are cached under the copy.
    assert streamed == [str(training_data)]
    assert (prepared / "normalization_stats" / "train.npz").is_file()
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    assert OmegaConf.load(model_dir / "config.yaml").dataset.root_dir == str(
        training_data
    )
    model, _ = eval_common.load_model(model_dir, torch.device("cpu"))
    assert sum(p.numel() for p in model.parameters()) > 0


def test_prechunked_dft_reads_whole_frames_and_source_params(
    tmp_path: pathlib.Path, training_data: pathlib.Path, trained: dict[str, Any]
) -> None:
    ae = trained["train_autoencoder"]
    prepared = tmp_path / "prechunked"
    cfg = compose(
        "surrogate/train_dft",
        "+test=train_dft",
        f"paths.data_dir={training_data}",
        f"pretrained_dir={pathlib.Path(ae.paths.weights_dir) / ae.name}",
        f"prechunk.output_root={prepared}",
        "prechunk.spatial_chunks=null",
        root=tmp_path,
    )
    load_script("scripts/surrogate/train.py").run(cfg)
    manifest = json.loads((prepared / ".rechunk-manifest.json").read_text())
    assert manifest["complete"] and manifest["options"]["spatial_chunks"] is None
    assert not (prepared / "param").exists()  # params come from the source
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    assert OmegaConf.load(model_dir / "config.yaml").dataset.root_dir == str(
        training_data
    )
    assert (model_dir / "weights.pt").exists()


def _finetune_dft_cfg(
    root: pathlib.Path, training_data: pathlib.Path, trained: dict[str, Any]
) -> Any:
    dft = trained["train_dft"]
    return compose(
        "surrogate/finetune_dft",
        "+test=finetune_dft",
        f"paths.data_dir={training_data}",
        f"pretrained_dir={pathlib.Path(dft.paths.weights_dir) / dft.name}",
        root=root,
    )


def test_finetune_dft_trains_adapters_and_skips_only(
    tmp_path: pathlib.Path, training_data: pathlib.Path, trained: dict[str, Any]
) -> None:
    cfg = _finetune_dft_cfg(tmp_path, training_data, trained)
    OmegaConf.set_struct(cfg, False)
    setup = load_script("scripts/utils/tasks.py").TASKS[cfg.task](cfg, tmp_path)
    trainable = [n for n, p in setup.model.named_parameters() if p.requires_grad]
    lora = [n for n in trainable if ".lora_" in n]
    for part in (".dft.encoder.", ".dft.decoder.", ".dft.subnetwork.seqmodel."):
        assert any(part in n for n in lora), part
    assert all(
        ".dft.encoder." in n or ".dft.decoder." in n or ".seqmodel." in n for n in lora
    )
    full = [n for n in trainable if ".lora_" not in n]
    for module in cfg.trainable_modules:  # every listed module trains, fully
        params = [n for n, _ in setup.model.named_parameters() if f".{module}" in n]
        assert params and all(n in full for n in params), module
    assert all(any(f".{m}" in n for m in cfg.trainable_modules) for n in full)
    assert not any("geometry_branch" in n or "_film" in n for n in trainable)
    assert not any(".param_mlp." in n for n in trainable)


def test_finetune_dft_rollout_and_export(
    tmp_path: pathlib.Path,
    training_data: pathlib.Path,
    trained: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neural_surrogates import Trainer
    from neural_surrogates.finetuning import resolve_target_modules

    # Every training-mode model call carries gradients: backprop through the
    # whole rollout.
    calls: list[bool] = []
    model_forward = Trainer._model_forward

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        if self.model.training:
            calls.append(torch.is_grad_enabled())
        return model_forward(self, *args, **kwargs)

    monkeypatch.setattr(Trainer, "_model_forward", spy)
    cfg = _finetune_dft_cfg(tmp_path, training_data, trained)
    load_script("scripts/surrogate/train.py").run(cfg)
    assert calls and all(calls)
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    with open(model_dir / "metrics.csv") as f:
        horizons = [int(row["pushforward_steps"]) for row in csv.DictReader(f)]
    assert horizons == [2, 3]  # the curriculum, up to dataset.pushforward_steps

    # A plain merged dict that rebuilds the architecture from config.yaml alone.
    dft = trained["train_dft"]
    before = torch.load(pathlib.Path(dft.paths.weights_dir) / dft.name / "weights.pt")
    after = torch.load(model_dir / "weights.pt")
    assert after.keys() == before.keys()
    eval_common = load_script("scripts/utils/eval_common.py")
    model, _ = eval_common.load_model(model_dir, torch.device("cpu"))
    adapted = resolve_target_modules(model, preset=cfg.lora.target_preset)
    trained_prefixes = (*adapted, *cfg.trainable_modules)
    for key in before:  # frozen: neither adapted nor listed
        if not any(f".{p}." in f".{key}." for p in trained_prefixes):
            assert torch.equal(after[key], before[key]), key
    for key in ("dft.subnetwork.seqmodel.input_proj.weight", "dft.decoder"):
        changed = [k for k in before if k.startswith(key)]
        assert not all(torch.equal(after[k], before[k]) for k in changed), key
    assert all(torch.equal(model.state_dict()[k], after[k]) for k in after)
    assert (model_dir / "adapter" / "adapter_config.json").exists()


def test_continue_dft_trains_the_pretrained_set_on_every_step(
    tmp_path: pathlib.Path, training_data: pathlib.Path, trained: dict[str, Any]
) -> None:
    """continue_dft.yaml trains the parameters train_dft.yaml trained, from its
    weights, here with rollout_loss: sum at a fixed horizon."""
    tasks = load_script("scripts/utils/tasks.py")
    dft = OmegaConf.create(OmegaConf.to_container(trained["train_dft"]))
    OmegaConf.set_struct(dft, False)
    names = {
        n
        for n, p in tasks.TASKS["dft"](dft, tmp_path / "dft").model.named_parameters()
        if p.requires_grad
    }
    cfg = compose(
        "surrogate/continue_dft",
        "+test=continue_dft",
        f"paths.data_dir={training_data}",
        f"pretrained_dir={pathlib.Path(dft.paths.weights_dir) / dft.name}",
        root=tmp_path,
    )
    OmegaConf.set_struct(cfg, False)
    setup = tasks.TASKS[cfg.task](cfg, tmp_path / "continued")
    assert {n for n, p in setup.model.named_parameters() if p.requires_grad} == names

    cfg = compose(
        "surrogate/continue_dft",
        "+test=continue_dft",
        f"paths.data_dir={training_data}",
        f"pretrained_dir={pathlib.Path(dft.paths.weights_dir) / dft.name}",
        root=tmp_path,
    )
    load_script("scripts/surrogate/train.py").run(cfg)
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    with open(model_dir / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    assert [int(row["pushforward_steps"]) for row in rows] == [3, 3]
    assert {"train_step_1", "train_step_2", "train_step_3"} <= rows[0].keys()
    assert not any(key.startswith("val_step") for key in rows[0])


def test_prechunk_max_buffer_mb_forwards_and_matches_default(
    tmp_path: pathlib.Path,
    training_data: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import xarray as xr
    from neural_surrogates.datasets import rechunk

    seen: list[float] = []
    real_prepare = rechunk.prepare_rechunked_dataset

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["max_buffer_mb"])
        return real_prepare(*args, **kwargs)

    monkeypatch.setattr(rechunk, "prepare_rechunked_dataset", spy)
    train = load_script("scripts/surrogate/train.py")
    default_dir = tmp_path / "buf_default"
    small_dir = tmp_path / "buf_small"
    cases: list[tuple[pathlib.Path, list[str]]] = [
        (default_dir, []),
        (small_dir, ["prechunk.max_buffer_mb=0.01"]),
    ]
    for out, extra in cases:
        cfg = compose(
            "surrogate/train_dft",
            "+test=train_dft",
            f"paths.data_dir={training_data}",
            f"prechunk.output_root={out}",
            "prechunk.prepare_only=true",
            *extra,
            root=tmp_path,
        )
        train.run(cfg)
    assert seen == [1024.0, 0.01]

    # Re-validating an existing cache with a different buffer size succeeds.
    reuse_cfg = compose(
        "surrogate/train_dft",
        "+test=train_dft",
        f"paths.data_dir={training_data}",
        f"prechunk.output_root={default_dir}",
        "prechunk.prepare_only=true",
        "prechunk.max_buffer_mb=2048",
        root=tmp_path,
    )
    train.run(reuse_cfg)
    assert seen[-1] == 2048.0

    rel_files = sorted(
        p.relative_to(default_dir) for p in default_dir.glob("state/*/*.nc")
    )
    assert rel_files
    assert (
        sorted(p.relative_to(small_dir) for p in small_dir.glob("state/*/*.nc"))
        == rel_files
    )
    for rel in rel_files:
        with (
            xr.open_dataset(default_dir / rel, decode_cf=False) as left,
            xr.open_dataset(small_dir / rel, decode_cf=False) as right,
        ):
            xr.testing.assert_identical(left, right)


@pytest.mark.parametrize("config_name", ["finetune_dft", "continue_dft"])  # type: ignore[misc]
def test_finetune_dft_default_architecture_is_noop(
    config_name: str,
    tmp_path: pathlib.Path,
    training_data: pathlib.Path,
    trained: dict[str, Any],
) -> None:
    dft = trained["train_dft"]
    pretrained_dir = pathlib.Path(dft.paths.weights_dir) / dft.name
    pretrained = OmegaConf.load(pretrained_dir / "config.yaml")
    cfg = compose(
        f"surrogate/{config_name}",
        f"+test={config_name}",
        f"paths.data_dir={training_data}",
        f"pretrained_dir={pretrained_dir}",
        root=tmp_path,
    )
    OmegaConf.set_struct(cfg, False)
    load_script("scripts/utils/tasks.py").TASKS[cfg.task](cfg, tmp_path / config_name)
    assert OmegaConf.to_container(cfg.architecture, resolve=False) == (
        OmegaConf.to_container(pretrained.architecture, resolve=False)
    )
    assert OmegaConf.to_container(cfg.architecture, resolve=True) == (
        OmegaConf.to_container(pretrained.architecture, resolve=True)
    )


def test_merge_non_null_handles_null_nested_section() -> None:
    tasks = load_script("scripts/utils/tasks.py")
    base = OmegaConf.create({"size": "S", "subnetwork_cfg": None})
    all_null = OmegaConf.create(
        {"max_internal_batchsize": None, "subnetwork_cfg": {"use_checkpoint": None}}
    )
    assert OmegaConf.to_container(
        tasks._merge_non_null(base, all_null), resolve=False
    ) == {"size": "S", "subnetwork_cfg": None}
    with_override = OmegaConf.create(
        {"max_internal_batchsize": 1, "subnetwork_cfg": {"use_checkpoint": True}}
    )
    assert OmegaConf.to_container(
        tasks._merge_non_null(base, with_override), resolve=False
    ) == {
        "size": "S",
        "max_internal_batchsize": 1,
        "subnetwork_cfg": {"use_checkpoint": True},
    }


@pytest.mark.parametrize("config_name", ["finetune_dft", "continue_dft"])  # type: ignore[misc]
def test_finetune_dft_architecture_overrides_apply_save_reload_and_match(
    config_name: str,
    tmp_path: pathlib.Path,
    training_data: pathlib.Path,
    trained: dict[str, Any],
) -> None:
    dft = trained["train_dft"]
    pretrained_dir = pathlib.Path(dft.paths.weights_dir) / dft.name
    pretrained = OmegaConf.load(pretrained_dir / "config.yaml")
    tasks = load_script("scripts/utils/tasks.py")
    train = load_script("scripts/surrogate/train.py")
    eval_common = load_script("scripts/utils/eval_common.py")

    memory_overrides = [
        "architecture.max_internal_batchsize=1",
        "architecture.spatial_checkpoint=true",
        "architecture.subnetwork_cfg.use_checkpoint=true",
    ]
    common = [
        f"paths.data_dir={training_data}",
        f"pretrained_dir={pretrained_dir}",
        "trainer.num_epochs=1",
        "trainer.activation_checkpoint_modules=null",
        "batch_sampler.seed=0",
    ]

    # Verify the built stepper receives every override before training.
    inspect_cfg = compose(
        f"surrogate/{config_name}",
        f"+test={config_name}",
        *common,
        *memory_overrides,
        "architecture.spatial_batch_tiles=true",
        root=tmp_path / "inspect",
    )
    OmegaConf.set_struct(inspect_cfg, False)
    setup = tasks.TASKS[inspect_cfg.task](inspect_cfg, tmp_path / "inspect")
    base_model = setup.model.get_base_model()
    assert base_model.max_internal_batchsize == 1
    assert base_model.dft.max_internal_batchsize == 1
    assert base_model.spatial_checkpoint is True
    assert base_model.spatial_batch_tiles is True
    assert base_model.dft.subnetwork.seqmodel.use_checkpoint is True

    # Train baseline vs memory-override runs from the same seed and verify parity.
    runs: dict[str, pathlib.Path] = {}
    run_cases: list[tuple[str, list[str]]] = [
        ("baseline", []),
        ("memory", memory_overrides),
    ]
    for label, extra in run_cases:
        torch.manual_seed(0)
        cfg = compose(
            f"surrogate/{config_name}",
            f"+test={config_name}",
            *common,
            *extra,
            root=tmp_path / label,
        )
        train.run(cfg)
        runs[label] = pathlib.Path(cfg.paths.weights_dir) / cfg.name

    saved = OmegaConf.load(runs["memory"] / "config.yaml")
    assert saved.architecture.max_internal_batchsize == 1
    assert saved.architecture.spatial_checkpoint is True
    assert saved.architecture.subnetwork_cfg.use_checkpoint is True
    assert (
        saved.architecture.subnetwork_cfg.in_context_patches
        == pretrained.architecture.subnetwork_cfg.in_context_patches
    )

    reloaded, _ = eval_common.load_model(runs["memory"], torch.device("cpu"))
    assert reloaded.max_internal_batchsize == 1
    assert reloaded.spatial_checkpoint is True
    assert reloaded.dft.subnetwork.seqmodel.use_checkpoint is True

    with (
        open(runs["baseline"] / "metrics.csv") as fb,
        open(runs["memory"] / "metrics.csv") as fm,
    ):
        base_rows = list(csv.DictReader(fb))
        mem_rows = list(csv.DictReader(fm))
    assert len(base_rows) == len(mem_rows) == 1
    for metric in ("train_loss", "val_loss"):
        assert float(mem_rows[0][metric]) == pytest.approx(
            float(base_rows[0][metric]), rel=1e-5, abs=1e-6
        )

    base_weights = torch.load(runs["baseline"] / "weights.pt", map_location="cpu")
    mem_weights = torch.load(runs["memory"] / "weights.pt", map_location="cpu")
    assert mem_weights.keys() == base_weights.keys()
    for key in base_weights:
        torch.testing.assert_close(
            mem_weights[key], base_weights[key], rtol=1e-5, atol=1e-6
        )


def _latent_cache_cfg(
    tmp_path: pathlib.Path, trained: dict[str, Any], *overrides: str
) -> Any:
    ae = trained["train_autoencoder"]
    return compose(
        "surrogate/train_latent_generator",
        "+test=train_latent_generator",
        f"paths.data_dir={trained['train_latent_generator'].paths.data_dir}",
        f"autoencoder_dir={pathlib.Path(ae.paths.weights_dir) / ae.name}",
        f"latent_cache.output_root={tmp_path / 'latents'}",
        *overrides,
        root=tmp_path,
    )


def test_latent_cache_prepare_only(
    tmp_path: pathlib.Path, trained: dict[str, Any]
) -> None:
    cfg = _latent_cache_cfg(tmp_path, trained, "latent_cache.prepare_only=true")
    load_script("scripts/surrogate/train.py").run(cfg)
    manifest = json.loads((tmp_path / "latents" / "manifest.json").read_text())
    assert manifest["complete"]
    assert not pathlib.Path(cfg.paths.weights_dir).exists()


def test_latent_generator_trains_from_the_cache(
    tmp_path: pathlib.Path, trained: dict[str, Any]
) -> None:
    eval_common = load_script("scripts/utils/eval_common.py")
    cfg = _latent_cache_cfg(tmp_path, trained)
    load_script("scripts/surrogate/train.py").run(cfg)
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    saved = OmegaConf.load(model_dir / "config.yaml")
    assert saved.dataset.root_dir == cfg.paths.data_dir  # evaluation reads states
    model, _ = eval_common.load_model(model_dir, torch.device("cpu"))
    assert bool(model.latent_stats_installed)


def test_adaln_latent_generator_rebuilds_from_its_config(
    tmp_path: pathlib.Path, trained: dict[str, Any]
) -> None:
    from neural_surrogates.architectures.latent_velocity_adaln import AdaLNVelocityNet

    eval_common = load_script("scripts/utils/eval_common.py")
    cfg = _latent_cache_cfg(
        tmp_path, trained, "architecture.velocity_conditioning=adaln"
    )
    load_script("scripts/surrogate/train.py").run(cfg)
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    saved = OmegaConf.load(model_dir / "config.yaml")
    assert saved.architecture.velocity_conditioning == "adaln"
    model, _ = eval_common.load_model(model_dir, torch.device("cpu"))
    assert isinstance(model.velocity_net, AdaLNVelocityNet)


def _finetune_latent_generator_cfg(
    tmp_path: pathlib.Path,
    trained: dict[str, Any],
    pretrained: pathlib.Path,
    *overrides: str,
) -> Any:
    ae = trained["train_autoencoder"]
    return compose(
        "surrogate/finetune_latent_generator",
        "+test=finetune_latent_generator",
        f"paths.data_dir={trained['train_latent_generator'].paths.data_dir}",
        f"autoencoder_dir={pathlib.Path(ae.paths.weights_dir) / ae.name}",
        f"pretrained_dir={pretrained}",
        *overrides,
        root=tmp_path,
    )


def test_finetune_latent_generator_starts_from_the_pretrained_one(
    tmp_path: pathlib.Path, trained: dict[str, Any]
) -> None:
    lg = trained["train_latent_generator"]
    pretrained = pathlib.Path(lg.paths.weights_dir) / lg.name
    before = torch.load(pretrained / "weights.pt")
    cfg = _finetune_latent_generator_cfg(tmp_path, trained, pretrained, "method=full")
    OmegaConf.set_struct(cfg, False)
    setup = load_script("scripts/utils/tasks.py").TASKS[cfg.task](cfg, tmp_path)
    state = setup.model.state_dict()
    assert all(torch.equal(state[k], before[k]) for k in before)

    cfg = _finetune_latent_generator_cfg(tmp_path, trained, pretrained, "method=full")
    load_script("scripts/surrogate/train.py").run(cfg)
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    after = torch.load(model_dir / "weights.pt")
    for key in ("latent_mean", "latent_std", "param_mean", "param_std"):
        assert torch.equal(after[key], before[key]), key  # kept, not recomputed
    assert not all(torch.equal(after[k], before[k]) for k in before)
    saved = OmegaConf.load(model_dir / "config.yaml")
    pretrained_cfg = OmegaConf.load(pretrained / "config.yaml")
    old = pretrained_cfg.generator.physical_schema.supported_geometries
    supported = saved.generator.physical_schema.supported_geometries
    assert all(g in supported for g in old)  # still knows its geometries
    eval_common = load_script("scripts/utils/eval_common.py")
    eval_common.load_model(model_dir, torch.device("cpu"))  # rebuilds strictly

    # Another autoencoder than the pretrained generator's: refused.
    other = tmp_path / "other"
    other.mkdir()
    (other / "weights.pt").symlink_to(pretrained / "weights.pt")
    config = OmegaConf.load(pretrained / "config.yaml")
    config.generator.ae_fingerprint = "0" * 64
    OmegaConf.save(config, other / "config.yaml")
    cfg = _finetune_latent_generator_cfg(tmp_path, trained, other)
    OmegaConf.set_struct(cfg, False)
    with pytest.raises(ValueError, match="not the autoencoder"):
        load_script("scripts/utils/tasks.py").TASKS[cfg.task](cfg, tmp_path)

    # Data conditioned on other parameters than the pretrained generator's.
    config = OmegaConf.load(pretrained / "config.yaml")
    config.generator.physical_schema.param_vars.reverse()
    OmegaConf.save(config, other / "config.yaml")
    cfg = _finetune_latent_generator_cfg(tmp_path, trained, other)
    OmegaConf.set_struct(cfg, False)
    with pytest.raises(ValueError, match="parameters, history and frame step"):
        load_script("scripts/utils/tasks.py").TASKS[cfg.task](cfg, tmp_path)

    # A trainable_modules entry that matches nothing.
    cfg = _finetune_latent_generator_cfg(
        tmp_path, trained, pretrained, "trainable_modules=[velocity_skp]"
    )
    OmegaConf.set_struct(cfg, False)
    with pytest.raises(ValueError, match="match no parameter"):
        load_script("scripts/utils/tasks.py").TASKS[cfg.task](cfg, tmp_path)


def test_finetune_latent_generator_through_lora(
    tmp_path: pathlib.Path, trained: dict[str, Any]
) -> None:
    lg = trained["train_latent_generator"]
    pretrained = pathlib.Path(lg.paths.weights_dir) / lg.name
    before = torch.load(pretrained / "weights.pt")
    tasks = load_script("scripts/utils/tasks.py")
    # From the latent cache: only the adapters and trainable_modules train.
    cfg = _finetune_latent_generator_cfg(
        tmp_path, trained, pretrained, f"latent_cache.output_root={tmp_path / 'lat'}"
    )
    OmegaConf.set_struct(cfg, False)
    setup = tasks.TASKS[cfg.task](cfg, tmp_path)
    assert setup.trainer_kwargs["_recursive_"] is False
    assert "weights_transform" in setup.trainer_kwargs
    trainable = [n for n, p in setup.model.named_parameters() if p.requires_grad]
    lora = [n for n in trainable if ".lora_" in n]
    assert lora and all(".velocity_net.seqmodel." in n for n in lora)
    full = [n for n in trainable if ".lora_" not in n]
    assert full and all(".velocity_skip." in n for n in full)
    assert not any(".ae." in n for n in trainable)
    # ... and trains from it.
    load_script("scripts/surrogate/train.py").run(cfg)
    assert torch.load(pathlib.Path(cfg.paths.weights_dir) / cfg.name / "weights.pt")

    # Encoding every batch (latent statistics before fit) and the export.
    cfg = _finetune_latent_generator_cfg(tmp_path, trained, pretrained)
    load_script("scripts/surrogate/train.py").run(cfg)
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    assert (model_dir / "adapter" / "adapter_config.json").exists()
    after = torch.load(model_dir / "weights.pt")
    assert after.keys() == before.keys()  # merged: no peft keys
    for key in before:
        if not key.startswith(("velocity_net.seqmodel.", "velocity_skip.")):
            assert torch.equal(after[key], before[key]), key  # AE, stats, heads
    assert not all(torch.equal(after[k], before[k]) for k in before)
    saved = OmegaConf.load(model_dir / "config.yaml")
    model = instantiate(
        saved.architecture,
        n_state_channels=len(saved.generator.physical_schema.state_vars),
        n_params=len(saved.generator.physical_schema.param_vars),
        _convert_="all",
    )
    model.load_state_dict(after)  # strict, as the generative spin-up loads it


@pytest.mark.parametrize(  # type: ignore[misc]
    "option",
    sorted(p.stem for p in (CONFIGS / "latent_generator_architecture").glob("*.yaml")),
)
def test_latent_generator_architecture_builds(
    option: str, tmp_path: pathlib.Path
) -> None:
    """Each velocity-net option, made shallow and narrow, builds on a tiny
    autoencoder and gives a finite velocity of the latent's shape."""
    pytest.importorskip("diffusers")
    from tests.neural_surrogates._latent_generator_fixtures import (
        GRID,
        HP,
        NET,
        C,
        P,
        make_ae_export,
    )

    cfg = compose(
        "surrogate/train_latent_generator",
        f"latent_generator_architecture={option}",
        root=tmp_path,
    )
    arch = cfg.architecture
    tiny = {**NET, "param_history_steps": HP, "max_latent_tokens": None}
    if arch.hidden_size is not None:
        tiny["hidden_size"] = 16
    for key in ("head_hidden", "mlp_hidden"):
        if key in arch:
            tiny[key] = 32
    model = instantiate(
        OmegaConf.merge(arch, tiny),
        n_state_channels=C,
        n_params=P,
        pretrained_ae_dir=str(make_ae_export(tmp_path)),
    )
    assert model.velocity_conditioning == arch.velocity_conditioning
    assert model.latent_skip == arch.latent_skip
    assert model.gaussian_skip == arch.gaussian_skip
    n, d = model.working_latent_dim, model.state_latent_dim
    model.set_latent_normalization(
        torch.zeros(n), torch.ones(n), second_moment=torch.eye(d)
    )
    cond = model.geometry_condition(torch.ones(*GRID), batch_size=2)
    z = torch.randn(2, d, *model.latent_grid_for(GRID))
    with torch.no_grad():
        v = model.velocity(z, torch.rand(2), torch.randn(2, HP, P), cond)
    assert v.shape == z.shape and torch.isfinite(v).all()


@pytest.mark.parametrize(  # type: ignore[misc]
    "design",
    [
        # Design A: narrow adaLN trunk + per-token head, clean-sample prediction.
        [
            "architecture.velocity_conditioning=adaln",
            "+architecture.head_hidden=32",
            "+architecture.head_layers=1",
            "+architecture.prediction=data",
        ],
        # Design B: D-wide residual stream, narrow attention, shifted time grid.
        [
            "architecture.velocity_conditioning=adaln_bottleneck",
            "+architecture.mlp_hidden=32",
            "+architecture.time_shift=3.0",
        ],
    ],
    ids=["design_a", "design_b"],
)
def test_full_reach_latent_generator_trains_samples_and_evaluates(
    tmp_path: pathlib.Path, trained: dict[str, Any], design: list[str]
) -> None:
    """A sub-D net with the Gaussian skip trains from the cache (which stores
    the second moment), rebuilds strictly, and goes through the evaluation."""
    eval_common = load_script("scripts/utils/eval_common.py")
    cfg = _latent_cache_cfg(
        tmp_path,
        trained,
        "architecture.hidden_size=16",
        # The Gaussian skip replaces the per-channel latent_skip.
        "architecture.latent_skip=false",
        "architecture.gaussian_skip=true",
        *design,
    )
    load_script("scripts/surrogate/train.py").run(cfg)
    model_dir = pathlib.Path(cfg.paths.weights_dir) / cfg.name
    model, _ = eval_common.load_model(model_dir, torch.device("cpu"))
    assert model.gaussian_skip and "gaussian_skip=True" in model.extra_repr()
    eig = model.latent_pca_eig
    assert torch.isfinite(eig).all() and float(eig.min()) > 0
    assert not torch.equal(model.latent_pca_basis, torch.eye(len(eig)))

    ev = compose(
        "surrogate/eval",
        "+test=eval",
        f"latent_generator.model_dir={model_dir}",
        "latent_generator.max_snapshots=2",
        "latent_generator.num_steps_sweep=[2]",
        root=tmp_path,
    )
    load_script("scripts/surrogate/evaluate_latent_generator.py").run(ev)
    summary = json.loads(
        (pathlib.Path(ev.latent_generator.output_dir) / "summary.json").read_text()
    )
    assert np.isfinite(summary["scalars"]["generated"]["w1"])
    assert all(np.isfinite(r) for r in summary["latent_spectrum"]["var_ratio"].values())


def test_evaluate_stepper(session_root: pathlib.Path, trained: dict[str, Any]) -> None:
    cfg = compose("surrogate/eval", "+test=eval", root=session_root)
    load_script("scripts/surrogate/evaluate_stepper.py").run(cfg)
    out = pathlib.Path(cfg.stepper.output_dir)
    for name in (
        "metrics.csv",
        "rmse.png",
        "slices.png",
        "tke_slices.png",
        "params.png",
    ):
        assert (out / name).exists(), name


def test_evaluate_stepper_inlet_turbulence(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    session_root: pathlib.Path,
    training_data: pathlib.Path,
    trained: dict[str, Any],
) -> None:
    """The forcing changes the first predicted frame only upstream of the
    building (x < 7)."""
    script = load_script("scripts/surrogate/evaluate_stepper.py")
    rollouts: dict[bool, Any] = {}
    rollout = script._rollout
    for enabled in (False, True):

        def capture(*args: Any, enabled: bool = enabled) -> Any:
            rollouts[enabled] = rollout(*args)
            return rollouts[enabled]

        monkeypatch.setattr(script, "_rollout", capture)
        cfg = compose(
            "surrogate/eval",
            "+test=eval",
            f"data_dir={inlet_turbulence_corpus(training_data, tmp_path / str(enabled))}",
            f"stepper.output_dir={tmp_path / str(enabled) / 'eval'}",
            "stepper.max_steps=3",
            f"inlet_turbulence.enabled={str(enabled).lower()}",
            root=session_root,
        )
        script.run(cfg)
        assert (pathlib.Path(cfg.stepper.output_dir) / "metrics.csv").exists()
    model_cfg = OmegaConf.load(session_root / "weights" / "stepper" / "config.yaml")
    first = int(model_cfg.dataset.get("num_history_steps") or 1)  # first predicted
    forced, plain = rollouts[True], rollouts[False]
    assert np.isfinite(forced).all()
    np.testing.assert_array_equal(forced[:first], plain[:first])  # the truth
    for c in range(forced.shape[1]):
        assert not np.allclose(forced[first, c, ..., 0], plain[first, c, ..., 0]), c
    np.testing.assert_array_equal(forced[first, ..., 7:], plain[first, ..., 7:])


def test_evaluate_stepper_inlet_turbulence_input(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    session_root: pathlib.Path,
    training_data: pathlib.Path,
    trained: dict[str, Any],
) -> None:
    """`apply: input` stores the model's own output: the first predicted frame
    (from the truth) is unforced, the next one sees the forced input."""
    script = load_script("scripts/surrogate/evaluate_stepper.py")
    rollouts: dict[bool, Any] = {}
    rollout = script._rollout
    for enabled in (False, True):

        def capture(*args: Any, enabled: bool = enabled) -> Any:
            rollouts[enabled] = rollout(*args)
            return rollouts[enabled]

        monkeypatch.setattr(script, "_rollout", capture)
        cfg = compose(
            "surrogate/eval",
            "+test=eval",
            f"data_dir={inlet_turbulence_corpus(training_data, tmp_path / str(enabled))}",
            f"stepper.output_dir={tmp_path / str(enabled) / 'eval'}",
            "stepper.max_steps=3",
            f"inlet_turbulence.enabled={str(enabled).lower()}",
            "inlet_turbulence.apply=input",
            root=session_root,
        )
        script.run(cfg)
    model_cfg = OmegaConf.load(session_root / "weights" / "stepper" / "config.yaml")
    first = int(model_cfg.dataset.get("num_history_steps") or 1)  # first predicted
    forced, plain = rollouts[True], rollouts[False]
    assert np.isfinite(forced).all()
    np.testing.assert_array_equal(forced[: first + 1], plain[: first + 1])
    assert not np.allclose(forced[first + 1], plain[first + 1])


def test_evaluate_stepper_inlet_turbulence_replace(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    session_root: pathlib.Path,
    training_data: pathlib.Path,
    trained: dict[str, Any],
) -> None:
    """`mode: replace` changes the first predicted frame only upstream of the
    building (x < 7) and adds its ramp width to metrics.csv; `add` does not."""
    script = load_script("scripts/surrogate/evaluate_stepper.py")
    rollouts: dict[str, Any] = {}
    rollout = script._rollout
    corpus = inlet_turbulence_corpus(training_data, tmp_path)
    for mode in ("add", "replace"):

        def capture(*args: Any, mode: str = mode) -> Any:
            rollouts[mode] = rollout(*args)
            return rollouts[mode]

        monkeypatch.setattr(script, "_rollout", capture)
        cfg = compose(
            "surrogate/eval",
            "+test=eval",
            f"data_dir={corpus}",
            f"stepper.output_dir={tmp_path / mode}",
            "stepper.max_steps=3",
            "inlet_turbulence.enabled=true",
            f"inlet_turbulence.mode={mode}",
            "inlet_turbulence.ramp_width=2",
            root=session_root,
        )
        script.run(cfg)
    columns = {
        mode: (tmp_path / mode / "metrics.csv").read_text().splitlines()[0]
        for mode in rollouts
    }
    assert "inlet_turbulence_ramp_width" in columns["replace"]
    assert "inlet_turbulence_ramp_width" not in columns["add"]
    model_cfg = OmegaConf.load(session_root / "weights" / "stepper" / "config.yaml")
    first = int(model_cfg.dataset.get("num_history_steps") or 1)  # first predicted
    replaced, added = rollouts["replace"], rollouts["add"]
    assert np.isfinite(replaced).all()
    np.testing.assert_array_equal(replaced[:first], added[:first])  # the truth
    assert not np.allclose(replaced[first, ..., 0], added[first, ..., 0])
    np.testing.assert_array_equal(replaced[first, ..., 7:], added[first, ..., 7:])


def test_evaluate_stepper_periodic_y(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    session_root: pathlib.Path,
    trained: dict[str, Any],
) -> None:
    """periodic_y changes the predictions at the y edges and adds a
    `periodic_y` column to metrics.csv; the default run has none."""
    script = load_script("scripts/surrogate/evaluate_stepper.py")
    rollouts: dict[bool, Any] = {}
    rollout = script._rollout
    for enabled in (False, True):

        def capture(*args: Any, enabled: bool = enabled) -> Any:
            rollouts[enabled] = rollout(*args)
            return rollouts[enabled]

        monkeypatch.setattr(script, "_rollout", capture)
        cfg = compose(
            "surrogate/eval",
            "+test=eval",
            f"stepper.output_dir={tmp_path / str(enabled)}",
            "stepper.max_steps=3",
            f"periodic_y={str(enabled).lower()}",
            root=session_root,
        )
        script.run(cfg)
        with open(pathlib.Path(cfg.stepper.output_dir) / "metrics.csv") as f:
            rows = list(csv.DictReader(f))
        if enabled:
            assert all(float(r["periodic_y"]) == 1 for r in rows)
        else:
            assert "periodic_y" not in rows[0]
    model_cfg = OmegaConf.load(session_root / "weights" / "stepper" / "config.yaml")
    first = int(model_cfg.dataset.get("num_history_steps") or 1)  # first predicted
    periodic, plain = rollouts[True], rollouts[False]
    assert np.isfinite(periodic).all()
    np.testing.assert_array_equal(periodic[:first], plain[:first])  # the truth
    for edge in (0, -1):
        assert not np.allclose(
            periodic[first, ..., edge, :], plain[first, ..., edge, :]
        )


def test_evaluate_stepper_model_defaults(
    tmp_path: pathlib.Path, session_root: pathlib.Path, trained: dict[str, Any]
) -> None:
    """`model_defaults` applies only to the model of its architecture (by
    class name): its `periodic_y` adds the column for that model alone."""
    model_cfg = OmegaConf.load(session_root / "weights" / "stepper" / "config.yaml")
    name = str(model_cfg.architecture._target_).rsplit(".", 1)[-1]
    script = load_script("scripts/surrogate/evaluate_stepper.py")
    for key, expect in ((name, True), ("NotThisModel", False)):
        cfg = compose(
            "surrogate/eval",
            "+test=eval",
            f"stepper.output_dir={tmp_path / key}",
            "stepper.max_steps=2",
            "periodic_y=false",
            f"model_defaults={{{key}:{{periodic_y:true}}}}",
            root=session_root,
        )
        script.run(cfg)
        with open(tmp_path / key / "metrics.csv") as f:
            rows = list(csv.DictReader(f))
        assert ("periodic_y" in rows[0]) is expect, key


def test_evaluate_autoencoder(
    session_root: pathlib.Path, trained: dict[str, Any]
) -> None:
    cfg = compose("surrogate/eval", "+test=eval", root=session_root)
    load_script("scripts/surrogate/evaluate_autoencoder.py").run(cfg)
    out = pathlib.Path(cfg.autoencoder.output_dir)
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["per_variable"]) == {"u", "v", "w"}
    assert metrics["spatial_mode"] == "local"
    assert set(metrics["seams"]) == {"truth", "reconstruction"}
    assert np.isfinite(metrics["seams"]["reconstruction"]["seam_ratio"])
    assert (out / "latent_stats.png").exists()
    assert list(out.glob("vertical_profiles_*.png"))


def test_evaluate_autoencoder_in_another_spatial_mode(
    session_root: pathlib.Path, trained: dict[str, Any]
) -> None:
    """`spatial_mode: local_blend` rebuilds the local AE blending its shifted
    tilings: the same encoder (KL), another reconstruction and seams."""
    assert trained["train_autoencoder"].architecture.spatial_mode == "local"
    metrics = {}
    for mode in ("local", "local_blend"):
        cfg = compose(
            "surrogate/eval",
            "+test=eval",
            f"autoencoder.output_dir={session_root / f'ae_eval_{mode}'}",
            f"autoencoder.spatial_mode={mode}",
            root=session_root,
        )
        load_script("scripts/surrogate/evaluate_autoencoder.py").run(cfg)
        out = pathlib.Path(cfg.autoencoder.output_dir)
        metrics[mode] = json.loads((out / "metrics.json").read_text())
    plain, blend = metrics["local"], metrics["local_blend"]
    assert blend["spatial_mode"] == "local_blend"
    assert blend["mean_kl"] == pytest.approx(plain["mean_kl"], rel=1e-6)
    assert blend["rmse"] != pytest.approx(plain["rmse"], rel=1e-6)
    assert blend["seams"]["truth"] == pytest.approx(
        plain["seams"]["truth"], nan_ok=True  # z is one tile: nan
    )
    assert blend["seams"]["reconstruction"]["seam_ratio"] != pytest.approx(
        plain["seams"]["reconstruction"]["seam_ratio"], rel=1e-4
    )


def test_compare_autoencoders(
    tmp_path: pathlib.Path, session_root: pathlib.Path, trained: dict[str, Any]
) -> None:
    """Every model is scored on evaluate_autoencoder.py's snapshots: a copy of
    the autoencoder scores exactly what that script scores for it alone."""
    model = session_root / "weights" / "autoencoder"
    copy = tmp_path / "autoencoder_copy"
    shutil.copytree(model, copy)
    cfg = compose(
        "surrogate/eval",
        "+test=eval",
        f"autoencoder.output_dir={tmp_path / 'single'}",
        f"autoencoder_compare.models=[{model},{copy}]",
        f"autoencoder_compare.output_dir={tmp_path / 'compare'}",
        root=session_root,
    )
    load_script("scripts/surrogate/evaluate_autoencoder.py").run(cfg)
    load_script("scripts/surrogate/compare_autoencoders.py").run(cfg)
    single = json.loads((tmp_path / "single" / "metrics.json").read_text())
    out = tmp_path / "compare"
    compared = json.loads((out / "metrics.json").read_text())
    assert list(compared) == ["autoencoder", "autoencoder_copy"]
    for summary in compared.values():
        for key in ("rmse", "rel_l2", "psnr_db", "mean_kl", "num_snapshots"):
            assert summary[key] == pytest.approx(single[key], rel=1e-6), key
        for name, values in single["per_variable"].items():
            assert summary["per_variable"][name] == pytest.approx(values, rel=1e-6)
    with open(out / "metrics.csv") as f:
        assert [r["model"] for r in csv.DictReader(f)] == list(compared)
    for name in ("per_channel_metrics.png", "error_hist.png", "latent_stats.png"):
        assert (out / name).exists(), name
    assert list(out.glob("reconstruction_*.png"))
    assert list(out.glob("vertical_profiles_*.png"))
    with pytest.raises(ValueError, match="at least two"):
        load_script("scripts/surrogate/compare_autoencoders.py").run(
            compose(
                "surrogate/eval",
                "+test=eval",
                f"autoencoder_compare.models=[{model}]",
                root=session_root,
            )
        )


def test_evaluate_latent_generator(
    session_root: pathlib.Path, trained: dict[str, Any]
) -> None:
    cfg = compose(
        "surrogate/eval",
        "+test=eval",
        f"latent_generator.rollout_stepper_dir={session_root / 'weights' / 'stepper'}",
        root=session_root,
    )
    load_script("scripts/surrogate/evaluate_latent_generator.py").run(cfg)
    out = pathlib.Path(cfg.latent_generator.output_dir)
    summary = json.loads((out / "summary.json").read_text())
    assert "passed" in summary["acceptance"]
    assert [row["num_steps"] for row in summary["step_sweep"]] == [2, 5]
    assert set(summary["rollout_kinetic_energy"]) == {"real", "ae_recon", "generated"}
    assert summary["decode_modes"] == []
    assert not any("_decode_" in source for source in summary["scalars"])
    assert "seam_ratio" in summary["scalars"]["generated"]  # a local AE
    spectrum = summary["latent_spectrum"]
    assert spectrum["var_ratio"] and all(
        np.isfinite(r) and r > 0 for r in spectrum["var_ratio"].values()
    )
    assert len(spectrum["real_eigenvalues"]) == len(spectrum["generated_variance"])
    with open(out / "metrics.csv") as f:
        generated = next(r for r in csv.DictReader(f) if r["source"] == "generated")
    assert all(f"latent_var_ratio_{b}" in generated for b in spectrum["var_ratio"])
    assert (out / "latent_spectrum.png").exists()


def test_evaluate_latent_generator_decode_modes_and_samplers(
    session_root: pathlib.Path, trained: dict[str, Any]
) -> None:
    """Decode-mode variants and a per-sampler step sweep add their own sources;
    the trained mode adds none, and the gate still judges `generated`."""
    cfg = compose(
        "surrogate/eval",
        "+test=eval",
        "latent_generator.output_dir=" + str(session_root / "lg_eval_variants"),
        "latent_generator.decode_modes=[local,halo,global]",
        "latent_generator.samplers=[euler,heun]",
        "latent_generator.num_steps=5",
        "latent_generator.max_snapshots=6",
        "latent_generator.max_internal_batchsize=2",
        root=session_root,
    )
    trained_mode = trained["train_autoencoder"].architecture.spatial_mode
    load_script("scripts/surrogate/evaluate_latent_generator.py").run(cfg)
    out = pathlib.Path(cfg.latent_generator.output_dir)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["num_steps"] == 5
    others = [m for m in ("local", "halo", "global") if m != trained_mode]
    assert summary["decode_modes"] == others
    expected = {f"{k}_decode_{m}" for m in others for k in ("generated", "ae_recon")}
    expected |= {"generated_steps2", "generated_steps5"}
    expected |= {"generated_heun_steps2", "generated_heun_steps5"}
    assert expected <= set(summary["scalars"])
    assert f"generated_decode_{trained_mode}" not in summary["scalars"]
    for m in others:
        assert "diversity" in summary["scalars"][f"generated_decode_{m}"]
    assert [
        (r["sampler"], r["num_steps"], r["nfe"]) for r in summary["step_sweep"]
    ] == [
        ("euler", 2, 2),
        ("euler", 5, 5),
        ("heun", 2, 4),
        ("heun", 5, 10),
    ]
    with open(out / "metrics.csv") as f:
        sources = {line.split(",")[0] for line in f.readlines()[1:]}
    assert expected <= sources
    for name in ("profiles.png", "histograms.png", "spectra.png", "step_sweep.png"):
        assert (out / name).exists(), name


def test_evaluate_latent_generator_local_blend(
    session_root: pathlib.Path, trained: dict[str, Any]
) -> None:
    """The `local_blend` decode mode adds its two sources; every source of a
    tiled AE gets seam ratios. The tiny AE's 16-cell tiles split the 20 x 20 x
    4 grid (padded to 32) along y and x (z is one tile), so the blend is real."""
    assert trained["train_autoencoder"].architecture.spatial_mode == "local"
    cfg = compose(
        "surrogate/eval",
        "+test=eval",
        "latent_generator.output_dir=" + str(session_root / "lg_eval_blend"),
        "latent_generator.decode_modes=[local_blend]",
        "latent_generator.num_steps_sweep=[2]",
        "latent_generator.latent_spectrum=false",
        root=session_root,
    )
    load_script("scripts/surrogate/evaluate_latent_generator.py").run(cfg)
    out = pathlib.Path(cfg.latent_generator.output_dir)
    summary = json.loads((out / "summary.json").read_text())
    scalars = summary["scalars"]
    assert summary["decode_modes"] == ["local_blend"]
    blended = {"generated_decode_local_blend", "ae_recon_decode_local_blend"}
    assert blended <= set(scalars)
    assert "diversity" in scalars["generated_decode_local_blend"]
    for row in scalars.values():
        assert {"seam_ratio", "seam_ratio_u", "seam_ratio_v", "seam_ratio_w"} <= set(
            row
        )
        assert np.isfinite([row["seam_ratio_axis_y"], row["seam_ratio_axis_x"]]).all()
        assert np.isnan(row["seam_ratio_axis_z"])
    for kind in ("generated", "ae_recon"):  # the blend changes the seams
        assert scalars[f"{kind}_decode_local_blend"]["seam_ratio"] != pytest.approx(
            scalars[kind]["seam_ratio"], rel=1e-4
        )


def _synthetic_seed_ensemble(corpus: pathlib.Path, dest: pathlib.Path) -> pathlib.Path:
    """A seed ensemble of the synthetic corpus's test trajectory 0 in
    generate_data.py's layout: member 0 is frame 0, the others frame 0 plus
    noise in the fluid. Member 5 is missing, as in the real ensemble, so the
    7 members also exercise the odd split-half path."""
    import xarray

    rng = np.random.default_rng(0)
    frame = xarray.load_dataset(corpus / "state" / "test" / "sample_0000.nc")
    params = xarray.load_dataset(corpus / "param" / "test" / "sample_0000.nc")
    fluid = frame.blanking.values == 0
    for d in ("state", "param"):
        (dest / d / "sample_0000").mkdir(parents=True)
    for member in (0, 1, 2, 3, 4, 6, 7):
        state = frame.isel(time=[0])
        if member:
            for v in ("u", "v", "w"):
                noise = rng.normal(0, 0.3, state[v].shape) * fluid
                state[v] = state[v] + noise.astype(np.float32)
        state.attrs.update(geometry="tiny", reference_sample=0, member=member)
        name = f"member_{member:04d}.nc"
        state.to_netcdf(dest / "state" / "sample_0000" / name)
        params.isel(time=[0]).to_netcdf(dest / "param" / "sample_0000" / name)
    OmegaConf.save(
        OmegaConf.create(
            {"data": {"seed_ensemble": {"reference_dir": str(corpus), "split": "test"}}}
        ),
        dest / "config.yaml",
    )
    return dest


def test_evaluate_latent_generator_ensemble_and_compare(
    session_root: pathlib.Path, trained: dict[str, Any], training_data: pathlib.Path
) -> None:
    """Every source and floor per geometry, member 0 matches frame 0, the noise
    depends only on (seed, sample, draw); the comparison pairs two runs."""
    ensemble = _synthetic_seed_ensemble(training_data, session_root / "seed_ensemble")
    script = load_script("scripts/surrogate/evaluate_latent_generator_ensemble.py")
    outputs = []
    for batch in (4, 2):
        cfg = compose(
            "surrogate/eval",
            "+test=eval",
            f"latent_generator_ensemble.ensemble_dir={ensemble}",
            "latent_generator_ensemble.output_dir="
            + str(session_root / f"lg_ensemble_eval_b{batch}"),
            f"latent_generator_ensemble.batch_size={batch}",
            root=session_root,
        )
        script.run(cfg)
        outputs.append(pathlib.Path(cfg.latent_generator_ensemble.output_dir))
    out = outputs[0]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["member0_max_abs_diff"] == 0.0
    assert summary["member0_rms_diff_over_median_pair"] == 0.0
    geometry = summary["per_geometry"]["sample_0000"]
    assert geometry["n_real"] == 7 and geometry["geometry"] == "tiny"
    scalars = geometry["scalars"]
    assert set(scalars) == {
        "real",
        "ae_recon",
        "generated",
        "generated_shuffled_params",
    }
    assert summary["decode_modes"] == []
    for key in ("crps_ratio", "spread_ratio", "energy_distance_rel", "rank_outer"):
        assert np.isfinite(scalars["generated"][key]), key
    assert np.isfinite(scalars["real"]["energy_distance_rel_half"])
    assert np.isfinite(scalars["real"]["spread_ratio_half_std"])
    assert scalars["real"]["zero_variance_cells"] == 0
    assert "w1_points_half_u" in scalars["ae_recon"]
    assert any(k.startswith("latent_var_ratio_") for k in scalars["generated"])
    agg = summary["aggregate"]["generated"]["crps_ratio"]
    assert agg["n"] == 1 and agg["mean"] == pytest.approx(
        scalars["generated"]["crps_ratio"]
    )
    with open(out / "metrics.csv") as f:
        rows = list(csv.DictReader(f))
    assert {(r["geometry"], r["source"]) for r in rows} >= {
        ("sample_0000", "generated"),
        ("mean", "generated"),
        ("mean", "real"),
    }
    arrays = np.load(out / "arrays" / "sample_0000.npz")
    nz = len(arrays["height_m"])
    assert arrays["generated.spread_ratio_profile"].shape == (3, nz)
    assert arrays["real.rank_counts"].shape == (3, 4)
    for name in ("spread_ratio_profiles.png", "rank_histograms.png"):
        assert (out / name).exists(), name
    assert (out / "std_maps_sample_0000.png").exists()
    # Per-draw noise: the batch size does not change the draws.
    other = json.loads((outputs[1] / "summary.json").read_text())
    other_gen = other["per_geometry"]["sample_0000"]["scalars"]["generated"]
    assert other_gen["crps"] == pytest.approx(scalars["generated"]["crps"], rel=1e-4)

    compare = compose(
        "surrogate/eval",
        "+test=eval",
        f"latent_generator_ensemble_compare.eval_dirs=[{outputs[0]},{outputs[1]}]",
        "latent_generator_ensemble_compare.tags=[b4,b2]",
        "latent_generator_ensemble_compare.reference=b4",
        "latent_generator_ensemble_compare.output_dir="
        + str(session_root / "lg_ensemble_compare"),
        root=session_root,
    )
    load_script("scripts/surrogate/compare_latent_generator_ensembles.py").run(compare)
    cmp_out = pathlib.Path(compare.latent_generator_ensemble_compare.output_dir)
    table = (cmp_out / "comparison.md").read_text()
    assert "| b2 |" in table and "| floor |" in table
    with open(cmp_out / "paired_differences.csv") as f:
        diffs = {r["metric"]: float(r["mean"]) for r in csv.DictReader(f)}
    assert diffs["crps_ratio"] == pytest.approx(0.0, abs=1e-4)
    for name in ("spread_ratio_profiles.png", "rank_histograms.png", "scores.png"):
        assert (cmp_out / name).exists(), name


def test_evaluate_latent_generator_ensemble_local_blend(
    session_root: pathlib.Path, trained: dict[str, Any], training_data: pathlib.Path
) -> None:
    """`decode_modes=[local_blend]` adds its two sources, scored like their
    kinds; every source gets seam ratios (finite along the tiled y and x)."""
    ensemble = _synthetic_seed_ensemble(
        training_data, session_root / "seed_ensemble_blend"
    )
    cfg = compose(
        "surrogate/eval",
        "+test=eval",
        f"latent_generator_ensemble.ensemble_dir={ensemble}",
        "latent_generator_ensemble.output_dir="
        + str(session_root / "lg_ensemble_eval_blend"),
        "latent_generator_ensemble.decode_modes=[local,local_blend]",
        root=session_root,
    )
    load_script("scripts/surrogate/evaluate_latent_generator_ensemble.py").run(cfg)
    out = pathlib.Path(cfg.latent_generator_ensemble.output_dir)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["decode_modes"] == ["local_blend"]  # local is the AE's own
    scalars = summary["per_geometry"]["sample_0000"]["scalars"]
    assert list(scalars)[-2:] == [
        "ae_recon_decode_local_blend",
        "generated_decode_local_blend",
    ]
    assert set(summary["aggregate"]) == set(scalars)
    assert all(np.isfinite(row["seam_ratio"]) for row in scalars.values())
    for kind in ("generated", "ae_recon"):
        blended = scalars[f"{kind}_decode_local_blend"]
        assert "w1_points_half_u" in blended and "profile_rmse" in blended
        assert blended["seam_ratio"] != pytest.approx(
            scalars[kind]["seam_ratio"], rel=1e-4
        )


@pytest.mark.integration  # type: ignore[misc]
def test_generate_data(tmp_path: pathlib.Path) -> None:
    cfg = compose("surrogate/generate_data", "+test=generate_data", root=tmp_path)
    load_script("scripts/surrogate/generate_data.py").run(cfg)
    out = pathlib.Path(cfg.paths.results_dir)
    counts = {
        s: len(list((out / "state" / s).glob("*.nc"))) for s in ("train", "val", "test")
    }
    assert counts == {"train": 2, "val": 1, "test": 1}


@pytest.mark.parametrize("enabled", [True, False])  # type: ignore[misc]
def test_generate_data_records_the_inlet_turbulence_timeline(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    """Samples run back to back on one model, which continues its clock: each
    state records its inlet turbulence seed and the driver record its run
    started at (InletTurbulence replays them); nothing without the knob."""
    import xarray

    script = load_script("scripts/surrogate/generate_data.py")
    cfg = compose(
        "surrogate/generate_data", "+test=generate_data", "data.seed=2", root=tmp_path
    )

    class FakeModel:
        def __init__(self, experiment_dir: pathlib.Path) -> None:
            self.inlet_turbulence: dict[str, Any] = {
                "enabled": enabled,
                "time_step": 0.5,
            }
            self._elapsed_time = 0.0
            self.dirs = type(
                "Dirs", (), {"experiment_dir": experiment_dir, "experiment_name": "999"}
            )()

        def __call__(self, state: Any, params: xarray.Dataset) -> xarray.Dataset:
            self._elapsed_time += 25.0  # spin-up + simulation
            times = np.array([5.0, 10.0])
            return xarray.Dataset({"u": ("time", times)}, coords={"time": times})

    def make_model(cfg: Any, geometry: Any, spinup: float) -> FakeModel:
        experiment_dir = tmp_path / "scratch"
        experiment_dir.mkdir(parents=True, exist_ok=True)
        return FakeModel(experiment_dir)

    def save(cfg: Any, model: Any, state: Any, params: Any, sp: Any, pp: Any) -> None:
        sp.parent.mkdir(parents=True, exist_ok=True)
        state.to_netcdf(sp)

    monkeypatch.setattr(script, "_make_model", make_model)
    monkeypatch.setattr(script, "_save", save)
    script.run(cfg)

    out = pathlib.Path(cfg.paths.results_dir)
    files = [("train", 0), ("train", 1), ("val", 0), ("test", 0)]
    for member, (split, index) in enumerate(files):
        attrs = xarray.load_dataset(
            out / "state" / split / f"sample_{index:04d}.nc"
        ).attrs
        if enabled:
            assert attrs["inlet_turbulence_seed"] == 2 * 100_003 + member
            assert attrs["inlet_turbulence_start_record"] == 50 * member
        else:
            assert "inlet_turbulence_seed" not in attrs
            assert "inlet_turbulence_start_record" not in attrs


@pytest.mark.parametrize("fail", [False, True])  # type: ignore[misc]
def test_generate_data_streams_a_lazy_udales_state(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    """With uDALES `lazy_output`, run() writes run_single's lazy state while
    its fielddumps still exist and cleans the output afterwards, also when the
    write fails."""
    import xarray

    script = load_script("scripts/surrogate/generate_data.py")
    cfg = compose("surrogate/generate_data", "+test=generate_data", root=tmp_path)
    fielddump = tmp_path / "fielddump.nc"
    events: list[str] = []

    class FakeModel:
        lazy_output = True
        inlet_turbulence: dict[str, Any] = {"enabled": False}

        def __call__(self, state: Any, params: xarray.Dataset) -> xarray.Dataset:
            raise AssertionError("__call__ loads the state")

        def run_single(self, state: Any, params: xarray.Dataset) -> xarray.Dataset:
            times = np.array([5.0, 10.0])
            xarray.Dataset({"u": ("time", times)}, coords={"time": times}).to_netcdf(
                fielddump
            )
            return xarray.open_dataset(fielddump, chunks={"time": 1})

    def save(cfg: Any, model: Any, state: Any, params: Any, sp: Any, pp: Any) -> None:
        assert state.u.chunks is not None
        assert fielddump.exists()
        events.append("save")
        if fail:
            raise OSError("disk full")
        sp.parent.mkdir(parents=True, exist_ok=True)
        state.to_netcdf(sp)

    def clean_outputs(model_name: str, model: Any) -> None:
        events.append("clean")
        fielddump.unlink()

    monkeypatch.setattr(script, "_make_model", lambda *args: FakeModel())
    monkeypatch.setattr(script, "_save", save)
    monkeypatch.setattr(script, "clean_outputs", clean_outputs)
    if fail:
        with pytest.raises(RuntimeError, match="geometries failed"):
            script.run(cfg)
        assert events == ["save", "clean"]
    else:
        script.run(cfg)
        assert events == ["save", "clean"] * 4
        out = pathlib.Path(cfg.paths.results_dir)
        assert len(list((out / "state").glob("*/*.nc"))) == 4
    assert not fielddump.exists()


def _write_fielddumps(out_dir: pathlib.Path, expnr: str) -> None:
    """Three x-strip fielddumps of a staggered 12 x 5 x 3 run, seven frames."""
    import xarray

    rng = np.random.default_rng(0)
    nt, nz, ny, nx_rank, ranks = 7, 3, 5, 4, 3
    time = 5.0 * np.arange(1, nt + 1) + 0.01  # uDALES stamps just past each target

    def axis(start: int, n: int, centred: bool) -> np.ndarray:
        # uDALES writes its grid axes as float32.
        return (2.0 * np.arange(start, start + n) + centred).astype(np.float32)

    zt, zm = axis(0, nz, True), axis(0, nz, False)
    yt, ym = axis(0, ny, True), axis(0, ny, False)
    for rank in range(ranks):
        x0 = rank * nx_rank
        xt, xm = axis(x0, nx_rank, True), axis(x0, nx_rank, False)

        def field(*shape: int) -> np.ndarray:
            return rng.normal(size=(nt, *shape)).astype(np.float32)

        xarray.Dataset(
            {
                "u": (("time", "zt", "yt", "xm"), field(nz, ny, nx_rank)),
                "v": (("time", "zt", "ym", "xt"), field(nz, ny, nx_rank)),
                "w": (("time", "zm", "yt", "xt"), field(nz, ny, nx_rank)),
            },
            coords={"time": time, "zt": zt, "zm": zm, "yt": yt, "ym": ym}
            | {"xt": xt, "xm": xm},
        ).to_netcdf(out_dir / f"fielddump.{rank:03d}.000.{expnr}.nc")


def test_lazy_output_writes_the_same_sample(tmp_path: pathlib.Path) -> None:
    """`lazy_output` streams the fielddumps to the sample file block by block;
    the file matches the one written from the loaded state."""
    import netCDF4
    import xarray
    from pyudales.forward_model import ForwardModel

    script = load_script("scripts/surrogate/generate_data.py")
    cfg = OmegaConf.create(
        {
            "model": {"name": "pyudales"},
            "data": {
                "save_vars": ["u", "v", "w"],
                "state_encoding": {
                    "zlib": True,
                    "complevel": 1,
                    "least_significant_digit": 3,
                },
            },
        }
    )
    experiment_dir, out_dir = tmp_path / "experiment", tmp_path / "outputs" / "999"
    experiment_dir.mkdir()
    out_dir.mkdir(parents=True)
    _write_fielddumps(out_dir, "999")
    (experiment_dir / "solid_c.txt").write_text("i j k\n1 1 1\n12 5 3\n")
    params = xarray.Dataset(
        {"inflow_angle": ("time", [0.0, 10.0])}, coords={"time": [0.0, 25.0]}
    )

    paths = {}
    for lazy in (False, True):
        model = ForwardModel.__new__(ForwardModel)
        model.dirs = type(
            "Dirs",
            (),
            {
                "output_dir": tmp_path / "outputs",
                "experiment_name": "999",
                "experiment_dir": experiment_dir,
            },
        )()
        model.lazy_output = lazy
        model.bounds = None
        model._output_nx = None
        model.spinup_time = 10.0  # drops the first two frames
        model.output_frequency = 5.0
        model._simulation_time = 25.0
        state = model._load_and_postprocess_state()
        assert (state.u.chunks is not None) == lazy
        paths[lazy] = tmp_path / f"sample_{lazy}.nc"
        script._save(
            cfg, model, state, params, paths[lazy], tmp_path / f"param_{lazy}.nc"
        )

    eager, streamed = (xarray.load_dataset(paths[f]) for f in (False, True))
    xarray.testing.assert_identical(eager, streamed)
    assert eager.sizes == {"time": 5, "zt": 3, "yt": 5, "xt": 12}
    with netCDF4.Dataset(paths[False]) as a, netCDF4.Dataset(paths[True]) as b:
        for name in a.variables:
            assert a[name].dtype == b[name].dtype
            assert a[name].filters() == b[name].filters()
            assert a[name].chunking() == b[name].chunking()


@pytest.mark.parametrize(  # type: ignore[misc]
    "frames, zlib, chunk",
    [(12, True, 3), (180, True, 30), (720, True, 90), (720, False, 720)],
)
def test_lazy_output_is_written_in_whole_netcdf_chunks(
    frames: int, zlib: bool, chunk: int
) -> None:
    """The chunk length netCDF gives a Paris-sized field (896 x 768 x 32), as in
    the written files: a lazy state is written in blocks of exactly that, or in
    one block when uncompressed (contiguous)."""
    import dask.array
    import xarray

    script = load_script("scripts/surrogate/generate_data.py")
    shape = (frames, 32, 768, 896)
    state = xarray.Dataset(
        {
            name: (
                ("time", "zt", "yt", "xt"),
                dask.array.zeros(shape, dtype=np.float32, chunks=(10, *shape[1:])),
            )
            for name in "uvw"
        }
    )
    encoding = {name: {"zlib": zlib} for name in "uvw"}
    assert script._netcdf_time_chunk(state, encoding) == chunk


def _seed_ensemble_corpus(root: pathlib.Path) -> pathlib.Path:
    """A reference corpus as the archived generator wrote it: two test samples."""
    import xarray

    (root / "state" / "test").mkdir(parents=True)
    (root / "param" / "test").mkdir(parents=True)
    (root / "geometries").mkdir()
    fields = "split,sample,stl_file,nx,ny,nz,lx_domain_m,ly_domain_m,lz_domain_m"
    rows = [
        f"{fields},x0_domain_m,y0_domain_m",
        "train,0000,a.stl,16,16,8,64,64,32,-8,-8",
    ]
    for i, (stl, spinup) in enumerate([("b.stl", 20.0), ("c.stl", 30.0)]):
        rows.append(f"test,{i:04d},{stl},16,32,8,64,128,32,-8,-16")
        (root / "geometries" / stl).touch()
        state = xarray.Dataset(attrs={"spinup_time_s": spinup})
        state.to_netcdf(root / "state" / "test" / f"sample_{i:04d}.nc")
        times = np.arange(0.0, 20.0, 5.0, dtype=np.float32)
        xarray.Dataset(
            {"inflow_angle": ("time", np.full(4, 10.0 * i))},
            coords={"time": times},
        ).to_netcdf(root / "param" / "test" / f"sample_{i:04d}.nc")
    (root / "geometries.csv").write_text("\n".join(rows) + "\n")
    return root


def test_seed_ensemble_reads_the_reference_samples(tmp_path: pathlib.Path) -> None:
    script = load_script("scripts/surrogate/generate_data.py")
    ref = _seed_ensemble_corpus(tmp_path / "ref")
    cfg = compose(
        "surrogate/generate_seed_ensemble",
        "+test=generate_seed_ensemble",
        f"data.seed_ensemble.reference_dir={ref}",
        root=tmp_path,
    )
    refs = script._references(cfg.data.seed_ensemble)
    assert [(r.index, r.geometry.stl.name, r.spinup) for r in refs] == [
        (0, "b.stl", 20.0),
        (1, "c.stl", 30.0),
    ]
    assert refs[0].geometry.bounds == ((-8.0, 56.0), (-16.0, 112.0), (0.0, 32.0))
    assert (refs[0].geometry.nx, refs[0].geometry.ny) == (16, 32)
    cfg.data.seed_ensemble.samples = [1]
    assert [r.index for r in script._references(cfg.data.seed_ensemble)] == [1]
    cfg.data.seed_ensemble.samples = [5]
    with pytest.raises(ValueError, match="only"):
        script._references(cfg.data.seed_ensemble)


@pytest.mark.parametrize(  # type: ignore[misc]
    "vary", [["initial_condition"], ["initial_condition", "inlet_turbulence"]]
)
def test_seed_ensemble_varies_only_the_chosen_seeds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, vary: list[str]
) -> None:
    """Each member is a cold start on a fresh clock with its own seeds; member 0
    keeps the reference's, and rerunning skips what is on disk."""
    import xarray

    script = load_script("scripts/surrogate/generate_data.py")
    ref = _seed_ensemble_corpus(tmp_path / "ref")
    cfg = compose(
        "surrogate/generate_seed_ensemble",
        "+test=generate_seed_ensemble",
        f"data.seed_ensemble.reference_dir={ref}",
        f"data.seed_ensemble.vary=[{','.join(vary)}]",
        root=tmp_path,
    )
    runs: list[dict[str, Any]] = []

    class FakeModel:
        def __init__(self, experiment_dir: pathlib.Path) -> None:
            self.inlet_turbulence: dict[str, Any] = {"seed": None}
            self._elapsed_time = 0.0
            self.dirs = type(
                "Dirs", (), {"experiment_dir": experiment_dir, "experiment_name": "999"}
            )()
            (experiment_dir / "namoptions.999").write_text("&RUN\nirandom = 43\n/\n")

        def __call__(self, state: Any, params: xarray.Dataset) -> xarray.Dataset:
            from pyudales.utils.namoptions_utils import NamoptionsFile

            namoptions = NamoptionsFile(self.dirs.experiment_dir / "namoptions.999")
            runs.append(
                {
                    "state": state,
                    "clock": self._elapsed_time,
                    "irandom": int(str(namoptions.get_value("RUN", "irandom"))),
                    "inlet_seed": self.inlet_turbulence["seed"],
                    "angle": float(params.inflow_angle[0]),
                }
            )
            self._elapsed_time += 25.0  # a cold start advances the clock
            times = np.array([5.0, 10.0])
            return xarray.Dataset({"u": ("time", times)}, coords={"time": times})

    def make_model(cfg: Any, geometry: Any, spinup: float) -> FakeModel:
        experiment_dir = tmp_path / "scratch" / geometry.stl.stem
        experiment_dir.mkdir(parents=True, exist_ok=True)
        return FakeModel(experiment_dir)

    def save(cfg: Any, model: Any, state: Any, params: Any, sp: Any, pp: Any) -> None:
        for path in (sp, pp):
            path.parent.mkdir(parents=True, exist_ok=True)
        state.to_netcdf(sp)
        params.to_netcdf(pp)

    monkeypatch.setattr(script, "_make_model", make_model)
    monkeypatch.setattr(script, "_save", save)
    script.run(cfg)

    out = pathlib.Path(cfg.paths.results_dir)
    assert len(runs) == 6
    assert all(r["state"] is None and r["clock"] == 0.0 for r in runs)
    assert [r["angle"] for r in runs] == [0.0] * 3 + [10.0] * 3
    # runs[0:3] are sample 0's members, runs[3:6] sample 1's.
    for member0 in (runs[0], runs[3]):
        assert member0["irandom"] == 43 and member0["inlet_seed"] is None
    others = runs[1:3] + runs[4:6]
    # Every varied (sample, member) pair has its own seeds.
    assert len({r["irandom"] for r in others} | {43}) == 5
    inlet_seeds = [r["inlet_seed"] for r in others]
    if "inlet_turbulence" in vary:
        assert None not in inlet_seeds and len(set(inlet_seeds)) == 4
    else:
        assert inlet_seeds == [None] * 4
    state = xarray.open_dataset(out / "state" / "sample_0001" / "member_0002.nc")
    assert state.sizes["time"] == 1 and float(state.time[0]) == 10.0
    assert state.attrs["member"] == 2 and state.attrs["spinup_time_s"] == 30.0
    assert (out / "param" / "sample_0001" / "member_0002.nc").exists()

    runs.clear()
    script.run(cfg)
    assert runs == []
