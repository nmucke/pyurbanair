"""LoRA fine-tuning unit tests for baseline architectures (P3D, UNetConvNeXt)."""

from __future__ import annotations

import copy
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from neural_surrogate_baselines import UNetConvNeXt
from scales.finetuning import (
    all_adaptable_module_names,
    inject_lora,
    merge_to_state_dict,
    resolve_target_modules,
)


def _p3d(n_params: Any = 2) -> Any:
    p3d = pytest.importorskip("neural_surrogate_baselines.p3d")
    pytest.importorskip("p3d_surrogate")
    return p3d.P3D(
        n_state_channels=3,
        n_params=n_params,
        size="S",
        normalize=True,
        predict_residual=True,
        param_conditioning="native",
    )


def _p3d_inputs(b: Any = 2, grid: Any = (16, 16, 16)) -> Any:
    state = torch.randn(b, 3, *grid)
    params = torch.randn(b, 2)
    geom = (torch.rand(b, *grid) > 0.2).float()
    return state, params, geom


def test_inject_is_identity_at_init() -> None:
    model = _p3d().eval()
    peft_model = inject_lora(
        copy.deepcopy(model),
        rank=8,
        alpha=16,
        target_modules=resolve_target_modules(model, preset="attention"),
    ).eval()
    state, params, geom = _p3d_inputs()
    with torch.no_grad():
        base = model(state, params, geom)
        wrapped = peft_model(state, params, geom)
    assert torch.allclose(base, wrapped, atol=1e-6)


def test_merge_round_trips_to_plain_state_dict() -> None:
    model = _p3d().eval()
    base_state = {k: v.clone() for k, v in model.state_dict().items()}
    peft_model = inject_lora(
        copy.deepcopy(model),
        rank=8,
        alpha=16,
        target_modules=resolve_target_modules(model, preset="attention+conv"),
    )
    merged = merge_to_state_dict(peft_model)
    fresh = _p3d()
    fresh.load_state_dict(merged)
    for k, v in base_state.items():
        assert torch.allclose(merged[k], v, atol=1e-6), k


def test_merge_parity_at_nonzero_lora_b() -> None:
    model = _p3d().eval()
    peft_model = inject_lora(
        copy.deepcopy(model),
        rank=8,
        alpha=16,
        target_modules=resolve_target_modules(model, preset="attention+conv"),
    )
    with torch.no_grad():
        n_bumped = 0
        for n, p in peft_model.named_parameters():
            if "lora_B" in n and p.requires_grad:
                p.add_(torch.randn_like(p) * 0.1)
                n_bumped += 1
    assert n_bumped, "no trainable lora_B parameters were perturbed"

    peft_model.eval()
    state, params, geom = _p3d_inputs()
    merged = merge_to_state_dict(peft_model)
    fresh = _p3d().eval()
    fresh.load_state_dict(merged)
    with torch.no_grad():
        base = model(state, params, geom)
        wrapped = peft_model(state, params, geom)
        reloaded = fresh(state, params, geom)

    assert not torch.allclose(wrapped, base, atol=1e-4)
    assert torch.allclose(wrapped, reloaded, atol=1e-5)


def test_only_adapter_and_modules_to_save_train() -> None:
    model = _p3d().eval()
    peft_model = inject_lora(
        copy.deepcopy(model),
        rank=8,
        alpha=16,
        target_modules=resolve_target_modules(model, preset="attention"),
        modules_to_save=["param_to_scalar"],
    )
    trainable = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert trainable, "nothing is trainable"
    for n in trainable:
        assert "lora_" in n or "param_to_scalar" in n, n
    frozen = [
        n
        for n, p in peft_model.named_parameters()
        if not p.requires_grad and "attn.qkv.base_layer" in n
    ]
    assert frozen, "expected a frozen base qkv layer"


def test_merge_preserves_trained_modules_to_save_head() -> None:
    model = _p3d().eval()
    base_head = model.param_to_scalar.weight.detach().clone()
    peft_model = inject_lora(
        copy.deepcopy(model),
        rank=8,
        alpha=16,
        target_modules=resolve_target_modules(model, preset="attention"),
        modules_to_save=["param_to_scalar"],
    )
    with torch.no_grad():
        n_bumped = 0
        for n, p in peft_model.named_parameters():
            if "param_to_scalar" in n and "weight" in n and p.requires_grad:
                p.add_(1.0)
                n_bumped += 1
    assert n_bumped == 1

    merged = merge_to_state_dict(peft_model)
    fresh = _p3d()
    fresh.load_state_dict(merged)
    assert torch.allclose(fresh.param_to_scalar.weight, base_head + 1.0, atol=1e-6)
    assert not torch.allclose(fresh.param_to_scalar.weight, base_head, atol=1e-6)


def test_all_preset_skips_grouped_and_1x1_convs() -> None:
    model = UNetConvNeXt(
        n_state_channels=3,
        n_params=2,
        base_channels=4,
        channel_mults=(1, 2),
        depths=(1, 1),
        kernel_size=3,
        expansion=2,
    )
    names = set(all_adaptable_module_names(model))
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv3d) and (
            module.groups != 1 or all(k == 1 for k in module.kernel_size)
        ):
            assert name not in names, f"{name} should be excluded"
    targets = resolve_target_modules(model, preset="all")
    inject_lora(copy.deepcopy(model), rank=4, alpha=8, target_modules=targets)
