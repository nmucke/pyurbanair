"""Generic LoRA fine-tuning unit tests for ``scales.finetuning``."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from scales.finetuning import (
    all_adaptable_module_names,
    inject_lora,
    merge_to_state_dict,
    resolve_target_modules,
)
from torch import nn


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv3d(3, 4, kernel_size=3, padding=1)
        self.pw = nn.Conv3d(4, 4, kernel_size=1)
        self.dw = nn.Conv3d(4, 4, kernel_size=3, padding=1, groups=4)
        self.proj = nn.Linear(4, 4)
        self.param_to_scalar = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        h = self.stem(x) + self.pw(self.stem(x)) + self.dw(self.stem(x))
        h = self.proj(h.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)
        return h + self.param_to_scalar(p).view(-1, 1, 1, 1, 1)


def test_all_preset_skips_grouped_and_1x1_and_excluded_head() -> None:
    model = _TinyNet()
    names = set(all_adaptable_module_names(model))
    assert "stem" in names
    assert "proj" in names
    assert "pw" not in names  # 1x1x1 conv excluded (unmergeable in peft)
    assert "dw" not in names  # grouped conv excluded
    assert "param_to_scalar" not in names  # default exclude

    targets = resolve_target_modules(model, preset="all")
    peft_model = inject_lora(
        copy.deepcopy(model), rank=2, alpha=4, target_modules=targets
    )
    x = torch.randn(2, 3, 4, 4, 4)
    p = torch.randn(2, 2)
    with torch.no_grad():
        assert torch.allclose(model(x, p), peft_model(x, p), atol=1e-6)


def test_merge_round_trips_nonzero_lora_and_modules_to_save() -> None:
    model = _TinyNet().eval()
    base_head = model.param_to_scalar.weight.detach().clone()
    peft_model = inject_lora(
        copy.deepcopy(model),
        rank=2,
        alpha=4,
        target_modules=resolve_target_modules(model, preset="all"),
        modules_to_save=["param_to_scalar"],
    )
    trainable = [n for n, param in peft_model.named_parameters() if param.requires_grad]
    assert trainable
    assert all("lora_" in n or "param_to_scalar" in n for n in trainable)
    n_lora_bumped = 0
    with torch.no_grad():
        for n, param in peft_model.named_parameters():
            if "lora_B" in n and param.requires_grad:
                param.add_(torch.randn_like(param) * 0.1)
                n_lora_bumped += 1
            if "param_to_scalar" in n and "weight" in n and param.requires_grad:
                param.add_(1.0)
    assert n_lora_bumped > 0
    peft_model.eval()
    x = torch.randn(2, 3, 4, 4, 4)
    p = torch.randn(2, 2)
    with torch.no_grad():
        base_out = model(x, p)
        peft_out = peft_model(x, p)
    assert not torch.allclose(base_out, peft_out, atol=1e-4)
    merged = merge_to_state_dict(peft_model)
    fresh = _TinyNet().eval()
    fresh.load_state_dict(merged)
    assert torch.allclose(fresh.param_to_scalar.weight, base_head + 1.0, atol=1e-6)
    with torch.no_grad():
        assert torch.allclose(peft_out, fresh(x, p), atol=1e-5)
