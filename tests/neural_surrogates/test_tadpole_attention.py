"""Regression tests for review finding H2: the vendored naive-attention path
must honour the configured ``num_heads``.

Upstream ``LLMLayer`` called ``AttentionBlock(dim, dim, num_heads, ...)`` while
``AttentionBlock``'s signature is ``AttentionBlock(dim, num_heads=8,
qkv_bias=False, ...)``. The second positional ``dim`` therefore bound to
``num_heads`` (giving ``head_dim = 1``) and the intended ``num_heads`` bound to
``qkv_bias`` (an ``int`` where a ``bool`` was expected). The local fix binds by
keyword; these tests assert the attention blocks report the *configured* head
count and that ``qkv_bias`` is a genuine boolean.

Gated with ``importorskip`` on the vendored Tadpole runtime deps so the module
is skipped (not errored) where they are absent. CPU-only and tiny.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")

from neural_surrogates.architectures._tadpole.architecture.downstream.llm import (  # noqa: E402
    AttentionBlock,
    LLMLayer,
    SequentialModel,
)


def _attn_blocks(module):
    return [m for m in module.modules() if isinstance(m, AttentionBlock)]


def test_llmlayer_naive_uses_configured_num_heads():
    """The pre-fix bug bound ``dim`` to ``num_heads``; assert the configured
    count wins so ``head_dim`` is ``dim // num_heads`` (not 1)."""
    dim, num_heads = 144, 8
    layer = LLMLayer(dim, dim * 4, num_heads, attention_method="naive")

    assert isinstance(layer.attn, AttentionBlock)
    # Pre-fix this was 144 (== dim, i.e. 144 heads of dimension 1).
    assert layer.attn.num_heads == num_heads
    assert dim % layer.attn.num_heads == 0
    assert dim // layer.attn.num_heads == dim // num_heads  # head_dim == 18, not 1


def test_attentionblock_qkv_bias_is_bool_not_int():
    """Pre-fix, ``num_heads`` (an int) leaked into the ``qkv_bias`` slot, so the
    qkv Linear picked up a bias by accident. Default (no explicit bias) must be
    biasless."""
    layer = LLMLayer(144, 576, 8, attention_method="naive")
    # qkv_bias defaults to False -> the Linear has no bias parameter.
    assert layer.attn.qkv.bias is None


@pytest.mark.parametrize("num_heads", [1, 4, 8])
def test_sequentialmodel_propagates_num_heads(num_heads):
    """Mirror how ``ParamConditionedSubnetwork`` builds the subnetwork (see
    ``tadpole_stepper.ParamConditionedSubnetwork``): ``SequentialModel`` with
    ``attention_method="naive"``. Every attention block must report the
    configured head count."""
    hidden_size = 144
    model = SequentialModel(
        in_dim=8,
        n_layers=3,
        attention_method="naive",
        num_heads=num_heads,
        hidden_size=hidden_size,
        mlp_ratio=4,
        init_zero_proj=True,
    )
    blocks = _attn_blocks(model)
    assert len(blocks) == 3
    for blk in blocks:
        assert blk.num_heads == num_heads
        assert hidden_size % blk.num_heads == 0
        # qkv_bias defaults False; a leaked int would have created a bias tensor.
        assert blk.qkv.bias is None


def test_subnetwork_num_heads_matches_config_via_stepper():
    """End-to-end through the real construction path: build the stepper's
    subnetwork the way ``_SUBNET_SIZES`` drives it and assert the naive
    attention blocks honour the table's ``num_heads`` (8 for size 'S')."""
    pytest.importorskip("diffusers")
    pytest.importorskip("timm")
    from neural_surrogates.architectures.tadpole_stepper import (
        _SUBNET_SIZES,
        ParamConditionedSubnetwork,
    )

    cfg = _SUBNET_SIZES["S"]
    sub = ParamConditionedSubnetwork(
        in_dim=8,
        n_params=0,
        n_layers=cfg["n_layers"],
        num_heads=cfg["num_heads"],
        hidden_size=cfg["hidden_size"],
        param_conditioning="none",
    )
    blocks = _attn_blocks(sub.seqmodel)
    assert len(blocks) == cfg["n_layers"]
    for blk in blocks:
        assert blk.num_heads == cfg["num_heads"]
        assert blk.num_heads != cfg["hidden_size"]  # the pre-fix (head_dim=1) value
        assert blk.qkv.bias is None


def _explicit_attention_block(blk: AttentionBlock, x):
    """Reference explicit ``(q @ k.T * scale).softmax(-1) @ v`` forward matching
    the pre-SDPA implementation."""
    b, n, c = x.shape
    qkv = (
        blk.qkv(x)
        .reshape(b, n, 3, blk.num_heads, c // blk.num_heads)
        .permute(2, 0, 3, 1, 4)
    )
    q, k, v = qkv[0], qkv[1], qkv[2]
    attn = (q @ k.transpose(-2, -1)) * blk.scale
    if blk.use_mask:
        attn = attn * torch.sigmoid(blk.att_mask).expand(b, -1, -1, -1)
    attn = attn.softmax(dim=-1)
    attn = blk.attn_drop(attn)
    out = (attn @ v).transpose(1, 2).reshape(b, n, c)
    return blk.proj_drop(blk.proj(out))


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-13), (torch.float32, 1e-5)])
@pytest.mark.parametrize("qk_scale", [None, 0.25])
def test_attentionblock_sdpa_matches_explicit_forward_and_backward(
    dtype, tol, qk_scale
):
    """Fused SDPA in ``AttentionBlock`` must match explicit attention in both
    forward outputs and backward gradients."""
    torch.manual_seed(42)
    sdpa_blk = AttentionBlock(
        dim=32, num_heads=4, qkv_bias=True, qk_scale=qk_scale, attn_drop=0.0
    ).to(dtype)
    ref_blk = AttentionBlock(
        dim=32, num_heads=4, qkv_bias=True, qk_scale=qk_scale, attn_drop=0.0
    ).to(dtype)
    ref_blk.load_state_dict(sdpa_blk.state_dict())

    x_sdpa = torch.randn(2, 19, 32, dtype=dtype, requires_grad=True)
    x_ref = x_sdpa.detach().clone().requires_grad_(True)

    out_sdpa = sdpa_blk(x_sdpa)
    out_ref = _explicit_attention_block(ref_blk, x_ref)
    assert (out_sdpa - out_ref).abs().max().item() < tol

    w = torch.randn_like(out_sdpa)
    (out_sdpa * w).sum().backward()
    (out_ref * w).sum().backward()

    assert (x_sdpa.grad - x_ref.grad).abs().max().item() < tol
    for (name, p_sdpa), (_, p_ref) in zip(
        sdpa_blk.named_parameters(), ref_blk.named_parameters()
    ):
        assert p_sdpa.grad is not None and p_ref.grad is not None, name
        assert (p_sdpa.grad - p_ref.grad).abs().max().item() < tol, name


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-13), (torch.float32, 1e-5)])
def test_sequentialmodel_sdpa_matches_explicit_forward_and_backward(dtype, tol):
    """Full ``SequentialModel`` with SDPA matches an explicit-attention clone
    in outputs and all parameter gradients."""
    import types

    torch.manual_seed(7)
    sdpa_model = SequentialModel(
        in_dim=8,
        hidden_size=16,
        num_heads=4,
        n_layers=2,
        attention_method="naive",
        init_zero_proj=False,
    ).to(dtype)
    ref_model = SequentialModel(
        in_dim=8,
        hidden_size=16,
        num_heads=4,
        n_layers=2,
        attention_method="naive",
        init_zero_proj=False,
    ).to(dtype)
    ref_model.load_state_dict(sdpa_model.state_dict())
    for blk in _attn_blocks(ref_model):
        blk.forward = types.MethodType(_explicit_attention_block, blk)

    x_sdpa = torch.randn(2, 8, 2, 2, 3, dtype=dtype, requires_grad=True)
    x_ref = x_sdpa.detach().clone().requires_grad_(True)

    out_sdpa = sdpa_model(x_sdpa)
    out_ref = ref_model(x_ref)
    assert (out_sdpa - out_ref).abs().max().item() < tol

    w = torch.randn_like(out_sdpa)
    (out_sdpa * w).sum().backward()
    (out_ref * w).sum().backward()

    assert (x_sdpa.grad - x_ref.grad).abs().max().item() < tol
    for (name, p_sdpa), (_, p_ref) in zip(
        sdpa_model.named_parameters(), ref_model.named_parameters()
    ):
        assert p_sdpa.grad is not None and p_ref.grad is not None, name
        assert (p_sdpa.grad - p_ref.grad).abs().max().item() < tol, name


def test_attentionblock_use_mask_and_eval_dropout():
    """``use_mask=True`` keeps the explicit masked path, and eval mode disables
    ``attn_drop`` under SDPA."""
    torch.manual_seed(9)
    masked = AttentionBlock(dim=16, num_heads=4, use_mask=True)
    with torch.no_grad():
        torch.nn.init.normal_(masked.att_mask, std=0.5)
    x = torch.randn(2, 196, 16, requires_grad=True)
    out = masked(x)
    ref = _explicit_attention_block(masked, x)
    assert torch.equal(out, ref)
    out.square().mean().backward()
    assert masked.att_mask.grad is not None
    assert masked.att_mask.grad.abs().sum() > 0

    drop_blk = AttentionBlock(dim=16, num_heads=4, attn_drop=0.5).eval()
    x_eval = torch.randn(2, 10, 16)
    with torch.no_grad():
        assert torch.allclose(
            drop_blk(x_eval), _explicit_attention_block(drop_blk, x_eval), atol=1e-5
        )
