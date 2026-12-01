import pytest
import torch

from looplab.device import select_device
from looplab.model import ModelConfig, TransformerClassifier


@pytest.fixture
def model_config() -> ModelConfig:
    torch.set_num_threads(2)
    torch.manual_seed(7)
    return ModelConfig(
        vocab_size=15, seq_len=12, num_classes=12, width=24, heads=4, ff_width=48
    )


def test_loop_count_reuses_the_single_block(model_config: ModelConfig) -> None:
    model = TransformerClassifier(model_config, depth=3, shared=True)
    tokens = torch.randint(model_config.vocab_size, (2, model_config.seq_len, 2))
    calls = []
    handle = model.blocks[0].register_forward_hook(
        lambda module, args, output: calls.append(id(module))
    )
    try:
        multi = model(tokens, capture=True)
    finally:
        handle.remove()
    one = model(tokens, loops=1, capture=True)

    assert calls == [id(model.blocks[0])] * 3
    assert len(model.blocks) == 1
    assert multi.logits.shape == one.logits.shape == (2, model_config.num_classes)
    assert len(multi.states) == 3
    assert multi.states[0].shape == (2, model_config.seq_len, model_config.width)
    assert all(not state.requires_grad for state in multi.states)
    torch.testing.assert_close(one.states[0], multi.states[0])
    assert not torch.allclose(one.logits, multi.logits)
    torch.testing.assert_close(multi.logits, model(tokens, loops=3).logits)
    assert model(tokens).states == ()
    # Extra passes can be evaluated with the same weight tensors.
    assert len(model(tokens, loops=5, capture=True).states) == 5
    with pytest.raises(ValueError, match="Expected tokens of shape"):
        model(tokens[..., 0])
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            model(tokens, loops=invalid)


def test_shared_gradient_sums_all_untied_block_gradients(
    model_config: ModelConfig,
) -> None:
    looped = TransformerClassifier(model_config, depth=3, shared=True)
    untied = TransformerClassifier(model_config, depth=3, shared=False)
    shallow = TransformerClassifier(model_config, depth=1, shared=False)
    size = sum(p.numel() for p in looped.parameters())
    assert size == sum(p.numel() for p in shallow.parameters())
    assert size < sum(p.numel() for p in untied.parameters())
    for module_name in (
        "source_embedding",
        "destination_embedding",
        "output_norm",
        "classifier",
    ):
        getattr(untied, module_name).load_state_dict(
            getattr(looped, module_name).state_dict()
        )
    with torch.no_grad():
        untied.position.copy_(looped.position)
    for block in untied.blocks:
        block.load_state_dict(looped.blocks[0].state_dict())
    assert len({block.qkv.weight.data_ptr() for block in untied.blocks}) == 3

    tokens = torch.randint(model_config.vocab_size, (2, model_config.seq_len, 2))
    shared_logits = looped(tokens).logits
    untied_logits = untied(tokens).logits
    torch.testing.assert_close(shared_logits, untied_logits)
    shared_logits.square().mean().backward()
    untied_logits.square().mean().backward()
    for name, parameter in looped.blocks[0].named_parameters():
        copies = [block.get_parameter(name).grad for block in untied.blocks]
        assert parameter.grad is not None and parameter.grad.abs().max() > 0
        torch.testing.assert_close(parameter.grad, torch.stack(copies).sum(dim=0))
    with pytest.raises(ValueError, match="shared model"):
        untied(tokens, loops=2)


@pytest.mark.parametrize("device_name", ["cpu", "mps"])
def test_model_backprop_on_available_devices(
    model_config: ModelConfig, device_name: str
) -> None:
    if device_name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Apple Metal is unavailable")
    device = select_device(device_name)
    model = TransformerClassifier(model_config, depth=2, shared=True).to(device)
    tokens = torch.randint(
        model_config.vocab_size, (2, model_config.seq_len, 2), device=device
    )
    logits = model(tokens).logits
    logits.square().mean().backward()
    assert logits.device.type == device_name
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
