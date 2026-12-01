"""Check serialized per-request switching on tiny, randomly initialized Inkling modules."""

import argparse
import copy
import json
from pathlib import Path

import torch
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig, __version__

TRANSFORMERS_REVISION = "d8f10a82213a3a9db48385aba3a4b57ab535de50"


@torch.inference_mode()
def two_steps(model: Inkling2LoopForCausalLM) -> tuple[torch.Tensor, torch.Tensor, int]:
    prompt = torch.tensor([[2, 5, 11, 3]])
    step = torch.tensor([[9]])
    prefill = model(input_ids=prompt, use_cache=True)
    continuation = model(input_ids=step, cache=prefill.cache, use_cache=True)
    return prefill.logits, continuation.logits, len(continuation.cache.layers)


@torch.inference_mode()
def reuse_shallow_cache(model: Inkling2LoopForCausalLM, shallow: int) -> torch.Tensor:
    model.config.loop_num_passes = shallow
    prefill = model(input_ids=torch.tensor([[2, 5, 11, 3]]), use_cache=True)
    model.config.loop_num_passes = 3
    continuation = model(
        input_ids=torch.tensor([[9]]), cache=prefill.cache, use_cache=True
    )
    return continuation.logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(3729)
    torch.set_num_threads(1)
    config = Inkling2LoopTextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=32,
        d_rel=4,
        rel_extent=32,
        max_position_embeddings=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        n_layers_per_attn_res_block=1,
        layer_types=["hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid_sliding"],
        loop_layer_index_start=1,
        loop_layer_index_end=3,
        loop_num_passes=3,
        loop_gate_rank=4,
        eos_token_id=1,
    )
    model = Inkling2LoopForCausalLM(config).eval()
    weight_ids = tuple(id(parameter) for parameter in model.parameters())
    references = {}
    for depth in (1, 2, 3):
        fixed_config = copy.deepcopy(config)
        fixed_config.loop_num_passes = depth
        fixed = Inkling2LoopForCausalLM(fixed_config).eval()
        fixed.load_state_dict(model.state_dict())
        references[depth] = two_steps(fixed)

    results = []
    for depth in (1, 3, 2, 1):
        model.config.loop_num_passes = depth
        before, after, slots = two_steps(model)
        expected_before, expected_after, expected_slots = references[depth]
        torch.testing.assert_close(before, expected_before, rtol=0, atol=0)
        torch.testing.assert_close(after, expected_after, rtol=0, atol=0)
        assert slots == expected_slots == 4 + 2 * (depth - 1)
        assert tuple(id(parameter) for parameter in model.parameters()) == weight_ids
        results.append(
            {"depth": depth, "cache_slots": slots, "matches_fixed_depth_bitwise": True}
        )

    delta = (references[1][1] - references[3][1]).abs().max().item()
    assert delta > 0
    mixed_delta = (reuse_shallow_cache(model, 1) - references[3][1]).abs().max().item()
    assert mixed_delta > 0
    two_to_three = None
    try:
        reuse_shallow_cache(model, 2)
    except IndexError as error:
        two_to_three = type(error).__name__
    output = {
        "provenance": "measured architecture smoke with random weights",
        "transformers_revision": TRANSFORMERS_REVISION,
        "transformers_version": __version__,
        "torch_version": torch.__version__,
        "device": "cpu",
        "physical_layers": config.num_hidden_layers,
        "core_layers": config.loop_layer_index_end - config.loop_layer_index_start,
        "parameters": sum(p.numel() for p in model.parameters()),
        "same_parameter_objects_across_requests": True,
        "depth_one_vs_three_max_logit_delta": delta,
        "mid_sequence_cache_reuse": {
            "one_to_three_logit_delta_vs_fresh_three": mixed_delta,
            "two_to_three_error": two_to_three,
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
