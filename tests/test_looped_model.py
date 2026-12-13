"""Local CPU unit & smoke tests for LoopedCausalLM and GSM8K answer extraction.

Uses a tiny randomly initialized Qwen2ForCausalLM (6 layers, hidden=64) so tests
run in seconds on CPU with zero downloads or GPU credits required.
"""

from __future__ import annotations

import os
import tempfile

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.data import extract_gsm8k_gold, extract_predicted_answer, is_correct_answer
from src.model import LoopConfig, LoopedCausalLM


def make_tiny_qwen() -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    return model


def test_k1_exact_identity():
    base = make_tiny_qwen()
    loop_cfg = LoopConfig(
        base_model_name="tiny-qwen2",
        prelude_layers=2,
        coda_layers=2,
        gate_type="selective",
        use_step_embed=True,
    )
    looped = LoopedCausalLM(base, loop_cfg)
    looped.eval()

    input_ids = torch.tensor([[10, 25, 42, 7, 99], [15, 3, 88, 12, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])

    with torch.no_grad():
        base_logits = base(input_ids=input_ids, attention_mask=attention_mask).logits
        loop_out = looped(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_loops=1,
            return_diagnostics=True,
        )
        loop_logits = loop_out["logits"]

    # Compare non-padded positions
    mask = attention_mask.bool()
    max_diff = (base_logits[mask] - loop_logits[mask]).abs().max().item()
    assert max_diff < 1e-4, f"K=1 mismatch with base model: max_diff={max_diff}"
    print(f"[PASS] K=1 exact identity check (max_diff={max_diff:.2e})")


def test_multistep_deep_supervision_and_grads():
    base = make_tiny_qwen()
    loop_cfg = LoopConfig(
        base_model_name="tiny-qwen2",
        prelude_layers=2,
        coda_layers=2,
        gate_type="selective",
        use_step_embed=True,
    )
    looped = LoopedCausalLM(base, loop_cfg)
    looped.train()

    input_ids = torch.randint(3, 250, (2, 12))
    labels = input_ids.clone()
    labels[:, :4] = -100

    out = looped(
        input_ids=input_ids,
        num_loops=4,
        return_all_steps=True,
        return_diagnostics=True,
    )
    assert len(out["all_logits"]) == 4
    assert len(out["diagnostics"]) == 4

    loss = sum(
        torch.nn.functional.cross_entropy(
            lg[:, :-1].reshape(-1, lg.size(-1)),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
        )
        for lg in out["all_logits"]
    ) / 4.0
    loss.backward()

    assert looped.gate.proj.weight.grad is not None and looped.gate.proj.weight.grad.abs().sum() > 0
    assert looped.step_embeddings.weight.grad is not None and looped.step_embeddings.weight.grad.abs().sum() > 0
    print(f"[PASS] Deep supervision & gradient flow check (loss={loss.item():.4f})")


def test_kv_cached_generation():
    base = make_tiny_qwen()
    loop_cfg = LoopConfig(
        base_model_name="tiny-qwen2",
        prelude_layers=2,
        coda_layers=2,
        gate_type="selective",
        use_step_embed=True,
    )
    looped = LoopedCausalLM(base, loop_cfg)
    looped.eval()

    prompt = torch.tensor([[10, 20, 30, 40]])
    # Compare K=1 cached generation against uncached greedy rollout
    gen_cached = looped.generate_looped(prompt, num_loops=1, max_new_tokens=6, eos_token_id=2)

    cur = prompt.clone()
    with torch.no_grad():
        for _ in range(6):
            logits = looped(cur, num_loops=1)["logits"]
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=-1)
            if nxt.item() == 2:
                break

    assert torch.equal(gen_cached, cur), f"KV cache mismatch: {gen_cached} vs {cur}"

    # Verify multi-loop K=3 cached generation runs cleanly
    gen_k3 = looped.generate_looped(prompt, num_loops=3, max_new_tokens=6, eos_token_id=2)
    assert gen_k3.shape[1] >= prompt.shape[1] + 1

    # Verify left-padded batched generation matches unbatched generation
    batch_ids = torch.tensor([[0, 0, 10, 20, 30, 40], [5, 15, 25, 35, 45, 55]])
    batch_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    gen_batch = looped.generate_looped(
        batch_ids, attention_mask=batch_mask, num_loops=1, max_new_tokens=6, eos_token_id=2
    )
    assert torch.equal(gen_batch[0, 6:], gen_cached[0, 4:]), (
        f"Left-padded batch mismatch: {gen_batch[0, 6:]} vs {gen_cached[0, 4:]}"
    )
    print("[PASS] KV-cached generation check (K=1 exact + K=3 multi-loop + left-padded batch)")


def test_save_and_reload():
    base = make_tiny_qwen()
    loop_cfg = LoopConfig(
        base_model_name="tiny-qwen2",
        prelude_layers=2,
        coda_layers=2,
        gate_type="selective",
        use_step_embed=True,
    )
    looped = LoopedCausalLM(base, loop_cfg)
    # Perturb gate & step embeddings so reload actually tests non-zero weights
    with torch.no_grad():
        looped.gate.proj.weight.fill_(0.05)
        looped.step_embeddings.weight.fill_(0.02)

    x = torch.tensor([[5, 11, 22, 33]])
    with torch.no_grad():
        logits_before = looped(x, num_loops=3)["logits"]

    with tempfile.TemporaryDirectory() as tmpdir:
        looped.save_pretrained(tmpdir)
        reloaded = LoopedCausalLM.from_pretrained(tmpdir)
        reloaded.eval()
        with torch.no_grad():
            logits_after = reloaded(x, num_loops=3)["logits"]

    max_diff = (logits_before - logits_after).abs().max().item()
    assert max_diff < 1e-5, f"Reload mismatch: {max_diff}"
    print(f"[PASS] Save & reload round-trip check (max_diff={max_diff:.2e})")


def test_gsm8k_answer_extraction():
    gold = "Natalia sold 48/2 = 24 clips in May.\nTotal = 48 + 24 = 72.\n#### 72"
    assert extract_gsm8k_gold(gold) == "72"
    assert is_correct_answer("Step 1... #### 72", gold)
    assert is_correct_answer("Therefore the answer is \\boxed{72.0}.", gold)
    assert is_correct_answer("Total clips sold is 72 clips.", gold)
    assert not is_correct_answer("Total clips sold is 48.", gold)
    assert extract_predicted_answer("#### $1,250") == "1250"
    print("[PASS] GSM8K answer extraction check")


if __name__ == "__main__":
    test_k1_exact_identity()
    test_multistep_deep_supervision_and_grads()
    test_kv_cached_generation()
    test_save_and_reload()
    test_gsm8k_answer_extraction()
    print("\nAll local unit & smoke tests passed!")
