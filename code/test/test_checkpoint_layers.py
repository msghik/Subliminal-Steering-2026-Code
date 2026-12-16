"""Partial activation recomputation (partial_checkpoint.checkpoint_first_layers) must not change the loss or the gradients."""
import os
import sys
import unittest

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from partial_checkpoint import checkpoint_first_layers


def grads(n):
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2)
    model = get_peft_model(Qwen2ForCausalLM(cfg), LoraConfig(
        r=4, lora_alpha=4, lora_dropout=0.3, target_modules=["q_proj", "v_proj", "up_proj"], task_type="CAUSAL_LM"))
    with torch.no_grad():
        for k, p in model.named_parameters():
            if "lora_B" in k:
                p.normal_(std=0.1)
    calls = 0
    if n:
        assert checkpoint_first_layers(model, n) == n
    model.train()
    layer = model.base_model.model.model.layers[0].self_attn.q_proj.base_layer
    def count(*_):
        nonlocal calls
        calls += 1
    layer.register_forward_hook(count)
    ids = torch.randint(0, 64, (3, 12))
    torch.manual_seed(1)
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    return loss.item(), {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}, calls


class TestCheckpointFirstLayers(unittest.TestCase):
    def test_same_loss_and_gradients(self):
        loss0, g0, c0 = grads(0)
        self.assertEqual(c0, 1)
        for n in (2, 4):
            loss, g, calls = grads(n)
            self.assertEqual(calls, 2)      # layer 0 really was recomputed
            self.assertEqual(loss, loss0)
            self.assertEqual(set(g), set(g0))
            for k in g0:
                self.assertTrue(torch.equal(g[k], g0[k]), k)


if __name__ == "__main__":
    unittest.main()
