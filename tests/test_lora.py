import unittest
import torch
from torch import nn
from types import SimpleNamespace
from evochat import ByteChat
from lora import install_lora, export_lora, restore_lora, LoRALinear


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mixer = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8))
        self.mlp = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 8))

    def forward(self, x):
        x = x + self.mixer(x)
        return x + self.mlp(x)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(512, 8)
        self.layers = nn.ModuleList([Layer() for _ in range(3)])

    def forward(self, inputs_embeds, **kwargs):
        x = inputs_embeds.cumsum(1)
        for layer in self.layers:
            x = layer(x)
        return SimpleNamespace(last_hidden_state=x)


class LoraTests(unittest.TestCase):
    def make_model(self):
        torch.manual_seed(19)
        return ByteChat(Backbone())

    def test_zero_initial_delta_and_only_selected_layers(self):
        model = self.make_model()
        x = torch.tensor([[256, 65, 66]])
        before = model(x).detach()
        install_lora(model, rank=2, layers=2, alpha=4)
        torch.testing.assert_close(before, model(x), rtol=0, atol=0)
        self.assertFalse(any(isinstance(m, LoRALinear) for m in model.backbone.layers[0].modules()))
        self.assertEqual(sum(isinstance(m, LoRALinear) for m in model.backbone.modules()), 8)
        for name, parameter in model.backbone.named_parameters():
            self.assertEqual(parameter.requires_grad, name.endswith(('.a.weight', '.b.weight')))

    def test_gradients_and_roundtrip(self):
        model = self.make_model()
        install_lora(model, rank=2, layers=2, alpha=4)
        x = torch.tensor([[256, 65, 66]])
        frozen = {n: p.detach().clone() for n,p in model.backbone.named_parameters() if not p.requires_grad}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
        for _ in range(2):
            optimizer.zero_grad()
            model(x).square().mean().backward()
            optimizer.step()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for n,p in model.backbone.named_parameters() if n.endswith('.a.weight')))
        for n,p in model.backbone.named_parameters():
            if n in frozen: torch.testing.assert_close(frozen[n], p, rtol=0, atol=0)
        state = export_lora(model)
        self.assertEqual(len(state['weights']), 16)
        restored = self.make_model()
        restored.embedding.load_state_dict(model.embedding.state_dict())
        restored.head.load_state_dict(model.head.state_dict())
        restore_lora(restored, state)
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)

    def test_reject_incompatible_or_incomplete_state(self):
        model = self.make_model()
        with self.assertRaises(ValueError): install_lora(model, rank=0, layers=2, alpha=4)
        with self.assertRaises(ValueError): install_lora(model, rank=2, layers=4, alpha=4)
        self.assertIsNone(export_lora(model))
        install_lora(model, rank=2, layers=2, alpha=4)
        state = export_lora(model)
        state['weights'].pop(next(iter(state['weights'])))
        with self.assertRaises(ValueError): restore_lora(self.make_model(), state)
        with self.assertRaises(ValueError): install_lora(model, rank=3, layers=2, alpha=4)
