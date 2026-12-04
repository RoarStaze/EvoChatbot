import torch
from torch import nn
from torch.nn import functional as F

BOS, EOS, VOCAB = 256, 257, 258

def prompt_ids(prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Expected nonempty prompt')
    return [BOS, *f'User: {prompt}\nAssistant: '.encode('utf-8')]

def record(row, mode, limit):
    if mode == 'chat':
        prefix = prompt_ids(row['prompt'])
        answer = row['response']
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError('Expected nonempty response')
        target = [*answer.encode('utf-8'), EOS]
        ids = prefix + target
        labels = [-100] * len(prefix) + target
    else:
        text = row['text']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Expected nonempty text')
        ids = [BOS, *text.encode('utf-8'), EOS]
        labels = ids.copy()
    if len(ids) > limit:
        raise ValueError('Record exceeds context limit; split text or shorten conversation')
    return ids, labels

class ByteChat(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        original = backbone.embed_tokens.weight
        self.embedding = nn.Embedding(VOCAB, original.shape[1], device=original.device)
        self.head = nn.Linear(original.shape[1], VOCAB, bias=False, device=original.device)
        with torch.no_grad():
            self.embedding.weight.normal_(0, max(original.float().std().item(), 1e-4))
    def forward(self, ids):
        hidden = self.backbone(inputs_embeds=self.embedding(ids).to(self.backbone.embed_tokens.weight.dtype), attention_mask=None, use_cache=False, return_dict=True).last_hidden_state
        return self.head(hidden.float())

def objective(model, ids, labels, target_index=None):
    """Predict each target using only its preceding bytes, never the suffix."""
    if len(ids) != len(labels):
        raise ValueError('Input and label lengths differ')
    positions = [i for i in range(1, len(labels)) if labels[i] != -100]
    if target_index is not None:
        if target_index not in positions:
            raise ValueError('Invalid or masked target index')
        positions = [target_index]
    if not positions:
        raise ValueError('No supervised targets')
    device = next(model.parameters()).device
    losses = []
    for i in positions:
        prefix = torch.tensor([ids[:i]], device=device)
        target = torch.tensor([labels[i]], device=device)
        logits = model(prefix)[:, -1, :]
        losses.append(F.cross_entropy(logits, target))
    return torch.stack(losses).mean(), len(positions)

@torch.no_grad()
def assert_causal(model):
    device = next(model.parameters()).device
    a = torch.tensor([[BOS, 65, 66, 67]], device=device)
    b = torch.tensor([[BOS, 65, 88, 89]], device=device)
    left, right = model(a)[:, :2], model(b)[:, :2]
    torch.testing.assert_close(left, right, rtol=1e-3, atol=1e-3)

@torch.no_grad()
def generate(model, ids, max_new, device):
    ids = list(ids)
    output = []
    for _ in range(max_new):
        logits = model(torch.tensor([ids], device=device))[0, -1].clone()
        logits[BOS] = -torch.inf
        token = int(logits.argmax())
        if token == EOS:
            break
        ids.append(token)
        output.append(token)
    return bytes(output).decode('utf-8', errors='replace')
