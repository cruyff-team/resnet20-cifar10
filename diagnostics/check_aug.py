"""Checks the GPU crop/flip indexing in train.py against plain slicing (no training)."""
import torch, torch.nn.functional as F
torch.manual_seed(0)
X = torch.randn(8, 3, 32, 32); P = F.pad(X, (4, 4, 4, 4)); ar = torch.arange(32)
oy = torch.randint(0, 9, (8,)); ox = torch.randint(0, 9, (8,)); flip = torch.rand(8) < 0.5
rows = (oy[:, None] + ar)[:, :, None]; cols = ox[:, None] + torch.where(flip[:, None], 31 - ar, ar)
out = P[torch.arange(8)[:, None, None], :, rows, cols[:, None, :]].permute(0, 3, 1, 2)
for b in range(8):
    ref = P[b, :, oy[b]:oy[b] + 32, ox[b]:ox[b] + 32]
    ref = ref.flip(-1) if flip[b] else ref
    assert torch.equal(out[b], ref)
print("crop/flip indexing matches slicing for 8 random cases; flips:", flip.tolist())
