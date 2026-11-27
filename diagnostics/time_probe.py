"""Timing probe only (random data, not a result): ms per training iteration for ResNet-20,
batch 128, fp32, deterministic cuDNN, same settings as train.py. Also prints the parameter count."""
import time, torch, torch.nn.functional as F, sys
sys.path.insert(0, "/work")
from resnet import CifarResNet
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
m = CifarResNet(3).cuda(); print("params", sum(p.numel() for p in m.parameters()), "weighted layers", m.n_weighted_layers())
opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
x = torch.randn(128, 3, 32, 32, device="cuda"); y = torch.randint(0, 10, (128,), device="cuda")
def step():
    loss = F.cross_entropy(m(x), y); opt.zero_grad(); loss.backward(); opt.step()
for _ in range(50): step()
torch.cuda.synchronize(); t = time.time()
for _ in range(500): step()
torch.cuda.synchronize(); ms = (time.time() - t) / 500 * 1000
print(f"{ms:.2f} ms/iter -> 64k iters ~ {ms * 64000 / 60000:.1f} min (excl. per-epoch test eval)")
