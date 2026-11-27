"""Reviewer's independent ResNet-20 evaluator. Does NOT import resnet.py or torchvision.
Checks raw CIFAR-10 batch md5s against the official values, recomputes the per-pixel mean from the 5 raw
train batches and compares it with the checkpoint's, then runs the forward pass in float64 NumPy
(BN in inference mode from running stats, option-A shortcuts) and counts argmax errors.
Usage: python -I indep_eval.py CKPT BATCHDIR"""
import sys, hashlib, pickle, numpy as np, torch

ckpt, d = sys.argv[1], sys.argv[2]
OFFICIAL = {"data_batch_1": "c99cafc152244af753f735de768cd75f", "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
            "data_batch_3": "54ebc095f3ab1f0389bbae665268c751", "data_batch_4": "634d18415352ddfa80567beed471001a",
            "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb", "test_batch": "40351d587109b95175f43aff81a1287e"}
for k, v in OFFICIAL.items():
    got = hashlib.md5(open(f"{d}/{k}", "rb").read()).hexdigest()
    assert got == v, (k, got); print(f"md5 {k} OK")
def batch(k):
    b = pickle.load(open(f"{d}/{k}", "rb"), encoding="bytes")
    return b[b"data"].reshape(-1, 3, 32, 32), np.array(b[b"labels"], np.int64)

ck = torch.load(ckpt, map_location="cpu", weights_only=False)
sd = {k: v.double().numpy() for k, v in ck["state_dict"].items() if v.is_floating_point()}
n = ck["n"]; print("n =", n, "iters =", ck["iters"], "seed =", ck["seed"])
nparam = sum(v.size for k, v in sd.items() if not ("running" in k))
print("trainable parameters:", nparam)

tr = np.concatenate([batch(f"data_batch_{i}")[0] for i in range(1, 6)])
mean = (tr.astype(np.float64) / 255).mean(0)
print("train images:", len(tr), " max |my mean - ckpt mean| =", np.abs(mean - ck["mean"].double().numpy()).max())

def conv(x, w, s):  # 3x3, pad 1, stride s, no bias; im2col + matmul
    N, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    Ho, Wo = (H - 1) // s + 1, (W - 1) // s + 1
    cols = np.stack([xp[:, :, i:i + s * Ho:s, j:j + s * Wo:s] for i in range(3) for j in range(3)], 2)  # N,C,9,Ho,Wo
    cols = cols.transpose(0, 3, 4, 1, 2).reshape(N * Ho * Wo, C * 9)
    out = cols @ w.reshape(w.shape[0], -1).T
    return out.reshape(N, Ho, Wo, -1).transpose(0, 3, 1, 2)
def bn(x, p):
    g, b, m, v = sd[p + ".weight"], sd[p + ".bias"], sd[p + ".running_mean"], sd[p + ".running_var"]
    return (x - m[None, :, None, None]) / np.sqrt(v + 1e-5)[None, :, None, None] * g[None, :, None, None] + b[None, :, None, None]
relu = lambda x: np.maximum(x, 0)

def forward(x):
    x = relu(bn(conv(x, sd["conv.weight"], 1), "bn"))
    for i in range(3 * n):
        p = f"blocks.{i}"
        w1 = sd[p + ".conv1.weight"]; s = 2 if (i % n == 0 and i > 0) else 1
        y = relu(bn(conv(x, w1, s), p + ".bn1"))
        y = bn(conv(y, sd[p + ".conv2.weight"], 1), p + ".bn2")
        sc = x[:, :, ::s, ::s]
        if y.shape[1] > sc.shape[1]:
            sc = np.pad(sc, ((0, 0), (0, y.shape[1] - sc.shape[1]), (0, 0), (0, 0)))
        x = relu(y + sc)
    x = x.mean((2, 3))
    return x @ sd["fc.weight"].T + sd["fc.bias"]

X, Y = batch("test_batch")
wrong, nll = 0, 0.0
for i in range(0, len(X), 500):
    z = forward(X[i:i + 500].astype(np.float64) / 255 - mean)
    t = Y[i:i + 500]
    wrong += int((z.argmax(1) != t).sum())
    zm = z.max(1, keepdims=True); lse = (zm[:, 0] + np.log(np.exp(z - zm).sum(1)))
    nll += (lse - z[np.arange(len(t)), t]).sum()
print(f"test: n={len(X)} misclassified={wrong} error={100 * wrong / len(X):.2f}% mean_CE={nll / len(X):.5f}")
