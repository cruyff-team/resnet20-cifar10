"""Standalone check: recompute the CIFAR-10 test error from the saved checkpoint alone
(the per-pixel mean is stored in the checkpoint). Prints MATCH/MISMATCH against final_metrics.json.
Usage: python eval.py [--ckpt checkpoints/resnet20_final.pt] [--data data]"""
import argparse, json, os
import torch
from resnet import CifarResNet, load_cifar, evaluate

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="checkpoints/resnet20_final.pt")
p.add_argument("--data", default="data")
p.add_argument("--metrics", default="logs/final_metrics.json")
args = p.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
ck = torch.load(args.ckpt, map_location="cpu")
model = CifarResNet(ck["n"]); model.load_state_dict(ck["state_dict"]); model.to(dev)
_, _, Xte8, Yte = load_cifar(args.data)
X = (Xte8.float().div(255) - ck["mean"]).to(dev); Y = Yte.to(dev)
loss, wrong = evaluate(model, X, Y)
print(f"device: {dev}")
print(f"checkpoint: {args.ckpt} (ResNet-{6 * ck['n'] + 2}, seed {ck['seed']}, iterations {ck['iters']})")
print(f"test images: {len(Y)}")
print(f"misclassified: {wrong}")
print(f"test error: {100.0 * wrong / len(Y):.2f}%")
print(f"mean test cross-entropy: {loss:.5f}")
if os.path.exists(args.metrics):
    m = json.load(open(args.metrics))
    print(f"final_metrics.json says {m['test_misclassified']} misclassified -> "
          f"{'MATCH' if m['test_misclassified'] == wrong else 'MISMATCH'}")
