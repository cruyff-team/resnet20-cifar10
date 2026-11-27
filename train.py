"""Train ResNet-20 on CIFAR-10 as in He et al. 2015, Sec. 4.2:
SGD momentum 0.9, weight decay 1e-4, batch 128, lr 0.1 divided by 10 at 32k and 48k iterations,
stop at 64k iterations. Augmentation: 4-pixel padding, random 32x32 crop, random horizontal flip,
per-pixel mean subtracted. Test set used only for logging; the final iteration is reported."""
import argparse, json, os, time, platform
import torch
import torch.nn.functional as F
from resnet import CifarResNet, load_cifar, per_pixel_mean, evaluate

p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=2015)
p.add_argument("--n", type=int, default=3)
p.add_argument("--iters", type=int, default=64000)
p.add_argument("--milestones", type=int, nargs=2, default=[32000, 48000])
p.add_argument("--lr", type=float, default=0.1)
p.add_argument("--wd", type=float, default=1e-4)
p.add_argument("--momentum", type=float, default=0.9)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--data", default="data")
p.add_argument("--logs", default="logs")
p.add_argument("--ckpt", default="checkpoints/resnet20_final.pt")
args = p.parse_args()

assert torch.cuda.is_available(), "CUDA not available - refusing to fall back to CPU"
dev = torch.device("cuda")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(args.seed)
os.makedirs(args.logs, exist_ok=True); os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
print(f"torch {torch.__version__}  cuda {torch.version.cuda}  cudnn {torch.backends.cudnn.version()}  "
      f"gpu {torch.cuda.get_device_name(0)}  seed {args.seed}  iters {args.iters}", flush=True)

Xtr8, Ytr, Xte8, Yte = load_cifar(args.data)
mean = per_pixel_mean(Xtr8)
Xtr = (Xtr8.float().div(255) - mean).to(dev)
Xte = (Xte8.float().div(255) - mean).to(dev)
Ytr, Yte = Ytr.to(dev), Yte.to(dev)
Xtr_pad = F.pad(Xtr, (4, 4, 4, 4))  # zero padding of the mean-subtracted image
print(f"train {tuple(Xtr.shape)}  test {tuple(Xte.shape)}")

model = CifarResNet(args.n).to(dev)
nparams = sum(p.numel() for p in model.parameters())
print(f"ResNet-{6 * args.n + 2}: {model.n_weighted_layers()} weighted layers, {nparams} parameters")
assert model.n_weighted_layers() == 6 * args.n + 2
if args.n == 3:
    assert round(nparams / 1e6, 2) == 0.27, "Table 6 lists 0.27M parameters for ResNet-20"

opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.wd)
sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=args.milestones, gamma=0.1)  # stepped per iteration

g = torch.Generator(device=dev).manual_seed(args.seed)
ar = torch.arange(32, device=dev)


def augmented_batch(idx):
    B = len(idx)
    oy = torch.randint(0, 9, (B,), device=dev, generator=g)
    ox = torch.randint(0, 9, (B,), device=dev, generator=g)
    flip = torch.rand(B, device=dev, generator=g) < 0.5
    rows = (oy[:, None] + ar)[:, :, None]                                   # (B,32,1)
    cols = ox[:, None] + torch.where(flip[:, None], 31 - ar, ar)            # (B,32)
    x = Xtr_pad[idx]                                                        # (B,3,40,40)
    x = x[torch.arange(B, device=dev)[:, None, None], :, rows, cols[:, None, :]]  # (B,32,32,3)
    return x.permute(0, 3, 1, 2).contiguous(), Ytr[idx]


fields = ["epoch", "iter_end", "lr", "train_loss", "train_error_pct", "test_loss", "test_error_pct",
          "test_misclassified", "seconds"]
log = open(os.path.join(args.logs, "train_log.csv"), "w"); log.write(",".join(fields) + "\n")
N, it, epoch = len(Xtr), 0, 0
t_start = time.time()
while it < args.iters:
    t0 = time.time(); epoch += 1
    perm = torch.randperm(N, device=dev, generator=g)
    model.train()
    sl, sw, sn = torch.zeros((), device=dev), torch.zeros((), device=dev), 0
    lr_used = opt.param_groups[0]["lr"]
    for b in range(N // args.batch):              # full batches only (390 per epoch)
        if it >= args.iters:
            break
        x, y = augmented_batch(perm[b * args.batch:(b + 1) * args.batch])
        out = model(x)
        loss = F.cross_entropy(out, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step(); it += 1
        sl += loss.detach() * len(y); sw += (out.argmax(1) != y).sum(); sn += len(y)
    tel, tew = evaluate(model, Xte, Yte)
    lr_end = opt.param_groups[0]["lr"]
    row = dict(epoch=epoch, iter_end=it, lr=f"{lr_used:g}" if lr_used == lr_end else f"{lr_used:g}->{lr_end:g}",
               train_loss=f"{sl.item() / sn:.5f}", train_error_pct=f"{100 * sw.item() / sn:.2f}",
               test_loss=f"{tel:.5f}", test_error_pct=f"{tew / 100:.2f}", test_misclassified=tew,
               seconds=f"{time.time() - t0:.1f}")
    log.write(",".join(str(row[k]) for k in fields) + "\n"); log.flush()
    print("  ".join(f"{k}={row[k]}" for k in fields), flush=True)
log.close()

torch.save({"state_dict": model.state_dict(), "mean": mean, "n": args.n, "seed": args.seed, "iters": it}, args.ckpt)
metrics = {
    "model": f"ResNet-{6 * args.n + 2}", "parameters": nparams,
    "test_error_pct": round(tew / 100, 2), "test_misclassified": tew, "test_total": len(Yte),
    "final_iteration": it, "epochs_started": epoch, "seed": args.seed,
    "batch_size": args.batch, "lr": args.lr, "lr_milestones": args.milestones, "momentum": args.momentum,
    "weight_decay": args.wd, "train_images": N,
    "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
    "cudnn_version": torch.backends.cudnn.version(), "gpu_name": torch.cuda.get_device_name(0),
    "python": platform.python_version(), "checkpoint": args.ckpt,
    "training_seconds": round(time.time() - t_start, 1),
}
json.dump(metrics, open(os.path.join(args.logs, "final_metrics.json"), "w"), indent=2)
print(json.dumps(metrics, indent=2))
