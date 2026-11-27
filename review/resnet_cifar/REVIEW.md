# Review of resnet_cifar/ ResNet-20 test error (reviewer, 2026-11-26). No retraining.

| Number | Claimed | Measured | Command | Log |
|---|---|---|---|---|
| Test errors | 819/10000 (8.19%) | 819/10000 (8.19%) | project `eval.py` in resnet-cifar-he15:1, GPU, project mounted read-only | `eval_rerun_stdout.txt` |
| Test errors (independent) | 819 | 819 | `python -I indep_eval.py <ckpt> <batches>`: float64 NumPy, raw CIFAR pickles, no project code, --network none | `indep_eval_stdout.txt` |
| Mean test CE | 0.34520 | 0.34520 | same | same |
| Parameters | 269,722 | 269,722 (from checkpoint tensors) | same | same |
| Per-pixel mean in ckpt | from 50k train images | matches my recomputation from the raw batches to 3e-8 | same | same |
| Data | logs/data_checksums.txt | sha256 identical; batch md5s match the official CIFAR-10 values | sha256sum / script | `hashes_now.txt` |
| Checkpoint | sha256 66121546… in README | identical | sha256sum | `hashes_now.txt` |
| Paper 8.75% | Table 6 row | "ResNet 20 0.27M 8.75" in resnet_cifar/paper_text.txt l.848 | grep | - |

train.py calls torch.save only once, after the last iteration (64000), so the checkpoint wasn't picked by test error.
Not verified: that run.sh reproduces this checkpoint from scratch (needs a ~30-45 min retrain).
