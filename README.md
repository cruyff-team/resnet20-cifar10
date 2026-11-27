# ResNet-20 on CIFAR-10: reproduction of He et al. 2015, Sec. 4.2

## Result: 8.19% test error (819 / 10,000); the paper reports 8.75%

| | Test error | Misclassified / 10,000 | Source |
|---|---|---|---|
| **This run** (ResNet-20, seed 2015, final iteration 64,000) | **8.19 %** | **819** | `logs/final_metrics.json`; recomputed from the checkpoint alone by `eval.py` → `logs/eval_stdout.txt` ("MATCH") |
| Paper | 8.75 % | (not given) | Table 6, p.7 of arXiv:1512.03385v1, row "ResNet 20 0.27M 8.75" |

Paper's Table 6 caption (p.7):

> "Table 6. Classification error on the CIFAR-10 test set. All methods are with data augmentation.
> For ResNet-110, we run it 5 times and show "best (mean±std)" as in [43]."

The text and Table 6 were checked against the rendered page (`paper_img/p-07.png`).

**Single run or best of several?** The paper doesn't say for ResNet-20. Only ResNet-110 is
described as "best (mean±std)" of 5 runs. Our number is from one run with one seed, so it doesn't
show how much the error varies between runs. For scale, the paper's ResNet-110 has a std of 0.16
over its 5 runs. Our 8.19% is 0.56 points below the paper's 8.75%. With a single run, we can't
tell whether that gap is seed noise or comes from one of the readings in `DEVIATIONS.md`.

The final iteration is reported, as the paper describes. The test set was only used for the
per-epoch log; no checkpoint was chosen by test error. For reference, the per-epoch test error over
the last 41 epochs, after the lr drop to 0.001, ranged from 7.98% to 8.29%
(`logs/train_log.csv`, rows 125–165).

## Training curve (from `logs/train_log.csv`)

| Epoch | Iteration | lr | Train error (running, augmented) | Test error |
|---|---|---|---|---|
| 1 | 390 | 0.1 | 59.40 % | 47.35 % |
| 82 | 31,980 | 0.1 | 8.14 % | 13.93 % |
| 83 | 32,370 | 0.1→0.01 at 32k | 5.40 % | 8.90 % |
| 123 | 47,970 | 0.01 | 1.45 % | 8.64 % |
| 124 | 48,360 | 0.01→0.001 at 48k | 1.22 % | 8.22 % |
| 165 | 64,000 | 0.001 | 0.82 % (last 40 iterations only) | **8.19 %** |

## How to run

You need Docker with the NVIDIA runtime. On Windows, use Git Bash.

```bash
cd resnet_cifar
bash run.sh
```

`run.sh` does the following, and everything it prints goes to `logs/run_stdout.txt`:
1. Builds the image `resnet-cifar-he15:1` (FROM `pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime`).
2. Runs a GPU check inside the container and writes `logs/gpu_check.txt`. It stops if CUDA isn't available.
3. Downloads CIFAR-10 with torchvision into `data/` and writes `logs/data_checksums.txt`. The tarball's md5 `c58f30108f718f92721af3b95e74349a` is torchvision's expected value. The Toronto server is slow (about 100 KB/s, about 30 min).
4. Runs `python train.py --seed 2015`: 64k iterations, logged every epoch.
5. Runs `python eval.py`, which recomputes the test error from the checkpoint and prints MATCH or MISMATCH.

To check the number again without retraining:

```bash
MSYS_NO_PATHCONV=1 docker run --rm --gpus all -v "$(pwd -W):/work" -w /work resnet-cifar-he15:1 python eval.py
```

## Files

| File | Contents |
|---|---|
| `resnet.py` | ResNet-20 with option A shortcuts, He init, data loading, evaluation |
| `train.py` | Training as in Sec. 4.2. Asserts 20 weighted layers and 0.27M parameters (exact: 269,722). |
| `eval.py` | Standalone test-error check from the checkpoint. The per-pixel mean is stored in the checkpoint. |
| `DEVIATIONS.md` | What follows the paper, with quotes, and our reading of each ambiguous point |
| `diagnostics/check_aug.py` | Checks the GPU crop/flip indexing against plain slicing |
| `diagnostics/time_probe.py` | Timing probe on random data; not a result |
| `logs/train_log.csv` | Per epoch: iteration, lr, running train loss/error, test loss/error/count, seconds |
| `logs/final_metrics.json` | Test error, misclassified count, seed, iterations, hyperparameters, versions, GPU |
| `logs/gpu_check.txt`, `logs/data_checksums.txt`, `logs/run_stdout.txt`, `logs/eval_stdout.txt` | Evidence from the run |
| `checkpoints/resnet20_final.pt` | Weights at iteration 64,000. sha256 `66121546d6904bf8d2de283525ce58913311f87d669b200af8b5cdd382b2d687` |
| `paper_dl/1512.03385v1.pdf`, `paper_text.txt`, `paper_img/p-07.png` | The paper, its text layer, and the rendered page 7 |

## Details of the run

- Software: torch 2.9.1+cu126, CUDA 12.6, cuDNN 9.10.2, Python 3.11.14.
- GPU: RTX 3080 Laptop. The run used float32 with TF32 off and deterministic cuDNN.
- Training took 2,694 s (45 min), longer than the roughly 26 min estimate. Epochs slowed from about 8.5 s to as much as 52 s between roughly epochs 40 and 120. During that stretch the GPU was only about 17% busy at 85 °C, while Steam and an Android emulator were running on the host. This only affects the `seconds` column.
