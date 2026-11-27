# Readings and deviations from He et al. 2015 (CIFAR-10, Sec. 4.2)

Paper: K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition",
arXiv:1512.03385v1. The PDF is `paper_dl/1512.03385v1.pdf`, sha256
`1e0651b6810ecba34a3dbc5b5b0209226f889004607c1f203540a48d64e5a93a`. Its text layer extracts
cleanly with pypdf into `paper_text.txt`, so no OCR was needed. Page numbers below are the PDF's
page numbers, which match the printed ones. Quotes from p.7 (Sec. 4.2 and Table 6) were checked
against the rendered page `paper_img/p-07.png`. Quotes from p.3–4 (Sec. 3.1, 3.3, 3.4) are copied
from the text layer and weren't compared with a render.

## Followed as written

| Item | Paper (quote, page) | Here |
|---|---|---|
| Architecture | "The first layer is 3×3 convolutions. Then we use a stack of 6n layers with 3×3 convolutions on the feature maps of sizes {32, 16, 8} respectively, with 2n layers for each feature map size. The numbers of filters are {16, 32, 64} respectively. The subsampling is performed by convolutions with a stride of 2. The network ends with a global average pooling, a 10-way fully-connected layer, and softmax." (p.7) | `resnet.CifarResNet(n=3)`; `train.py` asserts 20 weighted layers |
| Shortcuts | "On this dataset we use identity shortcuts in all cases (i.e., option A)" (p.7); "(A) The shortcut still performs identity mapping, with extra zero entries padded for increasing dimensions. … when the shortcuts go across feature maps of two sizes, they are performed with a stride of 2." (p.4) | `Block.shortcut`: `x[:, :, ::2, ::2]`, then zero-padded channels |
| Parameter count | Table 6: "ResNet 20 0.27M" (p.7) | asserted: the count rounds to 0.27M (exact count in `logs/final_metrics.json`) |
| BN / ReLU placement | "We adopt batch normalization (BN) [16] right after each convolution and before activation" (Sec. 3.4, p.4); "We adopt the second nonlinearity after the addition" (Sec. 3.1, p.3) | conv → BN → ReLU, and ReLU after the addition |
| Optimizer | "We use a weight decay of 0.0001 and momentum of 0.9, and adopt the weight initialization in [13] and BN [16] but with no dropout. These models are trained with a mini-batch size of 128 on two GPUs. We start with a learning rate of 0.1, divide it by 10 at 32k and 48k iterations, and terminate training at 64k iterations" (p.7) | SGD, momentum 0.9, wd 1e-4, batch 128, lr 0.1 → 0.01 at iteration 32,000 → 0.001 at 48,000, stop at 64,000 |
| Augmentation | "4 pixels are padded on each side, and a 32×32 crop is randomly sampled from the padded image or its horizontal flip. For testing, we only evaluate the single view of the original 32×32 image." (p.7) | GPU-side pad/crop/flip in `train.py`; `diagnostics/check_aug.py` checks the indexing against plain slicing |
| Input | "The network inputs are 32×32 images, with the per-pixel mean subtracted." (p.7) | mean of each of the 3×32×32 positions over the training images; no division by std |

## Places where the paper is ambiguous: our reading

1. **50k training images, not 45k.** The paper says "We present experiments trained on the
   training set and evaluated on the test set" and "terminate training at 64k iterations, which is
   determined on a 45k/5k train/val split" (p.7). We read this as: the 45k/5k split was only used
   to pick 64k, and the reported models train on all 50k. That's what we do. There's no
   validation split.
2. **One GPU, so BN statistics come from 128 images.** The paper trains "with a mini-batch size
   of 128 on two GPUs" (p.7). With data-parallel training of that era, each GPU would normally
   compute BN statistics on its own 64 images. We use one GPU and standard BN over all 128.
   That's a small change to the noise in the BN statistics. Gradients still cover the full
   batch of 128.
3. **Weight decay covers all parameters,** including the BN γ/β and the FC bias. The paper
   doesn't exclude any parameters.
4. **Initialisation.** [13] is He et al., "Delving deep into rectifiers". We use a zero-mean
   Gaussian with std √(2/fan_in), where fan_in = k²·c_in, for every conv and for the FC layer.
   FC bias is 0, BN γ = 1 and β = 0. The paper doesn't say how the FC layer is initialised.
5. **Padding value.** We pad the mean-subtracted image with zeros, which is the same as padding
   the raw image with the per-pixel mean. The paper and [24] don't say which value is used.
6. **Batching.** Each epoch reshuffles the 50k images and uses full batches of 128 (390 per
   epoch, so the last 80 images of each shuffle are skipped). 64,000 iterations is 164 full
   epochs plus 40 iterations into epoch 165. The learning-rate drops happen exactly at
   iterations 32,000 and 48,000. The paper only gives iteration counts.
7. **BN at test time** uses PyTorch's running averages (momentum 0.1). The paper doesn't describe
   how the test-time BN statistics are computed.
8. **Numerics.** float32 with TF32 disabled and deterministic cuDNN.

## How the paper's figure was produced

Table 6's caption says "For ResNet-110, we run it 5 times and show 'best (mean±std)' as in [43]"
(p.7). For ResNet-20 the paper gives one number, 8.75, and doesn't say how many runs it came
from. It may be a single run, but the paper doesn't state this. We did one run with one seed,
so run-to-run variation isn't measured here. As a scale, the paper's ResNet-110 has std 0.16
over its 5 runs.
