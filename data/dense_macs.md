# Per-image parameter and dense MAC accounting

Run `python dense_macs.py` to print the CSV. The formulas require only Python 3.8 or later. The method keys match the anonymous evaluation files. A blank cost for Ultra indicates that its state-space operations have no matching count in this analysis. Its parameter count is from the architecture record.

The RGB branch takes a 256 by 256 input. Its stride-two, kernel-two transposed convolutions count one kernel application per input position. Each transformer configuration runs one complete frozen ViT-S/14 at 448 by 448, even when reading only block 6. Attention uses 1,024 patches, one class token and four registers. There are 12 blocks, each with six heads of width 64. The two attention products contribute 2 × 1,029² × 384 MACs per block. One decoder takes 768 input channels, including a zero-filled half in each single-depth run. Two independent decoders reuse one encoder. Only allocated parameters are counted, including frozen weights, affine terms and biases.

One multiply-accumulate counts as one MAC. One GMAC equals one billion MACs. The reported operations cover dense convolution, transposed convolution, linear projections and the attention matrix products. They exclude biases, normalization, activation, scaling, softmax, pooling, interpolation, elementwise fusion and thresholding. The values describe arithmetic size. They do not measure latency or include all floating-point operations.

The three components were separately cross-checked against one local CPU PyTorch forward pass with shape hooks. Parameter totals were compared with model parameters. No training data or weights are needed to run this formula check.
