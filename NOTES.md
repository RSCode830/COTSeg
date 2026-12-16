# Implementation notes

The supplied unpublished draft specifies modality-specific ResNet-50 encoders, 256 feature channels at strides 4/8/16/32, two CTM layers with eight heads and 3x3 neighborhoods, AdamW, 150 epochs, lr/weight decay 1e-4, cosine decay and batch 8. This compact companion implements those modules and exposes unspecified choices in the configuration.

- **CTM (Eqs. 3-6):** valid spatial neighbors within each modality, including self, plus valid other modalities at the same pixel. One attention normalization covers both neighbor types. No dense image-wide graph is built.
- **OAST (Eqs. 7-14):** anchors are per sample and use predicted semantic probabilities from overlap, never GT labels. All overlap pixels contribute reliability-weighted features. With no overlap, anchors become their learned priors and support is zero; transfer remains admissible in single-modality regions, as the equations specify.
- **ECAD (Eqs. 15-18):** direct/transferred confidence, natural-log entropy and overlap support determine weights over admissible evidence only. A fully unobserved location has zero source weights and is excluded from loss and metrics.
- **Objectives (Eqs. 19-23):** full-resolution CE plus macro soft Dice; finest-scale anchor/modality CE and source-reliability KL. Reliability targets use detached correct-class probabilities; their normalization is evaluated in log space for stability.

Completion choices:

- Input adapters are learned 1x1 projections to RGB: identity initially for RGB, repeated channel average otherwise. They do not reconstruct missing modalities.
- Raw invalid values are zeroed before adaptation. ResNet convolutions and shortcuts are masked after every operation. Encoder BatchNorm running statistics are frozen, while affine and convolution weights remain trainable, for stable small-batch masked input.
- Binary masks and auxiliary labels are resized with nearest sampling. Coarse nodes represent sampled availability; extremely thin coverage can disappear at coarse scales. Original-resolution availability defines final supervision and reported coverage counts.
- Each scale has its own CTM/OAST/ECAD. Four fused feature maps are aligned to 1/4 scale, concatenated and decoded by two masked 3x3 blocks. Decoder GroupNorm and confidence-head widths are simple implementation choices.
- Auxiliary objectives are applied at the finest feature scale using nearest-sampled labels; the draft does not state its scale-supervision policy. They are not silently multiplied by four deep-supervision terms.
- Tau, agreement sensitivity, entropy/support coefficients default to 1; anchor cosine temperature is 0.1; auxiliary loss weights are 0.1 each. Exact values, Dice smoothing, decoder design and mask-pattern probabilities are not specified by the draft.

The default batch size is 2 as a convenience, with the stated architecture retained. Change it to 8 to use the draft's nominal batch setting. ImageNet pretraining is explicitly opt-in; random initialization is not equivalent to the draft's pretrained condition. GPU memory use, numerical correctness and training results have not been measured. No paper metric values, pretrained checkpoints, publication status or historical-source identity are asserted.
