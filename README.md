<div align="center">

# Deep-Learning-Sharif-Fall-2026

### Graduate Deep Learning Coursework — Lectures, Theory Solutions, Practical Notebooks & Exams

[![Course](https://img.shields.io/badge/Course-Deep%20Learning%20(Fall%202026)-0F4C81?style=flat-square)](https://github.com/AlirezaLashkar/Deep-Learning-Sharif-Fall-2026)
[![University](https://img.shields.io/badge/Sharif%20University%20of%20Technology-CE%20Dept.-0D9488?style=flat-square)](https://github.com/AlirezaLashkar/Deep-Learning-Sharif-Fall-2026)
[![Framework](https://img.shields.io/badge/PyTorch%20%7C%20NumPy%20%7C%20HF%20Diffusers-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Contents](https://img.shields.io/badge/23%20Slides%20%C2%B7%2015%20Notebooks%20%C2%B7%205%20Theory%20HWs%20%C2%B7%206%20Exams-16A34A?style=flat-square)](https://github.com/AlirezaLashkar/Deep-Learning-Sharif-Fall-2026)

*Complete Course Archive for **Deep Learning** — Instructed by **Dr. Mahdieh Soleymani Baghshah***  
*Department of Computer Engineering, Sharif University of Technology · Fall 2026*

</div>

---

## Overview

This repository archives the full curriculum materials for the graduate **Deep Learning** course at **Sharif University of Technology**, instructed by **Dr. Mahdieh Soleymani Baghshah**. It organizes **23 ordered lecture slide decks** (`slides/`), **5 practical programming homeworks across 15 notebooks** (`HW1`–`HW5`), **5 theoretical assignment sets with detailed solutions** (`theory/`), and **6 official quizzes and exams** (`exams/`).

The course progresses from first-principles optimization and NumPy backpropagation (`HW1`), through convolutional vision, segmentation, and recurrent sequence models (`HW2`), into modern Transformers, parameter-efficient LLM fine-tuning, reasoning, and RAG (`HW3`), deep generative modeling with VAEs, DDPMs, and VQ-VAE-2 (`HW4`), and self-supervised, vision-language, and latent-diffusion editing pipelines (`HW5`).

---

## Repository Structure

```text
Deep-Learning-Sharif-Fall-2026/
├── slides/                                      # 23 ordered lecture slide decks (01–23)
│   ├── 01_Introduction.pdf ... 23_Text_and_Image.pdf
├── HW1-Foundations-MLP-Optimizers/
│   ├── part1-pytorch-basics/                    # 1-Basics.ipynb, pytorch_basic.py
│   ├── part2-mlp-from-scratch/                  # 2-NN_Scratch.ipynb + NumPy utils/
│   └── part3-optimizers/                        # 3-OPTM.ipynb (SGD, Momentum, AdaGrad, RMSProp, Adam)
├── HW2-CNN-Segmentation-RNN/
│   ├── part1-emoji-cnn/                         # EmojiClassification.ipynb
│   ├── part2-captcha-segmentation/              # CAPTCHASegmantation.ipynb
│   └── part3-rnn-lstm-sentiment/                # RNNImplementation.ipynb
├── HW3-LLM-PEFT-Reasoning-RAG/
│   ├── part1-peft-lora-qlora/                   # dl-hw3-peft.ipynb
│   ├── part2-inference-reasoning/               # inference_techniques.ipynb + results/
│   └── part3-rag-pipeline/                      # Notebook3-RAG.ipynb
├── HW4-Generative-Models-VAE-DDPM-VQVAE2/
│   ├── part1-vae-celeba/                        # P1_VAE.ipynb
│   ├── part2-ddpm-diffusion/                    # P2_DDPM.ipynb
│   └── part3-vqvae2-omniglot/                   # P3_VQVAE.ipynb
├── HW5-SSL-CLIP-Diffusion-Editing/
│   ├── part1-simclr-ssl/                        # P1_SimCLR.ipynb
│   ├── part2-clip-lora-retrieval-sd/            # P2_CLIP_LoRA_SD.ipynb
│   └── part3-diffusion-editing/                 # P3_Diffusion_Editing.ipynb
├── theory/
│   ├── HW1_Theory_Questions_and_Solutions.pdf   # HW1 theory questions + solutions
│   ├── HW2_Theory_Questions_and_Solutions.pdf   # HW2 theory questions + solutions
│   ├── HW3_Theory_Questions_and_Solutions.pdf   # HW3 theory questions + solutions
│   ├── HW4_Theory_Questions_and_Solutions.pdf   # HW4 theory questions + solutions
│   └── HW5_Theory_Solutions.pdf                 # HW5 analytical theory solutions
├── exams/
│   ├── Quiz1_Solutions.pdf
│   ├── Quiz2.pdf
│   ├── Quiz3.pdf
│   ├── Quiz4_Solutions.pdf
│   ├── Midterm_Exam.pdf
│   └── Final_Exam.pdf
├── .gitignore
└── README.md
```

---

## Navigation by Technical Domain

- **Computer Vision & Segmentation:** [Emoji CNN (`HW2`)](HW2-CNN-Segmentation-RNN/part1-emoji-cnn) and [CAPTCHA Segmentation (`HW2`)](HW2-CNN-Segmentation-RNN/part2-captcha-segmentation) cover custom CNN classification and two-stage noisy digit segmentation.
- **Generative Models & Diffusion:** [CelebA-HQ VAEs (`HW4`)](HW4-Generative-Models-VAE-DDPM-VQVAE2/part1-vae-celeba), [DDPM + CFG (`HW4`)](HW4-Generative-Models-VAE-DDPM-VQVAE2/part2-ddpm-diffusion), [Hierarchical VQ-VAE-2 (`HW4`)](HW4-Generative-Models-VAE-DDPM-VQVAE2/part3-vqvae2-omniglot), and [Latent Diffusion Image Editing (`HW5`)](HW5-SSL-CLIP-Diffusion-Editing/part3-diffusion-editing) explore continuous/discrete latent spaces, denoising schedules, guidance, and editing.
- **Self-Supervised & Vision-Language:** [SimCLR Contrastive Pretraining (`HW5`)](HW5-SSL-CLIP-Diffusion-Editing/part1-simclr-ssl) and [CLIP LoRA + FAISS + Stable Diffusion (`HW5`)](HW5-SSL-CLIP-Diffusion-Editing/part2-clip-lora-retrieval-sd) investigate self-supervised visual representations and cross-modal retrieval/conditioning.
- **LLMs, Reasoning & RAG:** [QLoRA / LoRA Cross-Task Adaptation (`HW3`)](HW3-LLM-PEFT-Reasoning-RAG/part1-peft-lora-qlora), [GSM8K Inference-Time Reasoning (`HW3`)](HW3-LLM-PEFT-Reasoning-RAG/part2-inference-reasoning), and [FLAN-T5 Conversational RAG (`HW3`)](HW3-LLM-PEFT-Reasoning-RAG/part3-rag-pipeline) cover efficient adaptation, test-time compute scaling, and grounded retrieval.
- **Sequence Modeling & Foundations:** [IMDB RNN & LSTM (`HW2`)](HW2-CNN-Segmentation-RNN/part3-rnn-lstm-sentiment), [PyTorch Basics (`HW1`)](HW1-Foundations-MLP-Optimizers/part1-pytorch-basics), [Pure-NumPy MLP (`HW1`)](HW1-Foundations-MLP-Optimizers/part2-mlp-from-scratch), and [Optimizers from Scratch (`HW1`)](HW1-Foundations-MLP-Optimizers/part3-optimizers) build neural fundamentals from raw matrix calculus upward.
- **Theory, Slides & Exams:** Full lecture sequence in [`slides/`](slides), analytical homework derivations in [`theory/`](theory), and official assessments in [`exams/`](exams).

---

## Lecture Slides (`slides/`)

All **23 official course slide decks** are archived in exact lecture order in [`slides/`](slides):

1. [`01_Introduction.pdf`](slides/01_Introduction.pdf) — Course introduction and deep learning foundations overview
2. [`02_Deep_Networks.pdf`](slides/02_Deep_Networks.pdf) — Deep feed-forward architectures and representation depth
3. [`03_MLP_and_Backprop.pdf`](slides/03_MLP_and_Backprop.pdf) — Multilayer Perceptrons and backpropagation
4. [`04_Optimization.pdf`](slides/04_Optimization.pdf) — Optimization foundations and gradient descent dynamics
5. [`05_Optimization_II.pdf`](slides/05_Optimization_II.pdf) — Momentum, adaptive learning rates, and curvature methods
6. [`06_Generalization.pdf`](slides/06_Generalization.pdf) — Regularization, generalization bounds, and capacity control
7. [`07_Training_Neural_Networks_Practical_Issues.pdf`](slides/07_Training_Neural_Networks_Practical_Issues.pdf) — Initialization, vanishing/exploding gradients, and practical training diagnostics
8. [`08_CNN.pdf`](slides/08_CNN.pdf) — Convolutional Neural Networks, receptive fields, and pooling
9. [`09_Batch_Normalization.pdf`](slides/09_Batch_Normalization.pdf) — Batch Normalization and internal covariate shift
10. [`10_CNN_Case_Studies.pdf`](slides/10_CNN_Case_Studies.pdf) — Classic and modern CNN architectures
11. [`11_CNN_Vision_Applications.pdf`](slides/11_CNN_Vision_Applications.pdf) — Object detection, semantic segmentation, and vision pipelines
12. [`12_RNN_I.pdf`](slides/12_RNN_I.pdf) — Recurrent Neural Networks and BPTT
13. [`13_RNN_II.pdf`](slides/13_RNN_II.pdf) — Gated recurrent architectures (`LSTM`, `GRU`) and sequence modeling
14. [`14_Attention_and_Transformer_I.pdf`](slides/14_Attention_and_Transformer_I.pdf) — Attention mechanisms and the Transformer architecture
15. [`15_Transformer_II.pdf`](slides/15_Transformer_II.pdf) — Transformer variants, positional encodings, and Vision Transformers
16. [`16_LLMs_I.pdf`](slides/16_LLMs_I.pdf) — Large Language Models: pretraining and scaling laws
17. [`17_LLMs_II.pdf`](slides/17_LLMs_II.pdf) — Instruction tuning, alignment, PEFT, RAG, and reasoning
18. [`18_SSMs.pdf`](slides/18_SSMs.pdf) — State Space Models (`S4`, `Mamba`) for long-sequence modeling
19. [`19_Generative_Models_I.pdf`](slides/19_Generative_Models_I.pdf) — Deep generative modeling and Variational Autoencoders (`VAE`)
20. [`20_Generative_Models_II.pdf`](slides/20_Generative_Models_II.pdf) — Generative Adversarial Networks (`GAN`, `f-GAN`, `WGAN`)
21. [`21_Diffusion_Models.pdf`](slides/21_Diffusion_Models.pdf) — Score-based modeling, `DDPM`, `DDIM`, and guidance
22. [`22_Self_Supervised.pdf`](slides/22_Self_Supervised.pdf) — Contrastive & non-contrastive self-supervised learning (`SimCLR`, `MoCo`, `BYOL`, `DINO`, `MAE`)
23. [`23_Text_and_Image.pdf`](slides/23_Text_and_Image.pdf) — Multimodal Vision-Language models and text-to-image generation (`CLIP`, `BLIP-2`, `LLaVA`, Latent Diffusion)

---

## Practical Assignments (`HW1`–`HW5`)

### HW1 — PyTorch Foundations, MLP from Scratch & Optimizers
[`HW1-Foundations-MLP-Optimizers/`](HW1-Foundations-MLP-Optimizers)

- **PyTorch Tensor Mechanics & MNIST Training** ([`part1-pytorch-basics/`](HW1-Foundations-MLP-Optimizers/part1-pytorch-basics)): Explores rank-`N` tensor indexing, slicing, broadcasting, contiguous memory layouts, custom `nn.Module` layers, and MNIST training with t-SNE embedding visualization in `1-Basics.ipynb` and `pytorch_basic.py`.
- **Modular MLP Framework in Pure NumPy** ([`part2-mlp-from-scratch/`](HW1-Foundations-MLP-Optimizers/part2-mlp-from-scratch)): Builds affine layers, `ReLU`, `Sigmoid`, `Softmax`, and Cross-Entropy forward/backward passes purely in NumPy inside `2-NN_Scratch.ipynb` and `utils/`. Analytical gradients were verified against finite differences (`next_w error = 8.88e-09`), and the custom `Solver` was trained on `15,640` tabular training samples.
- **Optimization Algorithms from Scratch** ([`part3-optimizers/`](HW1-Foundations-MLP-Optimizers/part3-optimizers)): Implements Gradient Descent, Momentum, AdaGrad, RMSProp, and Adam update rules in `3-OPTM.ipynb`, analyzing convergence trajectories across ill-conditioned and non-convex surfaces.

### HW2 — Convolutional & Recurrent Architectures
[`HW2-CNN-Segmentation-RNN/`](HW2-CNN-Segmentation-RNN)

- **Facial Expression Emoji Classification** ([`part1-emoji-cnn/`](HW2-CNN-Segmentation-RNN/part1-emoji-cnn)): Trains and compares custom CNNs (`BaselineCNN` vs. `BetterCNN`) in `EmojiClassification.ipynb`, reaching **`93.60%` test accuracy** and **`0.9343` macro F1** alongside confusion-matrix and clean-vs.-hard sample analyses.
- **Multi-Digit Noisy CAPTCHA Segmentation & Recognition** ([`part2-captcha-segmentation/`](HW2-CNN-Segmentation-RNN/part2-captcha-segmentation)): Pairs a segmentation proposal network (`Avg Summed Loss = 0.1710` at epoch 10) with a digit classifier and compares it against an end-to-end 5-head baseline on `500` unseen 5-digit CAPTCHAs (`2,500` digits) in `CAPTCHASegmantation.ipynb`.
- **Sentiment Analysis with RNNs & LSTMs** ([`part3-rnn-lstm-sentiment/`](HW2-CNN-Segmentation-RNN/part3-rnn-lstm-sentiment)): Benchmarks vanilla RNN and gated LSTM models on the IMDB sentiment dataset in `RNNImplementation.ipynb`, achieving **`86.23%` test accuracy**.

### HW3 — LLMs: PEFT, Inference-Time Reasoning & RAG
[`HW3-LLM-PEFT-Reasoning-RAG/`](HW3-LLM-PEFT-Reasoning-RAG)

- **Cross-Task Transfer with LoRA / QLoRA** ([`part1-peft-lora-qlora/`](HW3-LLM-PEFT-Reasoning-RAG/part1-peft-lora-qlora)): Fine-tunes an instruction LLM across GSM8K, CommonsenseQA, and AG News in `dl-hw3-peft.ipynb`. The **General Matched** adapter trained on a balanced `900`-example mixture achieved **`0.597` mean Exact Match** across all three tasks, substantially outperforming both the zero-shot base model (`0.393`) and task-specific adapters trained individually on AG News (`0.373`), CommonsenseQA (`0.367`), or GSM8K (`0.317`).
- **Inference-Time Reasoning on GSM8K** ([`part2-inference-reasoning/`](HW3-LLM-PEFT-Reasoning-RAG/part2-inference-reasoning)): Benchmarks six decoding and test-time compute strategies on a clean `64`-problem GSM8K subset in `inference_techniques.ipynb` (logs in `results/`). Accuracy improved from Direct `/no_think` (`9.38%`, `47.5` avg tokens, `0.78s`) through CoT `/think` (`26.56%`, `512.0` tokens, `6.42s`), CoT `/no_think` (`45.31%`, `256.0` tokens, `3.19s`), and Few-shot `k = 1` (`46.88%`, `183.4` tokens, `2.19s`), reaching **`51.56%`** with both **Self-Consistency (`N = 5`)** (`1,266.3` tokens, `16.83s`) and **Self-Refinement** (`489.8` tokens, `6.49s`).
- **Conversational RAG Pipeline** ([`part3-rag-pipeline/`](HW3-LLM-PEFT-Reasoning-RAG/part3-rag-pipeline)): Implements end-to-end document chunking, dense retrieval, and stateful conversational question answering with FLAN-T5 in `Notebook3-RAG.ipynb`.

### HW4 — Deep Generative Models: VAEs, DDPM & VQ-VAE-2
[`HW4-Generative-Models-VAE-DDPM-VQVAE2/`](HW4-Generative-Models-VAE-DDPM-VQVAE2)

- **Variational Autoencoders & Latent Geometry on CelebA-HQ** ([`part1-vae-celeba/`](HW4-Generative-Models-VAE-DDPM-VQVAE2/part1-vae-celeba)): Benchmarks `Core`, `U-Net Skip`, `Latent Skip`, and `vae_se` architectures in `P1_VAE.ipynb`, where `U-Net Skip` reached **`28.91` PSNR** and **`0.92` SSIM**. Also includes SLERP interpolations, attribute traversal, PCA/t-SNE/UMAP diagnostics (`45/64` components capturing 90% variance), and unconditional sampling.
- **Denoising Diffusion (DDPM) & Classifier-Free Guidance** ([`part2-ddpm-diffusion/`](HW4-Generative-Models-VAE-DDPM-VQVAE2/part2-ddpm-diffusion)): Implements forward diffusion schedules, U-Net noise prediction, ancestral sampling, and Classifier-Free Guidance (CFG) in `P2_DDPM.ipynb`, achieving **`FID = 0.3397`** over `500` generated samples.
- **Hierarchical VQ-VAE-2 on Omniglot** ([`part3-vqvae2-omniglot/`](HW4-Generative-Models-VAE-DDPM-VQVAE2/part3-vqvae2-omniglot)): Implements two-level discrete vector quantization (`64×64`) with residual stacks, straight-through gradient estimation, and codebook utilization diagnostics in `P3_VQVAE.ipynb`.

### HW5 — Self-Supervised Learning, CLIP & Diffusion Editing
[`HW5-SSL-CLIP-Diffusion-Editing/`](HW5-SSL-CLIP-Diffusion-Editing)

- **Contrastive Self-Supervised Learning with SimCLR** ([`part1-simclr-ssl/`](HW5-SSL-CLIP-Diffusion-Editing/part1-simclr-ssl)): Trains SimCLR (ResNet-18 + MLP projection head + NT-Xent loss) on STL-10 in `P1_SimCLR.ipynb`. Frozen linear evaluation reached **`62.30%` Top-1 / `97.33%` Top-5** with full augmentations, compared to **`55.85%` Top-1 / `96.15%` Top-5** when disabling color jitter (`-6.45` pts) and **`28.00%` Top-1 / `79.54%` Top-5** from random initialization (`-34.30` pts).
- **CLIP LoRA Adaptation, FAISS Retrieval & Stable Diffusion Conditioning** ([`part2-clip-lora-retrieval-sd/`](HW5-SSL-CLIP-Diffusion-Editing/part2-clip-lora-retrieval-sd)): Evaluates CLIP on the 45-class RESISC45 remote-sensing benchmark in `P2_CLIP_LoRA_SD.ipynb`, boosting zero-shot Top-1 accuracy from **`67.79%`** to **`95.17%`** (`+27.38` pts) via LoRA fine-tuning, building a FAISS text-to-image retrieval gallery, and swapping the adapted text encoder into Stable Diffusion v1.5.
- **Latent Diffusion Editing Mechanics** ([`part3-diffusion-editing/`](HW5-SSL-CLIP-Diffusion-Editing/part3-diffusion-editing)): Analyzes Stable Diffusion 2.1 in `P3_Diffusion_Editing.ipynb`, covering **`48.00×`** VAE latent compression (`PSNR = 25.67 dB`), log-SNR forward schedules, ODE step (`4–50`) and CFG scale (`1.0–25.0`) sweeps, CLIP embedding interpolation (`0.9941` cat/kitten cosine similarity), iterative InstructPix2Pix editing, and `9`-channel SD2 Inpainting.

---

## Theory Assignments — Questions & Solutions (`theory/`)

All five theoretical homework sets and step-by-step analytical solutions (Persian) are archived in [`theory/`](theory):

- **[`HW1_Theory_Questions_and_Solutions.pdf`](theory/HW1_Theory_Questions_and_Solutions.pdf)** *(21 pp., Questions & Solutions)* — Matrix calculus and Jacobians (`ReLU` diagonal, `Softmax` `sᵢ(δᵢⱼ − sⱼ)`), vectorized 2-layer `tanh` MLP backprop, Gradient Descent on `50x² + y²`, AdaGrad/RMSProp/Adam bias correction, Newton's method quadratic convergence proof, Lipschitz composition bounds (`Lₖ ≤ L_σ ‖Wₖ‖₂`), and Lasso (`ℓ₁`) soft-thresholding vs. Ridge (`ℓ₂`) sparsity on whitened data (`XᵀX = nI`).
- **[`HW2_Theory_Questions_and_Solutions.pdf`](theory/HW2_Theory_Questions_and_Solutions.pdf)** *(26 pp., Questions & Solutions)* — Convolution translation equivariance proof and Toeplitz equivalence (`MLP` parameter-sharing comparison), exact `5×5` conv forward and backward passes (`stride = 2, pad = 1`), Efficient CNNs (`ShuffleNet` depthwise separable FLOPs, Eckart–Young–Mirsky rank-1 SVD comparison, Group Conv, differentiable Channel Shuffle), Structural Re-parameterization (`RepVGG` `Conv+BN` fusion, `1×1 → 3×3`, ResNet fusion, `-10.03%` FLOPs and `1.8×` Arithmetic Intensity), RNN BPTT vanishing/exploding gradient analysis, `LSTM` vs. `GRU` equivalence, Constant Error Carousel (`CEC`), and Minimal Gated Unit (`MGU`).
- **[`HW3_Theory_Questions_and_Solutions.pdf`](theory/HW3_Theory_Questions_and_Solutions.pdf)** *(47 pp., Questions & Solutions)* — Multi-Head Attention degeneracy under shared projections and gated head pruning, `Post-LN` vs. `Pre-LN` gradient flow and `T-Fixup`, `LoRA` parameter reduction (`99.61%` at `d = k = 4096, r = 8`) and dynamic vs. merged serving vs. inference-time verifier scaling (`6,000`-token budget), MAC complexity comparison between Full Self-Attention (`206.16 GMAC`), Local Causal Attention (`73.01 GMAC`), and Causal Convolution (`2,199.02 GMAC`), Prompt Tuning (`6,836×`) vs. Prefix Tuning (`712×`), ViT convolutional stem inductive bias, Swin shifted windows, DETR object queries and Hungarian matching (`L1 + GIoU + no-object`), and Sinusoidal PE vs. `RoPE` (`qₘᵀ kₙ = qᵀ R((n − m)θ) k`).
- **[`HW4_Theory_Questions_and_Solutions.pdf`](theory/HW4_Theory_Questions_and_Solutions.pdf)** *(29 pp., Questions & Solutions)* — Ladder VAE (`LVAE`) top-down inference, hierarchical KL ELBO decomposition, precision-weighted Gaussian fusion, and `β` warm-up vs. posterior collapse; `f`-GANs (Fenchel conjugates, mean-seeking vs. mode-seeking KL, `L_D* = −log 4 + 2 D_JS`, disjoint Dirac saturation vs. `W₁`, Precision/Recall); `DDPM` closed-form reverse posterior, `L_VLB`-to-MSE derivation, and `L_simple`; Tweedie's formula, Probability Flow ODE vs. SDE, and deterministic `DDIM`; SGLD, Annealed Langevin Dynamics, Classifier Guidance, and Classifier-Free Guidance (`CFG`).
- **[`HW5_Theory_Solutions.pdf`](theory/HW5_Theory_Solutions.pdf)** *(7 pp., Analytical Solutions)* — `CLIP` contrastive objective vs. compositionality ("bag-of-concepts" and easy-negative gradient dominance), `CoOp`/`CoCoOp` bias-variance trade-offs, and combined `λ_c L_CLIP + λ_g L_gen`; VLM connector design (`MLP projector` vs. `Q-Former` in `BLIP-2` and `LLaVA`); self-supervised architectures (`MoCo` `m = 0.999` queue consistency, `BYOL` stop-gradient/predictor dynamics, `DINO` centering vs. sharpening, `MAE` `75%` masking giving `93.75%` encoder savings); `InfoNCE` mutual information lower bound (`MI ≥ log N − L`) and `SimCLR` `2N × 2N` similarity matrix memory (`1 GiB` at `N = 8192`).

---

## Course Exams & Quizzes (`exams/`)

All six official course quizzes and examinations are archived in [`exams/`](exams):

- **[`Quiz1_Solutions.pdf`](exams/Quiz1_Solutions.pdf)** — Non-linearity necessity and high-dimensional saddle points, ill-conditioned curvature vs. RMSProp, overparameterized memorization, full backprop derivation with sigmoid saturation (`~10⁻²` damping), and Taylor step bound (`0 < η < 2/λ_max`).
- **[`Quiz2.pdf`](exams/Quiz2.pdf)** — Conv vs. FC layers and receptive fields (`4×4` stacks), Inception vs. Residual blocks, Faster R-CNN RPN and bounding-box regression, unidirectional RNN recency bias, U-Net shape progression, and RNN/LSTM partial derivatives.
- **[`Quiz3.pdf`](exams/Quiz3.pdf)** — Self-Attention structural expressivity (`W_V = X` limitation and `O(TD²)` associativity vs. Softmax `O(T²D)`), `LoRA` matrix gradients (`∂L/∂A`, `∂L/∂B`) and asymmetric zero/Gaussian initialization, and `LayerNorm` affine invariance alongside `Pre-LN` vs. `Post-LN` residual Jacobians (`I + J_F`).
- **[`Quiz4_Solutions.pdf`](exams/Quiz4_Solutions.pdf)** — Complete solution key covering the `GAN` minimax game, mode collapse, vanishing gradients, `WGAN` Wasserstein fix, `GAN` vs. `VAE` likelihood-vs.-sharpness trade-offs, ELBO reparameterization vs. score-function variance, and Implicit Score Matching to Diffusion.
- **[`Midterm_Exam.pdf`](exams/Midterm_Exam.pdf)** — Newton vs. first-order optimization, BatchNorm, Dropout ensembling, Seq2Seq attention, permutation-invariant set aggregation, 1D-CNN + AvgPool backprop, RPN anchor generation (`20×15×9`), ViT image captioning MLE, and ICL vs. full fine-tuning / RLHF.
- **[`Final_Exam.pdf`](exams/Final_Exam.pdf)** — BERT `[MASK]` 80/10/10 trade-off, Classifier-Free Guidance (`w = 0, 1, >0`), RLHF KL penalty, LoRA asymmetric initialization, shared `W_Q = W_K` symmetry, DDPM step compression vs. DDIM, `β`-VAE disentanglement, VLM connector warmup, cGAN (`D_adv + D_class`), SimCLR/BYOL collapse analysis, Linear Attention as implicit Gradient Descent in In-Context Learning, and DDPM KL-to-`L_simple` equivalence.

---

## Author & Course Details

- **Author:** **Alireza Lashkarbolooki** — M.Sc. Student in Bioinformatics, Sharif University of Technology · [Portfolio](https://alirezalashkar.github.io/) · [GitHub](https://github.com/AlirezaLashkar) · [LinkedIn](https://www.linkedin.com/in/alireza-lashkarbolooki)
- **Course:** Deep Learning (Fall 2026), instructed by **Dr. Mahdieh Soleymani Baghshah**, Department of Computer Engineering, Sharif University of Technology.
