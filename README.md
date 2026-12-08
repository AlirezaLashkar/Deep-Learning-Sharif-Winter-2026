<div align="center">

# Deep-Learning-Sharif-Fall-2026

### Graduate Deep Learning Assignments (HW1–HW5) & Exams — From NumPy MLPs to LLMs, VAEs, Diffusion & Vision-Language Models

[![Course](https://img.shields.io/badge/Course-Deep%20Learning%20(Fall%202026)-0F4C81?style=flat-square)](https://github.com/AlirezaLashkar/Deep-Learning-Sharif-Fall-2026)
[![University](https://img.shields.io/badge/Sharif%20University%20of%20Technology-CE%20Dept.-0D9488?style=flat-square)](https://github.com/AlirezaLashkar/Deep-Learning-Sharif-Fall-2026)
[![Framework](https://img.shields.io/badge/PyTorch%20%7C%20NumPy%20%7C%20HF%20Diffusers-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Assessments](https://img.shields.io/badge/5%20Homeworks%20(15%20Notebooks)%20%2B%204%20Exams-16A34A?style=flat-square)](https://github.com/AlirezaLashkar/Deep-Learning-Sharif-Fall-2026)

*Graduate Coursework & Examinations for **Deep Learning** — Instructed by **Dr. Mahdieh Soleymani Baghshah***  
*Department of Computer Engineering, Sharif University of Technology · Fall 2026*

</div>

---

## Overview

This repository brings together the complete practical coursework (**5 homeworks, 15 implementation notebooks, and modular Python utilities**) alongside **4 official course examination & solution papers** (`exams/`) from the graduate **Deep Learning** course at **Sharif University of Technology**, instructed by **Dr. Mahdieh Soleymani Baghshah**.

The projects progress systematically across the full modern deep learning stack:
- **Foundations & Optimization (`HW1`):** Tensor memory semantics, NumPy-only backpropagation verified by finite-difference gradient checks, and first-order adaptive optimizers from scratch.
- **Vision & Sequence Models (`HW2`):** Custom CNNs, two-stage noisy CAPTCHA segmentation, and gated recurrent architectures (RNN / LSTM) on IMDB.
- **Large Language Models (`HW3`):** Parameter-efficient fine-tuning (`LoRA` / `QLoRA`), inference-time reasoning (`CoT`, `Self-Consistency`, `Self-Refinement`), and conversational `FLAN-T5` RAG.
- **Deep Generative Models (`HW4`):** `CelebA-HQ` VAEs (`Core`, `U-Net Skip`, `Latent Skip`), `DDPM` with Classifier-Free Guidance, and hierarchical `VQ-VAE-2`.
- **Self-Supervised & Multimodal Diffusion (`HW5`):** `SimCLR` contrastive pretraining ablations, `CLIP` LoRA adaptation + `FAISS` retrieval + `Stable Diffusion` text-encoder swapping, and latent-diffusion image editing (`InstructPix2Pix` & 9-channel inpainting).

---

## Repository Structure

```text
Deep-Learning-Sharif-Fall-2026/
├── HW1-Foundations-MLP-Optimizers/
│   ├── part1-pytorch-basics/          # 1-Basics.ipynb, pytorch_basic.py
│   ├── part2-mlp-from-scratch/        # 2-NN_Scratch.ipynb + NumPy utils/
│   └── part3-optimizers/              # 3-OPTM.ipynb (SGD, Momentum, AdaGrad, RMSProp, Adam)
├── HW2-CNN-Segmentation-RNN/
│   ├── part1-emoji-cnn/               # EmojiClassification.ipynb
│   ├── part2-captcha-segmentation/    # CAPTCHASegmantation.ipynb
│   └── part3-rnn-lstm-sentiment/      # RNNImplementation.ipynb
├── HW3-LLM-PEFT-Reasoning-RAG/
│   ├── part1-peft-lora-qlora/         # dl-hw3-peft.ipynb
│   ├── part2-inference-reasoning/     # inference_techniques.ipynb + results/
│   └── part3-rag-pipeline/            # Notebook3-RAG.ipynb
├── HW4-Generative-Models-VAE-DDPM-VQVAE2/
│   ├── part1-vae-celeba/              # P1_VAE.ipynb
│   ├── part2-ddpm-diffusion/          # P2_DDPM.ipynb
│   └── part3-vqvae2-omniglot/         # P3_VQVAE.ipynb
├── HW5-SSL-CLIP-Diffusion-Editing/
│   ├── part1-simclr-ssl/              # P1_SimCLR.ipynb
│   ├── part2-clip-lora-retrieval-sd/  # P2_CLIP_LoRA_SD.ipynb
│   └── part3-diffusion-editing/       # P3_Diffusion_Editing.ipynb
├── exams/
│   ├── Quiz1_Solutions.pdf            # Quiz 1 full solution key (backprop, sigmoid saturation, SGD step bound)
│   ├── Quiz2.pdf                      # Quiz 2 (CNN receptive fields, U-Net dims, Faster R-CNN, RNN/LSTM derivatives)
│   ├── Midterm_Exam.pdf               # Midterm Exam (105 min: optimization, conv backprop, RPN, Transformer captioning, RLHF/ICL)
│   └── Final_Exam.pdf                 # Final Exam (120 min: BERT, CFG, LoRA init, DDPM KL/ELBO, cGAN, SimCLR/BYOL, ICL as GD)
├── assets/figures/                    # Extracted benchmark & diagnostic visualizations
├── .gitignore
└── README.md
```

---

## Projects by Technical Domain

| Technical Domain | Included Projects & Modules | Key Results |
| :--- | :--- | :--- |
| **Computer Vision & Segmentation** | [Emoji CNN](HW2-CNN-Segmentation-RNN/part1-emoji-cnn) · [CAPTCHA Segmentation](HW2-CNN-Segmentation-RNN/part2-captcha-segmentation) | `93.60%` Emoji CNN test accuracy (`0.9343` macro F1); 5-digit noisy CAPTCHA segmentation + reader on `500` unseen sequences |
| **Generative Models & Diffusion** | [CelebA-HQ VAEs](HW4-Generative-Models-VAE-DDPM-VQVAE2/part1-vae-celeba) · [DDPM + CFG](HW4-Generative-Models-VAE-DDPM-VQVAE2/part2-ddpm-diffusion) · [VQ-VAE-2](HW4-Generative-Models-VAE-DDPM-VQVAE2/part3-vqvae2-omniglot) · [SD2 Image Editing](HW5-SSL-CLIP-Diffusion-Editing/part3-diffusion-editing) | `U-Net Skip` VAE (`28.91` PSNR / `0.92` SSIM); DDPM `FID = 0.3397`; `48×` SD2 VAE (`25.67 dB`), InstructPix2Pix & 9-channel inpainting |
| **Self-Supervised & Vision-Language** | [SimCLR (STL-10)](HW5-SSL-CLIP-Diffusion-Editing/part1-simclr-ssl) · [CLIP LoRA + FAISS + SD](HW5-SSL-CLIP-Diffusion-Editing/part2-clip-lora-retrieval-sd) | SimCLR linear-eval `62.30%` vs `28.00%` random init; CLIP RESISC45 `67.79% → 95.17%` w/ LoRA + FAISS retrieval |
| **LLMs, Reasoning & RAG** | [QLoRA / LoRA Transfer](HW3-LLM-PEFT-Reasoning-RAG/part1-peft-lora-qlora) · [GSM8K Reasoning](HW3-LLM-PEFT-Reasoning-RAG/part2-inference-reasoning) · [FLAN-T5 RAG](HW3-LLM-PEFT-Reasoning-RAG/part3-rag-pipeline) | Mixed LoRA `0.597` vs `0.393` base EM; GSM8K `9.38% → 51.56%` (Self-Consistency & Self-Refinement); conversational RAG |
| **Sequence Modeling & NLP** | [IMDB RNN & LSTM](HW2-CNN-Segmentation-RNN/part3-rnn-lstm-sentiment) | `86.23%` IMDB test accuracy with gated LSTM vs vanilla RNN |
| **Neural Foundations & Optimizers** | [PyTorch Basics](HW1-Foundations-MLP-Optimizers/part1-pytorch-basics) · [NumPy MLP](HW1-Foundations-MLP-Optimizers/part2-mlp-from-scratch) · [Optimizers](HW1-Foundations-MLP-Optimizers/part3-optimizers) | Pure-NumPy MLP verified via gradient check (`8.88e-09` error); SGD, Momentum, AdaGrad, RMSProp & Adam from scratch |
| **Theoretical Exams** | [`exams/`](exams) | `Quiz1_Solutions.pdf`, `Quiz2.pdf`, `Midterm_Exam.pdf`, `Final_Exam.pdf` |

---

## Curriculum Summary at a Glance

| Homework | Core Theme | Key Highlights & Observed Results |
| :--- | :--- | :--- |
| **[HW1](#hw1--pytorch-foundations-mlp-from-scratch--optimizers)** | Foundations, NumPy MLP & Optimizers | Pure-NumPy MLP verified via gradient check (`8.88e-09` error); SGD, Momentum, AdaGrad, RMSProp & Adam from scratch |
| **[HW2](#hw2--convolutional--recurrent-architectures)** | CNNs, Segmentation & RNN/LSTM | Facial-emoji CNN (`93.60%` test acc, macro F1 `0.9343`), 5-digit CAPTCHA segmentation + reader, IMDB LSTM (`86.23%` test acc) |
| **[HW3](#hw3--llms-peft-reasoning--rag)** | PEFT (LoRA/QLoRA), Reasoning & RAG | Mixed LoRA adapter (`0.597` vs `0.393` base EM); GSM8K reasoning (`9.38% → 51.56%`); conversational FLAN-T5 RAG |
| **[HW4](#hw4--deep-generative-models-vaes-ddpm--vq-vae-2)** | VAEs, Diffusion & Vector Quantization | CelebA-HQ VAE (`U-Net Skip`: `28.91` PSNR / `0.92` SSIM); DDPM + CFG (`FID = 0.3397`); Hierarchical VQ-VAE-2 on Omniglot |
| **[HW5](#hw5--self-supervised-learning-clip--diffusion-editing)** | SimCLR, CLIP+SD & Diffusion Editing | SimCLR on STL-10 (`62.30%` vs `28.00%` random init); CLIP RESISC45 (`67.79% → 95.17%` w/ LoRA) + FAISS + SD swap; SD2 editing |

---

## Detailed Homework Breakdown

### HW1 — PyTorch Foundations, MLP from Scratch & Optimizers
[`HW1-Foundations-MLP-Optimizers/`](HW1-Foundations-MLP-Optimizers)

1. **PyTorch Tensor Mechanics & MNIST Training** ([`part1-pytorch-basics/`](HW1-Foundations-MLP-Optimizers/part1-pytorch-basics))
   - Covers rank-`N` tensor indexing, slicing, broadcasting, contiguous storage semantics, GPU/CPU interop, custom `nn.Module` design, and MNIST training with t-SNE embedding visualization (`1-Basics.ipynb`, `pytorch_basic.py`).
2. **Modular MLP Framework in Pure NumPy** ([`part2-mlp-from-scratch/`](HW1-Foundations-MLP-Optimizers/part2-mlp-from-scratch))
   - Implements affine layers, `ReLU`, `Sigmoid`, `Softmax`, and Cross-Entropy forward/backward passes solely in NumPy (`2-NN_Scratch.ipynb` + `utils/{data.py, gradient_check.py, optim.py, solver.py}`).
   - Verified analytical gradients against finite differences (`next_w error = 8.88e-09`) and trained on benchmark tabular data (`15,640` training samples) via a custom `Solver`.
3. **Optimization Algorithms & Curvature Dynamics** ([`part3-optimizers/`](HW1-Foundations-MLP-Optimizers/part3-optimizers))
   - Implements **Gradient Descent**, **Momentum**, **AdaGrad**, **RMSProp**, and **Adam** update rules from scratch (`3-OPTM.ipynb`) and compares trajectories across ill-conditioned and non-convex surfaces.

---

### HW2 — Convolutional & Recurrent Architectures
[`HW2-CNN-Segmentation-RNN/`](HW2-CNN-Segmentation-RNN)

1. **Facial Expression Emoji Classification (`BaselineCNN` vs. `BetterCNN`)** ([`part1-emoji-cnn/`](HW2-CNN-Segmentation-RNN/part1-emoji-cnn))
   - Custom CNN architectures built from scratch to classify facial expression emojis, analyzing loss curves, confusion matrices, clean vs. hard-sample accuracy, macro F1 (`0.9343`), and **`93.60%`** baseline test accuracy (`EmojiClassification.ipynb`).
2. **Multi-Digit Noisy CAPTCHA Segmentation & Recognition** ([`part2-captcha-segmentation/`](HW2-CNN-Segmentation-RNN/part2-captcha-segmentation))
   - Two-stage pipeline pairing a segmentation proposal network (`Avg Summed Loss = 0.1710` at epoch 10) with a digit classifier and benchmarking against an end-to-end 5-head baseline on `500` unseen 5-digit CAPTCHA images (`2,500` digits; `CAPTCHASegmantation.ipynb`).
3. **Sentiment Analysis with RNNs & LSTMs** ([`part3-rnn-lstm-sentiment/`](HW2-CNN-Segmentation-RNN/part3-rnn-lstm-sentiment))
   - Implemented and evaluated vanilla **RNN** vs. **LSTM** models on the **IMDB** sentiment benchmark, achieving **`86.23%` test accuracy** (`RNNImplementation.ipynb`).

---

### HW3 — LLMs: PEFT, Inference-Time Reasoning & RAG
[`HW3-LLM-PEFT-Reasoning-RAG/`](HW3-LLM-PEFT-Reasoning-RAG)

1. **Cross-Task Transfer with LoRA / QLoRA** ([`part1-peft-lora-qlora/`](HW3-LLM-PEFT-Reasoning-RAG/part1-peft-lora-qlora))
   - Fine-tuned a compact instruction LLM using **QLoRA / LoRA** across **GSM8K**, **CommonsenseQA**, and **AG News**, benchmarking specialized adapters against a **General Matched** (`900`-example mixed) adapter (`dl-hw3-peft.ipynb`):

| Adapter Strategy | Mean Exact Match (3 Tasks) ↑ |
| :--- | :---: |
| **General Matched (Mixed)** | **`0.597`** |
| Base Model (Zero-shot) | `0.393` |
| AG News Specialized | `0.373` |
| CommonsenseQA Specialized | `0.367` |
| GSM8K Specialized | `0.317` |

2. **Inference-Time Reasoning on GSM8K** ([`part2-inference-reasoning/`](HW3-LLM-PEFT-Reasoning-RAG/part2-inference-reasoning))
   - Evaluated 6 reasoning strategies on a `64`-sample clean **GSM8K** benchmark (`inference_techniques.ipynb` + full CSV logs in `results/`):

| Method | Accuracy ↑ | Avg. Tokens | Avg. Latency (s) |
| :--- | :---: | :---: | :---: |
| Direct `/no_think` | `9.38%` | `47.5` | `0.78` |
| CoT `/think` | `26.56%` | `512.0` | `6.42` |
| CoT `/no_think` | `45.31%` | `256.0` | `3.19` |
| Few-shot (`k = 1`) | `46.88%` | `183.4` | `2.19` |
| **Self-Consistency (`N = 5`)** | **`51.56%`** | `1,266.3` | `16.83` |
| **Self-Refinement** | **`51.56%`** | `489.8` | `6.49` |

<p align="center">
  <img src="HW3-LLM-PEFT-Reasoning-RAG/part2-inference-reasoning/results/accuracy_vs_tokens.png" alt="GSM8K accuracy vs generated tokens across inference techniques" width="66%"/>
</p>

3. **Conversational RAG Pipeline** ([`part3-rag-pipeline/`](HW3-LLM-PEFT-Reasoning-RAG/part3-rag-pipeline))
   - End-to-end **Retrieval-Augmented Generation (RAG)** system using document chunking, dense retrieval, and **FLAN-T5** with persistent conversation history (`Notebook3-RAG.ipynb`).

---

### HW4 — Deep Generative Models: VAEs, DDPM & VQ-VAE-2
[`HW4-Generative-Models-VAE-DDPM-VQVAE2/`](HW4-Generative-Models-VAE-DDPM-VQVAE2)

1. **Variational Autoencoders & Latent Geometry on CelebA-HQ** ([`part1-vae-celeba/`](HW4-Generative-Models-VAE-DDPM-VQVAE2/part1-vae-celeba))
   - Benchmarked `Core`, `U-Net Skip`, and `Latent Skip` VAE architectures alongside `vae_se` (Squeeze-and-Excitation), SLERP interpolations, latent-attribute traversal, PCA/t-SNE/UMAP projections (`45/64` components capturing 90% variance), and posterior-bootstrap unconditional generation (`P1_VAE.ipynb`):

<p align="center">
  <img src="assets/figures/vae_comparison_heatmap.png" alt="Comprehensive VAE architectural comparison across PSNR, SSIM, MSE, KL, and Active Units" width="84%"/>
</p>

2. **Denoising Diffusion Probabilistic Models (DDPM) & Classifier-Free Guidance** ([`part2-ddpm-diffusion/`](HW4-Generative-Models-VAE-DDPM-VQVAE2/part2-ddpm-diffusion))
   - Implemented forward noising, U-Net noise prediction, ancestral sampling, and **Classifier-Free Guidance (CFG)**, reaching **`FID = 0.3397`** over `500` samples (`P2_DDPM.ipynb`).
3. **Hierarchical VQ-VAE-2 on Omniglot** ([`part3-vqvae2-omniglot/`](HW4-Generative-Models-VAE-DDPM-VQVAE2/part3-vqvae2-omniglot))
   - Two-level hierarchical **VQ-VAE-2** (`64×64`) with residual stacks, straight-through discrete codebook quantization, and perplexity/utilization diagnostics (`P3_VQVAE.ipynb`).

---

### HW5 — Self-Supervised Learning, CLIP & Diffusion Editing
[`HW5-SSL-CLIP-Diffusion-Editing/`](HW5-SSL-CLIP-Diffusion-Editing)

1. **Contrastive Self-Supervised Learning with SimCLR** ([`part1-simclr-ssl/`](HW5-SSL-CLIP-Diffusion-Editing/part1-simclr-ssl))
   - Implemented **SimCLR** (ResNet-18 + MLP projection head + NT-Xent loss) on **STL-10** with frozen linear evaluation (`P1_SimCLR.ipynb`):

| Experiment Setup | Linear-Eval Top-1 ↑ | Linear-Eval Top-5 ↑ | Gap vs. Baseline |
| :--- | :---: | :---: | :---: |
| **SimCLR Baseline (Full Augmentations)** | **`62.30%`** | **`97.33%`** | — |
| Color Jitter Disabled (Ablation) | `55.85%` | `96.15%` | `-6.45` pts |
| Random Init (No Pretraining) | `28.00%` | `79.54%` | `-34.30` pts |

2. **CLIP Zero-Shot, LoRA Fine-Tuning, FAISS Retrieval & Stable Diffusion Conditioning** ([`part2-clip-lora-retrieval-sd/`](HW5-SSL-CLIP-Diffusion-Editing/part2-clip-lora-retrieval-sd))
   - Evaluated **CLIP** on the 45-class **RESISC45** remote-sensing dataset: **Zero-Shot Top-1 `67.79%`** → **LoRA Fine-Tuned Top-1 `95.17%`** (**`+27.38` pts**).
   - Built a **FAISS** text-to-image retrieval gallery and swapped the fine-tuned CLIP text encoder directly into **Stable Diffusion v1.5** (`P2_CLIP_LoRA_SD.ipynb`).

<p align="center">
  <img src="assets/figures/clip_lora_confusion.png" alt="Fine-tuned CLIP normalized confusion matrix across 45 RESISC45 classes" width="68%"/>
</p>

3. **Mechanics of Latent Diffusion Image Editing** ([`part3-diffusion-editing/`](HW5-SSL-CLIP-Diffusion-Editing/part3-diffusion-editing))
   - Dissected Stable Diffusion 2.1 (`P3_Diffusion_Editing.ipynb`): **`48.00×`** VAE latent compression (`PSNR = 25.67 dB`), forward noise schedule & log-SNR curves, ODE step sweeps (`4–50`), CFG scale sweeps (`1.0–25.0`), CLIP embedding interpolation (`0.9941` cat/kitten cosine similarity), **InstructPix2Pix** iterative editing, and `9`-channel **SD2 Inpainting**.

<p align="center">
  <img src="assets/figures/diffusion_schedule_snr.png" alt="Diffusion noise schedule alpha_bar_t and log10 SNR curve" width="76%"/>
</p>

---

## Course Exams & Theoretical Assessments (`exams/`)

All four official course assessments (plus Quiz 1 complete analytical solutions) are archived in [`exams/`](exams):

| Document | Scope & Core Theoretical Topics Covered |
| :--- | :--- |
| [`Quiz1_Solutions.pdf`](exams/Quiz1_Solutions.pdf) | Non-linearity necessity & saddle points in high dimensions; ill-conditioned curvature vs. RMSProp; overparameterized memorization; full backprop derivation & sigmoid saturation (`~10⁻²` damping); Taylor stability bound `0 < η < 2/λ_max` |
| [`Quiz2.pdf`](exams/Quiz2.pdf) | Conv vs. FC layers & receptive fields (`4×4` stack); Inception vs. Residual blocks; Faster R-CNN RPN & bbox regression; unidirectional RNN recency bias; U-Net shape table; RNN vanishing gradient & LSTM cell partial derivatives |
| [`Midterm_Exam.pdf`](exams/Midterm_Exam.pdf) | Second-order Newton vs. first-order optimization, BatchNorm, Dropout as ensembling, Attention in Seq2Seq, Permutation-invariant Set Aggregation, 1D-CNN + AvgPool backprop, RPN anchor generation (`20×15×9`), ViT-style Transformer Image Captioning MLE, ICL vs. Full Fine-Tuning & RLHF |
| [`Final_Exam.pdf`](exams/Final_Exam.pdf) | BERT `[MASK]` 80/10/10 trade-off, Classifier-Free Guidance (`w = 0, 1, >0`), RLHF KL penalty, LoRA asymmetric initialization (`B=0, A~N(0,σ²)`), shared `W_Q = W_K` attention symmetry, DDPM step-compression vs. DDIM, β-VAE disentanglement vs. posterior collapse, VLM connector warmup, cGAN objective (`D_adv + D_class`), SimCLR NT-Xent collapse prevention & BYOL predictor/EMA collapse analysis, Linear Attention as implicit Gradient Descent in In-Context Learning, and DDPM KL-to-`L_simple` equivalence |

---

## Author & Course Details

- **Author:** **Alireza Lashkarbolooki** — M.Sc. Student in Bioinformatics, Sharif University of Technology  
  [Portfolio](https://alirezalashkar.github.io/) · [GitHub](https://github.com/AlirezaLashkar) · [LinkedIn](https://www.linkedin.com/in/alireza-lashkarbolooki)
- **Course:** Deep Learning (Fall 2026)  
  Instructed by **Dr. Mahdieh Soleymani Baghshah**, Department of Computer Engineering, Sharif University of Technology.
