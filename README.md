<div align="center">

# Sharif-Deep-Learning-Coursework

### Graduate Deep Learning Assignments (HW1–HW5) — From NumPy MLPs to LLMs, VAEs, Diffusion & Vision-Language Models

[![Course](https://img.shields.io/badge/Course-Deep%20Learning%20(Winter%201404%20%2F%20Spring%202026)-0F4C81?style=flat-square)](https://github.com/AlirezaLashkar/Sharif-Deep-Learning-Coursework)
[![University](https://img.shields.io/badge/Sharif%20University%20of%20Technology-CE%20Dept.-0D9488?style=flat-square)](https://github.com/AlirezaLashkar/Sharif-Deep-Learning-Coursework)
[![Framework](https://img.shields.io/badge/PyTorch%20%7C%20NumPy%20%7C%20HF%20Diffusers-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Assignments](https://img.shields.io/badge/5%20Homeworks%20%7C%2015%20Practical%20Notebooks-16A34A?style=flat-square)](https://github.com/AlirezaLashkar/Sharif-Deep-Learning-Coursework)

*Practical Coursework for **Deep Learning** — Instructed by **Dr. Mahdieh Soleymani Baghshah***  
*Department of Computer Engineering, Sharif University of Technology · Winter 1404 (Spring 2026)*

</div>

---

## Overview

This repository organizes all **5 practical assignments (15 notebooks + modular Python utilities)** completed for the graduate **Deep Learning** course at **Sharif University of Technology** under **Dr. Mahdieh Soleymani Baghshah**.

The coursework spans the complete arc of modern deep learning — beginning with low-level tensor mechanics, NumPy-only backpropagation, and first-order optimizers (`HW1`), advancing through CNNs, CAPTCHA segmentation, and RNNs/LSTMs (`HW2`), into parameter-efficient LLM adaptation, inference-time reasoning, and RAG (`HW3`), generative modeling with VAEs, DDPMs, and VQ-VAE-2 (`HW4`), and concluding with self-supervised contrastive learning (`SimCLR`), vision-language adaptation (`CLIP` + `FAISS` + `Stable Diffusion`), and latent-diffusion image editing (`HW5`).

---

## Curriculum Summary at a Glance

| Homework | Core Theme | Notebooks & Modules | Key Highlights & Observed Results |
| :--- | :--- | :--- | :--- |
| **[HW1](#hw1--pytorch-foundations-mlp-from-scratch--optimizers)** | Foundations, NumPy MLP & Optimizers | `1-Basics.ipynb`, `2-NN_Scratch.ipynb`, `3-OPTM.ipynb` | NumPy MLP framework verified via numerical gradient checking (`8.88e-09` error); SGD, Momentum, AdaGrad, RMSProp & Adam from scratch |
| **[HW2](#hw2--convolutional--recurrent-architectures)** | CNNs, Segmentation & RNN/LSTM | `EmojiClassification.ipynb`, `CAPTCHASegmantation.ipynb`, `RNNImplementation.ipynb` | Facial-emoji CNN (`93.60%` test acc, macro F1 `0.9343`), 5-digit noisy CAPTCHA segmentation + reader, IMDB LSTM (`86.23%` test acc) |
| **[HW3](#hw3--llms-peft-reasoning--rag)** | PEFT (LoRA/QLoRA), Reasoning & RAG | `dl-hw3-peft.ipynb`, `inference_techniques.ipynb`, `Notebook3-RAG.ipynb` | General mixed LoRA (`0.597` vs `0.393` base EM); GSM8K reasoning (`9.38% → 51.56%` via Self-Consistency & Self-Refinement); FLAN-T5 RAG |
| **[HW4](#hw4--deep-generative-models-vaes-ddpm--vq-vae-2)** | VAEs, Diffusion & Vector Quantization | `P1_VAE.ipynb`, `P2_DDPM.ipynb`, `P3_VQVAE.ipynb` | CelebA-HQ VAE ablations (`vae_se`, latent prior, FID); DDPM + Classifier-Free Guidance (`FID = 0.3397`); Hierarchical VQ-VAE-2 on Omniglot |
| **[HW5](#hw5--self-supervised-learning-clip--diffusion-editing)** | SimCLR, CLIP+SD & Diffusion Editing | `P1_SimCLR.ipynb`, `P2_CLIP_LoRA_SD.ipynb`, `P3_Diffusion_Editing.ipynb` | SimCLR on STL-10 (`62.30%` linear-eval vs `28.00%` random init); CLIP RESISC45 (`67.79% → 95.17%` w/ LoRA) + FAISS + SD swap; SD2 editing |

---

## Detailed Breakdown

### HW1 — PyTorch Foundations, MLP from Scratch & Optimizers
[`HW1-Foundations-MLP-Optimizers/`](HW1-Foundations-MLP-Optimizers)

1. **Part 1 — PyTorch Tensor Mechanics & MNIST Training** ([`part1-pytorch-basics/`](HW1-Foundations-MLP-Optimizers/part1-pytorch-basics))
   - Covers rank-1/N tensor indexing, slicing, broadcasting, contiguous memory layouts, GPU/CPU interop, custom `nn.Module` pipelines, and MNIST training with t-SNE embedding visualization (`1-Basics.ipynb`, `pytorch_basic.py`).
2. **Part 2 — Modular MLP Framework from Scratch in Pure NumPy** ([`part2-mlp-from-scratch/`](HW1-Foundations-MLP-Optimizers/part2-mlp-from-scratch))
   - Implements affine layers, `ReLU`, `Sigmoid`, `Softmax`, and Cross-Entropy forward/backward passes from scratch in NumPy (`2-NN_Scratch.ipynb` + `utils/{data.py, gradient_check.py, optim.py, solver.py}`).
   - Verified analytical gradients against finite-difference numerical gradients (`next_w error = 8.88e-09`) and trained on California housing / benchmark data (`15,640` train samples) using a custom `Solver`.
3. **Part 3 — Optimization Algorithms & Curvature Dynamics** ([`part3-optimizers/`](HW1-Foundations-MLP-Optimizers/part3-optimizers))
   - Implements **Gradient Descent**, **Momentum**, **AdaGrad**, **RMSProp**, and **Adam** update rules from scratch (`3-OPTM.ipynb`) and compares their optimization trajectories across ill-conditioned and non-convex test surfaces.

---

### HW2 — Convolutional & Recurrent Architectures
[`HW2-CNN-Segmentation-RNN/`](HW2-CNN-Segmentation-RNN)

1. **Part 1 — Facial Expression Emoji Classification (`BaselineCNN` vs. `BetterCNN`)** ([`part1-emoji-cnn/`](HW2-CNN-Segmentation-RNN/part1-emoji-cnn))
   - Built custom CNN architectures from scratch to classify facial expression emojis, analyzing loss curves, confusion matrices, clean vs. hard-sample robustness, macro F1 (`0.9343`), and **`93.60%`** baseline test accuracy (`EmojiClassification.ipynb`).
2. **Part 2 — Multi-Digit Noisy CAPTCHA Segmentation & Recognition** ([`part2-captcha-segmentation/`](HW2-CNN-Segmentation-RNN/part2-captcha-segmentation))
   - Designed a two-stage pipeline combining a segmentation/proposal network (`Avg Summed Loss = 0.1710` at epoch 10) with a digit classifier and compared against an end-to-end 5-head baseline on `500` unseen 5-digit CAPTCHA images (`2,500` digits; `CAPTCHASegmantation.ipynb`).
3. **Part 3 — Sentiment Analysis with RNNs & LSTMs** ([`part3-rnn-lstm-sentiment/`](HW2-CNN-Segmentation-RNN/part3-rnn-lstm-sentiment))
   - Implemented and benchmarked vanilla **RNN** vs. **LSTM** architectures on the **IMDB** movie review sentiment dataset, demonstrating how gating alleviates vanishing gradients and achieving **`86.23%` test accuracy** (`RNNImplementation.ipynb`).

---

### HW3 — LLMs: PEFT, Inference-Time Reasoning & RAG
[`HW3-LLM-PEFT-Reasoning-RAG/`](HW3-LLM-PEFT-Reasoning-RAG)

1. **Part 1 — Cross-Task Transfer with LoRA / QLoRA** ([`part1-peft-lora-qlora/`](HW3-LLM-PEFT-Reasoning-RAG/part1-peft-lora-qlora))
   - Fine-tuned a compact instruction LLM with **PEFT (QLoRA / LoRA)** across three specialized tasks (**GSM8K**, **CommonsenseQA**, **AG News**) and compared specialized adapters against a **General Matched** (`900`-example mixed) adapter in a `3 × 5` transfer matrix (`dl-hw3-peft.ipynb`):

| Adapter Strategy | Mean Exact Match (3 Tasks) ↑ |
| :--- | :---: |
| **General Matched (Mixed)** | **`0.597`** |
| Base Model (Zero-shot) | `0.393` |
| AG News Specialized | `0.373` |
| CommonsenseQA Specialized | `0.367` |
| GSM8K Specialized | `0.317` |

2. **Part 2 — Inference-Time Reasoning on GSM8K** ([`part2-inference-reasoning/`](HW3-LLM-PEFT-Reasoning-RAG/part2-inference-reasoning))
   - Benchmarked 6 decoding and reasoning strategies on a `64`-sample clean **GSM8K** evaluation suite (`inference_techniques.ipynb` + full CSV logs in `results/`):

| Method | Accuracy ↑ | Avg. Tokens | Avg. Latency (s) |
| :--- | :---: | :---: | :---: |
| Direct `/no_think` | `9.38%` (`0.0938`) | `47.5` | `0.78` |
| CoT `/think` | `26.56%` (`0.2656`) | `512.0` | `6.42` |
| CoT `/no_think` | `45.31%` (`0.4531`) | `256.0` | `3.19` |
| Few-shot (`k = 1`) | `46.88%` (`0.4688`) | `183.4` | `2.19` |
| **Self-Consistency (`N = 5`)** | **`51.56%` (`0.5156`)** | `1,266.3` | `16.83` |
| **Self-Refinement** | **`51.56%` (`0.5156`)** | `489.8` | `6.49` |

<p align="center">
  <img src="HW3-LLM-PEFT-Reasoning-RAG/part2-inference-reasoning/results/accuracy_vs_tokens.png" alt="GSM8K accuracy vs generated tokens across inference techniques" width="68%"/>
</p>

3. **Part 3 — Conversational RAG Pipeline** ([`part3-rag-pipeline/`](HW3-LLM-PEFT-Reasoning-RAG/part3-rag-pipeline))
   - Built an end-to-end **Retrieval-Augmented Generation (RAG)** system from scratch using document chunking, dense retrieval, and **FLAN-T5** for grounded multi-turn QA with persistent conversation history (`Notebook3-RAG.ipynb`).

---

### HW4 — Deep Generative Models: VAEs, DDPM & VQ-VAE-2
[`HW4-Generative-Models-VAE-DDPM-VQVAE2/`](HW4-Generative-Models-VAE-DDPM-VQVAE2)

1. **Part 1 — Variational Autoencoders & Latent Space Geometry on CelebA-HQ** ([`part1-vae-celeba/`](HW4-Generative-Models-VAE-DDPM-VQVAE2/part1-vae-celeba))
   - Trained and systematically evaluated multiple VAE variants (including Squeeze-and-Excitation `vae_se` and learned latent prior / posterior bootstrap sampling) on **CelebA-HQ** (`P1_VAE.ipynb`).
   - Conducted latent PCA/t-SNE/UMAP projections (`45/64` components capturing 90% variance), attribute purity analysis, unconditional generation, image inpainting, and InceptionV3 diversity & FID evaluations.
2. **Part 2 — Denoising Diffusion Probabilistic Models (DDPM) & Classifier-Free Guidance** ([`part2-ddpm-diffusion/`](HW4-Generative-Models-VAE-DDPM-VQVAE2/part2-ddpm-diffusion))
   - Implemented the forward noising schedule, U-Net noise predictor, ancestral reverse sampling, and **Classifier-Free Diffusion Guidance (CFG)**, reaching **`FID = 0.3397`** across `500` generated samples (`P2_DDPM.ipynb`).
3. **Part 3 — Hierarchical VQ-VAE-2 on Omniglot** ([`part3-vqvae2-omniglot/`](HW4-Generative-Models-VAE-DDPM-VQVAE2/part3-vqvae2-omniglot))
   - Built a two-level hierarchical **VQ-VAE-2** (`64×64` inputs) with residual stacks, straight-through discrete codebook quantization, and codebook perplexity/utilization diagnostics (`P3_VQVAE.ipynb`).

---

### HW5 — Self-Supervised Learning, CLIP & Diffusion Editing
[`HW5-SSL-CLIP-Diffusion-Editing/`](HW5-SSL-CLIP-Diffusion-Editing)

1. **Part 1 — Contrastive Self-Supervised Learning with SimCLR** ([`part1-simclr-ssl/`](HW5-SSL-CLIP-Diffusion-Editing/part1-simclr-ssl))
   - Implemented **SimCLR** (ResNet-18 backbone + MLP projection head + NT-Xent contrastive loss) on **STL-10** and ran controlled linear-evaluation ablations (`P1_SimCLR.ipynb`):

| Experiment Setup | Linear-Eval Top-1 (%) ↑ | Linear-Eval Top-5 (%) ↑ | Gap vs. Baseline |
| :--- | :---: | :---: | :---: |
| **SimCLR Baseline (Full Augmentations)** | **`62.30%`** | **`97.33%`** | — |
| Color Jitter Disabled (Ablation) | `55.85%` | `96.15%` | `-6.45` pts |
| Random Init (No Pretraining) | `28.00%` | `79.54%` | `-34.30` pts |

2. **Part 2 — CLIP Zero-Shot, LoRA Fine-Tuning, FAISS Retrieval & Stable Diffusion Conditioning** ([`part2-clip-lora-retrieval-sd/`](HW5-SSL-CLIP-Diffusion-Editing/part2-clip-lora-retrieval-sd))
   - Evaluated **CLIP** on the **RESISC45** remote-sensing benchmark:
     - **Zero-Shot Classification:** **`67.79%`** Top-1 accuracy
     - **LoRA Fine-Tuned CLIP:** **`95.17%`** Top-1 accuracy (**`+27.38` pts** gain)
   - Built a **FAISS** text-to-image retrieval gallery over fine-tuned embeddings and swapped the fine-tuned CLIP text encoder directly into **Stable Diffusion v1.5** to compare baseline vs. domain-adapted generation (`P2_CLIP_LoRA_SD.ipynb`).
3. **Part 3 — Mechanics of Latent Diffusion Image Editing** ([`part3-diffusion-editing/`](HW5-SSL-CLIP-Diffusion-Editing/part3-diffusion-editing))
   - Dissected Stable Diffusion 2.1 components from first principles (`P3_Diffusion_Editing.ipynb`):
     - **VAE Latent Compression:** `786,432` pixels → **`48.00×` compression** (`PSNR = 25.67 dB` round-trip reconstruction)
     - **Forward Schedule & Log-SNR** visualization across timesteps `t`
     - **ODE Sampling Steps** (`4`, `10`, `25`, `50`) and **Classifier-Free Guidance (CFG)** scale sweeps (`1.0` to `25.0`)
     - **CLIP Conditioning:** Cosine similarity (`0.9941` for `"a photo of a cat"` vs `"a photo of a kitten"`) and prompt-embedding interpolation
     - **Iterative Editing & Inpainting:** Multi-step **InstructPix2Pix** editing and `9`-channel **Stable Diffusion 2 Inpainting** with failure-mode analysis.

---

## Author & Course Details

- **Author:** **Alireza Lashkarbolooki** — M.Sc. Student in Bioinformatics, Sharif University of Technology  
  [Portfolio](https://alirezalashkar.github.io/) · [GitHub](https://github.com/AlirezaLashkar) · [LinkedIn](https://www.linkedin.com/in/alireza-lashkarbolooki)
- **Course:** Deep Learning (Winter 1404 / Spring 2026)  
  Instructed by **Dr. Mahdieh Soleymani Baghshah**, Department of Computer Engineering, Sharif University of Technology.
