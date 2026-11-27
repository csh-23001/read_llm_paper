---
title: "DFlash: Block Diffusion for Flash Speculative Decoding"
authors:
  - Jian Chen
  - Yesheng Liang
  - Zhijian Liu
year: 2026
venue: ICML 2026
arxiv: https://arxiv.org/abs/2602.06036
aliases:
  - DFlash
tags:
  - llm
  - inference
  - speculative-decoding
---

# DFlash: Block Diffusion for Flash Speculative Decoding

DFlash 用轻量块扩散模型在一次前向中并行提出多个候选 token，再由自回归目标模型验证。

## 阅读入口

- 先看图 2 和 §4.1，沿图追一轮推理。看清目标模型提供哪些信息，以及草稿模型怎样用它们预测块内的掩码位置。
- 读到加速比时回看 §3.1–3.2，读到训练时对照图 4 和 §4.2。

## 公式讲解

## 张量形状

## 阅读答疑
