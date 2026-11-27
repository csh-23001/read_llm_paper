---
title: Token 采样
aliases: [Token 采样]
tags: [llm, inference, sampling]
url: https://github.com/z-lab/dflash/blob/main/dflash/model.py
---

# Token 采样

语言模型为一个待预测的位置输出一行词表 logits。greedy 选分数最高的 token，采样则按各 token 的概率随机抽取一个。

## 温度、top-k 和 top-p

- **温度**。设 $z_v$ 是词表中 token $v$ 的 logit，温度为 $\tau>0$ 时，取 $P_\tau(v)=\exp(z_v/\tau)/\sum_u\exp(z_u/\tau)$。$\tau=1$ 对应普通 [[Softmax]]。降低温度会让概率更集中，提高温度会让概率更平坦。正温度保留 logits 的排序，因此只做 argmax 时，调温不会改变最大项。DFlash 实现将温度 0 单独处理为 greedy。
- **Top-k**。按分数保留最高的 $k$ 个 token，在保留集合内重新归一化。$k=1$ 时只剩最高分的一项。
- **Top-p（核采样）**。按概率从高到低，保留累计概率首次达到或超过阈值 $p$ 的最短前缀，再归一化。若三个 token 的概率为 $(0.60,0.30,0.10)$，设 $p=0.8$ 就保留前两个，在它们之间以 $2/3$ 和 $1/3$ 的概率抽取。

## 使用位置

- [[DFlash - Block Diffusion for Flash Speculative Decoding]] 在每个掩码位置各抽一个候选。官方实现先用温度缩放 logits，启用 top-k 时取前 $k$ 项，做 softmax，再按 top-p 截断并归一化。这里的 $k$ 统计**一个位置可选的词表项数**，草稿块的掩码数 $K$ 统计**一次预测的位置数**。[官方推理实现](https://github.com/z-lab/dflash/blob/main/dflash/model.py)
- 截至 2026-11-27，Kimi K3 系列官方 Chat Completions API 固定使用温度 1 和 top-p 0.95。DeepSeek V4 Pro 的非思考模式允许设置温度和 top-p，思考模式忽略传入的温度，top-p 则随工具调用的启用状态固定为 0.95（启用）或 1（关闭）。两家的 Chat Completions 参数文档均未列出可调的 top-k。这里记录的是公开 API 的参数约束。[Kimi 模型参数](https://platform.kimi.com/docs/api/models-overview)、[Kimi Chat Completions](https://platform.kimi.com/docs/api/chat)、[DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)
