---
title: 交叉熵
aliases: [交叉熵, Cross Entropy]
tags: [llm, training]
url: https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
---

# 交叉熵

给定目标分布 $p$ 和模型预测分布 $q$，交叉熵是按 $p$ 加权的负对数概率。对词表 $\mathcal V$，其定义为

$$
H(p,q)=-\sum_{v\in\mathcal V}p(v)\log q(v).
$$

若标签是一个确定的 token $y$，则 $p(y)=1$，损失简化为 $-\log q(y)$。训练时从一行词表 logits 经 [[Softmax]] 得到 $q$，模型分给正确 token 的概率越高，损失越小。

## 在哪里用到

- [[DFlash - Block Diffusion for Flash Speculative Decoding]] 用目标模型生成的回答 token 监督草稿，在每个掩码位置计算交叉熵，并按距 anchor 的远近加权。
- [[ELF - Embedded Language Flows]] 在生成轨迹的终点使用词表预测损失，将连续表示映射回 token。
