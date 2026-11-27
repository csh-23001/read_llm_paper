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

## 1. 推理

图 2 有两路输入。蓝色是目标模型前缀的融合特征，为草稿的每一层提供 K/V。黄色是目标模型刚选出的一个 token，叫 **anchor**。它和绿色的掩码 token 一起组成当前块。首轮的 anchor 来自 prefill 的最后一个位置，之后每轮的 anchor 来自上一轮验证。下文按图 2 的全上下文、块内双向注意力讲解，验证以 temperature = 0 的 greedy 路径为例，考虑完整一轮。 [论文 §4.1](https://arxiv.org/html/2602.06036v2#S4.SS1)

### 1.1 数据流与关键公式

**① 目标模型 prefill，得到前缀特征和第一个 anchor**。目标模型处理 prompt，建立自己的 K/V 缓存，并从末位 logits 选出首个生成 token $a$。这时 $a$ 的 ID 已经确定，但它还没有作为输入经过目标模型。分别取选中的 $m$ 个目标层的隐藏状态 $H^{(\ell_j)}$，按隐藏维拼接，再投影到草稿宽度并做 [[RMSNorm]]。用行向量记法，$W_c$ 将维度 $md_t$ 映射到 $d$，其中 $d_t$ 是目标隐藏宽度，$d$ 是草稿隐藏宽度。

$$
C = \operatorname{RMSNorm}\!\left(
  \operatorname{Concat}_{\mathrm{hidden}}
  (H^{(\ell_1)},\ldots,H^{(\ell_m)})\,W_c
\right).
$$

**② 草稿模型一次前向填满掩码块**。将 $[a,\text{[MASK]},\ldots,\text{[MASK]}]$ 送入目标模型的 embedding 层，得到草稿输入 $X_0$。设 $X_i$ 是草稿第 $i$ 层 attention 的块内输入。该层从块内生成 Q，并用该层自己的 K/V 投影同时处理 $C$ 和 $X_i$，再沿序列维拼接。以下式子对应附录 A.3，省略各 head 的归一化和位置编码。

$$
\begin{aligned}
Q_i &= X_iW^Q_i,\\
K_i &= \operatorname{Concat}_{\mathrm{seq}}(CW^K_i,\ X_iW^K_i),\\
V_i &= \operatorname{Concat}_{\mathrm{seq}}(CW^V_i,\ X_iW^V_i).
\end{aligned}
$$

同一份 $C$ 供所有草稿层使用，由每层分别投影成自己的上下文 K/V。块里的每个位置可以读前缀 K/V 和同一块的所有位置。对一个 query head，取与它配对的 K/V head。设 $d_h$ 为每头维度，沿 key 位置做 [[Softmax]]，得到这个 head 对每个块内位置的输出。

$$
O_{\mathrm{head}}=\operatorname{softmax}_{\mathrm{key}}
\!\left(Q_{\mathrm{head}}K_{\mathrm{head}}^{\top}/\sqrt{d_h}\right)
V_{\mathrm{head}}.
$$

各 head 合并后，经 attention 输出投影、残差和 MLP 更新块状态。上下文只走 K/V 分支，草稿层的输出仍然只有当前块那么长。最后取掩码位置的输出，复用目标模型的 LM head。每个掩码位置的词表 logits 预测的是**这个掩码位置本身**。greedy 时逐位置取 argmax，一次得到全部候选 $y_1,\ldots,y_K$，其中 $K$ 是掩码数。 [论文附录 A.3](https://arxiv.org/html/2602.06036v2#A1.SS3)

**③ 目标模型一次因果前向验证候选**。目标模型复用自己的前缀缓存，输入 $[a,y_1,\ldots,y_K]$。令 $z_j$ 是这次前向在块内第 $j$ 行的 logits，行号从 0 开始。自回归 logits 总是预测下一个位置，所以 anchor 的 $z_0$ 验证 $y_1$，$y_1$ 的 $z_1$ 验证 $y_2$，依此类推。greedy 路径从左到右接受所有连续匹配的候选，设共接受了 $r$ 个。

$$
\hat y_j = \arg\max_v z_{j-1,v}\quad(1\le j\le K),
\qquad
a_{\mathrm{next}} = \arg\max_v z_{r,v}.
$$

首个不匹配位置由 $a_{\mathrm{next}}$ 填上，后面的草稿都丢弃。如果全部匹配，$z_K$ 还能再选出一个额外 token。两种情况都是在已经确定的 $a$ 后面新增 $r+1$ 个 token。 [官方推理解码循环](https://github.com/z-lab/dflash/blob/main/dflash/model.py)

**④ 更新缓存，进入下一轮**。目标模型本轮处理了整个验证块，只保留 $[a,y_1,\ldots,y_r]$ 对应的新增 K/V。同一批位置的目标层隐藏状态供下一轮融合和注入，之前前缀的草稿 K/V 可继续复用。当前块的临时草稿 K/V 用完即丢弃，下一轮需要的是根据目标模型实际处理结果得到的上下文 K/V。$a_{\mathrm{next}}$ 已由目标模型选出，将作为下一块的首位，其隐藏状态在下一轮目标验证时计算。 [官方推理解码循环](https://github.com/z-lab/dflash/blob/main/dflash/model.py)

### 1.2 张量形状

以单条请求 $B=1$ 阅读，保留 batch 轴。$T$ 是轮开始时目标模型已处理的前缀长度，**不含当前 anchor**。$S=K+1$ 是包含 anchor 的块长，$|\mathcal V|$ 是词表大小。注意力以草稿的 $h_q$ 个 query heads、$h_{kv}$ 个 K/V heads 和每头维度 $d_h$ 记形状。这里按目标与草稿宽度相同的配置展示，$d_t=d$，草稿直接复用目标的 embedding 和 LM head。

| 阶段 | 张量 | 形状与读法 |
|---|---|---|
| 前缀融合 | 每个目标层的隐藏状态 → 拼接 → $C$ | $[B,T,d_t]\to[B,T,md_t]\to[B,T,d]$。沿隐藏维拼，前缀仍是 $T$ 个位置。首轮 $T$ 等于 prompt 长度。 |
| 草稿输入 | 词表 ID → embedding | $[B,S]\to[B,S,d]$。序列轴是 1 个 anchor 和 $K$ 个掩码。 |
| 单层草稿注意力 | $Q_i$、前缀 K/V、块内 K/V | $Q_i$ 为 $[B,h_q,S,d_h]$，前缀 K/V 各为 $[B,h_{kv},T,d_h]$，块内 K/V 各为 $[B,h_{kv},S,d_h]$。$W^Q_i$、$W^K_i$、$W^V_i$ 的输出宽度分别为 $h_qd_h$、$h_{kv}d_h$、$h_{kv}d_h$，输入宽度均为 $d$。 |
| 单层草稿注意力 | 拼接后 K/V → 注意力 → 块状态 | K/V 各为 $[B,h_{kv},T+S,d_h]$，每个 query head 的打分矩阵为 $[S,T+S]$。汇合各 head 后，输出投影把最后一维从 $h_qd_h$ 映回 $d$，层输出为 $[B,S,d]$。 |
| 草稿输出 | 取掩码行 → LM head → 候选 ID | $[B,S,d]\to[B,K,d]\to[B,K,\lvert\mathcal V\rvert]\to[B,K]$。LM head 将宽度 $d$ 映射到整个词表。 |
| 目标验证 | 验证块 → logits → 用于判断候选的行 | $[B,S]\to[B,S,\lvert\mathcal V\rvert]\to[B,K,\lvert\mathcal V\rvert]$。比较候选时取前 $K$ 行，全部接受才用末行多生成一个 token。 |
| 下一轮更新 | 目标层新增特征 → 下一轮新增草稿上下文 | 每个选中的目标层先从 $[B,S,d_t]$ 截成 $[B,r+1,d_t]$，融合后为 $[B,r+1,d]$。表中的 $T$ 是注意力看到的逻辑前缀长度，实现上下一轮只需投影新保留的 $r+1$ 行，旧位置直接用已存的草稿 K/V。 |

**用 $T=6$、$S=4$ 走一轮**。草稿输入为 $[a,\text{[MASK]},\text{[MASK]},\text{[MASK]}]$。每个草稿 query head 的打分矩阵是 $[4,10]$，其中 10 列来自 6 个前缀位置和 4 个当前块位置。草稿生成 3 个候选后，目标模型在 $[a,y_1,y_2,y_3]$ 上给出 4 行 logits。若 $y_1$ 匹配、$y_2$ 不匹配，就用 $z_1$ 选出的 token 替代 $y_2$。接下来缓存长度从 6 增至 8，新增两行对应 $a$ 和 $y_1$。替代 token 是下一轮的 anchor，放在长度为 8 的前缀之后。

后续读到加速比可回看 §3.1–3.2，读到训练可对照图 4 和 §4.2。 [论文原文](https://arxiv.org/abs/2602.06036)

## 阅读答疑
