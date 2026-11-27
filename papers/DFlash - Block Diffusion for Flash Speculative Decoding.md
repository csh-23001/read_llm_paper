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

各 head 合并后，经 attention 输出投影、残差和 MLP 更新块状态。上下文只走 K/V 分支，草稿层的输出仍然只有当前块那么长。最后取掩码位置的输出，复用目标模型的 LM head。每个掩码位置的词表 logits 预测的是**这个掩码位置本身**。$K$ 个掩码位置的 logits 一次算出。greedy 时每行取 argmax，采样时每行按自己的词表分布抽一个 token，两种方式都能并行得到 $y_1,\ldots,y_K$。论文表 1 报告了温度为 0 和 1 的结果。[论文 §4.1 与表 1](https://arxiv.org/html/2602.06036v2#S4.SS1)

**③ 目标模型一次因果前向验证候选**。目标模型复用自己的前缀缓存，输入 $[a,y_1,\ldots,y_K]$。令 $z_j$ 是这次前向在块内第 $j$ 行的 logits，行号从 0 开始。自回归 logits 总是预测下一个位置，所以 anchor 的 $z_0$ 验证 $y_1$，$y_1$ 的 $z_1$ 验证 $y_2$，依此类推。greedy 路径从左到右接受所有连续匹配的候选，设共接受了 $r$ 个。

$$
\hat y_j = \arg\max_v z_{j-1,v}\quad(1\le j\le K),
\qquad
a_{\mathrm{next}} = \arg\max_v z_{r,v}.
$$

首个不匹配位置由 $a_{\mathrm{next}}$ 填上，后面的草稿都丢弃。如果全部匹配，$z_K$ 还能再选出一个额外 token。两种情况都是在已经确定的 $a$ 后面新增 $r+1$ 个 token。 [官方推理解码循环](https://github.com/z-lab/dflash/blob/main/dflash/model.py)

**④ 更新缓存，进入下一轮**。目标模型本轮处理了整个验证块，只保留 $[a,y_1,\ldots,y_r]$ 对应的新增 K/V。同一批位置的目标层隐藏状态供下一轮融合和注入，之前前缀的草稿 K/V 可继续复用。当前块的临时草稿 K/V 用完即丢弃，下一轮需要的是根据目标模型实际处理结果得到的上下文 K/V。$a_{\mathrm{next}}$ 已由目标模型选出，将作为下一块的首位，其隐藏状态在下一轮目标验证时计算。 [官方推理解码循环](https://github.com/z-lab/dflash/blob/main/dflash/model.py)

### 1.2 张量形状

以单条请求（$B=1$）为例，保留 batch 轴。$T$ 是 anchor 之前已处理的前缀长度，首轮等于 prompt 长度。当前块有 1 个 anchor 和 $K$ 个掩码，总长 $S=K+1$。这里取目标与草稿隐藏宽度 $d_t=d$，草稿直接复用目标的 embedding 和 LM head。$|\mathcal V|$ 表示词表大小。

#### 前缀融合与草稿输入

- **前缀特征**。每个选中目标层的隐藏状态是 $[B,T,d_t]$。把 $m$ 层沿最后一维拼接得到 $[B,T,md_t]$，投影并归一化后得到 $C$，形状为 $[B,T,d]$。每个前缀位置各有一个融合向量。
- **草稿块**。anchor 和掩码的 ID 组成 $[B,S]$。查 embedding 表后得到 $X_0$，形状为 $[B,S,d]$，每行对应一个块内位置。

#### 草稿每层的注意力

设草稿有 $h_q$ 个 query head、$h_{kv}$ 个 K/V head，每个 head 的宽度为 $d_h$。各投影的输入宽度都是 $d$。

- **Q 只来自当前块**。$W_i^Q$ 将宽度投影到 $h_q d_h$。拆成多个 head 后，$Q_i$ 的形状为 $[B,h_q,S,d_h]$。
- **K/V 来自前缀和当前块**。$W_i^K$ 和 $W_i^V$ 的输出宽度都是 $h_{kv}d_h$。拆头后，前缀 K/V 各为 $[B,h_{kv},T,d_h]$，块内 K/V 各为 $[B,h_{kv},S,d_h]$。沿序列维拼接后，K 和 V 各为 $[B,h_{kv},T+S,d_h]$。
- **层输出**。单条请求中，每个 query head 的打分矩阵为 $[S,T+S]$。每一行对应一个块内位置，可以读取 $T+S$ 个位置。合并各 head 后，输出投影把宽度从 $h_q d_h$ 映回 $d$，送往下一层的块状态为 $[B,S,d]$。

#### 草稿输出与目标验证

- **草稿预测掩码所在的位置**。从 $[B,S,d]$ 取出 $K$ 个掩码位置，得到 $[B,K,d]$。LM head 输出 $[B,K,|\mathcal V|]$，沿词表维取 argmax 后得到形状为 $[B,K]$ 的候选 ID。
- **目标模型预测每一行的下一个位置**。把 anchor 放在候选 ID 前面，验证输入为 $[B,S]$，输出 logits 为 $[B,S,|\mathcal V|]$。前 $K$ 行与 $K$ 个候选逐一对齐，形状为 $[B,K,|\mathcal V|]$。全部接受时，用末行再选出一个 token。

#### 缓存更新

设本轮连续接受了 $r$ 个候选。目标模型为整个验证块算出了隐藏状态，每个选中层的形状都是 $[B,S,d_t]$。截取 anchor 和已接受候选的 $r+1$ 行，得到 $[B,r+1,d_t]$。这些行跨层融合后为 $[B,r+1,d]$，供下一轮投影成新增草稿 K/V。旧前缀的 K/V 直接复用，下一轮看到的前缀长度为 $T+r+1$。

#### 以 6 个前缀位置和 4 个块内位置为例

1. 草稿输入是 $[a,\text{[MASK]},\text{[MASK]},\text{[MASK]}]$。每个 query head 的打分矩阵为 $[4,10]$。4 行对应块内位置，10 列覆盖 6 个前缀位置和 4 个块内位置。
2. 3 个掩码产生 3 个候选。目标模型读入 $[a,y_1,y_2,y_3]$，输出 4 行 logits。若 $y_1$ 匹配、$y_2$ 不匹配，就用 $y_1$ 所在行的 logits $z_1$ 选出替代 token。
3. 本轮 $r=1$，缓存新增 $a$ 和 $y_1$ 两行，长度从 6 增至 8。替代 token 放在这 8 个位置之后，作为下一轮的 anchor。

后续读到加速比可回看 §3.1–3.2，读到训练可对照图 4 和 §4.2。 [论文原文](https://arxiv.org/abs/2602.06036)

## 阅读答疑

### 注意力公式里的 $d_h$ 是每个 head 的维度，还是整个 hidden state 的维度？

本笔记中，$d$ 是一个 token 进入草稿层时的隐藏向量宽度，$d_h$ 是一个 head 的 query 或 key 向量宽度。从 $Q_i$ 的形状 $[B,h_q,S,d_h]$ 看，固定一条请求、一个 head 和一个位置，剩下的就是长度为 $d_h$ 的 query。它与同一 head 的一个 key 做点积时沿这 $d_h$ 个分量求和，所以注意力缩放用 $\sqrt{d_h}$。

原始 Transformer 的多头注意力也按单个 head 缩放，论文把单头 Q/K 宽度记作 $d_k$。以 base 模型为例，每个 head 将 512 维的 hidden state 投影成 64 维的 query 和 key。每个 head 独立计算 $q^\top k/\sqrt{64}$，也就是将自己的点积除以 8，再做 softmax。8 个 head 各自对 value 加权求和，之后才拼接输出。[Attention Is All You Need §3.2.1–3.2.2](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1)

[[MLA]] 的原始论文 DeepSeek-V2 在 §2.1.1 式 (1) 前明确把 $d_h$ 定义为 “the dimension per head”，式 (7) 给出了对应的缩放。Kimi K3 在 §2.1.1 的 KDA 开头也区分了这两个层次，用 $d$ 表示模型隐藏宽度，用 $d_k$ 表示单个 head 的 Q/K 宽度。它的 §2.1.2 才开始讲 Gated MLA。[DeepSeek-V2 §2.1.1](https://arxiv.org/html/2405.04434v5#S2.SS1.SSS1)、[Kimi K3 §2.1.1](https://arxiv.org/html/2607.24653v2#S2.SS1.SSS1)

### 掩码位置能按温度采样吗？采样后怎样验证？

可以。给定同一份上下文和 anchor，草稿一次前向就得到 $K$ 行词表 logits。官方实现可对每行应用温度、top-k 和 top-p，得到该位置实际用于起草的分布 $q_j$，再并行抽出 $y_j\sim q_j$。这三种参数怎样改变一行概率，见 [[Token-Sampling]]。[DFlash 推理实现](https://github.com/z-lab/dflash/blob/main/dflash/model.py)

目标模型仍一次前向验证整块。记 $p_j$ 为目标模型在已确认前缀、anchor 和前面候选 $y_1,\ldots,y_{j-1}$ 下，应用目标采样设置后的分布。在前面候选均已接受的条件下，第 $j$ 个候选以 $\min(1,p_j(y_j)/q_j(y_j))$ 的概率被接受。首次拒绝时，从归一化的 $\max(p_j-q_j,0)$ 中抽一个替代 token，结束本轮。若全部接受，则从目标模型末行的分布中再抽一个 token。这样最终输出服从目标模型在指定采样设置下的分布。[官方实现中的拒绝采样](https://github.com/z-lab/dflash/blob/main/dflash/model.py)
