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

图 2 有两路输入。蓝色是目标模型前缀的融合特征，为草稿的每一层提供 K/V。黄色是目标模型刚选出的一个 token，叫 **anchor**。它和绿色的掩码 token 一起组成当前块。首轮的 anchor 来自 prefill 的最后一个位置，之后每轮的 anchor 来自上一轮验证。下文按图 2 的全上下文、块内双向注意力讲解，并分别说明 greedy 和随机采样怎样验证一个完整块。[论文 §4.1](https://arxiv.org/html/2602.06036v2#S4.SS1)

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

**③ 目标模型一次因果前向验证候选**。草稿已经提出 $y_1,\ldots,y_K$。目标模型复用前缀缓存，输入 $[a,y_1,\ldots,y_K]$，一次算出 $z_0,\ldots,z_K$ 共 $K+1$ 行词表 logits。验证 $y_j$ 读的是 $z_{j-1}$。这一行已经看见 anchor 和 $y_1,\ldots,y_{j-1}$，预测的正是第 $j$ 个候选所在的位置。记 $A_j=1$ 为该位置通过检验，$A_j=0$ 为未通过。

**Greedy 检验**。取目标模型在这一行的最高分 token，与草稿 ID 比较。

$$
\hat y_j=\arg\max_{v\in\mathcal V} z_{j-1,v},
\qquad A_j=\mathbf 1\{y_j=\hat y_j\}.
$$

**随机采样检验**。令 $p_j$ 为对 $z_{j-1}$ 应用目标采样设置后得到的分布，$q_j$ 为草稿在第 $j$ 个掩码位置实际抽取 $y_j$ 时使用的分布。两边都要计入各自的温度、top-k、top-p 和重新归一化。只取这两个分布对**同一个候选 $y_j$** 给出的概率，计算接受率 $\alpha_j$。每个位置独立抽一个均匀随机数 $u_j$。

$$
\alpha_j=\min\!\left(1,\frac{p_j(y_j)}{q_j(y_j)}\right),
\qquad u_j\sim\mathrm{Uniform}[0,1),
\qquad A_j=\mathbf 1\{u_j<\alpha_j\}.
$$

因为 $y_j$ 已从 $q_j$ 中抽出，分母大于零。若 $p_j(y_j)\ge q_j(y_j)$，候选一定通过。若草稿给该 token 的概率过高，目标模型就按二者的比例接受它。[DFlash 官方验证实现](https://github.com/z-lab/dflash/blob/main/dflash/model.py)

**截断点由第一次失败决定**。设 $J$ 是第一个未通过的位置，全部通过时约定 $J=K+1$。接受的候选数为 $r=J-1$。代码用前缀连乘计算同一个量。

$$
J=\min\bigl(\{j\in\{1,\ldots,K\}:A_j=0\}\cup\{K+1\}\bigr),
\qquad r=J-1=\sum_{j=1}^{K}\prod_{i=1}^{j}A_i.
$$

例如 $(A_1,A_2,A_3)=(1,0,1)$ 的前缀连乘是 $(1,0,0)$，因此只保留 $y_1$。一旦替换 $y_2$，原来验证 $y_3$ 的那一行仍以旧 $y_2$ 为条件，必须随旧后缀一起丢弃。

**确定下一个 anchor**。若 $J\le K$，在第 $J$ 个位置补一个 token。greedy 直接取 $\hat y_J$。随机采样从修正分布 $\rho_J$ 抽取，优先补足目标分布中被草稿低估的概率。其中 $[x]_+=\max(x,0)$。

$$
\rho_J(v)=\frac{[p_J(v)-q_J(v)]_+}
{\sum_{w\in\mathcal V}[p_J(w)-q_J(w)]_+}.
$$

若全部通过，则用末行 $z_K$ 对应的目标分布选出额外 token（greedy 取最大项，采样按概率抽取）。两条路径都在原 anchor 后写入 $[y_1,\ldots,y_r,a_{\mathrm{next}}]$，完整一轮推进 $r+1$ 个位置。修正后仍服从目标分布的推导见 [[Speculative-Sampling]]。[官方解码循环](https://github.com/z-lab/dflash/blob/main/dflash/model.py)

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

- **草稿预测掩码所在的位置**。块长 $S$ 包含首位已知的 anchor，其余 $K=S-1$ 个位置都是掩码。对块的隐藏状态取切片 `H[:, 1:, :]`，形状从 $[B,S,d]$ 变成 $[B,S-1,d]=[B,K,d]$。LM head 输出 $[B,K,|\mathcal V|]$，沿词表维取 argmax 后得到形状为 $[B,K]$ 的候选 ID。
- **目标模型预测每一行的下一个位置**。把 anchor 放在候选 ID 前面，验证输入为 $[B,S]$，输出 logits 为 $[B,S,|\mathcal V|]$。前 $K$ 行与 $K$ 个候选逐一对齐，形状为 $[B,K,|\mathcal V|]$。全部接受时，用末行再选出一个 token。

#### 缓存更新

设本轮连续接受了 $r$ 个候选。目标模型为整个验证块算出了隐藏状态，每个选中层的形状都是 $[B,S,d_t]$。截取 anchor 和已接受候选的 $r+1$ 行，得到 $[B,r+1,d_t]$。这些行跨层融合后为 $[B,r+1,d]$，供下一轮投影成新增草稿 K/V。旧前缀的 K/V 直接复用，下一轮看到的前缀长度为 $T+r+1$。

#### 以 6 个前缀位置和 4 个块内位置为例

1. 草稿输入是 $[a,\text{[MASK]},\text{[MASK]},\text{[MASK]}]$。每个 query head 的打分矩阵为 $[4,10]$。4 行对应块内位置，10 列覆盖 6 个前缀位置和 4 个块内位置。
2. 3 个掩码产生 3 个候选。目标模型读入 $[a,y_1,y_2,y_3]$，输出 4 行 logits。若 $y_1$ 匹配、$y_2$ 不匹配，就用 $y_1$ 所在行的 logits $z_1$ 选出替代 token。
3. 本轮 $r=1$，缓存新增 $a$ 和 $y_1$ 两行，长度从 6 增至 8。替代 token 放在这 8 个位置之后，作为下一轮的 anchor。

加速比的推导见[论文 §3.1–3.2](https://arxiv.org/html/2602.06036v2#S3.SS1)。

## 2. 训练

推理时，草稿模型拿到一个已知的 anchor，要在一次前向中猜出后续 $K$ 个 token。训练时，作者从目标模型已经生成的回答里取一个 token 当 anchor，把它后面的 $K$ 个 token 遮住，用原来的 token ID 给这 $K$ 个预测打分。一条回答可以提供许多这样的训练块。[论文 §4.2 与图 4](https://arxiv.org/html/2602.06036v2#S4.SS2)

### 2.1 训练数据流与损失函数

**准备回答和目标特征**。论文从 NVIDIA Nemotron Post-Training Dataset V2 和 CodeAlpaca 收集约 80 万条样本，用要加速的目标模型为 prompt 生成回答。记拼接后的干净序列为 $x=(p_1,\ldots,p_P,r_1,\ldots,r_R)$。回答中的 $r_i$ 提供监督标签。另将整条 $x$ 送入冻结的因果目标模型，一次前向取出各位置的多层隐藏状态，按 §1.1 的公式融合成 $C$。这些目标特征为草稿提供上下文。目标隐藏状态可以在训练步中在线计算，也可以预先离线缓存。[论文 §5](https://arxiv.org/html/2602.06036v2#S5)、[附录 A.1](https://arxiv.org/html/2602.06036v2#A1.SS1)

**从同一回答构造多个块**。每个 epoch 都重新从回答中随机抽 anchor。设 $a$ 是某个 anchor 在整条序列中的位置，$S=K+1$ 是块长。对于后续标签完整的块，草稿输入与监督按下面的位置对齐。

$$
\begin{aligned}
\text{草稿输入} &:\quad (x_a,\ \mathrm{[MASK]},\ \ldots,\ \mathrm{[MASK]}),\\
\text{监督标签} &:\quad (\text{跳过},\ x_{a+1},\ \ldots,\ x_{a+K}).
\end{aligned}
$$

图 4 中 $S=4$。以 $r_1$ 开头的块同时预测 $(r_2,r_3,r_4)$，以 $r_2$ 开头的块同时预测 $(r_3,r_4,r_5)$。同一个 $r_3$ 在第一个块里离 anchor 两步，在第二个块里只离一步。固定每条序列抽取的块数，每个 epoch 更换抽样位置，就能用相同数量的草稿位置练习不同前缀。[论文 §4.2](https://arxiv.org/html/2602.06036v2#S4.SS2)

**按 anchor 划定注意力的可见范围**。把多个草稿块串起来做一次前向和反向。对以 $x_a$ 为 anchor 的块，图 4 的每一行都有两组可见位置。

- **读目标特征时**，只开放位置 $j<a$ 的 $C_j$。因此 $r_1$ 块能读 $p_1,\ldots,p_4$，而 $r_2$ 块能多读 $r_1$。anchor 自身通过草稿块首位的 embedding 输入。即使目标模型已处理整条回答，草稿能读到的目标特征也都来自 anchor 之前。
- **读草稿块时**，开放本块全部 $S$ 个位置，屏蔽其他块。以 $r_1$ 为 anchor 的块，其第一个掩码要预测 $r_2$。尽管旁边的块把真实 $r_2$ 放在首位，这条跨块连接已被屏蔽。图 4 左侧的蓝色阶梯表示可见前缀，右侧的对角方块表示块内双向注意力。论文用 FlexAttention 执行这个稀疏掩码。[论文图 4](https://arxiv.org/html/2602.06036v2#S4.SS2)

**计算损失并更新草稿**。令 $h_{a,k}$ 是草稿在第 $k$ 个掩码处的最终隐藏向量，$k=1,\ldots,K$。复用目标模型的 LM head，按行向量记其权重为 $W_{\mathrm{LM}}\in\mathbb R^{d\times|\mathcal V|}$。经过 [[Softmax]] 得到词表分布 $q_{a,k}$，从中取出标签 $x_{a+k}$ 的概率计算 [[Cross-Entropy]]。按论文式 (4) 加权，一个完整块对损失的贡献可写成下式，其中省略了整体归一化常数。

$$
\begin{aligned}
q_{a,k} &= \operatorname{softmax}(h_{a,k}W_{\mathrm{LM}}),\\
w_k &= \exp\!\left(-\frac{k-1}{\gamma}\right),\\
\mathcal L_a &= -\sum_{k=1}^{K} w_k\log q_{a,k}(x_{a+k}).
\end{aligned}
$$

这里的监督是**硬标签**。令 $y=x_{a+k}$，即目标模型生成的回答在该位置实际记录的 token ID。它在数学上等价于 one-hot 分布 $p(v)=\mathbf 1[v=y]$，实现中可直接把整数 ID 传给交叉熵。公式里取对数的 $q_{a,k}(y)$ 是**草稿模型**给这个 token 的概率。若改用目标模型的整行词表概率 $p_{\mathrm{target}}(v)$ 作软标签，单位置损失才会变成 $-\sum_v p_{\mathrm{target}}(v)\log q_{a,k}(v)$。[论文 §5 的数据构造](https://arxiv.org/html/2602.06036v2#S5)、[NeMo 的 DFlash 训练实现](https://github.com/NVIDIA-NeMo/Automodel/blob/main/nemo_automodel/components/speculative/dflash/core.py)

第一个掩码的权重是 1，第二个是 $e^{-1/\gamma}$。这样加权是因为推理时按前缀接受候选。第一个候选一旦被拒绝，这一轮后面的预测即使猜对，也无法延长接受前缀。对各块的有效掩码位置汇总损失并反传，更新草稿网络。目标模型及共享的 embedding、LM head 保持冻结。[论文 §4.2，式 (4)](https://arxiv.org/html/2602.06036v2#S4.SS2)

附录 A.1 的配置为每条序列抽取 512 个 anchor，训练 6 个 epoch。优化器使用 AdamW，学习率为 $6\times10^{-4}$，前 4% 的训练步用于 warmup，随后按余弦调度。块长为 16、10、8 时，$\gamma$ 分别取 7、5、4。[论文附录 A.1](https://arxiv.org/html/2602.06036v2#A1.SS1)

### 2.2 张量形状

记 $B$ 为 batch 大小，$L=P+R$ 为干净序列长度，$N$ 为每条序列抽取的块数。以下按等长、标签完整的块说明，沿用 §1.2 的隐藏宽度和 head 记号。

#### 从一条干净序列得到上下文和训练块

- **目标特征**。输入 token ID 为 $[B,L]$。选取的 $m$ 个目标层各给出 $[B,L,d_t]$，沿隐藏维拼成 $[B,L,md_t]$，融合成 $C$，形状为 $[B,L,d]$。同一条干净序列的所有块共享这份上下文。
- **草稿输入和标签**。anchor 位置为 $[B,N]$。每个 anchor 后接 $K$ 个掩码，得到 $[B,N,S]$ 的草稿 ID。把块和块内位置两轴展平，再查 embedding，得到 $[B,NS,d]$。从原回答取出的监督 ID 为 $[B,N,K]$，每个掩码对应一个标签。

以图 4 的前两个块为例，每块有 4 个位置。看 token ID 时，每块是 $[B,4]$，两块首尾相接得到 $[B,8]$，此时序列轴恰好是最后一轴。若先查 embedding，每块是 $[B,4,d]$，沿序列轴拼完得到 $[B,8,d]$。增长的是**位置数**，每个位置的特征宽度仍为 $d$。

#### 多个块怎样在一轮 attention 中隔离

- **Q 与 K/V**。草稿层为 $NS$ 个草稿位置生成 Q，形状为 $[B,h_q,NS,d_h]$。K/V 同时包含 $L$ 个目标特征位置和 $NS$ 个草稿位置，各为 $[B,h_{kv},L+NS,d_h]$。
- **可见性**。对一条序列、一个 query head，逻辑打分矩阵为 $[NS,L+NS]$。图 4 的三个块各有四行，共 12 行。其中 $r_2$ 块的四行各能读 5 个目标位置和本块 4 个位置，即各有 9 个可见位置。稀疏掩码决定哪些行列对参与计算。

#### 从草稿输出得到标量损失

- **词表预测**。将草稿输出 $[B,NS,d]$ 恢复为 $[B,N,S,d]$。每块跳过首位 anchor，有效隐藏向量为 $[B,N,K,d]$，经 LM head 得到 $[B,N,K,|\mathcal V|]$ 的逻辑 logits。
- **归约**。按 $[B,N,K]$ 的标签逐位置计算交叉熵，词表轴消去，得到 $[B,N,K]$。长度为 $K$ 的位置权重沿最后一轴相乘，再对 batch、块和有效预测位置汇总成一个标量。图 4 的例子每条序列有 $3\times3=9$ 个预测位置参与损失。

## 3. 块扩散怎样加噪与去噪

这里的“加噪”发生在查 embedding **之前**。把某个位置的 token ID 换成特殊 ID $M=\mathrm{[MASK]}$，位置还在，原来是什么词的信息被遮住了。DFlash 训练时直接把 anchor 后的所有位置变成 $M$，推理时从同样的掩码块起草。要理解这个设计，可以先看普通掩码扩散怎样逐步走到“全部遮住”这个状态。[DFlash §4.1–4.2](https://arxiv.org/html/2602.06036v2#S4.SS1)

### 3.1 普通掩码扩散怎样逐步加噪

借用图 2 的四个位置做例子。固定已知的 anchor “for”，只对后面的三个位置加噪。设 $\beta_t$ 是**上一步还可见的 token 在第 $t$ 步被遮住的概率**。每个可见位置独立抽一次。已经是 $M$ 的位置继续保持 $M$，这就是“吸收态”的意思。以下取 $\beta_1=\tfrac12,\ \beta_2=\tfrac12,\ \beta_3=1$ 来演示一条可能的轨迹。[MDLM §3.2.1](https://arxiv.org/html/2406.07524v2#S3.SS2.SSS1)

1. **第 0 步**。干净块是 $(\text{for},\text{speculative},\text{decoding},\mathrm{EOS})$。
2. **第 1 步**。三个后缀位置各有 $1/2$ 的概率被遮住。假设这次只遮住了 “decoding”，得到 $(\text{for},\text{speculative},M,\mathrm{EOS})$。
3. **第 2 步**。只对仍可见的 “speculative” 和 $\mathrm{EOS}$ 再各抽一次。假设这次只遮住 $\mathrm{EOS}$，得到 $(\text{for},\text{speculative},M,M)$。
4. **第 3 步**。令 $\beta_3=1$，最后可见的 “speculative” 一定被遮住，得到 $(\text{for},M,M,M)$。

为什么连续两步各遮 $1/2$，第二步结束时单个位置被遮住的概率是 $3/4$？因为它要连续两次都保留下来，才能继续可见，概率为 $(1-\beta_1)(1-\beta_2)=1/4$。这个 $3/4$ 是**指定位置**的累计掩码概率。一条具体轨迹每步可以遮住零个、一个或多个位置。一般的 $t$ 步公式见 [[Diffusion-Language-Model#吸收态掩码的前向过程]]。

### 3.2 DFlash 训练时直接构造全掩码后缀

图 4 中，每个 epoch 从回答里随机选择 anchor。**一旦 anchor 和块长确定，哪些位置被遮住就完全确定了**。设块长 $S=K+1$，干净块为 $b=(a,y_1,\ldots,y_K)$。草稿输入 $\tilde b$ 和监督标签按位置构造。

$$
\tilde b_0=a,\qquad
\tilde b_j=M,\quad \mathrm{label}_j=y_j\quad (1\le j\le K).
$$

套回上例，训练数据直接给出输入 $(\text{for},M,M,M)$ 和三个标签 $(\text{speculative},\text{decoding},\mathrm{EOS})$。用 §3.1 的记号理解，这个输入等价于对后缀做一次 $\beta_1=1$ 的加噪。论文的训练流程直接生成这个终态，跳过部分遮住的中间块，也无需抽取扩散时间步 $t$。这样草稿每次练习的，恰好就是推理时只知道 anchor 和前缀、整个后缀都要猜的情形。[DFlash §4.2 与图 4](https://arxiv.org/html/2602.06036v2#S4.SS2)

加噪到这里已经完成。接下来才调用草稿网络，让它根据 $\tilde b$ 和 anchor 之前的目标上下文特征 $C$，在一次前向中预测各个 $y_j$。训练时按 §2.1 的加权交叉熵计算损失，其中 $j$ 表示 token 离 anchor 有多远。

### 3.3 推理时一步还原候选块

图 2 中，目标模型读过前缀 “Diffusion is good”，选出 “for” 作为 anchor。此时 $y_1,y_2,y_3$ 仍未知，直接以 $\tilde b=(\text{for},M,M,M)$ 为输入。令 $E$ 为共享的 token embedding，$f_\theta$ 为草稿 Transformer。它读取四个块内位置和各层注入的前缀 K/V，输出这些位置的最终隐藏向量。按单块、行向量记法，

$$
(h_0,h_1,h_2,h_3)=f_\theta(E(\tilde b),C),\qquad
q_j=\operatorname{softmax}(h_jW_{\mathrm{LM}}),\quad j=1,2,3.
$$

三个 $M$ 查到同一个 embedding，但处于三个不同的位置。块内双向注意力让每个位置结合自身位置信息、anchor、前缀和同块其他位置的隐藏状态。$q_1,q_2,q_3$ 在**同一次前向**中产生，计算 $q_2$ 时也无需先选出第一个候选。

每个位置从自己的 $q_j$ 取 argmax 或采样。图 2 的示意输出是 $(\text{for},\text{speculative},\text{decoding},\mathrm{EOS})$，其中 “for” 直接沿用，后面三项是草稿候选。多步去噪会对同一块反复调用草稿网络。DFlash 为缩短起草耗时，用**一次草稿前向**完成从三个掩码到三个候选的恢复。多层 Transformer 都在这一步内部依次更新隐藏状态。接下来的目标模型前向负责验证候选。若生成继续，下一轮围绕新 anchor 构造一个新的掩码块。[论文 §3.2、§4.1](https://arxiv.org/html/2602.06036v2#S4.SS1)

## 阅读答疑

### 注意力公式里的 $d_h$ 是每个 head 的维度，还是整个 hidden state 的维度？

本笔记中，$d$ 是一个 token 进入草稿层时的隐藏向量宽度，$d_h$ 是一个 head 的 query 或 key 向量宽度。从 $Q_i$ 的形状 $[B,h_q,S,d_h]$ 看，固定一条请求、一个 head 和一个位置，剩下的就是长度为 $d_h$ 的 query。它与同一 head 的一个 key 做点积时沿这 $d_h$ 个分量求和，所以注意力缩放用 $\sqrt{d_h}$。

原始 Transformer 的多头注意力也按单个 head 缩放，论文把单头 Q/K 宽度记作 $d_k$。以 base 模型为例，每个 head 将 512 维的 hidden state 投影成 64 维的 query 和 key。每个 head 独立计算 $q^\top k/\sqrt{64}$，也就是将自己的点积除以 8，再做 softmax。8 个 head 各自对 value 加权求和，之后才拼接输出。[Attention Is All You Need §3.2.1–3.2.2](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1)

[[MLA]] 的原始论文 DeepSeek-V2 在 §2.1.1 式 (1) 前明确把 $d_h$ 定义为 “the dimension per head”，式 (7) 给出了对应的缩放。Kimi K3 在 §2.1.1 的 KDA 开头也区分了这两个层次，用 $d$ 表示模型隐藏宽度，用 $d_k$ 表示单个 head 的 Q/K 宽度。它的 §2.1.2 才开始讲 Gated MLA。[DeepSeek-V2 §2.1.1](https://arxiv.org/html/2405.04434v5#S2.SS1.SSS1)、[Kimi K3 §2.1.1](https://arxiv.org/html/2607.24653v2#S2.SS1.SSS1)

### 掩码位置能按温度采样吗？采样后怎样验证？

可以。给定同一份上下文和 anchor，草稿一次前向就得到 $K$ 行词表 logits。官方实现可对每行应用温度、top-k 和 top-p，得到该位置实际用于起草的分布 $q_j$，再并行抽出 $y_j\sim q_j$。这三种参数怎样改变一行概率，见 [[Token-Sampling]]。[DFlash 推理实现](https://github.com/z-lab/dflash/blob/main/dflash/model.py)

以 §1.1 步骤③的随机采样检验为例。假设 $y_1$ 已通过，第二个位置的词表为 $(A,B,C)$，草稿分布 $q_2=(0.5,0.3,0.2)$，目标分布 $p_2=(0.2,0.5,0.3)$，草稿抽中了 $y_2=A$。它的接受率是 $0.2/0.5=0.4$。

- 若抽到 $u_2=0.3$，就接受 $A$，继续检查 $y_3$。
- 若抽到 $u_2=0.7$，就在第二个位置截断，只保留 $y_1$。差值 $p_2-q_2=(-0.3,0.2,0.1)$ 取正部并归一化后为 $(0,2/3,1/3)$，因此用 $B$ 或 $C$ 替换 $A$，作为下一轮的 anchor。[官方实现中的拒绝采样](https://github.com/z-lab/dflash/blob/main/dflash/model.py)

### 已接受的 $r$ 个候选 token，它们的主模型 K/V 是什么时候算的？

就在本轮验证的那次前向里。主模型一次读入 $[a,y_1,\ldots,y_K]$，在各层为每个输入位置计算 K/V。验证第 $j$ 个候选 $y_j$ 用的是**前一位置**的 logits，保存 $y_j$ 的 K/V 取的是 **$y_j$ 自己的输入位置**。因果注意力保证 $y_j$ 的表示只依赖当前位置及其前缀。确定前 $r$ 个候选被接受后，主模型直接保留这 $r$ 个位置已经算好的 K/V，裁掉后续候选即可。[官方推理解码循环](https://github.com/z-lab/dflash/blob/main/dflash/model.py)

### 图 4 为什么把多个训练块拼起来？横轴是什么？

拼起来后，同一条回答抽出的多个块共享一份目标上下文特征，草稿模型在一次前向中预测各块的掩码位置，再汇总各块的损失做一次反向传播。这样可以省去逐块调用草稿模型的开销。

图上的每一行是一个草稿 query 位置，每一列是一个可供读取的 key 位置。左侧的列来自目标序列，右侧的列来自各草稿块。只看右侧前两个块对应的行和列，两个长为 4 的块排成 $8\times8$ 的区域。对角线上两个 $4\times4$ 方块允许块内双向读取，另外两个 $4\times4$ 方块屏蔽跨块读取。因此两个块可以同时训练，而第一个块预测 $r_2$ 时读不到第二个块首位的 $r_2$。论文用 FlexAttention 利用这种稀疏性。[论文 §4.2 与图 4](https://arxiv.org/html/2602.06036v2#S4.SS2)
