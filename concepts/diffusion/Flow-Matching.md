---
title: Flow Matching
aliases:
  - FM
  - Rectified Flow
tags:
  - generative-model
  - diffusion
  - flow
---

# Flow Matching

## 一句话定义

Flow Matching (FM) 是一类**连续时间**生成模型框架：通过学习一个速度场 $v_\theta(z_t, t)$ 把噪声分布上的样本沿 ODE/SDE 流动到数据分布。可以视为把 score-based diffusion 推广到连续时间 + 任意 interpolant，并允许用 ODE 直接采样。

## 关键公式

给定数据 $x \sim p_{\text{data}}$、噪声 $\epsilon \sim p_{\text{noise}}$，定义一条插值路径（"rectified flow" 是其中最常用的线性形式）：

$$
z_t = t\, x + (1 - t)\, \epsilon,\quad t \in [0, 1]
$$

固定这一次抽到的起点 $\epsilon$ 和终点 $x$，对 $t$ 求导，得到这条直线的训练目标速度 $u$：

$$
u = \frac{d z_t}{dt} = x - \epsilon
$$

训练目标（v-prediction）：

$$
\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, x, \epsilon}\, \| v_\theta(z_t, t) - (x - \epsilon) \|^2
$$

### 为什么用干净样本也能算出速度？

$t=0$ 时在噪声 $\epsilon$，$t=1$ 时到达干净样本 $x$。沿这条直线匀速前进，在时刻 $t$ 到终点还差多少？用终点减去当前位置，代入插值式：

$$
x-z_t=x-[t x+(1-t)\epsilon]=(1-t)(x-\epsilon)=(1-t)u.
$$

所以 $t<1$ 时，$u=(x-z_t)/(1-t)$：**剩余位移除以剩余时间，就是这条直线的速度**。例如 $\epsilon=2$、$x=10$，在 $t=0.75$ 时走到 $z_t=8$。还差 $2$，还剩 $0.25$ 个时间单位，速度就是 $2/0.25=8$，与 $10-2$ 一致。

“三者”指速度、干净样本和起点噪声。给定 $z_t,t$，向前走剩下的时间可得 $x=z_t+(1-t)u$，向后退去已经走过的时间可得 $\epsilon=z_t-tu$。因此预测干净样本 $\hat x_\theta$ 时可用 $(\hat x_\theta-z_t)/(1-t)$ 换算速度（$t<1$）；预测噪声 $\hat\epsilon_\theta$ 时可用 $(z_t-\hat\epsilon_\theta)/t$ 换算速度（$t>0$）。

训练时知道抽到的两个端点，可以直接计算目标 $u$。生成时网络只看到 $z_t,t$，许多端点对都可能经过这里。平方误差下，理想的速度预测是这些轨迹在此处的条件平均 $\mathbb E[u\mid z_t,t]$。上面的换算对条件平均也成立，因为给定 $z_t,t$ 后，换算式对预测量是线性的加减和缩放。

## 采样

- **ODE**：$dz_t/dt = v_\theta(z_t, t)$，用 Euler / Heun / RK45 等数值求解；步数少且 deterministic。
- **SDE**：可派生出对应的 stochastic 形式，每步注入小噪声、回拨 $t$，在少步数下通常更稳。

## 与 score / DDPM 的关系

- [[DDPM]] 也可以在预测噪声与预测干净样本之间换算，具体系数由它的加噪公式决定。上面的 $1-t$ 来自本笔记选用的线性插值。
- FM 的好处是**插值路径自由**（不限于 VP/VE SDE 决定的曲线），且天然兼容连续时间。

## 被哪些论文使用 / 变体

- [[ELF]]（embedded language flows，x-prediction、共享权重 denoiser-decoder）
- DFM (Potaptchik 2026)、CFM (Davis 2026) —— 离散/分类版本的 flow map
- FLM / FMLM (Lee 2026) —— flow map language model
- LangFlow (Chen 2026)
- SiT (Ma 2024) —— 把 FM 用到图像扩散 Transformer
- SD3 / FLUX (Esser 2024) —— 大规模图像生成里的 rectified flow

## 主要参考

- Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023
- Liu et al., *Flow Straight and Fast: Rectified Flow*, ICLR 2023
- Albergo & Vanden-Eijnden, *Building Normalizing Flows with Stochastic Interpolants*, ICLR 2023
- Albergo, Boffi, Vanden-Eijnden, *Stochastic Interpolants: A Unifying Framework*, JMLR 2025
