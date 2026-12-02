---
title: DDPM 的图像加噪、训练与采样
aliases: [去噪扩散概率模型, Denoising Diffusion Probabilistic Models]
arxiv: https://arxiv.org/abs/2006.11239
tags: [diffusion, image-generation]
---

# DDPM 的图像加噪、训练与采样

拿一张猫的照片，训练时我们知道原图，也知道往里面掺了多少噪声。生成时只有一张随机噪声图。连接这两个过程的是一个带时间步输入的网络：给它当前图像 $x_t$，让它估计其中的噪声，再用这个估计计算**少一层噪声的图像 $x_{t-1}$ 该从哪里采样**。下面推导 Ho 等人提出的像素空间 DDPM。[DDPM 原文，§2–3](https://arxiv.org/abs/2006.11239)

## 1. 一步加噪，怎样直接算到第 t 步？

把像素缩放到 $[-1,1]$。先看一个像素的一个颜色通道，原值记为 $x_0$。预先选定 $T$ 个噪声方差 $0<\beta_t<1$，令 $\alpha_t=1-\beta_t$。一步把旧值缩小，再加独立的标准高斯噪声 $z_t$：

$$
x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{\beta_t}\,z_t.
$$

例如 $\beta_t=0.01$ 时，新噪声的标准差是 $0.1$。把前一步代入，原信号的系数会连乘。记 $\bar\alpha_0=1$、$\bar\alpha_t=\prod_{s=1}^t\alpha_s$，则第 $t$ 步的原信号系数为 $\sqrt{\bar\alpha_t}$。给定原像素，若前一步累计噪声的方差为 $1-\bar\alpha_{t-1}$，独立性给出这一步的方差

$$
\alpha_t(1-\bar\alpha_{t-1})+\beta_t=1-\bar\alpha_t.
$$

独立高斯的线性组合仍是高斯。把所有像素、通道叠成向量，$I$ 表示对应维数的单位阵。于是可以直接抽取任意噪声水平的整张图：

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
$$

这里 $\epsilon$ 代表前 $t$ 步噪声合成并标准化后的结果。训练只需它的一次抽样。日程使 $\bar\alpha_T$ 接近零时，终点近似标准高斯，这给生成提供了容易采样的起点。

## 2. 已知原图时，怎样倒推一步？

令 $q$ 表示固定的前向过程。训练时可以借助原图计算后验 $q(x_{t-1}\mid x_t,x_0)$。对 $t\ge2$，把待求的上一张图简记为 $u$。由贝叶斯公式与前向链的马尔可夫性，

$$
q(u\mid x_t,x_0)\propto q(x_t\mid u)\,q(u\mid x_0).
$$

第一项要求 $u$ 再加一步噪声能解释眼前的 $x_t$，第二项要求 $u$ 与从原图走 $t-1$ 步的结果相容。代入上节的两种高斯，忽略与 $u$ 无关的项，有

$$
\begin{aligned}
-2\log q(u\mid x_t,x_0)
&=\frac{\|x_t-\sqrt{\alpha_t}u\|^2}{\beta_t}
+\frac{\|u-\sqrt{\bar\alpha_{t-1}}x_0\|^2}{1-\bar\alpha_{t-1}}+C\\
&= A\|u\|^2-2b^\top u+C',\\
A&=\frac{\alpha_t}{\beta_t}+\frac{1}{1-\bar\alpha_{t-1}}
=\frac{1-\bar\alpha_t}{\beta_t(1-\bar\alpha_{t-1})},\\
b&=\frac{\sqrt{\alpha_t}}{\beta_t}x_t+
\frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0 .
\end{aligned}
$$

配方得到 $A\|u-b/A\|^2+\text{常数}$。因此后验是 $\mathcal N(\tilde\mu_t,\tilde\beta_t I)$，方差为 $1/A$，均值为 $b/A$：

$$
\tilde\beta_t=\frac{\beta_t(1-\bar\alpha_{t-1})}{1-\bar\alpha_t},\qquad
\tilde\mu_t=
\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0+
\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t .
$$

## 3. 生成时看不到原图，网络学什么？

把第一节的式子解出 $x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$，代回后验均值。合并 $x_t$ 的系数后，

$$
\tilde\mu_t=\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\right).
$$

右边只剩一个生成时未知的量 $\epsilon$。DDPM 用 U-Net $\epsilon_\theta(x_t,t)$ 估计它。把估计值代入上式得到模型均值 $\mu_\theta$，再取预设方差 $\sigma_t^2 I$，就定义了反向转移 $p_\theta(x_{t-1}\mid x_t)$。时间步告诉网络当前噪声强度，卷积和跨尺度特征让它能参考周围像素判断某个亮点是图像细节还是噪声。

这个预测目标可以从似然推出来。负对数似然的变分上界在中间步 $t\ge2$ 要求模型拟合第二节的后验。两个高斯的方差固定时，KL 散度中依赖 $\theta$ 的部分只含均值差：

$$
\begin{aligned}
D_{\rm KL}(q\|p_\theta)
&=\frac{1}{2\sigma_t^2}\|\tilde\mu_t-\mu_\theta\|^2+C_t\\
&=\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}
\|\epsilon-\epsilon_\theta(x_t,t)\|^2+C_t .
\end{aligned}
$$

完整上界还有终点先验项与 $t=1$ 的图像重建项。原论文实际使用的简化目标去掉上式随时间变化的权重，在 $1$ 到 $T$ 均匀抽一个时间步，统一做噪声回归：

$$
L_{\rm simple}=\mathbb E_{x_0,t,\epsilon}
\left[\|\epsilon-\epsilon_\theta(
\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,t)\|^2\right].
$$

每次更新从训练集取图、抽 $t$ 和 $\epsilon$、合成 $x_t$，跑一次网络就有损失。相同的带噪观测可以对应多张合理原图，均方误差下理想的预测值是条件平均 $\mathbb E[\epsilon\mid x_t,t]$。

## 4. 从一张噪声图生成图像

先抽 $x_T\sim\mathcal N(0,I)$。对 $t=T,T-1,\ldots,1$，用当前图像重新预测噪声，然后更新

$$
x_{t-1}=\underbrace{\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right)}_{\text{反向一步的均值}}
+\sigma_t z,\qquad
z\sim\mathcal N(0,I)\ (t>1),\quad z=0\ (t=1).
$$

例如中间步可以取 $\sigma_t^2=\tilde\beta_t$。均值把图像移向较低噪声水平，新抽的 $z$ 表达这一步可能有多种合理结果。最后一步直接输出均值，把得到的 $x_0$ 映射回像素范围。[DDPM，算法 1、2](https://arxiv.org/pdf/2006.11239#page=4)

## 张量形状

**加噪**。一批图像 $x_0$ 的形状为 $[B,C,H,W]$，分别表示批量、通道、高、宽。每张图独立抽一个 $t$，得到 $[B]$。查表取出对应的 $\bar\alpha_t$，重塑为 $[B,1,1,1]$，让同一张图共享噪声强度。噪声 $\epsilon$ 的形状与图像相同，各元素独立抽样。广播相加后 $x_t$ 仍为 $[B,C,H,W]$。

**预测与更新**。U-Net 接收 $x_t$ 和时间步嵌入，输出每个通道、每个位置的噪声估计 $[B,C,H,W]$。训练将预测误差平方后归约成标量。采样把预测代入更新式，输出同形状的 $x_{t-1}$，供下一轮使用。

## 与语言扩散对照

- [[Masked-Diffusion]] 同样可以直接从干净样本抽到第 $t$ 步。它的 $\bar\alpha_t$ 表示一个词仍然可见的概率；图像 DDPM 中，$\sqrt{\bar\alpha_t}$ 是每个像素保留的信号系数。
- [[DFlash - Block Diffusion for Flash Speculative Decoding]] 在已知前缀条件下从掩码块预测草稿 token。它展示了离散去噪在推测解码中的用法，可以和这里从高斯噪声反复更新像素的过程对照。

## 答疑

### 为什么连续加噪 t 步，可以用一份高斯噪声直接得到第 t 步的样本？

**先展开两步，看清原图和每份噪声各自经历了什么**。固定原图 $x_0$，记 $\alpha_s=1-\beta_s$，每一步独立抽取 $z_s\sim\mathcal N(0,I)$。把第一步的 $x_1$ 代入第二步：

$$
\begin{aligned}
x_1 &= \sqrt{\alpha_1}\,x_0+\sqrt{\beta_1}\,z_1,\\
x_2 &= \sqrt{\alpha_2}\,x_1+\sqrt{\beta_2}\,z_2\\
    &= \sqrt{\alpha_2\alpha_1}\,x_0
       +\underbrace{\sqrt{\alpha_2\beta_1}\,z_1+\sqrt{\beta_2}\,z_2}_{\text{两步累积的噪声}}.
\end{aligned}
$$

原图被缩小了两次，第一步的噪声也被第二步缩小了一次。由于 $z_1,z_2$ 是独立标准高斯向量，它们的加权和仍是零均值高斯。看其中任意一个坐标，乘以系数 $c$ 会让方差乘以 $c^2$，独立噪声的方差再相加。因此两步累积的噪声方差为

$$
\alpha_2\beta_1+\beta_2
=\alpha_2(1-\alpha_1)+(1-\alpha_2)
=1-\alpha_1\alpha_2.
$$

**推广到第 $t$ 步**。原图每走一步都乘一次 $\sqrt{\alpha_s}$，最后的系数为 $\sqrt{\bar\alpha_t}$，其中 $\bar\alpha_t=\prod_{s=1}^t\alpha_s$。再看噪声，令 $V_t$ 表示累积噪声在一个坐标上的方差。起初 $V_0=0$。第 $t$ 步把旧噪声乘以 $\sqrt{\alpha_t}$，再加入方差为 $\beta_t$ 的独立新噪声，所以

$$
V_t=\alpha_t V_{t-1}+\beta_t
=\alpha_t V_{t-1}+1-\alpha_t.
$$

移项得 $1-V_t=\alpha_t(1-V_{t-1})$。从 $1-V_0=1$ 开始连乘，得到 $1-V_t=\bar\alpha_t$，即 $V_t=1-\bar\alpha_t$。

**把逐步加噪的等式直接改写成目标形式**。第 $s$ 步加入 $\sqrt{\beta_s}\,z_s$，从第 $s+1$ 步到第 $t$ 步，它和图像一起被逐步缩小。把每一份噪声都写出来，递推式就展开为

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+
\underbrace{\sum_{s=1}^t
\sqrt{\beta_s}\left(\prod_{j=s+1}^t\sqrt{\alpha_j}\right)z_s}_{\displaystyle n_t}.
$$

这里 $n_t$ 是这次加噪实际累积的噪声。最后一项 $s=t$ 的乘积为空，取值为 $1$，所以这一项恰好是刚加入的 $\sqrt{\beta_t}\,z_t$。

现在只改写 $n_t$。上面已推出 $n_t\sim\mathcal N(0,(1-\bar\alpha_t)I)$。对于 $t\ge 1$，把它除以标准差，**定义** $\epsilon=n_t/\sqrt{1-\bar\alpha_t}$，于是 $\epsilon\sim\mathcal N(0,I)$。把刚除掉的系数乘回来，就有 $n_t=\sqrt{1-\bar\alpha_t}\,\epsilon$。将这个等式原样代回 $x_t=\sqrt{\bar\alpha_t}\,x_0+n_t$，得到

$$
\boxed{x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon},
\qquad \epsilon\sim\mathcal N(0,I).
$$

训练时给定 $x_0$ 和抽中的时间步 $t$，直接新抽一份 $\epsilon$，得到的 $x_t$ 与逐步加噪到该时刻具有相同的条件分布 $q(x_t\mid x_0)$。
