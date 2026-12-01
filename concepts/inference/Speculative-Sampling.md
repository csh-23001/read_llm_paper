---
title: 推测采样
aliases: [推测采样, Speculative Sampling]
tags: [llm, inference, speculative-decoding]
arxiv: https://arxiv.org/abs/2211.17192
---

# 推测采样

草稿先从分布 $q$ 提出一个 token，目标模型用分布 $p$ 验证。接受和拒绝后的修正共同保证最终 token 服从 $p$。下面固定已接受的前缀，$p,q$ 都是该步实际使用的词表分布。[Leviathan 等，算法 1](https://arxiv.org/abs/2211.17192)

## 为什么拒绝后从差值分布补采样？

对 $q(v)>0$ 的候选 $v$，先抽到它、再以概率 $\min(1,p(v)/q(v))$ 接受它，两件事同时发生的概率为

$$
q(v)\min(1,p(v)/q(v))=\min(q(v),p(v)).
$$

对 $q(v)=0$ 的词，这一路贡献也为零。因此每个词还缺的概率恰为 $p(v)-\min(q(v),p(v))=[p(v)-q(v)]_+$，其中 $[x]_+=\max(x,0)$。这些缺口之和 $Z=1-\sum_v\min(q(v),p(v))$ 正好是总拒绝概率。

发生拒绝时按 $\rho(v)=[p(v)-q(v)]_+/Z$ 重新抽取，则词 $v$ 的最终概率为 $\min(q(v),p(v))+Z\rho(v)=p(v)$。若 $Z=0$，所有候选均接受。

## 使用位置

- [[DFlash - Block Diffusion for Flash Speculative Decoding]] 的随机采样路径一次提出多个候选，目标模型并行算出各行分布，验证时保留从块首开始连续通过的候选。
