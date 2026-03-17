# Longcat Flash MLA 与 DeepSeekV3 技术路线对照

## 结论先行

短结论是：**两者的 MLA 技术路线同源，但不是完全一样的实现**。

- 如果问题是“`Longcat Flash` 的 MLA 是否和 `DeepSeekV3` 属于同一类思路”，答案是 **是**。
- 如果问题是“`Longcat Flash` 的 MLA 是否等同于 `DeepSeekV3Attention` 原样照搬”，答案是 **不是**。

从本地源码看，`LongcatFlashMLA` 直接继承自 `DeepseekV3Attention`，所以底层结构明显沿用了 `DeepSeekV3` 的 MLA 框架；但 `Longcat Flash` 又对这套注意力路径做了几处明确的定制。

## 这两个实现的共同点

先看它们为什么可以被归到同一条技术路线里。

### 1. 都是低秩 `Q/KV` 路径，而不是普通 dense QKV

两者都不是传统的：

```text
hidden_states -> q_proj / k_proj / v_proj
```

而是更接近：

```text
hidden_states
  -> Q: low-rank path -> multi-head q
  -> KV: compressed path -> multi-head k + v
```

对应代码：

- [modular_longcat_flash.py](./modular_longcat_flash.py)
- [../deepseek_v3/modeling_deepseek_v3.py](../deepseek_v3/modeling_deepseek_v3.py)

### 2. 都把 `Q/K` 拆成 `RoPE` 部分和 `non-RoPE` 部分

两者的核心步骤都一致：

1. 生成 `q_states`
2. 拆成 `q_pass` 和 `q_rot`
3. 生成压缩后的 `KV`
4. 拆成 `k_pass` 和 `k_rot`
5. 对 `q_rot`、`k_rot` 应用 RoPE
6. 把 `q_pass + q_rot`、`k_pass + k_rot` 拼回完整的 `query_states` 与 `key_states`

也就是说，它们都不是“整块 head 全部统一上 RoPE”，而是显式区分了不同子空间的角色。

### 3. 都采用 `qk_head_dim` 与 `v_head_dim` 分离的设计

这点也很关键。两者都不是把 `Q/K/V` 做成完全对称的头维结构，而是：

- `qk_head_dim = qk_nope_head_dim + qk_rope_head_dim`
- `v_head_dim` 单独配置

因此在 `flash_attention_2` 下，两者都用了相同的兼容逻辑：

1. 如果 `qk_head_dim != v_head_dim`，先对 `value_states` 做 pad
2. attention 结束后再把输出 slice 回 `v_head_dim`

### 4. 都围绕 KV cache 组织增量解码

两者都在 attention 内部处理：

- `past_key_values`
- `cache_position`
- `sin/cos` 与 cache 的联动更新

这说明它们的注意力设计都不是只服务训练全量前向，而是显式考虑了生成式推理。

## 最重要的差异点

下面这些差异决定了：`Longcat Flash` 虽然继承了 `DeepSeekV3` 的 MLA 路线，但已经不是“原版 DeepSeekV3 attention”。

## 对照表

| 维度 | Longcat Flash MLA | DeepSeekV3 Attention |
| --- | --- | --- |
| 继承关系 | `LongcatFlashMLA(DeepseekV3Attention)` | 原始基类实现 |
| `Q` 路径 | 直接走 `q_a_proj -> q_a_layernorm -> q_b_proj` | 保留两条分支：`q_proj` 或 `q_a_proj -> q_b_proj` |
| Query LoRA 是否可选 | 从当前实现看，基本固定为“启用” | 可选，`q_lora_rank is None` 时退回普通 `q_proj` |
| 低秩缩放 | 额外乘 `mla_scale_q_lora`、`mla_scale_kv_lora` | 没有这一步 |
| RoPE 形式 | 直接固定调用 `apply_rotary_pos_emb_interleave` | 由 `rope_interleave` 开关决定 interleave 或普通 RoPE |
| 兼容 `flash_attention_2` | 支持，且有 pad/slice | 支持，且逻辑基本一致 |
| 服务场景 | 更偏长上下文与长序列推理 | 原始 DeepSeekV3 配置更偏标准上下文范围 |

## 差异 1：`Longcat Flash` 基本把 Query LoRA 主路径“锁死”了

`DeepSeekV3Attention` 在 `Q` 路径上保留了两种分支：

```text
if q_lora_rank is None:
    q_proj
else:
    q_a_proj -> q_a_layernorm -> q_b_proj
```

也就是说，`DeepSeekV3` 的 `Q` 低秩路径在实现上是可选的。

而 `LongcatFlashMLA` 的 `forward` 里直接写成了：

```text
q_a_proj -> q_a_layernorm -> q_b_proj
```

并且源码还写了注释：

```text
we always do a lora for queries as well
```

这意味着在当前 `Longcat Flash` 版本里，`Q` 低秩路径不是一个“可退回 dense q_proj 的可选分支”，而是主路径本身。

## 差异 2：`Longcat Flash` 多了一步显式的低秩缩放

这是两个实现最实质的差异之一。

`Longcat Flash` 在 `__init__` 里新增了：

```text
mla_scale_q_lora = (hidden_size / q_lora_rank) ** 0.5
mla_scale_kv_lora = (hidden_size / kv_lora_rank) ** 0.5
```

然后在 `forward` 中显式执行：

```text
q_pass = q_pass * mla_scale_q_lora
q_rot  = q_rot  * mla_scale_q_lora
k_pass = k_pass * mla_scale_kv_lora
```

而 `DeepSeekV3Attention` 没有这一段。

这说明 `Longcat Flash` 不是只“复用 DeepSeekV3 的 MLA 结构”，而是进一步对低秩表示的数值尺度做了调整。

从工程视角看，这通常意味着：

- 它希望低秩 `Q/KV` 路径的幅值更可控
- 它对 MLA 的数值行为做了额外校正

但仅从当前代码，不能再往外推导成训练收益或性能收益，因为本地源码没有给出相关实验信息。

## 差异 3：`Longcat Flash` 把 RoPE interleave 固定了

`DeepSeekV3Attention` 对 RoPE 有一个开关：

```text
if rope_interleave:
    apply_rotary_pos_emb_interleave(...)
else:
    apply_rotary_pos_emb(...)
```

配置侧也能看到 `DeepSeekV3Config` 里有 `rope_interleave=True` 这个字段。

而 `Longcat Flash` 这里直接调用：

```text
apply_rotary_pos_emb_interleave(...)
```

也就是说：

- `DeepSeekV3` 是“支持 interleave 版本”
- `Longcat Flash` 是“直接把 interleave 版本作为固定实现”

这属于“保留同一路线，但减少可变分支”的定制化。

## 差异 4：两者服务的上下文范围和配置目标不同

如果只看 MLA 内核本身，两者相似度很高；但如果把配置也纳入考虑，它们显然面向不同目标。

### Longcat Flash 默认配置

- `max_position_embeddings = 131072`
- `rope_theta = 10000000.0`
- `hidden_size = 6144`
- `num_attention_heads = 64`

### DeepSeekV3 默认配置

- `max_position_embeddings = 4096`
- `rope_theta = 10000.0`
- `hidden_size = 7168`
- `num_attention_heads = 128`

这不代表 MLA 算法本身变了，但说明：

- `Longcat Flash` 明显更偏向长上下文目标
- `DeepSeekV3` 当前这份本地默认配置更像原始通用配置

所以更准确的说法是：**MLA 的骨架相近，但 `Longcat Flash` 把这套路线拉向了长上下文方向。**

## 逐步流程对照

### DeepSeekV3 Attention

```text
hidden_states
  -> Q path: q_proj 或 q_a_proj -> q_a_layernorm -> q_b_proj
  -> split to q_pass / q_rot
  -> KV path: kv_a_proj_with_mqa
  -> split to k_pass / k_rot
  -> kv_a_layernorm
  -> kv_b_proj
  -> split to k_pass / value_states
  -> RoPE: interleave or normal
  -> concat query_states / key_states
  -> cache update
  -> attention backend
  -> o_proj
```

### Longcat Flash MLA

```text
hidden_states
  -> Q path: q_a_proj -> q_a_layernorm -> q_b_proj
  -> split to q_pass / q_rot
  -> KV path: kv_a_proj_with_mqa
  -> split to k_pass / k_rot
  -> kv_a_layernorm
  -> apply mla_scale_q_lora / mla_scale_kv_lora
  -> kv_b_proj
  -> split to k_pass / value_states
  -> RoPE: always interleave
  -> concat query_states / key_states
  -> cache update
  -> attention backend
  -> o_proj
```

这两个流程一对比，最清楚的差异就是：

- `Longcat Flash` 去掉了 `Q` 的 dense fallback
- `Longcat Flash` 增加了低秩缩放
- `Longcat Flash` 固定使用 interleaved RoPE

## 为什么我说“同源，但不完全一样”

因为如果只看下面这些关键骨架：

- 低秩 `Q/KV`
- `Q/K` 分拆成 `RoPE` 与非 `RoPE`
- `qk_head_dim` / `v_head_dim` 分离
- `flash_attention_2` pad/slice 兼容
- KV cache 协同

那么 `Longcat Flash` 和 `DeepSeekV3` 明显是一家人。

但如果看真正影响实现行为的细节：

- `Q` 是否允许退回普通投影
- 是否做显式 LoRA 缩放
- RoPE 是否允许非 interleave 分支
- 配置是否明显偏长上下文

那么 `Longcat Flash` 又确实做了自己的定制。

所以比较严谨的说法应该是：

> `Longcat Flash MLA` 是建立在 `DeepSeekV3` MLA 思路上的定制化变体，而不是完全独立的新路线，也不是对 `DeepSeekV3Attention` 的零修改复刻。

## 一个容易混淆的点

即使 MLA 路线接近，也**不要把整个 decoder 层当成一样**。

`Longcat Flash` 的注意力虽然继承自 `DeepSeekV3Attention`，但它的 `DecoderLayer` 结构已经改成了：

```text
2 x attention sublayers
2 x dense MLP
1 x shortcut MoE
```

而不是直接沿用 `DeepSeekV3` 的整层拼装方式。

所以更准确的层级判断是：

- **attention/MLA 路线：高度同源**
- **整层架构：已经不是同一个组织方式**

## 参考源码

- [modular_longcat_flash.py](./modular_longcat_flash.py)
- [configuration_longcat_flash.py](./configuration_longcat_flash.py)
- [../deepseek_v3/modeling_deepseek_v3.py](../deepseek_v3/modeling_deepseek_v3.py)
- [../deepseek_v3/configuration_deepseek_v3.py](../deepseek_v3/configuration_deepseek_v3.py)
