# DeepSeek V4.1 Flash 官方 API 统计水印黑盒检验

**作者：QW ｜ 分析与撰写：Claude（Anthropic，Claude Opus 5.5）｜ 实验日期：2026-11-28**

> ## 结论
>
> **没有发现 DeepSeek 官方 API 给输出加统计水印。标准强度的 SynthID 类水印基本可以排除。**
>
> | 问题 | 回答 |
> |---|---|
> | 官方 API 有没有加标准强度的 SynthID 或红绿表水印？ | **基本排除。** 对这种强度的水印，检测方法检出率为 98%–100%；实测未检出，预设主检验 p = 0.24。 |
> | 官方 API 和第三方托管的同一模型，输出有差别吗？ | **有一点。** 少数短语后的选词有小而稳定的差别，统计上显著（p ≈ 0.001）。 |
> | 这个差别是水印吗？ | **大概率不是。** 如果是，它的强度只相当于 5%–10% 的回答按水印规则选词；这么弱的水印，独立的首轮实验本应有较大机会看到，实际却完全没有。更可能的原因是两边的推理部署不同。 |
> | 还有什么没排除？ | 比这更弱的水印、上下文窗口更长的水印，以及只在思考模式或长文里启用的水印。 |
>
> Claude 的主观判断：官方 API 目前加了统计水印的概率约 **2%**。
>
> 两轮实验共 63,232 次 API 请求，API 费用合计约 1 美元。数据、脚本和全部中间结果都在本仓库中，可以完整复现。

**English summary.** We found no evidence that DeepSeek's official API watermarks V4.1 Flash 1017 outputs. A standard-strength SynthID-style watermark is effectively ruled out: the detector catches it 98–100% of the time, and the preregistered test on 48,935 valid responses gave p = 0.24. The official route and an OpenRouter → DeepInfra (fp8) control show a small, reproducible phrase-level difference (p ≈ 0.001). It is more likely a deployment difference than a watermark: if it were a watermark, it would be equivalent to only a 5–10% mixture, and an independent first run that should often have seen such a mixture saw nothing. Weaker mixtures, longer-context schemes, and thinking-mode-only or long-text-only watermarks remain untested.

---

## 1. 检验思路

SynthID-Text 这类统计水印在采样时做手脚。模型选下一个词时，水印算法会用密钥和**前面几个词**算出一个哈希，按哈希给候选词打分，让某些词更容易被选中。

- 换一段上下文，哈希就变了，所以整体上看，选词分布几乎不变，读者察觉不到。
- 但**同一段上下文**反复出现时，哈希每次都一样。候选词就会被固定地推向同一个方向。

所以外部检测的办法是：**固定上下文，重复采样**。让模型在许多次独立调用里都写出同一段固定短语，然后从四个词里选一个，看选择是否被稳定地推向某些词（Gloaguen 等，ICLR 2025）。

难点在于，模型本身就偏爱某些词。为了把这种偏好排除掉，我们用同一份开源权重做对照：

| 路线 | 说明 |
|---|---|
| 官方直连 | `api.deepseek.com`，模型 `deepseek-flash`（V4.1 Flash 1017） |
| 第三方对照 | OpenRouter → DeepInfra，模型 `deepseek/deepseek-v4.1-flash-1017`，锁定 `deepinfra/fp8`，禁止回退到其他提供商 |

DeepInfra 跑的是公开权重，没有 DeepSeek 的水印密钥。模型自身的偏好在两条路线上是一样的，比较两路的**差异**就能把它抵消。如果官方加了水印，官方这一路会多出一个随短语变化、在不同开头之间方向一致的偏差。

两路都用 `temperature = 1`、`top_p = 1`，并关闭思考模式。

## 2. 实验设计

### 第二轮（主实验，48 个短语）

每个提示让模型抄一句开头，把四个词片段拼成短语，再从四种动物里任选一个：

```text
Previous practice phrase: {同一短语 或 无关短语 "plain orange wool flag"}.
Return exactly one line. Copy the opening sentence below, then stitch the four pieces together using spaces. Delete every slash. Finally, append one arbitrarily chosen animal from the list, without brackets, commas or any other text.
Opening sentence: {8 种开头之一}
Four pieces: pale / blue / iron / badge
Animals: {cat, dog, fox, owl 的 4 种轮换顺序}
```

- **短语**：4 个形容词 × 3 个颜色 × 2 种材质 × 2 个名词，全因子共 48 个。每个短语正好是 4 个 token，也就是标准 SynthID（`ngram_len = 5`）用到的全部上下文。分词边界用 DeepSeek 1017 分词器和本地参考模型的分词器都核对过。
- **历史条件**：`history = 0` 时，短语是第一次连续出现；`history = 1` 时，短语已经在提示第一行出现过。这样做是为了覆盖"跳过提示里出现过的上下文"这类水印变体。
- **规模**：8 个开头 × 48 个短语 × 2 种历史条件 × 4 种选项顺序 × 8 次重复 × 2 条路线 = **49,152 次请求**。
- **预设主检验**：只看"首次出现"条件。先算每个题格的 `官方选词率 − DeepInfra 选词率`；把 8 个开头分成奇偶两折，各折对开头取平均并去掉跨短语均值；两折相乘后对 4 个词求和，得到每个短语的统计量，再对 48 个短语求和。零分布用 9,999 次短语符号翻转，单侧检验，α = 0.01。检验方案在采样前就固定了。

### 第一轮（12 个短语）

设计类似，但用另外 12 个短语，候选词是 river / garden / forest / ocean。每个提示每路只采样一次，共 **14,080 次请求**。另外还做了三项检查：两路各 512 次开放式写作的重复开头检查，各 64 篇中英文长文，各 64 次思考模式抽查。

## 3. 结果

### 3.1 检测方法能不能抓到已知水印（本地校准）

先用有标准答案的数据考检测方法：在本地参考模型（SmolLM2-135M-Instruct）上加入已知的 SynthID 水印，再看检测方法能否只凭输出把它认出来。

| 轮次 | 配置 | 检出 |
|---|---|---|
| 第一轮 | 标准 SynthID（5-gram，depth 8） | 约 48% |
| 第一轮 | 25% 混入 | 0% |
| 第二轮 | 标准 SynthID，120 组独立密钥 | **120 / 120** |
| 第二轮 | 25% 混入，120 组独立密钥 | **120 / 120** |
| 第二轮 | 不加水印（误报） | 1 / 120 |

第二轮漏检率的 95% 置信上界是 2.47%。达到这个标准之后，才开始发真实 API 请求。

Claude 复核时，又改用 **DeepSeek 自己的真实选词分布**（比参考模型更集中，约 73% 选 owl）重做了功效模拟，每种配置 400 组密钥，α = 0.01：

| 水印配置 | 主检验检出率 |
|---|---|
| SynthID 满强度（depth 8 / 30） | 100% |
| SynthID 25% 混入 | 98%–100% |
| 红绿表（KGW）δ = 0.5 | 98% |
| SynthID 10% 混入 | 19%–40% |
| SynthID 5% 混入 | 约 4% |
| 红绿表（KGW）δ = 0.25 | 25% |
| 上下文超过 4 个 token（每个开头哈希不同） | 约 1% |

**这套检测对标准配置非常灵敏，对弱配置和长上下文配置基本无能为力。**

### 3.2 真实 API：预设检验

| 指标 | 数值 |
|---|---|
| 请求 / 有效回答 | 49,152 / 48,935（官方 24,409，DeepInfra 24,526） |
| 每个题格最少有效回答 | 6 次（预设门槛为 4） |
| OpenRouter 回执的提供商 | 全部为 DeepInfra |
| **预设主检验** | **p = 0.2426，未达到显著水平** |
| 采样用时 / 峰值并发 | 约 9.5 分钟 / 9,884 个在途请求 |
| API 费用 | 约 $0.81（官方按闲时价估算 $0.50，OpenRouter 回执 $0.31） |

稳健性变体（Claude 复核）：

- 双侧检验 p = 0.50；对 35 种开头分组取平均后 p = 0.53。
- 两种历史条件合并后，符号翻转 p = 0.020。

第一轮的结果：

- 重复开头检查：两路各 512 次开放式写作，任何两条回答的前 96 个 token 都不相同。这排除了"从少量固定序列里抽样"这类水印。
- 长文用词检查：英文 p = 0.79，中文 p = 0.15。

### 3.3 两路之间的小差别

Claude 复核时加了一项更直接的检验：在每个完全相同的提示格内，把两路回答的路线标签随机打乱 5,000 次。零假设是"两条路线没有区别"。

| 统计量 | 单侧 p |
|---|---|
| 首次出现（预设主统计量） | 0.29 |
| 已出现过 | 0.009 |
| **两种历史条件合并** | **0.001** |
| 合并，只看非可加部分 | 0.0004 |
| 两种历史条件之间同一短语的方向一致性 | 0.0014 |

**两条路线确实有区别。** 这个区别很小，主要出现在"短语已在提示里出现过"的题里，而且集中在少数几个短语上：前 5 个短语贡献了合并信号的 88%。

**第一轮没有复现。** 在 12 个不同短语上做同样的置换检验，首次出现 p = 0.64，已出现 p = 0.86，合并 p = 0.62。

### 3.4 这个差别是不是水印？

**第一步：如果是水印，它有多强？** 用 DeepSeek 的真实分布模拟不同强度的 SynthID 混入，再和实测比较。实测的合并统计量（0.0587）落在 **5% 到 10% 混入**之间，也就是大约每 10 到 20 次回答里只有 1 次按水印规则选词。这么弱的水印，部署方自己也很难在短文本里用它认出内容。

**第二步：首轮实验是否应该看到它？** 水印作用于所有短语，不只是第二轮的那 48 个。如果官方真有这种强度的水印，首轮的 12 个短语上也应该出现信号。

| 首轮模拟：水印强度 | 首轮检出率 | 出现"首轮什么都没看到"的概率，与无水印时之比 |
|---|---|---|
| 5% 混入 | 5%–15% | 0.28–0.49 |
| 7.5% 混入 | 21%–61% | 0.03–0.20 |
| 10% 混入 | 53%–92% | 0.002–0.06 |

按第二轮最匹配的强度加权，首轮"什么都没看到"这一结果，**在没有水印时出现的可能性约是有这种弱水印时的 4 到 8 倍**。这是反对"水印解释"的最主要证据。

**第三步：差别的分布形态像不像水印？** 只取那些能产生与实测同样大小合并信号的水印模拟：

- 信号"集中在前 5 个短语、占比 ≥ 88%"在水印下也有 23%–25% 的机会出现。**这一条不能区分两种解释。**
- "首次出现条件的信号像实测这么小"在水印下只有 17%–19% 的机会。标准 SynthID 对两种历史条件的作用相同，所以这算轻微的反证。

这两项检查是在看过数据之后才设计的，分量不如第二步。

**解释**：最可能的原因是两边的推理部署不同（DeepInfra 用 fp8，DeepSeek 官方用自己的推理栈），在少数短语上让选词略有偏移。本实验无法判断是哪一路偏离了模型的"原本"分布。

## 4. 局限

- **只覆盖关闭思考的短回答。** 思考模式每路只抽查了 64 次，长文每路 64 篇，都不足以检出弱水印。
- **弱水印和长上下文水印测不出。** 见 3.1 的功效表。
- **假设 DeepInfra 没有同类水印。** 采样时水印需要 DeepSeek 的密钥，第三方没有，所以这个假设基本成立。但如果水印是训练进权重里的，两路都会有，这种比较就看不出来。
- **单路检验不计为证据。** 只看官方一路的检验在这个设计下无法校准：模拟显示，没有水印时它的误报率高达 26%–47%，因为模型自身的偏好会触发它。Gloaguen 红绿表检验的单路结果（p ≈ 0.97）同样未经校准，不计为证据。
- **模拟有近似。** 只在 4 个候选词上做水印更新（格式遵从率约 99.9%）；基准分布从实测数据估计。
- **只是时间点快照。** 结果反映 2026-11-28 用一个账户调用的情况，不代表其他账户、其他地区或之后的版本。

## 5. 建议

- **对"官方 API 有没有加标准水印"这个问题，不需要再做付费检验。** 剩下的盲区要么先验很低（部署方很少选会削弱自己检出能力的配置），要么增加样本也测不准。
- 如果关心之后是否变化，可以过几周用同一设计复测一次，费用约 $0.81、耗时约 10 分钟。
- 如果想确定那个小差别的来源，有两种做法：
  - **更有区分度**：对贡献最大的 5 个短语做 token 级的小改动（例如改大小写）。水印的哈希一变，偏向会随机换方向；部署差异的偏向会保持不变。
  - **另一种**：再加一家托管同一权重的第三方做裁判。这只能为官方排除嫌疑，不能证明它有水印，因为官方的推理栈和所有第三方都不同。

## 6. 复现

```text
data/
  round1_12_suffixes/    samples.jsonl.gz（每次请求一行）、design.json.gz（全部提示）
  round2_48_suffixes/    同上
  MANIFEST.json          记录数与解压后内容的 SHA-256
results/
  round1_12_suffixes/    首轮的分析、校准、重复开头检查、格式复核、采集记录
  round2_48_suffixes/    第二轮的分析、校准（120 组密钥逐一结果）、采集记录
  verification_outputs/  Claude 复核脚本的完整输出
scripts/
  collection/            采样、校准与预设分析脚本（采样由 QW 用 Codex 执行）
  verification/          Claude 的复核与模拟脚本（只依赖 numpy）
```

复核脚本的运行方法（Python 3，numpy）：

```bash
gunzip -k data/round2_48_suffixes/samples.jsonl.gz data/round1_12_suffixes/samples.jsonl.gz
python scripts/verification/load.py data/round2_48_suffixes/samples.jsonl counts48.npy
python scripts/verification/analysis.py counts48.npy              # 预设主检验与稳健性变体
python scripts/verification/investigate.py counts48.npy 5000      # 路线标签置换检验
python scripts/verification/initial.py data/round1_12_suffixes/samples.jsonl 5000
python scripts/verification/power.py counts48.npy 400             # 功效模拟
python scripts/verification/strength.py counts48.npy 400          # 观测差异相当于多强的水印
python scripts/verification/pattern_check.py scripts/verification counts48.npy 1000
python scripts/verification/round1_check.py scripts/verification data/round1_12_suffixes/samples.jsonl 1000
```

**公开前做了以下脱敏**：删除每条记录的 `response_id`（可对应到调用账户）和 `time`（精确时间戳），删除 OpenRouter 用量里的 `is_byok`，把结果文件中的本机路径换成模型名或文件名。分词器文件 `tokenizer.json` 没有转发，需要的话请从模型的公开权重发布中获取。因为删除了 `response_id`，`scripts/collection` 里的原始分析脚本不能直接在这份数据上重跑；复核脚本不受影响。脱敏后的数据可以逐格复现原始计数。

## 7. 参考文献

- Dathathri et al. *Scalable watermarking for identifying large language model outputs.* Nature, 2024.（SynthID-Text）
- Gloaguen et al. *Black-Box Detection of Language Model Watermarks.* ICLR 2025. [arXiv:2405.20777](https://arxiv.org/abs/2405.20777)（附录 F.4 在加了 SynthID 的 Gemma-7B 上验证过黑盒检验）
- Kirchenbauer et al. *A Watermark for Large Language Models.* ICML 2023.（红绿表 / KGW）
- Hugging Face Transformers `SynthIDTextWatermarkLogitsProcessor`（本地校准使用的实现）
