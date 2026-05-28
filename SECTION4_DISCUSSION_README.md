# Section 4 Discussion README

本文件用于辅助撰写论文第 4 章结果与讨论部分，基于当前已经完成并确认的实验结果，重点覆盖以下三个小节：

- `4.1 Zero-shot cross-unit generalization`
- `4.2 Few-shot adaptation to a new unit`
- `4.3 Contribution of knowledge enhancement`

当前建议将第 4 章的核心主线收束为：

1. `KELM-CE` 的优势并不主要体现在容易样本或同分布场景，而是体现在更困难的跨机组迁移场景。
2. `KELM-CE` 在极少量目标标签下仍能保持稳定适配能力，体现出较强的 low-resource transfer value。
3. 这种优势并非仅来自 LLM backbone，而与知识增强本身有关，而且知识增强在 harder transfer settings 中更有价值。

其中：

- `KELM-CE` 对应完整知识增强版本，即此前的 `P2`
- `KELM-CE without KE` 对应 `NoPrompt` 版本，即完全不输入文本提示，仅保留数值重编程 token

---

## 4.1 Zero-shot cross-unit generalization

### 本节要回答的问题

- 在完全不使用目标机组标签的情况下，模型能否泛化到未见机组？
- 随着目标机组与训练机组的分布差异增大，模型性能如何变化？
- `KELM-CE` 的优势是普遍存在，还是主要体现在更困难的 holdout 上？

### 当前结果支持的主要现象

基于四台煤机组 `BW41/BW42/BW43/BW44` 的 `LOUO` 结果，可以得到以下现象：

1. 在较容易的 holdout 上，不同模型之间差距较小。
   - 在 `BW41` 和 `BW42` 上，`LightGBM`、`Transformer` 和 `KELM-CE` 都取得了较高的 `R²`，误差差异有限。
   - 这说明这些目标机组与源机组之间的分布偏移相对较弱，zero-shot transfer 难度有限。

2. 随着 holdout 难度提升，模型间差异明显扩大。
   - 在 `BW43` 上，`KELM-CE` 已经明显优于 `LightGBM` 和 `Transformer`。
   - 在 `BW44` 上，这种差异被进一步放大。

3. `BW44` 是当前 benchmark 中最关键的 OOD 目标机组。
   - `LightGBM` 在 `BW44` 上出现严重退化，`Test MAE = 78.60`，`Test R² = 0.3110`。
   - `Transformer` 相比 `LightGBM` 更稳，但仍明显退化，`Test MAE = 58.29`，`Test R² = 0.6433`。
   - `KELM-CE` 在 `BW44` 上保持了较低误差和较高拟合度，`Test MAE = 14.71`，`Test R² = 0.9751`。

4. `Transformer` 的表现整体介于 `LightGBM` 与 `KELM-CE` 之间。
   - 这说明普通深度时序建模比树模型更能承受跨机组偏移。
   - 但仅靠数值序列建模仍不足以达到 `KELM-CE` 的 transfer robustness。

### 建议写进正文的核心结论

- `KELM-CE` 的优势并不主要体现在容易或近似同分布的 holdout 上，而是体现在 harder target units 上。
- 与树模型相比，`KELM-CE` 在强 cross-unit distribution shift 下表现出更好的鲁棒性。
- 与普通 `Transformer` 相比，知识增强后的 LLM 重编程进一步提升了未见机组上的泛化能力。

### 可直接参考的英文表达

> The zero-shot LOUO results show that the advantage of KELM-CE becomes increasingly evident as the target-unit shift grows.

> On the easier holdouts, all models remain competitive; however, the gap widens substantially on the most challenging unit, BW44.

> LightGBM suffers from severe degradation under strong unit shift, while the proposed KELM-CE framework remains highly stable.

> Transformer improves over the tree-based baseline but still falls noticeably behind KELM-CE on the most difficult target unit.

### 写作提醒

本节不要写成：

- `KELM-CE` 在所有 holdout 上都大幅领先
- 所有 baseline 都在 zero-shot 下明显失效

更准确的表述应当是：

- easy holdouts 上差距有限
- harder holdouts 上差距被拉开
- `BW44` 是最能体现方法差异的关键 OOD case

---

## 4.2 Few-shot adaptation to a new unit

### 本节要回答的问题

- 当目标机组只提供极少量标注时，模型能否快速适配？
- `KELM-CE` 是否比 `LightGBM` 和 `Transformer` 更有 label efficiency？
- few-shot 比例从 `1%` 提升到 `5%`、`10%` 时，性能变化是否稳定？

### 当前结果支持的主要现象

基于 `BW44` 的 few-shot 结果，可以得到以下结论：

1. `KELM-CE` 在 `1%/5%/10%` 三种 few-shot 比例下都显著优于 `LightGBM` 和 `Transformer`。
   - 这说明其在低资源新机组适配场景中具有明显优势。

2. `LightGBM` 和 `Transformer` 随着 few-shot 比例提升都有改善，但改善后仍明显落后于 `KELM-CE`。
   - `LightGBM` 的测试 MAE 从 `57.1009` 下降到 `31.1796` 再到 `28.2087`。
   - `Transformer` 的测试 MAE 从 `51.6314` 下降到 `44.4001` 再到 `32.3630`。

3. `KELM-CE` 在 `1%` 时已经达到很强表现。
   - `1%` 时，`KELM-CE` 的 `Test MAE = 14.1141`，`Test R² = 0.9758`。
   - 这显著优于 `LightGBM` 和 `Transformer`，说明其在极低标注比例下就能形成较强适配能力。

4. `KELM-CE` 的 few-shot 曲线不是严格单调的。
   - `1%`、`5%`、`10%` 下的测试 MAE 分别约为 `14.11`、`14.83`、`14.77`。
   - 这说明当前结果更支持“高 label efficiency”，而不支持“随着 target labels 增加持续单调提升”。

### 建议写进正文的核心结论

- `KELM-CE` 在极低标注比例下已经能够实现高质量的新机组适配。
- 相比 `LightGBM` 和 `Transformer`，`KELM-CE` 体现出更强的 low-resource adaptation capability。
- 当前 few-shot 结果支持“高 label efficiency”，而不是“样本越多越好”的单调提升结论。

### 可直接参考的英文表达

> Under all three few-shot ratios, KELM-CE substantially outperforms both the tree-based and Transformer-based baselines.

> The strongest practical implication is that KELM-CE already achieves high adaptation quality with only 1% labeled target-unit data.

> This result suggests strong label efficiency in low-resource unit adaptation.

> However, the few-shot performance of KELM-CE is not strictly monotonic with increasing target-label ratio, indicating that the current adaptation mechanism may still be sensitive to sampling variation or source-target interaction.

### 写作提醒

本节不要写成：

- `KELM-CE` 的 few-shot 性能随标签比例增加而持续提升
- `KELM-CE` 已经完全解决了新机组适配问题

更准确的表述应当是：

- `KELM-CE` 在很少标签下已经很强
- 其 low-resource value 已经成立
- 但当前 few-shot adaptation 机制仍有进一步优化空间

---

## 4.3 Contribution of knowledge enhancement

### 本节要回答的问题

- 知识增强本身是否真的带来了跨机组迁移性能提升？
- 这种提升是普遍存在，还是主要在更困难目标机组上更明显？
- 4.3 的知识增强分析能否与 4.1 的 zero-shot 结果以及 4.2 的 few-shot 结果形成一致主线？

### 当前最推荐的主比较对象

对于当前论文初稿，最干净、最有说服力的消融对比是：

- `KELM-CE without KE`
- `KELM-CE`

原因如下：

1. `KELM-CE without KE` 是真正的 prompt-free reprogramming baseline。
   - 它完全不输入文本提示，仅保留数值重编程 token。
   - 因此更适合作为“无知识增强”的基线。

2. `KELM-CE` 是完整知识增强版本。
   - 包含动态运行语义和机组级元信息。

3. 相比旧的 `P0/P1/P2` 组合，这组对比更纯净。
   - 旧 `P0` 仍然带有统计型文本提示，不适合再作为最核心的“without KE”基线。

### 当前结果支持的主要现象

基于 `KELM-CE without KE` 与 `KELM-CE` 在四个煤机 holdout 上的 zero-shot 结果，可以得到以下结论：

1. `KELM-CE` 在四个 holdout 上全部优于 `KELM-CE without KE`。
   - `BW41`: `MAE 2.3297 -> 2.24`
   - `BW42`: `MAE 4.2190 -> 4.11`
   - `BW43`: `MAE 7.7552 -> 6.81`
   - `BW44`: `MAE 15.4334 -> 14.71`

2. 知识增强的收益不是均匀的。
   - 在 `BW41` 和 `BW42` 上提升较小。
   - 在 `BW43` 和 `BW44` 上提升更明显。

3. 这说明知识增强更适合帮助 harder transfer cases。
   - 当目标机组与训练机组相对接近时，数值重编程本身已经较强，知识增强的额外收益有限。
   - 当目标机组分布偏移更强时，知识增强提供的条件信息开始更明显地发挥作用。

### 与 4.1 的连贯性

这一节与 `4.1 Zero-shot cross-unit generalization` 的结论是连贯的：

- `4.1` 已经表明，`KELM-CE` 的优势主要体现在 harder holdouts，尤其是 `BW43` 和 `BW44`。
- `4.3` 进一步说明，这种优势并不只是来自 backbone，而与 knowledge enhancement 本身有关。
- 换言之，`KELM-CE` 在困难跨机组迁移中的优势，至少部分来源于显式知识注入，而不是仅仅因为使用了 LLM reprogramming。

因此，`4.3` 可以自然支撑 `4.1` 中的关键论点：

- `KELM-CE` 的价值不是在所有目标机组上等比例放大性能差距。
- 它的价值主要体现在 harder cross-unit transfer settings 中。

### 与 4.2 的连贯性

这一节也与 `4.2 Few-shot adaptation to a new unit` 保持一致：

- `4.2` 表明 `KELM-CE` 在 `BW44` 的 `1%/5%/10%` few-shot 设置下都显著优于 `LightGBM` 和 `Transformer`。
- `4.3` 则进一步说明，这种 low-resource adaptation 优势不是凭空出现的，而是建立在知识增强已经能改善 zero-shot transfer 的基础之上。
- 因此，few-shot 阶段的优势可以理解为：知识增强先提高了跨机组迁移的先验质量，随后在极少量目标标签介入时继续保持适配优势。

也就是说，三节之间可以形成清晰的逻辑闭环：

1. `4.1` 证明 `KELM-CE` 在 zero-shot harder holdout 上更稳。
2. `4.2` 证明这种优势在 low-resource adaptation 下仍然成立。
3. `4.3` 说明这种优势与 knowledge enhancement 本身有关。

### 建议写进正文的核心结论

- Compared with the prompt-free reprogramming baseline, KELM-CE consistently improves zero-shot transfer performance on all four coal-unit holdouts.
- The contribution of knowledge enhancement is not uniform across target units; it becomes more evident as transfer difficulty increases.
- This pattern is consistent with both the zero-shot and few-shot findings, indicating that knowledge enhancement is most valuable under harder transfer conditions rather than easy in-distribution-like cases.

### 可直接参考的英文表达

> Compared with the prompt-free reprogramming baseline, KELM-CE consistently improves zero-shot transfer performance on all four coal-unit holdouts.

> The gain is relatively small on easier targets such as BW41 and BW42, but becomes more evident on the more difficult targets BW43 and BW44.

> This indicates that knowledge enhancement is not equally important in all transfer cases; rather, its value increases with transfer difficulty.

> This observation is also consistent with the few-shot results on BW44, where KELM-CE shows a substantial advantage under extremely limited target-unit supervision.

### 写作提醒

当前结果支持以下表述：

- knowledge enhancement 确实带来了性能改善
- 这种改善在 harder holdout 上更明显
- 这与 zero-shot 和 few-shot 的整体主线是一致的

但当前结果不适合写成：

- knowledge enhancement always yields large gains regardless of target difficulty
- the proposed knowledge is uniformly dominant in every transfer setting

更稳妥的表述应强调：

- 增益存在，但具有条件性
- harder target units 更能体现知识增强的价值

---

## 第 4 章的总体衔接建议

建议将第 4 章整体写成如下逻辑：

1. `4.1` 先证明：
   - `KELM-CE` 在 zero-shot harder holdout 上显著优于 `LightGBM` 和 `Transformer`

2. `4.2` 再证明：
   - 在极少量目标标签可用时，`KELM-CE` 仍显著优于 baseline，体现出较强的 label efficiency

3. `4.3` 最后解释：
   - 这种优势与 knowledge enhancement 本身有关
   - 而且知识增强在 harder transfer settings 中更重要

因此，第 4 章的主线可以概括为：

- `KELM-CE` 的价值不在于在所有场景下都全面拉开差距，而在于在困难跨机组迁移和低资源适配场景下提供更稳健的预测能力。
- 知识增强不是在所有目标机组上等比例发挥作用，而是随着 transfer difficulty 提升而更具价值。
