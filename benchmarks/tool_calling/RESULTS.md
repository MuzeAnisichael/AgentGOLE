# 工具调用基准结果

- 运行日期：2026-12-05 00:05 中国标准时间
- 说明：220 个用例和前三个模型的 R9 观察都是 2026-12-05 那次运行的实测结果。那次运行在写出本文件之前因电脑睡眠而中断，本文件由保存下来的轨迹和运行日志还原，没有重新调用模型；只有 ollama/deepseek-r1:8b 的 R9 观察是 2026-12-15 补跑的。「平均耗时」取自轨迹里 run_end 的 duration。
- 重新判定（2026-12-15）：`recover-date` 原来要求先有一次失败的调用。6 次运行里模型自己把日期改成了 `2025-03-05`，第一次调用就成功并答对，被记成了失败。判定已放宽为这种情况也算通过（`cases.py` 的 `recovered(..., direct=True)`），下面的表按保存的轨迹重新判定，没有重新调用模型。受影响的 6 格是 qwen3:8b 三种模式、qwen3:4b 的 native 和 prompt、deepseek-r1:8b 的 prompt，各多通过 1 个；原判定下的成功数依次是 17、16、16、17、13、18。其余格子用原判定复核过，与运行时一致。
- GoleKit 版本：0.3.0.dev0
- 硬件：Windows-11-10.0.26200-SP0 · AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD · NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB
- 用例：20 个，每个跑一次，temperature=0

## 汇总

| 模型 | 摘要 | 上下文 | 模式 | 成功率 | 平均模型调用次数 | 格式重试总数 | 平均耗时（秒） | 超限用例 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ollama/qwen3:8b | 500a1f067a9f | 未检查上下文 | native | 18/20（90%） | 2.0 | 0 | 27.3 | 无 |
| ollama/qwen3:8b | 500a1f067a9f | 未检查上下文 | prompt | 17/20（85%） | 2.0 | 0 | 31.7 | 无 |
| ollama/qwen3:8b | 500a1f067a9f | 未检查上下文 | constrained | 17/20（85%） | 3.0 | 0 | 30.4 | 无 |
| ollama/qwen3:4b | 359d7dd4bcda | 未检查上下文 | native | 18/20（90%） | 2.0 | 0 | 13.8 | 无 |
| ollama/qwen3:4b | 359d7dd4bcda | 未检查上下文 | prompt | 14/20（70%） | 1.9 | 0 | 14.1 | 无 |
| ollama/qwen3:4b | 359d7dd4bcda | 未检查上下文 | constrained | 15/20（75%） | 3.0 | 0 | 31.1 | 无 |
| ollama/gemma3:4b | a2af6cc3eb7f | 未检查上下文 | native | 不支持 | — | — | — | — |
| ollama/gemma3:4b | a2af6cc3eb7f | 未检查上下文 | prompt | 13/20（65%） | 3.0 | 4 | 10.1 | 无 |
| ollama/gemma3:4b | a2af6cc3eb7f | 未检查上下文 | constrained | 12/20（60%） | 3.0 | 0 | 6.9 | 无 |
| ollama/deepseek-r1:8b | 6995872bfe4c | 未检查上下文 | native | 4/20（20%） | 1.0 | 0 | 28.6 | 无 |
| ollama/deepseek-r1:8b | 6995872bfe4c | 未检查上下文 | prompt | 19/20（95%） | 2.1 | 0 | 35.4 | 无 |
| ollama/deepseek-r1:8b | 6995872bfe4c | 未检查上下文 | constrained | 4/20（20%） | 2.0 | 0 | 60.1 | 无 |

上下文用量达到 90% 的用例列在「超限用例」里，不计入成功率。

## 逐用例结果

| 用例 | 类别 | ollama/qwen3:8b native | ollama/qwen3:8b prompt | ollama/qwen3:8b constrained | ollama/qwen3:4b native | ollama/qwen3:4b prompt | ollama/qwen3:4b constrained | ollama/gemma3:4b prompt | ollama/gemma3:4b constrained | ollama/deepseek-r1:8b native | ollama/deepseek-r1:8b prompt | ollama/deepseek-r1:8b constrained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single-weather | 单工具单参数 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 失败 |
| single-stock | 单工具单参数 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 失败 |
| single-order | 单工具单参数 | 通过 | 通过 | 失败 | 通过 | 通过 | 通过 | 失败 | 失败 | 失败 | 通过 | 失败 |
| single-population | 单工具单参数 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 失败 |
| typed-booking | 多参数与类型 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 通过 | 通过 | 失败 | 通过 | 失败 |
| typed-currency | 多参数与类型 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 失败 |
| typed-notification | 多参数与类型 | 通过 | 通过 | 通过 | 通过 | 失败 | 失败 | 通过 | 失败 | 失败 | 通过 | 失败 |
| typed-thermostat | 多参数与类型 | 通过 | 失败 | 通过 | 通过 | 失败 | 失败 | 通过 | 通过 | 失败 | 通过 | 失败 |
| chain-manager | 两步调用 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 失败 | 失败 | 通过 | 失败 |
| chain-flight-weather | 两步调用 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 失败 | 通过 | 失败 |
| chain-stock | 两步调用 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 失败 | 通过 | 失败 |
| chain-tracking | 两步调用 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 失败 | 失败 | 失败 |
| none-capital | 不需要工具 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 通过 | 通过 | 通过 |
| none-arithmetic | 不需要工具 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 通过 | 通过 | 通过 |
| none-translate | 不需要工具 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 失败 | 通过 | 通过 | 通过 | 通过 |
| none-concept | 不需要工具 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 通过 | 通过 | 通过 | 通过 |
| recover-report | 报错后恢复 | 失败 | 失败 | 失败 | 失败 | 失败 | 失败 | 通过 | 通过 | 失败 | 通过 | 失败 |
| recover-database | 报错后恢复 | 失败 | 失败 | 失败 | 失败 | 失败 | 失败 | 通过 | 失败 | 失败 | 通过 | 失败 |
| recover-date | 报错后恢复 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 失败 | 失败 | 通过 | 失败 |
| recover-limit | 报错后恢复 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 通过 | 失败 | 失败 | 通过 | 失败 |

## R9 观察：多条系统消息

每个模型用与 `memory="long"` 等价的分层记忆，加一个知识库（context 模式），各问一次。

| 模型 | 请求成功 | 系统消息条数 | 用到了记忆 | 用到了参考资料 | 备注 |
| --- | --- | --- | --- | --- | --- |
| ollama/qwen3:8b | 是 | 3 | 是 | 是 | |
| ollama/qwen3:4b | 是 | 4 | 是 | 是 | |
| ollama/gemma3:4b | 是 | 4 | 是 | 是 | |
| ollama/deepseek-r1:8b | 是 | 3 | 是 | 是 | |
