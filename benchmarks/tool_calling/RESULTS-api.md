# 工具调用基准结果

- 运行日期：2026-12-15 16:38 中国标准时间
- GoleKit 版本：0.3.0.dev0
- 硬件：Windows-11-10.0.26300-SP0 · AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD · NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB
- 用例：20 个，每个跑一次，temperature=0

## 汇总

| 模型 | 摘要 | 上下文 | 模式 | 成功率 | 平均模型调用次数 | 格式重试总数 | 平均耗时（秒） | 超限用例 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek/deepseek-chat | — | 未检查上下文 | native | 19/20（95%） | 2.1 | 0 | 3.1 | 无 |
| deepseek/deepseek-chat | — | 未检查上下文 | prompt | 20/20（100%） | 2.2 | 0 | 3.4 | 无 |

上下文用量达到 90% 的用例列在「超限用例」里，不计入成功率。

## 逐用例结果

| 用例 | 类别 | deepseek/deepseek-chat native | deepseek/deepseek-chat prompt |
| --- | --- | --- | --- |
| single-weather | 单工具单参数 | 通过 | 通过 |
| single-stock | 单工具单参数 | 通过 | 通过 |
| single-order | 单工具单参数 | 通过 | 通过 |
| single-population | 单工具单参数 | 通过 | 通过 |
| typed-booking | 多参数与类型 | 通过 | 通过 |
| typed-currency | 多参数与类型 | 通过 | 通过 |
| typed-notification | 多参数与类型 | 通过 | 通过 |
| typed-thermostat | 多参数与类型 | 通过 | 通过 |
| chain-manager | 两步调用 | 通过 | 通过 |
| chain-flight-weather | 两步调用 | 通过 | 通过 |
| chain-stock | 两步调用 | 通过 | 通过 |
| chain-tracking | 两步调用 | 通过 | 通过 |
| none-capital | 不需要工具 | 通过 | 通过 |
| none-arithmetic | 不需要工具 | 通过 | 通过 |
| none-translate | 不需要工具 | 通过 | 通过 |
| none-concept | 不需要工具 | 通过 | 通过 |
| recover-report | 报错后恢复 | 通过 | 通过 |
| recover-database | 报错后恢复 | 通过 | 通过 |
| recover-date | 报错后恢复 | 失败 | 通过 |
| recover-limit | 报错后恢复 | 通过 | 通过 |

## R9 观察：多条系统消息

每个模型用与 `memory="long"` 等价的分层记忆，加一个知识库（context 模式），各问一次。

| 模型 | 请求成功 | 系统消息条数 | 用到了记忆 | 用到了参考资料 | 备注 |
| --- | --- | --- | --- | --- | --- |
| deepseek/deepseek-chat | 是 | 4 | 是 | 是 | |
