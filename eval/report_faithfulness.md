# LLM-as-Judge 忠实度检查

## 方法

- 从 `eval/golden_set.jsonl` 中随机抽取 10 条（种子 42）。
- 检索：`fixed` 切块索引，pgvector 召回 top-3。
- 生成：当前后端的 `MockLLM`（经 `LangfuseLLM` 包装）。
- Judge：本地确定性判官，计算回答的字符 bigram 与检索上下文的重合度，作为忠实度分数。
- 判定：分数 >= 0.7 为 `faithful`，>= 0.4 为 `partial`，否则为 `not_faithful`。

## 结果

| 问题 | 忠实度 | 判定 |
| --- | --- | --- |
| 你熟悉哪些编程语言？ | 0.2105 | not_faithful |
| 你在第一家公司负责什么系统？ | 0.2857 | not_faithful |
| 你的职业定位是什么？ | 0.1316 | not_faithful |
| 你熟悉 Kubernetes 吗？ | 0.2667 | not_faithful |
| 你用 Docker 和 Kubernetes 吗？ | 0.3846 | not_faithful |
| 你部署过生产环境吗？ | 0.1842 | not_faithful |
| 你是什么专业毕业的？ | 0.1579 | not_faithful |
| 你做过后端数据库优化吗？ | 0.2000 | not_faithful |
| 你有开源项目吗？ | 0.1429 | not_faithful |
| 电商项目你负责订单还是库存？ | 0.2195 | not_faithful |

平均忠实度：**0.2184**

## 结论

当前 `MockLLM` 生成的是模板化回答，没有真正引用检索到的上下文，因此忠实度整体偏低，10 条均判定为 `not_faithful`。

这符合预期：本阶段 LLM 仍是 mock，后续接入真实生成模型后，需要用同样的 judge 重新评估，确保回答被检索来源支撑、不产生幻觉。

以上数字均来自 `python eval/faithfulness.py` 的真实输出，原始结果保存在 `eval/faithfulness_results.json`。
