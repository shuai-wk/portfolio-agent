# 切块策略对比实验

## 方法

- 语料：`eval/corpus/` 下 10 个源文档。
- 评测集：`eval/golden_set.jsonl`，共 30 条。
- 检索：`BAAI/bge-small-zh-v1.5`（512 维），pgvector 召回 top-5。
- 指标：Hit@1、Hit@3、Recall@5、MRR，均在源文档级别计算。
- 策略：
  - `fixed`：固定约 512 token 切块，中文按约 1.4 字符/token 估算。
  - `semantic`：按 Markdown 标题切块。

## 索引规模

| 策略 | chunk 数 |
| --- | --- |
| fixed | 11 |
| semantic | 22 |

## 指标对比

| 指标 | fixed | semantic |
| --- | --- | --- |
| Hit@1 | 0.6667 | 0.7333 |
| Hit@3 | 0.8000 | 0.8333 |
| Recall@5 | 0.9667 | 0.9000 |
| MRR | 0.7678 | 0.7856 |

## 结论

在 BGE-small 下，`semantic` 的 Hit@1、Hit@3 和 MRR 更高，说明标题切块有利于首选结果排序；
`fixed` 的 Recall@5 更高，更适合需要尽量覆盖相关上下文的 RAG 生成。当前评测保留两种策略，
生产入库继续使用标题切块，并按业务优先指标决定后续默认策略。

以上数字均来自 `python eval/run_eval.py` 的真实输出，原始结果保存在 `eval/results_fixed.json` 和 `eval/results_semantic.json`。
