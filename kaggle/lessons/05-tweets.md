# 第 5 讲　灾害推文分类如何选阈值？

[比赛数据](https://www.kaggle.com/competitions/nlp-getting-started/data) · [训练脚本](../disaster-tweets/train.py) · [离线文本练习](../learn/10-nlp.ipynb)

把比赛的 train.csv、test.csv 放入 kaggle/disaster-tweets，在该目录执行 `python train.py`。脚本只使用 text 列，预测 1 表示推文描述真实灾害，0 表示其他内容。提交文件包含 id 和 target。

## 一个词能决定标签吗？

“The stage was on fire tonight” 可能在夸赞演出，而 “Fire crews evacuated the building” 描述的是应急事件。单独的 fire 容易产生歧义。脚本同时提取单词和相邻词对，让分类器能为 fire crews 学习单独的系数。

把文本变为向量 $x$ 后，逻辑回归输出 $p=1/(1+e^{-z})$，其中 $z=w^Tx+b$。提高阈值会减少预测为正的样本，召回率不会上升，精确率却未必提高。

## 用五条推文手算 F1

| 样本 | A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: |
| 真实标签 | 1 | 0 | 1 | 0 | 1 |
| 示例概率 | 0.90 | 0.72 | 0.61 | 0.49 | 0.42 |

取概率大于等于阈值为正。令 TP、FP、FN 分别表示真正例、假正例和假负例。

$$F_1=\frac{2TP}{2TP+FP+FN}.$$

阈值为 0.50 时，A、B、C 判为正，TP 为 2，FP 和 FN 各为 1，F1 为 2/3。把阈值降低到 0.40 会怎样？

<details><summary>展开答案</summary>

五条都判为正。TP 为 3，FP 为 2，FN 为 0，F1 为 0.75。这只是五条示例数据上的比较，不能直接用来选比赛阈值。

</details>

## 实验　词对是否有用？

把脚本中的 ngram_range 从 (1, 2) 改成 (1, 1)，保持随机种子与其余参数不变，比较两次折外 F1。脚本按忽略大小写和多余空白后的文本分组，可避免相同文本跨折。每折的词表和逆文档频率都只在训练部分拟合。

若要试验概率阈值，在 main 函数中获得 folds 后、模型建立后加入以下代码。

```python
prob = cross_val_predict(
    model, text, target, groups=groups, cv=folds, method="predict_proba"
)[:, 1]
for threshold in (0.35, 0.50, 0.65):
    print(threshold, f1_score(target, prob >= threshold))
```

这段代码只比较阈值，不改变提交文件。确定阈值后，需在最终拟合后对 test 使用 predict_proba，并将判断结果转为整数。用同一组折挑出的最佳分数可能偏高，独立评估时要另留测试样本。
