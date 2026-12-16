# 第 4 讲　同一组乘客应该拆开验证吗？

[Spaceship Titanic 数据](https://www.kaggle.com/competitions/spaceship-titanic/data) · [训练脚本](../spaceship-titanic/train.py)

把 train.csv 和 test.csv 放进 kaggle/spaceship-titanic，在该目录执行 `python train.py`。目标列 Transported 表示乘客是否被传送，提交时保留原始 PassengerId。

## 1　先定义要预测谁

假设有四条模拟记录。

| PassengerId | Cabin | 同行组 |
| --- | --- | --- |
| 0012_01 | A/7/P | 0012 |
| 0012_02 | A/7/P | 0012 |
| 0031_01 | B/4/S | 0031 |
| 0031_02 | B/4/S | 0031 |

如果每组第一人进入训练集，第二人进入验证集，模型可以利用相似的舱位或消费信息。若目标是预测全新的同行组，可以把 0012 整组留作验证。脚本用 GroupKFold 将每组分到唯一的验证折。

## 2　核对划分

在脚本的 main 函数内，得到 X、y 和 groups 后运行以下代码。交集为空，说明同行组没有跨越本折的训练集和验证集。

```python
for tr, va in GroupKFold(5).split(X, y, groups):
    assert set(groups.iloc[tr]).isdisjoint(groups.iloc[va])
    print(len(va), groups.iloc[va].nunique(), y.iloc[va].mean())
```

最后一列是每折传送比例。按组划分不保证每折比例一致，比较分数时也要看这一列。

## 3　从字段中提取信息

- 把 A/7/P 拆成甲板 A、舱号 7、船侧 P。基线保留甲板和船侧。
- 合计五类消费。五项全缺失时保留空值，部分缺失时得到的是已知消费小计。
- 数值缺失由训练折的中位数填补。类别缺失标为 Unknown，验证时出现的新类别由编码器处理。

## 4　课堂实验

保留同一套特征和随机森林，比较按行分层五折和按组五折。下面的代码放在 model 建好以后。

```python
from sklearn.model_selection import StratifiedKFold
row_cv = StratifiedKFold(5, shuffle=True, random_state=42)
row_scores = cross_val_score(model, X, y, cv=row_cv, scoring="accuracy")
print(row_scores.mean(), row_scores.std())
```

**思考题**　如果按行验证高出 3 个百分点，能否证明模型发生了泄漏？

<details><summary>参考答案</summary>

单凭差值无法证明。两种划分代表不同预测任务，折内样本比例也可能不同。先检查组重叠率、各折目标比例和组大小，再根据未来预测对象选择验证方式。

</details>
