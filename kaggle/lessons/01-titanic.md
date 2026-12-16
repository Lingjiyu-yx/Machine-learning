# 第 1 讲　Titanic 乘客生存预测

**本讲任务**　给定一名乘客的舱位、年龄、性别和票价等信息，预测其是否生存。下课前要能解释验证集的作用，并检查自己的提交文件。

[竞赛题目](https://www.kaggle.com/competitions/titanic) · [模型比较笔记](../titanic/compare.ipynb) · [提交脚本](../titanic/train.py)

## 1　先读懂一行数据

下面是四条课堂模拟记录。最后一列是训练时要学习的目标。测试集没有这一列。

| PassengerId | Pclass | Age | Sex | Survived |
| --- | --- | --- | --- | --- |
| 101 | 1 | 18 | female | 1 |
| 102 | 3 | 22 | male | 0 |
| 103 | 2 | 40 | female | 1 |
| 104 | 3 | 缺失 | male | 0 |

先考虑一个简单规则，所有人都预测为 0。四人中猜对两人，准确率为 2 ÷ 4 = 50%。这个分数只描述上面的四行。真实训练集的基准分可以用下方代码计算。

```python
import pandas as pd
train = pd.read_csv('train.csv')
print(train.Survived.value_counts(normalize=True))
print('全猜 0 的准确率', train.Survived.eq(0).mean())
```

PassengerId 用于把预测对应到乘客。脚本保留它写入提交文件，训练时将它排除。

## 2　先划分，再填空

假设训练部分的已知年龄为 18、22、40 岁，验证部分有一名 60 岁乘客和一名年龄未知的乘客。

- 用训练部分计算，中位数为 22。
- 如果先把全表排序，中间两项为 22 和 40，中位数变成 31。

第二种做法让验证乘客影响训练过程。即使完全没有查看生存标签，也发生了数据泄漏。打开提交脚本，找出 SimpleImputer 在哪一步建立，再找到 cross_val_score 接收的对象。传入完整的 Pipeline 后，每折会重新学习中位数。

## 3　动手比较三种模型

打开模型比较笔记。没有 train.csv 时可以先用模拟数据练习。将树的 max_depth 从 3 改到 6，记录结果。只改这一处，保留相同的五折划分。

| 设置 | 第 1 折 | 第 2 折 | 第 3 折 | 第 4 折 | 第 5 折 | 均值 |
| --- | --- | --- | --- | --- | --- | --- |
| 深度 3 | | | | | | |
| 深度 6 | | | | | | |
| 差值 | | | | | | |

如果平均分上升，先看有几折上升。一次划分的高分可能掩盖其他折的下降。调参结束后，最好保留一组未参与选模的数据做最终评估。

## 4　提交前排错

按[运行说明](../README.md)生成 submission.csv。进入 titanic 目录后执行下面的检查。

```python
import pandas as pd
test = pd.read_csv('test.csv')
sub = pd.read_csv('submission.csv')
assert sub.columns.tolist() == ['PassengerId', 'Survived']
assert sub.PassengerId.equals(test.PassengerId)
assert sub.Survived.isin([0, 1]).all()
```

## 课后题

验证集中有 100 人，其中 65 人没有生存。模型 A 猜所有人都未生存，模型 B 正确识别了 55 名未生存者和 20 名生存者。两个模型的准确率和生存者召回率分别是多少？

<details><summary>展开参考答案</summary>

A 的准确率为 65%，生存者召回率为 0。B 的准确率为 75%，生存者召回率为 20 ÷ 35，约 57.1%。召回率只看实际生存的 35 人。两个指标回答的问题不同。

</details>

下一讲读[房价预测与对数误差](02-house-prices.md)。
