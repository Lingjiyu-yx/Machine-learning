# 第 17 讲　房价融合为什么没赢过最好的模型？

[房价基线](02-house-prices.md) · [等权融合脚本](../house-prices/ensemble.py) · [离线测试数据的生成方式](../tests/ensemble_smoke.py)

## 同一套五折划分

将比赛的 train.csv 和 test.csv 放在 kaggle/house-prices 下，进入该目录运行 `python ensemble.py`。脚本用相同的五折分别训练 Ridge 和 ExtraTrees。每一折都在训练部分重新学习填充值、标准化参数和类别编码，再把预测写回留出行的原位置。

报告的折外 RMSE 将所有留出行拼起来后统一开平方。原 train.py 则先分别计算各折 RMSE 再取平均。比较模型请使用 ensemble.py 同一次运行的三行输出。

## 等权平均发生在哪个尺度？

若两模型分别预测 100000 和 225000，对数预测取平均再还原，得到的是几何平均数 150000。直接求价格算术平均会得到 162500。两种结果不同。

$$
\exp((\log a+\log b)/2)=\sqrt{ab}.
$$

## 一次离线实验

在仓库根目录运行 `python kaggle/tests/ensemble_smoke.py`。以下是固定种子生成的 70 条模拟记录上的结果，未向 Kaggle 提交。

| 模型 | 折外对数 RMSE，越小越好 |
| --- | ---: |
| Ridge | 0.112985 |
| ExtraTrees | 0.089236 |
| 等权融合 | 0.095673 |

设两个模型在某一行的对数误差为 $e_1,e_2$，则

$$
\left(\frac{e_1+e_2}{2}\right)^2
=\frac{e_1^2+e_2^2}{2}-\frac{(e_1-e_2)^2}{4}.
$$

融合的均方误差不超过两个均方误差的平均值，但仍可能高于较小的那个。两模型经常错在同一侧时，取平均能抵消的误差有限。

## 接下来试什么？

将 Ridge 的权重依次设为 0、0.25、0.5、0.75、1，另一个模型的权重取余量。若要报告经过选权后的泛化误差，应按[第 15 讲](15-validation.md)将选权放到内层，并保持外层数据独立。当前脚本固定等权，输出 submission_ensemble.csv，原 submission.csv 会保留。
