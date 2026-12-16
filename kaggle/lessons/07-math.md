# 第 7 讲　四种算法怎样从公式变成代码？

先拿纸笔算一轮，再打开对应的 Notebook 验证。下文的模型都将样本排在矩阵的行上。为简化记号，可把常数 1 放进特征向量，截距便是对应的权重。

## 1　线性回归的梯度为什么要乘转置矩阵？

[练习 12](../learn/12-linear.ipynb)　设 $X$ 有 $n$ 行、$d$ 列，残差 $r=Xw-y$。取损失为

$$L(w)=\frac{1}{2n}\sum_{i=1}^n r_i^2.$$

对第 $j$ 个参数求导。由于每个残差对该参数的导数为 $X_{ij}$，链式法则给出

$$\frac{\partial L}{\partial w_j}=\frac1n\sum_{i=1}^n X_{ij}r_i,\qquad
\nabla L=\frac{X^Tr}{n}.$$

这正是 NumPy 中的 `X.T @ (X @ w - y) / len(y)`。转置把每个样本的贡献汇总到对应参数上，结果长度为 $d$。如果采用普通均方误差，梯度还要乘 2。

**手算**　不含截距，输入为 1、2，目标为 2、4。初始权重为 0，梯度为 −5。学习率为 0.1 时，第一步后权重为 0.5。

## 2　逻辑回归也能用预测减真值吗？

[练习 13](../learn/13-logistic.ipynb)　对单个样本，记 $z=x^Tw$，$p=\sigma(z)$。从二元交叉熵出发，

$$\ell=-y\log p-(1-y)\log(1-p),\quad
\frac{d\ell}{dz}=\left(-\frac{y}{p}+\frac{1-y}{1-p}\right)p(1-p)=p-y.$$

批量梯度因此是 $X^T(p-y)/n$。当 $y=1$、$p=0.2$ 时，对得分的导数为 −0.8，梯度下降倾向于提高这个样本的得分。

检查手写梯度时，可以只改变一个参数，用中心差分近似该偏导数。

```python
import numpy as np

def check_coordinate(loss, w, j, h=1e-5):
    delta = np.zeros_like(w, dtype=float)
    delta[j] = h
    return (loss(w + delta) - loss(w - delta)) / (2 * h)
```

## 3　KNN 的邻居会随单位变化吗？

[练习 14](../learn/14-knn.ipynb)　查询点为原点。候选点 A 为 (1, 10)，B 为 (3, 0)。按欧氏距离，B 更近。将第二列缩小 10 倍后，A 的距离变为 $\sqrt 2$，B 的距离仍为 3，最近邻随之改变。实际建模时先在训练集拟合标准化参数，再应用到验证集。

## 4　K-Means 为什么更新到均值？

[练习 15](../learn/15-kmeans.ipynb)　固定一个非空簇 $C$，中心为 $c$，均值为 $\bar x$。展开平方后交叉项消失，因为 $\sum_{x\in C}(x-\bar x)=0$。

$$\sum_{x\in C}\|x-c\|^2
=\sum_{x\in C}\|x-\bar x\|^2+|C|\|c-\bar x\|^2.$$

第一项与候选中心无关，第二项在 $c=\bar x$ 时最小。因此固定分组后，更新为均值不会增大平方误差。交替执行分组和更新仍可能得到不同的局部解。

**思考题**　两个聚类结果的标签分别是 [0, 0, 1] 和 [1, 1, 0]，分组有差异吗？

<details><summary>参考答案</summary>

分组相同，只有簇编号不同。可比较同簇样本对，或用调整兰德指数衡量一致性。

</details>
