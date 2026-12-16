# Machine-learning
Some codes and datas of ML, maybe also some Deep Learning.

## 从决策树到 Kaggle

[决策树原笔记](决策树.ipynb)记录了 Titanic 的探索过程，保留了当时的本地数据路径。想直接运行，可以从下面的对照实验开始。

| 实验 | 要回答的问题 | 入口 |
| --- | --- | --- |
| Titanic 模型比较 | 固定验证折后，树、KNN 和逻辑回归的表现差多少？ | [交互笔记](kaggle/titanic/compare.ipynb) |
| Titanic 分类 | 如何把乘客信息转换成生存预测？ | [逻辑回归](kaggle/titanic/train.py) |
| House Prices 回归 | 为什么在对数尺度比较预测价格？ | [岭回归](kaggle/house-prices/train.py) |

[数据下载、运行命令与提交格式](kaggle/README.md)

在仓库根目录运行以下命令即可用合成数据检查环境。

```bash
python -m pip install -r kaggle/requirements.txt
python kaggle/tests/synthetic_smoke.py
```
