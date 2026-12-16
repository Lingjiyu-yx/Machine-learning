# Machine-learning

[专题练习](kaggle/learn/) · [中文讲义](kaggle/lessons/) · [六个竞赛项目与数据入口](kaggle/README.md)

首次学习可从 01 开始。想手写算法，可先读[四种算法的数学推导](kaggle/lessons/07-math.md)，再完成 12 到 15 的练习。

## [Kaggle 竞赛实战专章](kaggle/chapter/README.md)

第一次参赛可以直接从这里开始。用 Titanic 跑一轮读题、分层验证、家庭特征对照、生成 CSV 和提交预检。没有比赛数据时可离线练习。

| 学习目标 | 入口 |
| --- | --- |
| 完成第一份提交文件 | [Titanic 全流程 Notebook](kaggle/learn/43-kaggle-titanic.ipynb) |
| 判断哪一个模型得分更高 | [准确率、F1、对数 RMSE 与 RMSLE](kaggle/learn/44-kaggle-metrics.ipynb) |
| 参加其他比赛 | [六个比赛的选题和验证方案](kaggle/chapter/README.md#六道比赛的对照表) · [数据与命令](kaggle/README.md) |
| 检查文件、记录实验 | [提交预检](kaggle/chapter/check_submission.py) · [复盘示例与模板](kaggle/chapter/experiment.md) |

## Kaggle 经典练习

按 [Kaggle Learn](https://www.kaggle.com/learn) 常见主题编写的中文练习。每份笔记自带小型数据和参考代码，安装依赖后可离线运行。题目为独立编写，官方原题与课程进度请在 Kaggle 查看。

| 练习笔记 | 练习内容 | 延伸阅读 |
| --- | --- | --- |
| [01 Python](kaggle/learn/01-python.ipynb) | 函数、条件与列表 | [Python](https://www.kaggle.com/learn/python) |
| [02 表格分析](kaggle/learn/02-pandas.ipynb) | 筛选、分组与汇总 | [Pandas](https://www.kaggle.com/learn/pandas) |
| [03 数据可视化](kaggle/learn/03-visualization.ipynb) | 用图形分析分布和关系 | [Data Visualization](https://www.kaggle.com/learn/data-visualization) |
| [04 机器学习入门](kaggle/learn/04-intro-ml.ipynb) | 预测房价，比较树模型的误差 | [Intro to ML](https://www.kaggle.com/learn/intro-to-machine-learning) |
| [05 机器学习进阶](kaggle/learn/05-intermediate-ml.ipynb) | 缺失值、类别编码和交叉验证 | [Intermediate ML](https://www.kaggle.com/learn/intermediate-machine-learning) |
| [06 特征工程](kaggle/learn/06-features.ipynb) | 构造特征，评估信息量 | [Feature Engineering](https://www.kaggle.com/learn/feature-engineering) |
| [07 数据清洗](kaggle/learn/07-data-cleaning.ipynb) | 订单去重、异常日期、金额解析 | [Data Cleaning](https://www.kaggle.com/learn/data-cleaning) |
| [08 SQL](kaggle/learn/08-sql.ipynb) | 用 SQLite 练习连接、聚合与窗口函数 | [Intro](https://www.kaggle.com/learn/intro-to-sql) · [Advanced](https://www.kaggle.com/learn/advanced-sql) |
| [09 时间序列](kaggle/learn/09-time-series.ipynb) | 按时间切分，用滞后特征预测销量 | [Time Series](https://www.kaggle.com/learn/time-series) |
| [10 文本分类](kaggle/learn/10-nlp.ipynb) | TF-IDF、短文本分类 | [文本特征](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction) |
| [11 图像分类](kaggle/learn/11-images.ipynb) | 手写数字和误判分析 | [竞赛讲义](kaggle/lessons/03-digits.md) |
| [12 手写线性回归](kaggle/learn/12-linear.ipynb) | 均方误差、梯度下降与数值检查 | [数学讲义](kaggle/lessons/07-math.md) |
| [13 手写逻辑回归](kaggle/learn/13-logistic.ipynb) | 交叉熵与二元分类 | [灾害推文](kaggle/lessons/05-tweets.md) |
| [14 手写 KNN](kaggle/learn/14-knn.ipynb) | 欧氏距离与近邻投票 | [分类对照实验](kaggle/titanic/compare.ipynb) |
| [15 手写 K-Means](kaggle/learn/15-kmeans.ipynb) | 聚类分配、更新与收敛 | [数学讲义](kaggle/lessons/07-math.md) |
| [16 反向传播](kaggle/learn/16-backprop.ipynb) | 两层网络、链式法则、梯度检查 | [神经网络讲义](kaggle/lessons/08-neural-networks.md) |
| [17 PyTorch](kaggle/learn/17-pytorch.ipynb) | 用 CPU 训练多层感知机 | [手写数字](kaggle/lessons/03-digits.md) |
| [18 CNN](kaggle/learn/18-cnn.ipynb) | 卷积、池化与误判分析 | [比赛实现](kaggle/digit-recognizer/cnn.py) |
| [19 Boosting](kaggle/learn/19-boosting.ipynb) | 比较四种提升树 | [集成学习讲义](kaggle/lessons/09-ensemble.md) |
| [20 Stacking](kaggle/learn/20-stacking.ipynb) | 折外预测、逻辑回归融合 | [集成学习讲义](kaggle/lessons/09-ensemble.md) |
| [21 PCA 与 SVD](kaggle/learn/21-pca.ipynb) | 投影、解释方差、低秩重构 | [几何讲义](kaggle/lessons/10-geometry.md) |
| [22 支持向量机](kaggle/learn/22-svm.ipynb) | 几何间隔、核函数 | [几何讲义](kaggle/lessons/10-geometry.md) |
| [23 朴素贝叶斯](kaggle/learn/23-bayes.ipynb) | 词频、平滑、对数后验 | [概率讲义](kaggle/lessons/11-probability.md) |
| [24 高斯混合模型](kaggle/learn/24-gmm.ipynb) | EM 迭代与对数似然 | [概率讲义](kaggle/lessons/11-probability.md) |
| [25 置换重要性](kaggle/learn/25-importance.ipynb) | 单列和联合置换 | [Titanic 实战](kaggle/lessons/12-importance.md) |
| [26 自注意力](kaggle/learn/26-attention.ipynb) | 缩放点积、因果遮罩 | [注意力讲义](kaggle/lessons/13-attention.md) |
| [27 SVM 对偶与 KKT](kaggle/learn/27-kkt.ipynb) | 恢复对偶变量、检查互补松弛 | [对偶推导](kaggle/lessons/14-duality.md) |
| [28 偏差与方差](kaggle/learn/28-bias-variance.ipynb) | 重复抽样与误差分解 | [模型验证](kaggle/lessons/15-validation.md) |
| [29 多头注意力](kaggle/learn/29-multihead.ipynb) | 拆分、重组、逐头核对 | [编码器讲义](kaggle/lessons/16-encoder.md) |
| [30 Transformer 编码层](kaggle/learn/30-encoder.ipynb) | 位置编码与因果遮罩 | [编码器讲义](kaggle/lessons/16-encoder.md) |
| [31 嵌套交叉验证](kaggle/learn/31-nested-cv.ipynb) | 内层选参、外层评价 | [模型验证](kaggle/lessons/15-validation.md) |
| [32 Titanic 家庭特征](kaggle/learn/32-titanic-features.ipynb) | 比较三个特征集合 | [特征解释](kaggle/lessons/12-importance.md) |
| [33 MLE 与 MAP](kaggle/learn/33-mle-map.ipynb) | 伯努利估计、先验与后验 | [概率估计](kaggle/lessons/18-estimation.md) |
| [34 熵与 KL 散度](kaggle/learn/34-entropy.ipynb) | 交叉熵、零概率事件 | [信息论算例](kaggle/lessons/18-estimation.md) |
| [35 字符分词](kaggle/learn/35-tokenizer.ipynb) | 词表、嵌入、填充遮罩 | [语言模型](kaggle/lessons/19-language-model.md) |
| [36 手写解码块](kaggle/learn/36-decoder.ipynb) | 因果注意力、残差与前馈层 | [语言模型](kaggle/lessons/19-language-model.md) |
| [37 训练微型 GPT](kaggle/learn/37-tiny-gpt.ipynb) | 下一字符预测、困惑度和采样 | [实验记录](kaggle/lessons/19-language-model.md) |
| [38 房价融合选权](kaggle/learn/38-blend.ipynb) | 解析解、边界与独立验证 | [比赛实现](kaggle/house-prices/weighted.py) |
| [39 Fisher 信息](kaggle/learn/39-fisher.ipynb) | 得分函数与 Cramér–Rao 下界 | [数学讲义](kaggle/lessons/21-information.md) |
| [40 随机梯度下降](kaggle/learn/40-sgd.ipynb) | 数值梯度与学习率稳定性 | [数学讲义](kaggle/lessons/21-information.md) |
| [41 手写 RNN](kaggle/learn/41-rnn.ipynb) | 序列递推与 PyTorch 对照 | [循环网络](kaggle/lessons/22-recurrent.md) |
| [42 LSTM 与 GRU](kaggle/learn/42-lstm-gru.ipynb) | 门控与短序列回归 | [循环网络](kaggle/lessons/22-recurrent.md) |
| [43 Kaggle 首次参赛](kaggle/learn/43-kaggle-titanic.ipynb) | 从训练到提交 | [竞赛实战专章](kaggle/chapter/README.md) |
| [44 Kaggle 评分](kaggle/learn/44-kaggle-metrics.ipynb) | 四种指标与排名变化 | [实验记录](kaggle/chapter/experiment.md) |

在仓库根目录启动 JupyterLab，打开任意笔记，按顺序执行。读完题目后先自己写一遍，再对照参考解答。

```bash
python -m pip install -r kaggle/learn/requirements.txt
python -m jupyterlab kaggle/learn
```

运行全部 44 份练习时，将上面第一条命令换成 `python -m pip install -r kaggle/learn/advanced.txt`。该文件包含基础依赖以及 PyTorch、XGBoost 和 LightGBM。神经网络练习支持 CPU。运行 01–16、21–25、27–28、31–34、38–40、43–44 时，使用原基础环境即可。

## 配套讲义

- [第 1 讲　Titanic 乘客生存预测](kaggle/lessons/01-titanic.md)　从四条乘客记录出发，手算准确率，检查数据泄漏，比较树深并验证提交格式。
- [第 2 讲　House Prices 房价预测](kaggle/lessons/02-house-prices.md)　比较两套房的估价误差，理解对数评分，动手调整岭回归参数。
- [第 3 讲　手写数字识别](kaggle/lessons/03-digits.md)　还原图像，用混淆矩阵定位最常见的误判。
- [第 4 讲　太空船乘客预测](kaggle/lessons/04-spaceship.md)　区分按行验证与按同行组验证。
- [第 5 讲　灾害推文分类](kaggle/lessons/05-tweets.md)　手算 F1，比较词对和分类阈值。
- [第 6 讲　门店销量预测](kaggle/lessons/06-sales.md)　确定预测起点，比较不同长度的历史窗口。
- [第 7 讲　四种算法的数学推导](kaggle/lessons/07-math.md)　从梯度、距离和平方误差推导 NumPy 实现。
- [第 8 讲　从反向传播到手写数字识别](kaggle/lessons/08-neural-networks.md)　手算一次更新，再将离线 CNN 迁移到竞赛数据。
- [第 9 讲　第二个模型应该学习什么？](kaggle/lessons/09-ensemble.md)　比较 Boosting 与 Stacking，并分析同分模型的误判。
- [第 10 讲　保留最大方差，能否保留分类信息？](kaggle/lessons/10-geometry.md)　用四个样本比较 PCA 和 SVM 的目标。
- [第 11 讲　已知类别与隐藏类别](kaggle/lessons/11-probability.md)　手算词概率与高斯混合分量的后验权重。
- [第 12 讲　打乱哪一列，预测会变差？](kaggle/lessons/12-importance.md)　用五折验证解释 Titanic 基线。
- [第 13 讲　自注意力怎样限制未来信息？](kaggle/lessons/13-attention.md)　从三个向量推导注意力权重。
- [第 14 讲　从几何间隔推到 SVM 对偶](kaggle/lessons/14-duality.md)　用两个点手算对偶解。
- [第 15 讲　选参后的泛化误差](kaggle/lessons/15-validation.md)　从偏差方差分解到嵌套验证。
- [第 16 讲　多头注意力与编码器](kaggle/lessons/16-encoder.md)　检查形状与信息流。
- [第 17 讲　房价融合为什么没赢过最好的模型？](kaggle/lessons/17-house-ensemble.md)　比较折外预测和融合误差。
- [第 18 讲　30 次试验，18 次成功，下一次成功的概率是多少？](kaggle/lessons/18-estimation.md)　比较三种估计，手算 KL 散度。
- [第 19 讲　从汉字到下一字符预测](kaggle/lessons/19-language-model.md)　训练小型语言模型，评估留出组合和采样结果。
- [第 20 讲　用折外预测选择房价融合权重](kaggle/lessons/20-weighted.md)　推导解析解，再用嵌套验证评价选权效果。
- [第 21 讲　信息量与梯度下降的步长](kaggle/lessons/21-information.md)　从估计方差到二次目标的稳定步长。
- [第 22 讲　循环网络如何保存历史？](kaggle/lessons/22-recurrent.md)　由单步递推理解门控结构。
- [独立专章　Kaggle 竞赛实战](kaggle/chapter/README.md)　第一次参赛、六题选题指南与章末作业。

## 从决策树到 Kaggle

[决策树原笔记](决策树.ipynb)记录了 Titanic 的探索过程，保留了当时的本地数据路径。想直接运行，可以从下面的对照实验开始。

| 实验 | 要回答的问题 | 入口 |
| --- | --- | --- |
| Titanic 模型比较 | 固定验证折后，树、KNN 和逻辑回归的表现差多少？ | [交互笔记](kaggle/titanic/compare.ipynb) |
| Titanic 分类 | 如何把乘客信息转换成生存预测？ | [逻辑回归](kaggle/titanic/train.py) · [特征解释](kaggle/titanic/explain.py) |
| House Prices 回归 | 为什么在对数尺度比较预测价格？ | [岭回归](kaggle/house-prices/train.py) · [等权融合](kaggle/house-prices/ensemble.py) · [自动选权](kaggle/house-prices/weighted.py) |
| Digit Recognizer | 哪两种数字最容易混淆？ | [随机森林](kaggle/digit-recognizer/train.py) · [CNN](kaggle/digit-recognizer/cnn.py) |
| Spaceship Titanic | 模型对新同行组表现如何？ | [分组验证](kaggle/spaceship-titanic/train.py) |
| Disaster Tweets | 怎样防止重复推文跨折？ | [TF-IDF 与逻辑回归](kaggle/disaster-tweets/train.py) |
| Store Sales | 未知未来销量时怎么做多步预测？ | [按星期预测销量](kaggle/store-sales/train.py) |

[数据下载、运行命令与提交格式](kaggle/README.md)

在仓库根目录运行以下命令即可用合成数据检查环境。

```bash
python -m pip install -r kaggle/requirements.txt
python kaggle/tests/synthetic_smoke.py
python kaggle/tests/next_smoke.py
python kaggle/tests/text_sales_smoke.py
python kaggle/tests/importance_smoke.py
python kaggle/tests/ensemble_smoke.py
python kaggle/tests/weighted_smoke.py
python kaggle/tests/submission_smoke.py
```
