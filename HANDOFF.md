# 项目交接文档 (HANDOFF.md)

> **项目名称**
>
> ：Rain in Australia — 端到端机器学习预测与 Streamlit 交互式系统
> **代码仓库**
>
> ：
>
> `c:\Users\yanhu\PycharmProjects\RainInAustralia`
> **最后更新时间**
>
> ：2026-10-04
> **运行环境**
>
> ：Windows (PowerShell), Python 3.10+, Streamlit 1.62, Scikit-learn 1.9, LightGBM 4.7, SHAP 0.52



***

## 0. Git 提交状态（2026-10-04 更新）

> \[!WARNING]
> **当前所有工作均未提交**
>
> ：
>
> `git status`
>
>  显示 13 个已修改 / 删除的跟踪文件 + 4 个未跟踪项（含本交接文档与两个 notebook）。
> 交付或续接前请先提交，
>
> `git add -A`
>
>  会自动把 
>
> `data_understranding.py`
>
>  的删除识别为对 
>
> `data_understanding.py`
>
>  的重命名：
>

```
git add -A
git commit -m "feat: 完整 ML 流水线仪表盘（7 阶段）+ 数据管线解耦 + 交接文档"
```

未跟踪项：`HANDOFF.md`、`data_understanding.py`、`hyperparameter-tuning-92-f1-auc-roc.ipynb`、`tests/`

> 说明：
>
> `weatherAUS.csv`
>
>  与 
>
> `.gitignore`
>
> （已修复 BOM/CRLF 问题）均在库内，
>
> `.venv`
>
>  / 
>
> `.idea`
>
>  / 
>
> `__pycache__`
>
>  已被正确忽略。

## 1. 我们在做什么任务 (Project Overview)

本项目基于 Kaggle 经典数据集 **「Rain in Australia」**（约 14.5 万条观测记录，涵盖全澳 49 个气象站 10 年的气象数据），目标是构建一个端到端的机器学习应用，预测**明天是否会下雨（二分类任务，**`RainTomorrow`**）**。

整个项目依托 **Streamlit** 构建为 7 个标准 CRISP-DM 阶段的交互式 Web 仪表盘：



1. **Data Understanding**：数据概览、缺失率统计、数据类型与正样本率。

2. **EDA (探索性数据分析)**：类别平衡分布、站点分布直方图、数值特征矩阵图、皮尔逊相关性热力图。

3. **Data Preprocessing (数据预处理)**：时序切分、中位数 / 众数插补、IQR 极值截尾处理。

4. **Feature Engineering (特征工程)**：日历周期特征 (`Month_Sin`/`Month_Cos`)、气象物理差分 (`Temp_Range`/`Humidity_Diff`/`Pressure_Diff`)、One-Hot 编码与 StandardScaler 标准化。

5. **Baseline Models (基准模型对比)**：7 大模型家族横向评估、PR/ROC 曲线对比、混淆矩阵网格与指标深度解读。

6. **Model Optimization (模型调优)**：验证集交互式超参寻优与决策阈值微调，结合测试集单次快照评估。

7. **Model Interpretation (模型可解释性)**：TreeSHAP 全局特征贡献度（Beeswarm）与单样本局部归因（Waterfall）。



***

## 2. 已经完成了什么 (Completed Work)

### 2.1 数据管线解耦与分步传递改造 (Pipeline Data Flow)



* **核心模块重构 (**[utils.py](file:///c:/Users/yanhu/PycharmProjects/RainInAustralia/utils.py)**)**：


  * 将原本揉合的管线解耦为串联函数：


    * `preprocess_data(df)`：负责清洗、时序切分、插补与 IQR 截尾，输出物理单位完整的干净数据集（0 NaN）。

    * `engineer_features(prep_artifacts)`：消费预处理产物，衍生特征、One-Hot 编码、StandardScaler 标准化，产出模型就绪矩阵。

  * 保持 `get_pipeline_artifacts()` 与 `get_processed_data()` 的完全向后兼容。

* **状态跨页面同步 (**[dashboard.py](file:///c:/Users/yanhu/PycharmProjects/RainInAustralia/dashboard.py)**)**：


  * 在 `st.session_state` 中同步缓存 `prep_artifacts` 与 `fe_artifacts`，并显式注入给各个页面函数，实现 “上一步数据被下一步使用”。

### 2.2 预处理与特征工程各步骤数据全展现 (Intermediate Data Previews)



* **阶段 3 (**[data\_preprocessing.py](file:///c:/Users/yanhu/PycharmProjects/RainInAustralia/data_preprocessing.py)**)**：


  * Tab 1 缺失值插补后：展示填充完成的真实数据表格（`train_imputed.head(8)`）。

  * Tab 2 异常值截尾后：展示所选特征截尾前后数值样本对比（`head(10)`）及截尾后特征矩阵（`train_capped.head(8)`）。

  * Tab 3 预处理输出：提供单选切换查看 `Train` / `Validation` / `Test` 清洗后原始物理量数据。

* **阶段 4 (**[feature\_engineering.py](file:///c:/Users/yanhu/PycharmProjects/RainInAustralia/feature_engineering.py)**)**：


  * Tab 1 衍生特征后：展示并入衍生特征后的完整数据集（`train_fe_unscaled.head(8)`，扩展至 26 列）。

  * Tab 2 类别编码后：展示 One-Hot 哑变量编码后的数据表格（`train_encoded.head(8)`，扩展至 115 列）。

  * Tab 3 数值标准化后：展示 `StandardScaler` 调整后的正态分布特征矩阵（`X_train_scaled.head(8)`）。

  * Tab 4 模型就绪矩阵：交互式单选切换查看 $X_{train}$ / $X_{val}$ / $X_{test}$，并展示标签向量 $y_{train}$ 样本与正负样本比。

### 2.3 基准模型池扩展至 7 大家族 ([baseline\_models.py](file:///c:/Users/yanhu/PycharmProjects/RainInAustralia/baseline_models.py))



* 从原有的 3 个模型扩充为 7 个分类器：

1. `Logistic Regression`（线性基线）

2. `Decision Tree`（单树基线）

3. `Random Forest`（Bagging 随机森林）

4. `Extra Trees`（极端随机树）

5. `HistGradientBoosting`（Scikit-learn 直方图 GBDT）

6. `LightGBM`（高效梯度提升机）

7. `Gaussian Naive Bayes`（朴素贝叶斯概率基线）

* 新增 `st.multiselect` 支持交互式勾选对比。

* 新增指标：训练耗时 (`Train Time / s`)。

* 新增 PR 曲线（Precision-Recall Curves）及 No-Skill 随机基线。

* 混淆矩阵改为自适应 3 列网格排布。

### 2.4 评估指标深度解读与选型指南嵌入



* 在 Baseline 页面嵌入详细解读，明确澳洲降雨任务的指标优先级：


  * **第一核心指标：PR-AUC (⭐⭐⭐⭐⭐)**：在 22% 降雨的不平衡场景下，直接衡量正类预测质量，克服了 ROC-AUC 因 78% 负样本基数被稀释虚高的问题。

  * **第二业务指标：Recall 与 F1 (⭐⭐⭐⭐)**：气象预报中 “漏报下雨”（FN）的灾害损失远大于 “虚报下雨”（FP），因此优先看防漏报的 **Recall**，兼顾误报看 **F1**。

  * **最具欺骗性指标：Accuracy (⭐)**：盲猜 “不下雨” 即可达到 78% 准确率，切勿以 Accuracy 为主。

### 2.5 深度解析 Kaggle 方案 `hyperparameter-tuning-92-f1-auc-roc.ipynb`



* 揭示了该 Notebook 声称 **92% F1 / ROC-AUC** 的根本原因：**严重的过采样数据泄漏（Data Leakage via Oversampling）**。其在切分前对全量数据执行 `resample`，导致相同样本同时出现在训练集和测试集中，模型仅仅是死记硬背了重复行。

* 提炼了其合理的借鉴点：按站点分组插补（Grouped Imputation by Location）、神经网络 MLP 尝试、网格调参参数空间。

### 2.6 自动化测试覆盖 ([tests/test\_smoke.py](file:///c:/Users/yanhu/PycharmProjects/RainInAustralia/tests/test_smoke.py))



* 编写了无依赖冒烟测试脚本，使用 `streamlit.testing.v1.AppTest` 覆盖管线单测及全部 7 个页面的真实端到端渲染，全部通过。



***

## 3. 当前状态与未竟事宜 (Current Status & Blockers)



* **代码质量与运行状态**：当前所有代码结构清晰，语法及全流程冒烟测试 **100% 通过**，无报错、无挂起任务。

* **当前停顿点 / 待决设计**：

1. **站点精细化插补尚未接入生产**：当前仍采用全澳全局中位数进行数值插补，尚未按 `Location` 分组计算训练集中位数。

2. **阶段 6 仅支持手动调参**：LightGBM 超参目前通过滑杆手动拖动，尚未提供一键自动化搜索（如 `RandomizedSearchCV` 或 Optuna）。

3. **时序滞后特征未构造**：目前特征仅包含当天的差分和日历月份，未引入针对历史前 1\~3 天降雨 / 气温的时序滞后特征（Lag Features）。



***

## 4. 下一步计划 (Next Steps & Roadmap)



1. **改造按站点分组的无泄漏插补 (Location-based Imputation)**：

* 在 `utils.preprocess_data()` 中，基于 `train_df` 计算每个 `Location` 的局部中位数与众数。

* 验证集与测试集按站点映射填充；遇到未见站点或站点局部全空时回退至全局训练集中位数。

1. **阶段 6 引入自动化超参寻优模式 (Automated Hyperparameter Tuning)**：

* 在 Stage 6 中增加「运行自动化超参搜索」按钮，在验证集上基于 `RandomizedSearchCV` 进行 20 次快速采样寻优，自动将最优参数填入滑杆。

1. **引入时序滞后特征 (Temporal Lag & Rolling Features)**：

* 按 `Location` 分组按日期排序，构建 `Rainfall_Lag1`（昨日降雨）、`Temp_Range_Lag1`、`Rainfall_Roll3d_Sum`（近 3 日累计降水）等高预测力特征。

1. **概率校准与交互式预测模拟器 (Inference Playground)**：

* 针对 `class_weight='balanced'` 导致概率偏移的问题，引入 Isotonic/Platt 概率校准曲线。

* 新增交互式 “天气推演模拟器” 小组件：用户输入当天气象指标，实时输出明日降雨概率及 SHAP 力导向图解释。



***

## 5. 踩过的坑与前车之鉴 (Lessons Learned & Pitfalls to Avoid)

> \[!CAUTION]
> **以下为本项目及机器学习实践中总结的致命雷区，后续开发绝对不要再犯！**



1. **绝对不要在切分数据集之前进行重采样或插补（Catastrophic Data Leakage）**：

* *教训*：Kaggle notebook `hyperparameter-tuning-92-f1-auc-roc.ipynb` 先做了 `resample(replace=True)` 扩充正样本，然后再做 `train_test_split`，直接把包含完全相同样本的行分到了训练集和测试集，得到了虚假的 92% 指标。

* *防范*：**永远先按时间顺序切分 Train / Val / Test**！所有的 Imputer、IQR 截尾边界、One-Hot 列集合、StandardScaler **必须严格只在 Train 集上&#x20;**`fit`，Val/Test 只能做 `transform`！

1. **绝对不要对气象时序数据使用随机洗牌切分（Temporal Leakage）**：

* *教训*：气象是连续时间演化系统。如果使用 `train_test_split(shuffle=True)`，模型会使用 “未来的气压 / 温度” 去预测 “昨天的下雨”，在离线评测中虚高，在真实业务中失效。

* *防范*：必须坚持按 `Date` 进行严格的时序切分（70% 过去历史训练，15% 中期验证，15% 未来测试）。

1. **绝对不要在类别不平衡场景下单看 Accuracy**：

* *教训*：无雨天占 78%，全猜 0 就能有 78% 准确率。

* *防范*：模型评估与调参必须重点看 **PR-AUC、Recall 与 F1-Score**，混淆矩阵中必须关注漏报数（FN）和虚报数（FP）。

1. **绝对不要使用 PCA 等破坏物理可解释性的降维操作**：

* *教训*：Kaggle notebook 盲目对气象变量做 PCA (10)，把物理意义明确的温度、气压变成了 `Col_0`\~`Col_9`，导致后续完全无法利用 SHAP 做气象因果解释。

* *防范*：坚持基于领域知识做物理差分（温差、气压差、湿度差）与周期变换（正余弦月份）。

1. **Windows PowerShell 环境与 Python 执行陷阱**：

* *陷阱 A*：PowerShell 下 `python -m py_compile *.py` 不会自动展开通配符，会报错 `[Errno 22] Invalid argument: '*.py'`。必须使用：



```
Get-ChildItem -Filter *.py | ForEach-Object { .venv\Scripts\python.exe -m py_compile $_.FullName }
```



* *陷阱 B*：运行任何脚本或测试时，务必指明虚拟环境路径 `.venv\Scripts\python.exe`，直接输入 `python` 会调用系统 Python 导致缺失三方库报错。

* *陷阱 C*：进度条（如 `tqdm`）或特殊字符在 Windows 终端默认编码（`cp1252`）下输出可能抛出 `UnicodeEncodeError`，脚本处理文本及写入日志时必须显式指定 `encoding="utf-8"`。



***

## 6. 常用命令速查 (Quick Reference Commands)



```
# 1. 激活虚拟环境
.venv\Scripts\activate

# 2. 语法完整性检查
Get-ChildItem -Filter *.py | ForEach-Object { .venv\Scripts\python.exe -m py_compile $_.FullName }

# 3. 执行端到端自动化冒烟测试 (含管线校验与 7 页面真实渲染)
.venv\Scripts\python.exe tests/test_smoke.py

# 4. 启动 Streamlit 本地服务
streamlit run dashboard.py
```