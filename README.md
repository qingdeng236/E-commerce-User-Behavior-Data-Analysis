# 电商用户行为数据分析

> 1,000 名电商用户、13 个非 ID 属性（含 7 个行为/交易字段）的端到端分析：EDA → 统计检验 → RFM 分层 → 聚类 → 价值评分 → 流失建模。

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Status](https://img.shields.io/badge/Report-脚本生成-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

**数据来源**：[Kaggle - ecommerce-product-recommendation-collaborative](https://www.kaggle.com/datasets/kartikeybartwal/ecommerce-product-recommendation-collaborative)

**数据性质声明**：本数据集为公开的模拟/教学数据（数值特征近似均匀分布，最大绝对偏度 0.0985，IQR 异常值 0 个），不具备真实电商业务分布特征。本项目的价值在于**分析流程与统计纪律**，结论限定在样本内，不外推为行业规律。

---

## 目录结构

```text
电商用户行为数据分析/
├── .gitignore
├── LICENSE
├── README.md                         本文件（由 builders/build_report.py 生成）
├── requirements.txt
├── 项目报告.md                        完整分析报告（脚本生成）
├── 口径说明.md                        口径冻结与禁用表述清单
├── 展示页.html                        静态展示页（builders/build_dashboard.py 生成，单文件自包含）
├── data/
│   └── user_personalized_features.csv 唯一的原始数据，只读
├── scripts/                           项目分析代码
│   ├── config.py                      路径配置（绝对路径，与工作目录无关）
│   ├── ecommerce_analysis.py          基础 EDA + RFM k=4 聚类
│   ├── advanced_analysis.py           统计检验 / 聚类 / 价值评分 / 流失模型
│   └── visualization.py               12 张基础图表（只保存，不弹窗）
├── builders/                          生成与校验代码（json / md / html / ipynb / 长图）
│   ├── combine_charts.py              18 张图拼接长图
│   ├── build_metrics.py               汇总 -> outputs/metrics.json
│   ├── build_report.py                metrics -> README / 项目报告 / 口径说明
│   ├── build_dashboard.py             metrics + 图表 -> 展示页.html
│   ├── build_notebook.py              生成并执行 notebook
│   └── validate.py                    一致性校验 + 禁用词扫描
├── notebook/
│   └── ecommerce_complete_analysis.ipynb  可执行报告（调用脚本，不含重复实现）
├── outputs/
│   ├── all_charts_combined.png        18 图拼接长图
│   ├── metrics.json                   唯一事实源
│   ├── charts/
│   │   ├── chart_01_demographics.png
│   │   ├── chart_02_engagement.png
│   │   ├── chart_03_spending.png
│   │   ├── chart_04_product_preference.png
│   │   ├── chart_05_correlation.png
│   │   ├── chart_06_newsletter.png
│   │   ├── chart_07_segmentation.png
│   │   ├── chart_08_prediction.png
│   │   ├── chart_09_regression.png
│   │   ├── chart_10_interest_behavior.png
│   │   ├── chart_11_income_tier.png
│   │   ├── chart_12_gender_location.png
│   │   ├── advanced_chart_01_hypothesis_testing.png
│   │   ├── advanced_chart_02_rfm_segmentation.png
│   │   ├── advanced_chart_03_clustering_validation.png
│   │   ├── advanced_chart_04_clv_analysis.png
│   │   ├── advanced_chart_05_churn_prediction.png
│   │   └── advanced_chart_06_dashboard.png
│   └── tables/
│       ├── analysis_result.csv
│       ├── rfm_analysis.csv
│       ├── cluster_results.csv
│       ├── clv_analysis.csv
│       ├── hypothesis_test_results.csv
│       ├── chi2_results.csv
│       ├── churn_prediction.csv
│       ├── advanced_analysis_result.csv
│       └── run_stats.json
└── tests/
    └── test_pipeline.py               断言测试
```

---

## 文档导航

| 文档 | 内容 |
| --- | --- |
| `README.md`（本文件） | 项目简介、核心结论速览、目录结构、快速开始、技术栈 |
| `项目报告.md` | 完整分析报告：数据质量、统计检验、卡方、RFM、聚类、价值评分、流失模型、A/B、局限 |
| `口径说明.md` | 口径冻结、禁用表述清单与数字溯源路径 |

---

## 核心结论速览

完整表格与判断见 `项目报告.md`，口径见 `口径说明.md`。

- 5 个业务假设仅 1 个显著（收入→消费，p=0.0075，r²=0.0071，解释力不足 1%）；5 组分类变量卡方检验全部不显著。
- RFM 改为 rank 后五等分（每档 200 人）：高价值 81 人（8.1%）。
- 聚类按轮廓系数取 k=8（0.1055），结构弱且不稳定（ARI 最低 0.365），仅作探索性分群。
- 流失模型测试 AUC：LR 0.4870 / RF 0.5147，接近随机；结论是「无时间维度下结构性不可做」。
- 价值评分 `CLV_Estimate` 与总消费相关系数仅 0.0341，非财务 CLV。

---

## 快速开始

```bash
pip install -r requirements.txt

python scripts/ecommerce_analysis.py   # 基础 EDA + RFM，输出 1 张表
python scripts/advanced_analysis.py    # 检验/聚类/评分/模型，输出 7 张表 + 6 张图
python scripts/visualization.py        # 12 张基础图（只保存，不弹窗）

python builders/combine_charts.py      # 18 张图拼成 1 张长图
python builders/build_metrics.py       # 汇总指标 -> outputs/metrics.json
python builders/build_report.py        # 生成 README / 项目报告 / 口径说明
python builders/build_dashboard.py     # 生成静态展示页 展示页.html
python builders/validate.py            # 一致性校验 + 禁用词扫描
python tests/test_pipeline.py          # 断言测试
```

所有脚本共用 `scripts/config.py` 提供的绝对路径，可在任意工作目录运行；图表统一通过 `matplotlib.use('Agg')` 渲染，只写入 `outputs/charts/`，不会弹窗。

---

## 产出物

| 类型 | 数量 | 位置 |
| --- | --- | --- |
| 图表 | 18 张 | `outputs/charts/` |
| 汇总长图 | 1 张 | `outputs/all_charts_combined.png` |
| 派生表 | 8 张 | `outputs/tables/` |
| 指标事实源 | 1 份 | `outputs/metrics.json` |
| 文档 | 3 份 | `README.md` / `项目报告.md` / `口径说明.md` |
| 展示页 | 1 个 | `展示页.html`（静态，非实时） |

---

## 技术栈

| 层级 | 工具 |
| --- | --- |
| 数据处理 | pandas、numpy |
| 可视化 | matplotlib、seaborn（Agg 后端，无弹窗） |
| 统计 | scipy（t 检验、ANOVA、Mann-Whitney U、卡方、Shapiro-Wilk、Levene） |
| 机器学习 | scikit-learn（K-Means、层次聚类、逻辑回归、随机森林、Pipeline、交叉验证） |
| 图像处理 | Pillow（图表拼接） |
| 工程 | config 路径配置、metrics 单一事实源、validate 一致性校验、pytest 断言 |

---

## License

MIT，见 [LICENSE](LICENSE)。
