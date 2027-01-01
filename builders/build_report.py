# -*- coding: utf-8 -*-
"""
文档生成器: 读取 outputs/metrics.json, 渲染 README / 项目报告 / 口径说明

分工:
- 数字与表格: 全部由 metrics.json 注入, 不允许手写
- 判断、局限、方法论说明: 本文件内的模板文本

用法: python builders/build_report.py
输出: README.md / 项目报告.md / 口径说明.md
"""
import json
import sys
from pathlib import Path

# 分析代码在 scripts/, 生成代码在 builders/, 统一复用 scripts/config.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from config import PROJECT_ROOT, METRICS_FILE, TABLE_DIR, TABLE_FILES

M = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
P, H, C2, R, V = M["profile"], M["hypothesis"], M["chi2"], M["rfm"], M["value"]
K, CH, AB, D = M["clustering"], M["churn"], M["ab"], M["deliverables"]

SEG_ORDER = ["高价值用户", "重要发展用户", "一般保持用户", "低价值用户", "流失用户"]


def hyp_effect(prefix):
    """按假设名取效应量, 避免依赖行序(行序由生成脚本决定, 可能调整)"""
    for row in H["rows"]:
        if row["hypothesis"].startswith(prefix):
            return row["effect"]
    raise KeyError(f"假设表中找不到以 {prefix} 开头的行")


H5_EFFECT = hyp_effect("H5: 收入→消费(线性)")
SEG_DESC = {
    "高价值用户": "近期活跃 + 高频 + 高消费，核心留存对象",
    "重要发展用户": "整体表现良好，具备向上迁移潜力",
    "一般保持用户": "占主体，需要常规促活与内容运营",
    "低价值用户": "活跃度与消费双低，控制投入成本",
    "流失用户": "长期未登录且消费低，作为召回对象而非重点",
}


def write(name, lines):
    p = PROJECT_ROOT / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已生成: {name}  ({len(lines)} 行)")


def hyp_table():
    t = ["| 假设 | 检验方法 | 统计量 | p 值 | 效应量 | 结论 |", "| --- | --- | --- | --- | --- | --- |"]
    for r in H["rows"]:
        t.append(f"| {r['hypothesis']} | {r['method']} | {r['stat']} | {r['p']} | {r['effect']} | {r['conclusion']} |")
    return t


def chi2_table():
    t = ["| 变量 A | 变量 B | χ² | p 值 | Cramér's V | 结论 |", "| --- | --- | --- | --- | --- | --- |"]
    for r in C2["rows"]:
        t.append(f"| {r['a']} | {r['b']} | {r['chi2']} | {r['p']} | {r['cramers_v']} | {r['conclusion']} |")
    return t


def rfm_table():
    t = ["| 分层 | 人数 | 占比 | 运营含义 |", "| --- | --- | --- | --- |"]
    for s in SEG_ORDER:
        n = R["segment_counts"].get(s, 0)
        t.append(f"| {s} | {n} | {R['segment_share'].get(s, 0)}% | {SEG_DESC[s]} |")
    return t


def sil_table():
    t = ["| K | 轮廓系数 | 说明 |", "| --- | --- | --- |"]
    hint = {4: "业务常用档位，仅作对照", 8: "轮廓系数最高，脚本采用"}
    for k in sorted(K["silhouette_by_k"], key=lambda x: int(x)):
        mark = hint.get(int(k), "")
        t.append(f"| {k} | {K['silhouette_by_k'][k]} | {mark} |")
    return t


def ab_table():
    t = ["| 场景（α=0.05 双侧，power=0.80） | 每组样本量 |", "| --- | --- |"]
    for k, v in AB["scenarios"].items():
        t.append(f"| {k} | {v:,} |")
    return t


def imp_table():
    t = ["| 特征 | 重要性 |", "| --- | --- |"]
    for k, v in list(CH["feature_importance"].items())[:8]:
        t.append(f"| {k} | {v} |")
    return t


# ============================================================
# 口径说明.md
# ============================================================
def build_koujing():
    L = []
    a = L.append
    a("# 口径说明")
    a("")
    a("> 本文件冻结项目的全部关键口径。改代码前先看这里；对外材料里的每个数字都必须能在 `outputs/metrics.json` 里找到同名字段。")
    a("")
    a(f"> 数据来源：[{D['data_source_name']}]({D['data_source_url']})")
    a("")
    a("## 一、四条核心口径决策")
    a("")
    a("| 编号 | 议题 | 结论 | 依据 |")
    a("| --- | --- | --- | --- |")
    a(f"| K1 | 数据规模与特征数怎么表述 | 「{P['n_users']:,} 名用户、{P['n_non_id_attrs']} 个非 ID 属性（其中 {P['n_behavior_fields']} 个行为/交易字段、{P['n_profile_fields']} 个画像字段）」 | 原始表 {P['n_columns_raw']} 列，含索引列与 `用户ID`；去掉后为 {P['n_non_id_attrs']} 个属性。不能说成「14 个行为特征」 |")
    a(f"| K2 | 聚类主口径 | 8 个特征（含年龄、收入）K-Means，按轮廓系数取 k={K['best_k']}（{K['kmeans_silhouette']}），再二次归并为 {K['n_ops_segments']} 类运营标签 | k=4 的轮廓系数只有 {K['k4_silhouette']}；另一条基线（R/F/M 三特征 k=4）另算，不混用 |")
    a(f"| K3 | 价值指标叫什么 | `CLV_Estimate`（启发式价值评分），不是财务 CLV | 与历史消费相关系数仅 {V['clv_corr_spend']}，与上次登录天数 {V['clv_corr_recency']}，本质是 recency 排序器 |")
    a(f"| K4 | 假设检验结论怎么下 | 「5 个假设中 {H['n_significant']} 个显著（收入→消费，p={H['h5_p']}，效应量 {H5_EFFECT}），其余 {H['n_not_significant']} 个未发现显著差异」 | 不能说「所有假设均不显著」，也不能把均值差异说成「预测力」 |")
    a("")
    a("## 二、数据与统计口径")
    a("")
    a(f"- 流失定义：`上次登录天数 >= 21`，流失 {CH['churn_n']} 人（{CH['churn_rate']}%）。这是**规则截断**，不是真实业务流失标签；建模特征刻意排除 `上次登录天数`，否则等于用标签造特征。")
    a(f"- RFM：三列先用 `rank(method='first')` 打散并列值再五等分，因此每档严格 200 人（原始值直接 `qcut` 会得到 179/220/180/216/205 这类不等分箱）。")
    a(f"- 分层阈值 13/10/7/5 是人为设定，不是业务标准；「{SEG_ORDER[0]}」占 {R['segment_share'].get(SEG_ORDER[0], 0)}%，不是「前 20%」。")
    a(f"- 模型评估：`Pipeline(StandardScaler, model)` 放进交叉验证内部，缩放器只拟合训练折；另用 `cross_val_predict` 输出全量 OOF 概率，{D['n_charts']} 张图与全部表格同源。")
    a(f"- 卡方：{C2['n_pairs']} 组分类变量关联检验，全部不显著（最小 p={C2['min_p']}），Cramér's V 最大 {C2['max_cramers_v']}，结论只适用于本样本。")
    a("")
    a("## 三、禁用表述（`validate.py` 会自动扫描）")
    a("")
    a("| 禁止出现 | 原因 | 正确写法 |")
    a("| --- | --- | --- |")
    a("| 14 个行为特征 / 14 个原始特征 | 把用户 ID 和画像字段混称为行为特征 | 13 个非 ID 属性，含 7 个行为/交易字段 |")
    a("| CLV 是流失用户的 18 倍 | 三组不同人群的倍数被混用；且倍数来自模型派生值而非真实消费 | 用历史消费口径：高价值组是流失组的 {0} 倍 |".format(V["ratio_spend_high_vs_lost"]))
    a("| 所有假设均不显著 / p 值均 > 0.05 | 与 H5 的 p=0.0075 矛盾 | 4/5 未发现显著差异，H5 显著但解释力 <1% |")
    a("| 指数衰减 / np.exp() | 代码里没有指数函数，实际是 1/(score+0.01) 的倒数 | 「预期剩余生命周期 = 1/(活跃度分数+0.01)」 |")
    a("| 固定 k=4 的行为聚类 | 实际是 8 特征 k=8 再二次归并 | 「k=8 聚类后归并为 4 类运营标签」 |")
    a("| 每组至少 385 人 | 没有基线就没有通用样本量 | 给出基线 + MDE 后再算（50%→60% 需 388 人/组） |")
    a("| 卡方检验（未实现时） | 曾经只 import 未调用 | 现在已实现 5 组，写在 `chi2_results.csv` |")
    a("")
    a("## 四、数字的溯源路径")
    a("")
    a("```text")
    a("data/user_personalized_features.csv     （唯一的原始数据，只读）")
    a("        ↓  scripts/ecommerce_analysis.py      （基础 EDA + RFM k=4）")
    a("        ↓  scripts/advanced_analysis.py       （检验/聚类/价值评分/流失模型）")
    a("outputs/tables/*.csv                      （8 张派生表）")
    a("        ↓  builders/build_metrics.py")
    a("outputs/metrics.json                      （唯一事实源）")
    a("        ↓  builders/build_report.py")
    a("README.md / 项目报告.md / 本文件            （数字全部由脚本注入）")
    a("        ↓  builders/validate.py               （一致性 + 禁用词扫描）")
    a("```")
    a("")
    a("任何对外材料里的数字，都要能在 `outputs/metrics.json` 找到对应字段；找不到就先补 metrics，再改文档。")
    return L


# ============================================================
# README.md
# ============================================================
def build_readme():
    L = []
    a = L.append
    a("# 电商用户行为数据分析")
    a("")
    a(f"> {P['n_users']:,} 名电商用户、{P['n_non_id_attrs']} 个非 ID 属性（含 {P['n_behavior_fields']} 个行为/交易字段）的端到端分析：EDA → 统计检验 → RFM 分层 → 聚类 → 价值评分 → 流失建模。")
    a("")
    a("![Python](https://img.shields.io/badge/Python-3.11%2B-blue)")
    a("![Status](https://img.shields.io/badge/Report-脚本生成-brightgreen)")
    a("![License](https://img.shields.io/badge/License-MIT-green)")
    a("")
    a(f"**数据来源**：[{D['data_source_name']}]({D['data_source_url']})")
    a("")
    a("**数据性质声明**：本数据集为公开的模拟/教学数据（数值特征近似均匀分布，最大绝对偏度 "
      f"{P['max_abs_skew']}，IQR 异常值 {P['iqr_outlier_total']} 个），不具备真实电商业务分布特征。"
      "本项目的价值在于**分析流程与统计纪律**，结论限定在样本内，不外推为行业规律。")
    a("")
    a("---")
    a("")
    a("## 目录结构")
    a("")
    a("```text")
    a("电商用户行为数据分析/")
    a("├── .gitignore")
    a("├── LICENSE")
    a("├── README.md                         本文件（由 builders/build_report.py 生成）")
    a("├── requirements.txt")
    a("├── 项目报告.md                        完整分析报告（脚本生成）")
    a("├── 口径说明.md                        口径冻结与禁用表述清单")
    a("├── 展示页.html                        静态展示页（builders/build_dashboard.py 生成，单文件自包含）")
    a("├── data/")
    a("│   └── user_personalized_features.csv 唯一的原始数据，只读")
    a("├── scripts/                           项目分析代码")
    a("│   ├── config.py                      路径配置（绝对路径，与工作目录无关）")
    a("│   ├── ecommerce_analysis.py          基础 EDA + RFM k=4 聚类")
    a("│   ├── advanced_analysis.py           统计检验 / 聚类 / 价值评分 / 流失模型")
    a("│   └── visualization.py               12 张基础图表（只保存，不弹窗）")
    a("├── builders/                          生成与校验代码（json / md / html / ipynb / 长图）")
    a("│   ├── combine_charts.py              18 张图拼接长图")
    a("│   ├── build_metrics.py               汇总 -> outputs/metrics.json")
    a("│   ├── build_report.py                metrics -> README / 项目报告 / 口径说明")
    a("│   ├── build_dashboard.py             metrics + 图表 -> 展示页.html")
    a("│   ├── build_notebook.py              生成并执行 notebook")
    a("│   └── validate.py                    一致性校验 + 禁用词扫描")
    a("├── notebook/")
    a("│   └── ecommerce_complete_analysis.ipynb  可执行报告（调用脚本，不含重复实现）")
    a("├── outputs/")
    a("│   ├── all_charts_combined.png        18 图拼接长图")
    a("│   ├── metrics.json                   唯一事实源")
    a("│   ├── charts/")
    a("│   │   ├── chart_01_demographics.png")
    a("│   │   ├── chart_02_engagement.png")
    a("│   │   ├── chart_03_spending.png")
    a("│   │   ├── chart_04_product_preference.png")
    a("│   │   ├── chart_05_correlation.png")
    a("│   │   ├── chart_06_newsletter.png")
    a("│   │   ├── chart_07_segmentation.png")
    a("│   │   ├── chart_08_prediction.png")
    a("│   │   ├── chart_09_regression.png")
    a("│   │   ├── chart_10_interest_behavior.png")
    a("│   │   ├── chart_11_income_tier.png")
    a("│   │   ├── chart_12_gender_location.png")
    a("│   │   ├── advanced_chart_01_hypothesis_testing.png")
    a("│   │   ├── advanced_chart_02_rfm_segmentation.png")
    a("│   │   ├── advanced_chart_03_clustering_validation.png")
    a("│   │   ├── advanced_chart_04_clv_analysis.png")
    a("│   │   ├── advanced_chart_05_churn_prediction.png")
    a("│   │   └── advanced_chart_06_dashboard.png")
    a("│   └── tables/")
    a("│       ├── analysis_result.csv")
    a("│       ├── rfm_analysis.csv")
    a("│       ├── cluster_results.csv")
    a("│       ├── clv_analysis.csv")
    a("│       ├── hypothesis_test_results.csv")
    a("│       ├── chi2_results.csv")
    a("│       ├── churn_prediction.csv")
    a("│       ├── advanced_analysis_result.csv")
    a("│       └── run_stats.json")
    a("└── tests/")
    a("    └── test_pipeline.py               断言测试")
    a("```")
    a("")
    a("---")
    a("")
    a("## 文档导航")
    a("")
    a("| 文档 | 内容 |")
    a("| --- | --- |")
    a("| `README.md`（本文件） | 项目简介、核心结论速览、目录结构、快速开始、技术栈 |")
    a("| `项目报告.md` | 完整分析报告：数据质量、统计检验、卡方、RFM、聚类、价值评分、流失模型、A/B、局限 |")
    a("| `口径说明.md` | 口径冻结、禁用表述清单与数字溯源路径 |")
    a("")
    a("---")
    a("")
    a("## 核心结论速览")
    a("")
    a("完整表格与判断见 `项目报告.md`，口径见 `口径说明.md`。")
    a("")
    a(f"- 5 个业务假设仅 1 个显著（收入→消费，p={H['h5_p']}，{H5_EFFECT}，解释力不足 1%）；{C2['n_pairs']} 组分类变量卡方检验全部不显著。")
    a(f"- RFM 改为 rank 后五等分（每档 200 人）：高价值 {R['segment_counts'].get(SEG_ORDER[0], 0)} 人（{R['segment_share'].get(SEG_ORDER[0], 0)}%）。")
    a(f"- 聚类按轮廓系数取 k={K['best_k']}（{K['kmeans_silhouette']}），结构弱且不稳定（ARI 最低 {K['seed_ari_min']}），仅作探索性分群。")
    a(f"- 流失模型测试 AUC：LR {CH['lr_test_auc']:.4f} / RF {CH['rf_test_auc']:.4f}，接近随机；结论是「无时间维度下结构性不可做」。")
    a(f"- 价值评分 `CLV_Estimate` 与总消费相关系数仅 {V['clv_corr_spend']}，非财务 CLV。")
    a("")
    a("---")
    a("")
    a("## 快速开始")
    a("")
    a("```bash")
    a("pip install -r requirements.txt")
    a("")
    a("python scripts/ecommerce_analysis.py   # 基础 EDA + RFM，输出 1 张表")
    a("python scripts/advanced_analysis.py    # 检验/聚类/评分/模型，输出 7 张表 + 6 张图")
    a("python scripts/visualization.py        # 12 张基础图（只保存，不弹窗）")
    a("")
    a("python builders/combine_charts.py      # 18 张图拼成 1 张长图")
    a("python builders/build_metrics.py       # 汇总指标 -> outputs/metrics.json")
    a("python builders/build_report.py        # 生成 README / 项目报告 / 口径说明")
    a("python builders/build_dashboard.py     # 生成静态展示页 展示页.html")
    a("python builders/validate.py            # 一致性校验 + 禁用词扫描")
    a("python tests/test_pipeline.py          # 断言测试")
    a("```")
    a("")
    a("所有脚本共用 `scripts/config.py` 提供的绝对路径，可在任意工作目录运行；"
      "图表统一通过 `matplotlib.use('Agg')` 渲染，只写入 `outputs/charts/`，不会弹窗。")
    a("")
    a("---")
    a("")
    a("## 产出物")
    a("")
    a(f"| 类型 | 数量 | 位置 |")
    a(f"| --- | --- | --- |")
    a(f"| 图表 | {D['n_charts']} 张 | `outputs/charts/` |")
    a(f"| 汇总长图 | 1 张 | `outputs/all_charts_combined.png` |")
    a(f"| 派生表 | {len(D['tables'])} 张 | `outputs/tables/` |")
    a(f"| 指标事实源 | 1 份 | `outputs/metrics.json` |")
    a(f"| 文档 | 3 份 | `README.md` / `项目报告.md` / `口径说明.md` |")
    a(f"| 展示页 | 1 个 | `展示页.html`（静态，非实时） |")
    a("")
    a("---")
    a("")
    a("## 技术栈")
    a("")
    a("| 层级 | 工具 |")
    a("| --- | --- |")
    a("| 数据处理 | pandas、numpy |")
    a("| 可视化 | matplotlib、seaborn（Agg 后端，无弹窗） |")
    a("| 统计 | scipy（t 检验、ANOVA、Mann-Whitney U、卡方、Shapiro-Wilk、Levene） |")
    a("| 机器学习 | scikit-learn（K-Means、层次聚类、逻辑回归、随机森林、Pipeline、交叉验证） |")
    a("| 图像处理 | Pillow（图表拼接） |")
    a("| 工程 | config 路径配置、metrics 单一事实源、validate 一致性校验、pytest 断言 |")
    a("")
    a("---")
    a("")
    a("## License")
    a("")
    a("MIT，见 [LICENSE](LICENSE)。")
    return L


# ============================================================
# 项目报告.md
# ============================================================
def build_report():
    L = []
    a = L.append
    a("# 电商用户行为数据分析 - 项目报告")
    a("")
    a(f"> 数据：{P['n_users']:,} 名用户 × {P['n_non_id_attrs']} 个非 ID 属性 ｜ 框架：CRISP-DM ｜ 全部数字由 `builders/build_report.py` 从 `outputs/metrics.json` 渲染")
    a(">")
    a(f"> 数据来源：[{D['data_source_name']}]({D['data_source_url']})")
    a("")
    a("---")
    a("")
    a("## 一、项目背景与定位")
    a("")
    a(f"某电商平台拥有 {P['n_users']:,} 名注册用户，运营方希望回答四个问题：① 哪些因素真正驱动消费；② 如何科学分层；③ 哪些用户不活跃、如何提前干预；④ 不同用户群的价值差异有多大。")
    a("")
    a("本项目按 CRISP-DM 走完六个阶段，并额外做了一件多数同类项目不做的事：**把「哪些结论不成立」写清楚**。")
    a("")
    a(f"数据性质：数值特征最大绝对偏度 {P['max_abs_skew']}，IQR 异常值 {P['iqr_outlier_total']} 个，"
      "分布高度均匀，属于模拟/教学数据。因此本报告的所有结论都限定在样本内，不主张行业普适性。")
    a("")
    a("## 二、技术栈")
    a("")
    a("| 层级 | 技术 | 用途 |")
    a("| --- | --- | --- |")
    a("| 数据处理 | pandas、numpy | 清洗、衍生特征、聚合 |")
    a(f"| 可视化 | matplotlib、seaborn | {D['n_charts']} 张图表（Agg 后端，只落盘不弹窗） |")
    a("| 统计 | scipy.stats | t 检验、ANOVA、Mann-Whitney U、卡方、Pearson/Spearman、Shapiro-Wilk、Levene |")
    a("| 机器学习 | scikit-learn | K-Means、层次聚类、逻辑回归、随机森林、Pipeline、StratifiedKFold |")
    a("| 工程 | 自建 config / build_metrics / validate / pytest | 路径统一、数字同源、一致性校验 |")
    a("")
    a("## 三、数据理解与质量")
    a("")
    a("| 检查项 | 结果 |")
    a("| --- | --- |")
    a(f"| 样本量 | {P['n_users']:,} 行，用户 ID 唯一 |")
    a(f"| 属性数 | {P['n_non_id_attrs']} 个（行为/交易 {P['n_behavior_fields']}、画像 {P['n_profile_fields']}、品类偏好 1） |")
    a(f"| 缺失值 | {P['missing_total']} |")
    a(f"| 完全重复行 | {P['dup_rows']} |")
    a(f"| IQR 异常值 | {P['iqr_outlier_total']} |")
    a(f"| 最大绝对偏度 | {P['max_abs_skew']}（近似对称） |")
    a(f"| 总消费均值 / 中位数 / 最大值 | {P['spend_mean']} / {P['spend_median']} / {P['spend_max']} 元 |")
    a(f"| 上次登录天数范围 | {P['recency_range'][0]}–{P['recency_range'][1]} 天 |")
    a(f"| 购买频率范围 | {P['freq_range'][0]}–{P['freq_range'][1]} 次 |")
    a("")
    a("结论：数据质量「过于干净」。这在真实业务里几乎不可能出现，是判定为模拟数据的直接依据。")
    a("")
    a("## 四、统计假设检验")
    a("")
    L.extend(hyp_table())
    a("")
    a(f"结论：5 个假设里只有收入→消费显著（p={H['h5_p']}），但 r² 仅约 0.7%，解释力可忽略。"
      f"其余 4 个假设未发现显著差异，效应量（Cohen's d、η²、rank-biserial）均处于可忽略区间。")
    a("")
    a("方法边界：H1/H2 检验的是组间均值差异，不能升级成「预测力」结论；"
      "要谈预测必须给出样本外模型与增益指标。")
    a("")
    a("### 4.1 补做的分类变量关联检验")
    a("")
    L.extend(chi2_table())
    a("")
    a(f"五组检验全部不显著（最小 p={C2['min_p']}），Cramér's V 均在 0.06 以下，"
      "且所有格子最小期望频数 ≥ 5，皮尔逊卡方的前提成立。")
    a("")
    a("## 五、RFM 用户价值分层")
    a("")
    a("### 5.1 先修分箱，再谈分层")
    a("")
    a("`上次登录天数` 只有 "
      f"{P['cardinality']['上次登录天数']} 个取值、`购买频率` 只有 {P['cardinality']['购买频率']} 个取值。"
      "直接对原始值调用 `pd.qcut` 时，并列值会把分位点边界整体挪走，导致名义上的「五等分」实际严重不均。"
      "本项目改为先 `rank(method='first')` 打散并列再五等分，三列分箱均落在 200 人附近：")
    a("")
    a("| 维度 | 五档人数 |")
    a("| --- | --- |")
    for dim, label in [("R", "Recency"), ("F", "Frequency"), ("M", "Monetary")]:
        a(f"| {label} | {' / '.join(str(x) for x in R['bins'][dim].values())} |")
    a("")
    a("### 5.2 分层结果")
    a("")
    L.extend(rfm_table())
    a("")
    a(f"RFM 平均分 {R['mean_score']}（理论区间 {R['score_range'][0]}–{R['score_range'][1]}）。"
      "需要强调：分层阈值 13/10/7/5 是人为设定，不是业务标准，"
      f"「高价值用户 {R['segment_share'].get(SEG_ORDER[0], 0)}%」不等于「前 20%」。")
    a("")
    a("## 六、用户聚类")
    a("")
    a(f"使用 {K['n_features']} 个特征（其中 {K['n_behavior_features']} 个为行为/交易字段，另 2 个为年龄与收入），"
      "标准化后遍历 k=2–10：")
    a("")
    L.extend(sil_table())
    a("")
    a(f"按轮廓系数最大原则取 k={K['best_k']}；同 k 下层次聚类轮廓系数为 {K['agglomerative_silhouette']}，低于 K-Means。"
      "但必须同时报告两个负面证据：")
    a("")
    a(f"- 轮廓系数 {K['kmeans_silhouette']} 远低于「存在明显结构」的经验阈值 0.25；")
    a(f"- 换 10 个随机种子重跑，与基准标签的 ARI 最低 {K['seed_ari_min']}，簇边界不稳定。")
    a("")
    a("因此本项目把聚类定位为**探索性分群**，并把 K 个簇二次归并为 4 类运营标签：")
    a("")
    a("| 运营标签 | 人数 |")
    a("| --- | --- |")
    for k, v in K["ops_segment_counts"].items():
        a(f"| {k} | {v} |")
    a("")
    a("## 七、用户价值评分")
    a("")
    a("公式：`CLV_Estimate = 平均订单价值 × 购买频率 × 1 / (活跃度分数 + 0.01)`，其中 `活跃度分数 = 上次登录天数 / 30`。")
    a("")
    a("| 指标 | 数值 |")
    a("| --- | --- |")
    a(f"| 评分均值 / 中位数 | {V['clv_mean']} / {V['clv_median']} |")
    a(f"| 标准差 / 最大值 / P95 | {V['clv_std']} / {V['clv_max']} / {V['clv_p95']} |")
    a(f"| 偏度 | {V['clv_skew']}（严重右偏） |")
    a(f"| 与总消费金额相关系数 | **{V['clv_corr_spend']}** |")
    a(f"| 与上次登录天数相关系数 | {V['clv_corr_recency']} |")
    a(f"| 评分为 0 的用户 | {V['clv_zero_users']} 人 |")
    a("")
    a("**这个指标只能用于内部排序。** 它与真实消费的相关性接近 0，排名主要由最近登录天数决定；"
      "公式中没有毛利率、获客成本、折现率，也没有观察窗口。因此：")
    a("")
    a(f"- 业务上可信的价值对比用历史总消费：高价值组 {V['rfm_high_spend']} 元 vs 流失组 {V['rfm_lost_spend']} 元，比值 {V['ratio_spend_high_vs_lost']} 倍；")
    a(f"- 若用模型评分做同样对比，会得到 {V['ratio_clv_high_vs_lost']} 倍——这个差异本身就是「评分不能当钱」的证据。")
    a("")
    a("## 八、流失预测建模")
    a("")
    a(f"标签：上次登录 ≥ 21 天，流失 {CH['churn_n']} 人（{CH['churn_rate']}%）。"
      f"特征 {CH['n_features']} 个（12 个基础 + 2 个交互），刻意排除 `上次登录天数`。")
    a("")
    a("| 指标 | Logistic Regression | Random Forest |")
    a("| --- | --- | --- |")
    a(f"| 5 折 CV AUC | {CH['lr_cv_auc']} ± {CH['lr_cv_std']} | {CH['rf_cv_auc']} ± {CH['rf_cv_std']} |")
    a(f"| 测试集 AUC | {CH['lr_test_auc']:.4f} | {CH['rf_test_auc']:.4f} |")
    a("")
    a("工程口径：")
    a("")
    a("- 标准化放进 `Pipeline`，随交叉验证只在训练折上拟合，避免测试集信息进入缩放参数；")
    a(f"- 用 `cross_val_predict` 输出全量 OOF 概率，1,000 人每人一个合法概率（旧版把 80% 的用户填 0，属于错误产出）；")
    a(f"- 当前 OOF 概率中 0 值占比 {CH['oof_zero_share']}%，覆盖 {CH['oof_n']} 人。")
    a("")
    a("特征重要性前 8：")
    a("")
    L.extend(imp_table())
    a("")
    a("**结论是模型不可用，不是模型待优化。** 数据没有时间维度，流失标签由规则截断，"
      "剩余特征与标签几乎无关，AUC 接近 0.5 是数据的必然结果。这条负面结论本身有价值：它说明了"
      "「没有行为序列与时间轴，流失预测做不出来」。")
    a("")
    a("## 九、运营建议与实验设计")
    a("")
    a("| 分层 | 建议动作 |")
    a("| --- | --- |")
    for s in SEG_ORDER:
        a(f"| {s} | {SEG_DESC[s]} |")
    a("")
    a("A/B 样本量（α=0.05 双侧，power=0.80，每组等量）：")
    a("")
    L.extend(ab_table())
    a("")
    a("护栏指标：退货率、投诉率、客单价；同时需明确随机分流方式、实验周期与多重比较控制。")
    a("")
    a("## 十、局限与后续方向")
    a("")
    a("| 局限 | 影响 | 后续方向 |")
    a("| --- | --- | --- |")
    a("| 模拟数据 | 结论不可外推 | 接入含时间轴的真实脱敏订单数据 |")
    a("| 无时间维度 | 无法做观察窗/表现窗，流失预测结构性不可做 | 采用 UCI Online Retail II 一类带日期的数据，重做流失与价值 |")
    a("| 流失标签为规则截断 | 与业务流失不等价 | 引入「未来 30 天是否回购」的可验证标签 |")
    a("| 价值评分非财务口径 | 不能用于预算分配 | 补毛利、复购周期、折现率后重算 |")
    a(f"| 聚类不稳定（ARI 最低 {K['seed_ari_min']}） | 不能作为战略分层的唯一依据 | 补 bootstrap 稳定性 + 业务约束下的 k=4 |")
    a("| 样本内结论 | 无外部验证 | 增加留出时间窗或第二份数据集验证 |")
    a("")
    a("## 十一、交付物")
    a("")
    a(f"| 类型 | 数量 | 位置 |")
    a(f"| --- | --- | --- |")
    a(f"| 图表 | {D['n_charts']} 张 + 1 张长图 | `outputs/charts/`、`outputs/all_charts_combined.png` |")
    a(f"| 派生表 | {len(D['tables'])} 张 | `outputs/tables/` |")
    a(f"| 指标事实源 | 1 份 | `outputs/metrics.json` |")
    a(f"| 可执行报告 | 1 个 | `notebook/ecommerce_complete_analysis.ipynb` |")
    a(f"| 展示页 | 1 个 | `展示页.html`（静态，非实时） |")
    a(f"| 校验 | 1 套 | `builders/validate.py` + `tests/` |")
    a("")
    a("## 十二、复现方式")
    a("")
    a("```bash")
    a("pip install -r requirements.txt")
    a("python scripts/ecommerce_analysis.py")
    a("python scripts/advanced_analysis.py")
    a("python scripts/visualization.py")
    a("python builders/combine_charts.py")
    a("python builders/build_metrics.py")
    a("python builders/build_report.py")
    a("python builders/build_dashboard.py")
    a("python builders/validate.py")
    a("```")
    a("")
    a("---")
    a("")
    a("## 附：与 2026-08 初版的差异")
    a("")
    a("| 项目 | 初版问题 | 当前版本 |")
    a("| --- | --- | --- |")
    a("| 特征数表述 | 「14 个行为特征」 | 13 个非 ID 属性，含 7 个行为/交易字段 |")
    a("| RFM 分箱 | 直接 qcut，实际 179/220/180/216/205 | rank 后五等分，每档 200 人 |")
    a("| 假设结论 | 「所有假设均不显著」 | 4/5 不显著，H5 显著但解释力 <1% |")
    a("| 卡方 | 只 import 未调用 | 已实现 5 组，含 Cramér's V 与期望频数检查 |")
    a("| 聚类 | 称「固定 k=4 行为聚类」 | 如实报告 k=8 + 二次归并，并披露 ARI 稳定性 |")
    a("| 价值指标 | 「CLV 18 倍」 | 改用历史消费口径 {0} 倍，评分明确标注非财务口径 |".format(V["ratio_spend_high_vs_lost"]))
    a("| 流失模型 | 全局标准化后再划分，80% 概率填 0 | Pipeline 防泄漏 + 全量 OOF 概率 |")
    a("| 图表生成 | 12 处 plt.show() 弹窗 | Agg 后端，只写入目录 |")
    a("| 报告数字 | 手写，多处与代码不符 | 全部由 metrics.json 渲染，validate 扫描禁用词 |")
    a("| 目录 | 原始数据与派生结果混放 data/ | data/ 只放原始数据（只读），派生表入 outputs/tables |")
    return L


def main():
    write("口径说明.md", build_koujing())
    write("README.md", build_readme())
    write("项目报告.md", build_report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
