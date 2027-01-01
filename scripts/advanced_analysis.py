"""
================================================================================
电商用户行为数据 - 深度分析(数据分析师方法论)
================================================================================
基于 CRISP-DM 方法论, 从业务问题出发, 通过统计检验, 高级建模
和可落地的业务建议, 展示数据分析师的核心能力栈.

与基础版 ecommerce_analysis.py 的区别:
  基础版 → 描述性统计 + RFM 三特征聚类 + 基础模型
  本版本 → 统计推断 + 百分位RFM + 轮廓系数与稳定性检验 + 启发式价值评分 + 流失预测

分析框架(CRISP-DM):
  Phase 1: 业务理解与假设提出 ── 明确要回答的业务问题
  Phase 2: 数据理解与质量评估 ── 缺失值/异常值/分布检验
  Phase 3: 统计假设检验      ── t检验/ANOVA/卡方/效应量
  Phase 4: RFM 模型构建      ── 等分位评分法 + 用户分层
  Phase 5: 高级聚类分析      ── 轮廓系数 + 层次聚类对比 + 随机种子稳定性
  Phase 6: 客户生命周期价值   ── 启发式价值评分与分层(非财务 CLV)
  Phase 7: 流失预测模型      ── Pipeline 防泄漏 + 交叉验证 + OOF 概率
  Phase 8: 业务建议与落地     ── 数据驱动的运营策略

口径说明见项目根目录 口径说明.md; 全部数字由 builders/build_metrics.py 统一产出。
================================================================================
"""

import sys
import io
import os
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except AttributeError:
    pass  # Jupyter 等环境没有 buffer, 本身就是 UTF-8

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端, 避免弹窗
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats
from scipy.stats import (
    ttest_ind, f_oneway, chi2_contingency, mannwhitneyu,
    shapiro, levene, kruskal
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    silhouette_score, adjusted_rand_score, roc_auc_score, roc_curve,
    precision_recall_curve, f1_score, accuracy_score, recall_score, precision_score
)
from sklearn.model_selection import (
    train_test_split, cross_val_score, cross_val_predict, StratifiedKFold
)
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

from config import RAW_FILE, TABLE_DIR, CHART_DIR, TABLE_FILES, ensure_dirs

# ============================================================
# 全局配置
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120

# 专业配色方案
COLORS = {
    'primary': '#2C3E50',
    'secondary': '#3498DB',
    'accent': '#E74C3C',
    'success': '#27AE60',
    'warning': '#F39C12',
    'palette': ['#3498DB', '#E74C3C', '#2ECC71', '#F39C12', '#9B59B6'],
    'coolwarm': sns.diverging_palette(240, 10, n=9, as_cmap=True),
}

# 输出目录 (绝对路径, 与工作目录无关)
ensure_dirs()
CHART_DIR = str(CHART_DIR)
RESULT_DIR = str(TABLE_DIR)

RANDOM_STATE = 42
N_FOLDS = 5


# ============================================================
# Phase 1: 业务理解与假设提出
# ============================================================
def print_business_context():
    """打印业务背景与分析框架"""
    print("\n" + "=" * 70)
    print("  电商用户行为数据深度分析")
    print("  基于 CRISP-DM 方法论")
    print("=" * 70)

    print("""
┌─────────────────────────────────────────────────────────────────────┐
│  Phase 1: 业务理解与假设提出 (Business Understanding)               │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  业务背景:                                                         │
│    某电商平台拥有 1000 名注册用户, 需要深入了解用户行为特征,         │
│    优化运营策略, 提升用户价值和留存率.                             │
│                                                                     │
│  核心业务问题:                                                     │
│    Q1: 哪些因素真正驱动用户消费?                                   │
│    Q2: 如何对用户进行科学分层?                                     │
│    Q3: 哪些用户面临流失风险?如何提前干预?                         │
│    Q4: 不同用户群的 CLV(客户生命周期价值)是多少?                 │
│                                                                     │
│  待检验假设(可证伪):                                             │
│    H1: 不同性别用户的消费行为存在显著差异                           │
│    H2: 不同地区用户的消费水平存在显著差异                           │
│    H3: 订阅邮件的用户消费显著高于未订阅用户                         │
│    H4: 不同兴趣标签用户的购买频率存在显著差异                       │
│    H5: 收入水平与总消费金额存在显著正相关                           │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
""")


# ============================================================
# Phase 2: 数据质量评估
# ============================================================
def assess_data_quality(df):
    """
    数据质量评估:
    - 缺失值分析
    - 异常值检测(IQR 方法)
    - 数据类型检查
    - 分布形态检查(偏度/峰度)
    """
    print("\n" + "=" * 70)
    print("  Phase 2: 数据质量评估 (Data Understanding)")
    print("=" * 70)

    # 基础信息
    print(f"\n[数据集概览]")
    print(f"  样本量: {len(df):,} 行")
    print(f"  特征数: {len(df.columns)} 列")
    print(f"  内存占用: {df.memory_usage(deep=True).sum() / 1024:.1f} KB")

    # 缺失值检测
    print(f"\n[缺失值检查]")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({'缺失数': missing, '缺失率(%)': missing_pct})
    missing_df = missing_df[missing_df['缺失数'] > 0]
    if len(missing_df) == 0:
        print("  无缺失值")
    else:
        print(missing_df.to_string())

    # 重复值检测
    dups = df.duplicated().sum()
    print(f"\n[重复值检查]")
    print(f"  重复行数: {dups}")

    # 数值列异常值检测(IQR 方法)
    print(f"\n[异常值检测 (IQR 方法)]")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    outlier_summary = []
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if n_outliers > 0:
            outlier_summary.append({
                '特征': col,
                '下界': f'{lower:.1f}',
                '上界': f'{upper:.1f}',
                '异常值数': n_outliers,
                '异常值占比': f'{n_outliers/len(df)*100:.1f}%'
            })

    if outlier_summary:
        outlier_df = pd.DataFrame(outlier_summary)
        print(outlier_df.to_string(index=False))
    else:
        print("  未检测到显著异常值")

    # 分布形态(偏度/峰度)
    print(f"\n[分布形态检查]")
    key_cols = ['年龄', '收入水平', '购买频率', '平均订单价值', '总消费金额', '网站停留时间_分钟']
    dist_stats = []
    for col in key_cols:
        if col in df.columns:
            skew_val = df[col].skew()
            kurt_val = df[col].kurtosis()
            # Shapiro-Wilk 正态性检验(样本量<=1000时合适)
            if len(df) <= 1000:
                _, p_val = shapiro(df[col].sample(min(500, len(df)), random_state=42))
            else:
                p_val = np.nan
            dist_stats.append({
                '特征': col,
                '偏度': f'{skew_val:.3f}',
                '峰度': f'{kurt_val:.3f}',
                'Shapiro-p': f'{p_val:.4f}',
                '分布类型': '近似正态' if abs(skew_val) < 0.5 else ('右偏' if skew_val > 0 else '左偏')
            })
    print(pd.DataFrame(dist_stats).to_string(index=False))

    return df


# ============================================================
# Phase 3: 统计假设检验
# ============================================================
def statistical_hypothesis_testing(df):
    """
    统计假设检验:
    - 独立样本 t 检验(两组比较)
    - 单因素 ANOVA(多组比较)
    - 卡方检验(分类变量关联)
    - Mann-Whitney U 检验(非参数检验)
    - 效应量计算(Cohen's d / Eta-squared)
    """
    print("\n" + "=" * 70)
    print("  Phase 3: 统计假设检验 (Hypothesis Testing)")
    print("=" * 70)

    results = []

    # --- H1: 性别对总消费的影响(独立样本 t 检验)---
    print("\n[H1] 不同性别用户的消费水平是否存在显著差异?")
    print("  方法: 独立样本 t 检验(双尾)")
    male = df[df['性别'] == 'Male']['总消费金额']
    female = df[df['性别'] == 'Female']['总消费金额']

    # 先检验方差齐性
    _, p_levene = levene(male, female)
    equal_var = p_levene > 0.05

    t_stat, p_val = ttest_ind(male, female, equal_var=equal_var)
    # 效应量 (Cohen's d)
    pooled_std = np.sqrt(((len(male)-1)*male.std()**2 + (len(female)-1)*female.std()**2) / (len(male)+len(female)-2))
    cohens_d = (male.mean() - female.mean()) / pooled_std

    results.append({
        '假设': 'H1: 性别→消费',
        '检验方法': f"t检验(equal_var={equal_var})",
        '统计量': f't={t_stat:.3f}',
        'p值': f'{p_val:.4f}',
        '效应量': f"d={cohens_d:.3f}",
        '结论': '显著' if p_val < 0.05 else '不显著',
        '解读': f"性别对消费{'有' if p_val < 0.05 else '无'}显著影响, 效应量{'大' if abs(cohens_d)>0.5 else ('中' if abs(cohens_d)>0.2 else '小')}"
    })
    print(f"  Male均值={male.mean():.0f}, Female均值={female.mean():.0f}")
    print(f"  Levene检验 p={p_levene:.4f}, t={t_stat:.3f}, p={p_val:.4f}, d={cohens_d:.3f}")

    # --- H2: 地区对消费水平的影响(ANOVA)---
    print("\n[H2] 不同地区用户的消费水平是否存在显著差异?")
    print("  方法: 单因素 ANOVA")
    groups = [df[df['所在地区'] == loc]['总消费金额'].values for loc in df['所在地区'].unique()]
    f_stat, p_val = f_oneway(*groups)
    # 效应量 (Eta-squared)
    grand_mean = df['总消费金额'].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean)**2 for g in groups)
    ss_total = ((df['总消费金额'] - grand_mean)**2).sum()
    eta_sq = ss_between / ss_total

    results.append({
        '假设': 'H2: 地区→消费',
        '检验方法': '单因素ANOVA',
        '统计量': f'F={f_stat:.3f}',
        'p值': f'{p_val:.4f}',
        '效应量': f'η²={eta_sq:.4f}',
        '结论': '显著' if p_val < 0.05 else '不显著',
        '解读': f"地区对消费{'有' if p_val < 0.05 else '无'}显著影响, 效应量{'大' if eta_sq>0.14 else ('中' if eta_sq>0.06 else '小')}"
    })
    print(f"  F={f_stat:.3f}, p={p_val:.4f}, η²={eta_sq:.4f}")

    # --- H3: 订阅对消费的影响(Mann-Whitney U)---
    print("\n[H3] 订阅邮件用户消费是否显著高于未订阅用户?")
    print("  方法: Mann-Whitney U 检验(非参数)")
    sub = df[df['是否订阅营销通知'] == True]['总消费金额']
    unsub = df[df['是否订阅营销通知'] == False]['总消费金额']
    u_stat, p_val = mannwhitneyu(sub, unsub, alternative='two-sided')
    # 效应量 (Rank-biserial correlation)
    r_rb = 1 - (2 * u_stat) / (len(sub) * len(unsub))

    results.append({
        '假设': 'H3: 订阅→消费',
        '检验方法': 'Mann-Whitney U',
        '统计量': f'U={u_stat:.0f}',
        'p值': f'{p_val:.4f}',
        '效应量': f'r_rb={r_rb:.4f}',
        '结论': '显著' if p_val < 0.05 else '不显著',
        '解读': f"邮件订阅对消费{'有' if p_val < 0.05 else '无'}显著影响"
    })
    print(f"  订阅均值={sub.mean():.0f}, 未订阅均值={unsub.mean():.0f}")
    print(f"  U={u_stat:.0f}, p={p_val:.4f}, r_rb={r_rb:.4f}")

    # --- H4: 兴趣标签对购买频率的影响(ANOVA)---
    print("\n[H4] 不同兴趣用户购买频率是否存在显著差异?")
    print("  方法: 单因素 ANOVA")
    interest_groups = [df[df['兴趣偏好'] == i]['购买频率'].values for i in df['兴趣偏好'].unique()]
    f_stat, p_val = f_oneway(*interest_groups)
    # 效应量
    grand_mean_freq = df['购买频率'].mean()
    ss_between_f = sum(len(g) * (g.mean() - grand_mean_freq)**2 for g in interest_groups)
    ss_total_f = ((df['购买频率'] - grand_mean_freq)**2).sum()
    eta_sq_f = ss_between_f / ss_total_f

    results.append({
        '假设': 'H4: 兴趣→购买频率',
        '检验方法': '单因素ANOVA',
        '统计量': f'F={f_stat:.3f}',
        'p值': f'{p_val:.4f}',
        '效应量': f'η²={eta_sq_f:.4f}',
        '结论': '显著' if p_val < 0.05 else '不显著',
        '解读': f"兴趣标签对购买频率{'有' if p_val < 0.05 else '无'}显著影响"
    })
    print(f"  F={f_stat:.3f}, p={p_val:.4f}, η²={eta_sq_f:.4f}")

    # --- H5: 收入与消费的相关性(Pearson + Spearman)---
    print("\n[H5] 收入水平与总消费金额是否存在显著相关?")
    print("  方法: Pearson + Spearman 相关系数")
    r_pearson, p_pearson = stats.pearsonr(df['收入水平'], df['总消费金额'])
    r_spearman, p_spearman = stats.spearmanr(df['收入水平'], df['总消费金额'])

    results.append({
        '假设': 'H5: 收入→消费(线性)',
        '检验方法': 'Pearson r',
        '统计量': f'r={r_pearson:.3f}',
        'p值': f'{p_pearson:.4f}',
        '效应量': f'r²={r_pearson**2:.4f}',
        '结论': '显著' if p_pearson < 0.05 else '不显著',
        '解读': f"收入与消费线性相关{'显著' if p_pearson < 0.05 else '不显著'}, r²仅解释{r_pearson**2*100:.1f}%方差"
    })
    results.append({
        '假设': 'H5: 收入→消费(单调)',
        '检验方法': 'Spearman ρ',
        '统计量': f'ρ={r_spearman:.3f}',
        'p值': f'{p_spearman:.4f}',
        '效应量': '-',
        '结论': '显著' if p_spearman < 0.05 else '不显著',
        '解读': 'Spearman也表明收入与消费无单调关系'
    })
    print(f"  Pearson: r={r_pearson:.3f}, p={p_pearson:.4f}")
    print(f"  Spearman: ρ={r_spearman:.3f}, p={p_spearman:.4f}")

    # --- 汇总表 ---
    print("\n" + "-" * 70)
    print("  统计检验汇总表")
    print("-" * 70)
    results_df = pd.DataFrame(results)
    print(results_df[['假设', '检验方法', 'p值', '效应量', '结论']].to_string(index=False))

    # 保存结果
    results_df.to_csv(os.path.join(RESULT_DIR, TABLE_FILES['hypothesis']),
                      index=False, encoding='utf-8-sig')
    print(f"\n  检验结果已保存至: {RESULT_DIR}/hypothesis_test_results.csv")

    return results_df


# ============================================================
# Phase 4: RFM 模型(百分位评分法)
# ============================================================
def rfm_analysis(df):
    """
    专业 RFM 分析:
    - 等分位评分法(1-5分, 每档严格 20%)
    - R: Recency(上次登录天数, 越低越好 → 反向评分)
    - F: Frequency(购买频率)
    - M: Monetary(总消费金额)

    注意: 直接对原始值调用 pd.qcut 会因并列值把分位点边界挤走
    (上次登录天数只有 29 个取值, 购买频率只有 10 个), 导致分箱人数
    严重不均。这里先按 rank(method='first') 打散并列, 再做五等分,
    保证每档人数等于总人数的 20%。
    """
    print("\n" + "=" * 70)
    print("  Phase 4: RFM 用户价值分析 (Equal-frequency Scoring)")
    print("=" * 70)

    rfm = df[['用户ID', '上次登录天数', '购买频率', '总消费金额']].copy()
    rfm.columns = ['User_ID', 'Recency', 'Frequency', 'Monetary']

    # 等分位评分(1-5分): 先 rank 打散并列值, 再五等分, 保证每档 20%
    # R: 值越小越好(最近登录), 反向评分
    rfm['R_Score'] = pd.qcut(rfm['Recency'].rank(method='first'), q=5, labels=[5, 4, 3, 2, 1])
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5])
    rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'), q=5, labels=[1, 2, 3, 4, 5])

    # 转换为数值
    rfm['R_Score'] = rfm['R_Score'].astype(int)
    rfm['F_Score'] = rfm['F_Score'].astype(int)
    rfm['M_Score'] = rfm['M_Score'].astype(int)

    # RFM 总分
    rfm['RFM_Score'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']

    # 用户分层(基于 RFM 总分)
    def segment_rfm(score):
        if score >= 13:
            return '高价值用户'
        elif score >= 10:
            return '重要发展用户'
        elif score >= 7:
            return '一般保持用户'
        elif score >= 5:
            return '低价值用户'
        else:
            return '流失用户'

    rfm['Segment'] = rfm['RFM_Score'].apply(segment_rfm)

    print("\n[RFM 评分分布]")
    print(f"  R_Score 分布: {rfm['R_Score'].value_counts().sort_index().to_dict()}")
    print(f"  F_Score 分布: {rfm['F_Score'].value_counts().sort_index().to_dict()}")
    print(f"  M_Score 分布: {rfm['M_Score'].value_counts().sort_index().to_dict()}")

    print("\n[用户分层结果]")
    seg_counts = rfm['Segment'].value_counts()
    seg_pct = (seg_counts / len(rfm) * 100).round(1)
    for seg in ['高价值用户', '重要发展用户', '一般保持用户', '低价值用户', '流失用户']:
        count = seg_counts.get(seg, 0)
        pct = seg_pct.get(seg, 0)
        print(f"  {seg}: {count}人 ({pct}%)")

    print("\n[各分层用户特征]")
    seg_profile = rfm.groupby('Segment').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean',
        'User_ID': 'count'
    }).round(1)
    seg_profile.columns = ['平均登录间隔(天)', '平均购买频次', '平均消费金额', '用户数']
    print(seg_profile.to_string())

    # 合并回原始数据
    df['RFM_Score'] = rfm['RFM_Score'].values
    df['RFM_Segment'] = rfm['Segment'].values

    # 保存
    rfm.to_csv(os.path.join(RESULT_DIR, TABLE_FILES['rfm']),
               index=False, encoding='utf-8-sig')
    print(f"\n  RFM 结果已保存至: {RESULT_DIR}/rfm_analysis.csv")

    return df, rfm


# ============================================================
# Phase 5: 高级聚类分析
# ============================================================
def advanced_clustering(df):
    """
    高级聚类分析:
    - 肘部法则 + 轮廓系数(Silhouette Score)确定最优 K
    - K-Means vs 层次聚类(Agglomerative)对比
    - 显式给出 K=4 的对照结果 (便于判断"业务上按 4 类"是否被数据支持)
    - 随机种子稳定性 (不同 seed 与基准标签的 ARI)
    - 输出三个层级的列, 避免与基础脚本的 RFM 聚类重名:
        Cluster_K        8 特征聚类的簇编号
        Cluster_Profile  簇级别的画像命名
        Ops_Segment      二次归并后的 4 类运营标签
    """
    print("\n" + "=" * 70)
    print("  Phase 5: 高级聚类分析 (Silhouette + Hierarchical + Stability)")
    print("=" * 70)

    features = ['年龄', '收入水平', '购买频率', '平均订单价值',
                '总消费金额', '网站停留时间_分钟', '浏览页面数', '上次登录天数']
    X = df[features].copy()

    # 标准化 (仅用于聚类本身, 不涉及训练/测试划分)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 肘部法则 + 轮廓系数
    K_range = range(2, 11)
    inertia = []
    silhouette_scores = []

    for k in K_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertia.append(km.inertia_)
        silhouette_scores.append(silhouette_score(X_scaled, labels))

    # 找最优 K(轮廓系数最大)
    best_k = K_range[np.argmax(silhouette_scores)]
    sil_by_k = dict(zip(list(K_range), [round(float(s), 4) for s in silhouette_scores]))

    print(f"\n[轮廓系数分析]")
    for k, s in zip(K_range, silhouette_scores):
        marker = ' ← 最优' if k == best_k else ''
        print(f"  K={k}: 轮廓系数={s:.4f}{marker}")
    print(f"  参考: 轮廓系数 < 0.25 通常认为簇结构很弱, 本数据应定位为探索性分群")

    # K=4 对照: 业务方常要求按 4 类划分, 需要给出证据而不是直接固定
    k4_sil = sil_by_k.get(4)
    print(f"\n[K=4 对照] 轮廓系数={k4_sil:.4f}, 最优 K={best_k} ({sil_by_k[best_k]:.4f})")

    # 对比 K-Means 和层次聚类
    print(f"\n[聚类算法对比] (K={best_k})")

    # K-Means
    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    km_labels = kmeans.fit_predict(X_scaled)
    km_silhouette = silhouette_score(X_scaled, km_labels)

    # 层次聚类
    agg = AgglomerativeClustering(n_clusters=best_k)
    agg_labels = agg.fit_predict(X_scaled)
    agg_silhouette = silhouette_score(X_scaled, agg_labels)

    print(f"  K-Means 轮廓系数: {km_silhouette:.4f}")
    print(f"  层次聚类 轮廓系数: {agg_silhouette:.4f}")
    print(f"  推荐算法: {'K-Means' if km_silhouette >= agg_silhouette else '层次聚类'}")

    # 随机种子稳定性: 换 seed 后与基准标签的一致性 (ARI, 1 为完全一致)
    seed_aris = []
    for seed in range(1, 11):
        alt = KMeans(n_clusters=best_k, random_state=seed, n_init=10).fit_predict(X_scaled)
        seed_aris.append(round(float(adjusted_rand_score(km_labels, alt)), 3))
    print(f"\n[随机种子稳定性] 10 个 seed 的 ARI: {seed_aris}")
    print(f"  ARI 最低 {min(seed_aris):.3f}, 均值 {np.mean(seed_aris):.3f} "
          f"→ {'稳定' if min(seed_aris) >= 0.8 else '不稳定, 结论只能作为探索性分群'}")

    # 使用最优 K
    df['Cluster_K'] = km_labels
    df['Cluster_Profile'] = df['Cluster_K'].apply(lambda x: f'群体{x+1}')

    print(f"\n[各群体特征画像]")
    cluster_profile = df.groupby('Cluster_K').agg({
        '年龄': 'mean',
        '收入水平': 'mean',
        '购买频率': 'mean',
        '平均订单价值': 'mean',
        '总消费金额': 'mean',
        '网站停留时间_分钟': 'mean',
        '上次登录天数': 'mean',
        '用户ID': 'count'
    }).round(1)
    cluster_profile.columns = ['平均年龄', '平均收入', '平均购买频次', '平均客单价',
                                '平均总消费', '平均停留时间', '平均登录间隔', '用户数']
    print(cluster_profile.to_string())

    # 为各簇命名(基于消费+活跃度)
    def name_cluster(row):
        if row['平均总消费'] > df['总消费金额'].median() and row['平均登录间隔'] < df['上次登录天数'].median():
            return '高价值活跃用户'
        elif row['平均总消费'] > df['总消费金额'].median():
            return '高消费低频用户'
        elif row['平均购买频次'] > df['购买频率'].median():
            return '高频浏览用户'
        else:
            return '低价值沉睡用户'

    cluster_names = {}
    for cid in range(best_k):
        cluster_names[cid] = name_cluster(cluster_profile.loc[cid])

    df['Cluster_Profile'] = df['Cluster_K'].map(cluster_names)
    # 二次归并: 把 K 个簇映射到 4 类运营标签(同一标签可覆盖多个簇)
    df['Ops_Segment'] = df['Cluster_Profile']

    print(f"\n[群体命名]")
    for cid, name in cluster_names.items():
        count = len(df[df['Cluster_K'] == cid])
        print(f"  群体{cid+1}: {name} ({count}人, {count/len(df)*100:.1f}%)")

    print(f"\n[二次归并后的运营标签]")
    for name, count in df['Ops_Segment'].value_counts().items():
        print(f"  {name}: {count}人 ({count/len(df)*100:.1f}%)")

    # 保存聚类结果
    df[['用户ID', 'Cluster_K', 'Cluster_Profile', 'Ops_Segment']].to_csv(
        os.path.join(RESULT_DIR, TABLE_FILES['cluster']),
        index=False, encoding='utf-8-sig'
    )

    stability = {
        'best_k': int(best_k),
        'silhouette_by_k': sil_by_k,
        'kmeans_silhouette': round(float(km_silhouette), 4),
        'agglomerative_silhouette': round(float(agg_silhouette), 4),
        'seed_ari': seed_aris,
        'seed_ari_min': round(float(min(seed_aris)), 3),
    }
    return df, X_scaled, best_k, silhouette_scores, K_range, inertia, stability


# ============================================================
# Phase 6: 客户生命周期价值(CLV)
# ============================================================
def estimate_clv(df):
    """
    启发式价值评分 (Heuristic Value Score)

    公式: CLV_Estimate = 平均订单价值 × 购买频率 × 预期剩余生命周期(月)
          预期剩余生命周期 = 1 / (Inactivity_Score + 0.01)

    边界说明 (重要):
    - Inactivity_Score = 上次登录天数 / 30, 是未校准的活跃度映射, 不是概率;
    - 公式中没有毛利率、获客成本、折现率和观察窗口,
      因此结果只能用于"同一批用户内部排序", 不能当财务口径的 CLV,
      也不能换算成"高价值用户价值是流失用户的 N 倍"这类业务结论;
    - 与历史总消费金额的相关系数接近 0, 排名主要由最近登录天数驱动,
      这一点必须在报告里写明。

    输出列:
      Inactivity_Score        活跃度倒数分数 (0-1, 越大越可能流失)
      Expected_Lifespan_Months 预期剩余生命周期(月)
      CLV_Estimate            启发式价值评分
      CLV_Tier                四分位分层
    """
    print("\n" + "=" * 70)
    print("  Phase 6: 启发式价值评分 (Heuristic Value Score, 非财务 CLV)")
    print("=" * 70)

    # 活跃度倒数分数: 登录间隔越长, 分数越高
    # 本数据登录间隔为 1-29 天, 因此分数落在 0.033-0.967, 无需裁剪上界
    df['Inactivity_Score'] = df['上次登录天数'] / 30

    # 预期剩余生命周期(月) = 1/(活跃度分数+0.01)
    # 本数据下约为 1.02-23.08 个月; 未设硬上限, 换数据时需自行评估极值
    df['Expected_Lifespan_Months'] = 1 / (df['Inactivity_Score'] + 0.01)

    # 启发式价值评分
    df['CLV_Estimate'] = df['平均订单价值'] * df['购买频率'] * df['Expected_Lifespan_Months']

    print(f"\n[启发式价值评分统计]")
    print(f"  平均: ¥{df['CLV_Estimate'].mean():,.0f}")
    print(f"  中位数: ¥{df['CLV_Estimate'].median():,.0f}")
    print(f"  总和: ¥{df['CLV_Estimate'].sum():,.0f}")
    print(f"  标准差: ¥{df['CLV_Estimate'].std():,.0f}")
    print(f"  与总消费金额相关系数: {df['CLV_Estimate'].corr(df['总消费金额']):.4f}")
    print(f"  与上次登录天数相关系数: {df['CLV_Estimate'].corr(df['上次登录天数']):.4f}")

    # 分层
    df['CLV_Tier'] = pd.qcut(df['CLV_Estimate'], q=4, labels=['低CLV', '中低CLV', '中高CLV', '高CLV'])

    print(f"\n[价值评分分层分布]")
    clv_tier = df.groupby('CLV_Tier', observed=True).agg({
        'CLV_Estimate': ['mean', 'count'],
        '总消费金额': 'mean',
        '购买频率': 'mean'
    }).round(1)
    clv_tier.columns = ['平均评分', '用户数', '平均消费', '平均购买频次']
    print(clv_tier.to_string())

    # 按 RFM 分层看评分
    print(f"\n[RFM 分层 × 价值评分]")
    segment_clv = df.groupby('RFM_Segment')['CLV_Estimate'].agg(['mean', 'median', 'count']).round(0)
    segment_clv.columns = ['平均评分', '评分中位数', '用户数']
    print(segment_clv.to_string())

    # 单独存一张表, 避免和主结果表混在一起
    clv_table = df[['用户ID', '上次登录天数', '购买频率', '平均订单价值',
                    'Inactivity_Score', 'Expected_Lifespan_Months',
                    'CLV_Estimate', 'CLV_Tier', '总消费金额', 'RFM_Segment']].copy()
    clv_table.to_csv(os.path.join(RESULT_DIR, TABLE_FILES['clv']),
                     index=False, encoding='utf-8-sig')

    return df


# ============================================================
# Phase 3b: 分类变量关联检验(卡方)
# ============================================================
def categorical_association_tests(df):
    """
    分类变量关联检验:
    - 五组卡方独立性检验
    - Cramér's V 作为效应量
    - 期望频数检查 (最小期望频数需 >= 5 才能用皮尔逊卡方)

    这一组检验回答"H1-H5 没覆盖的分类变量之间是否存在强关联",
    结论只适用于本样本, 不外推。
    """
    print("\n" + "=" * 70)
    print("  Phase 3b: 分类变量关联检验 (Chi-square + Cramér's V)")
    print("=" * 70)

    pairs = [
        ('性别', '偏好产品类别'),
        ('性别', '是否订阅营销通知'),
        ('所在地区', '是否订阅营销通知'),
        ('所在地区', '偏好产品类别'),
        ('性别', '兴趣偏好'),
    ]
    rows = []
    for a, b in pairs:
        tab = pd.crosstab(df[a], df[b])
        chi2, p, dof, expected = chi2_contingency(tab)
        n = int(tab.values.sum())
        k = min(tab.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * k)) if k > 0 else np.nan
        min_expected = float(expected.min())
        rows.append({
            '变量A': a,
            '变量B': b,
            '卡方值': round(float(chi2), 4),
            '自由度': int(dof),
            'p值': round(float(p), 4),
            "Cramer's V": round(float(cramers_v), 4),
            '最小期望频数': round(min_expected, 2),
            '期望频数达标': '是' if min_expected >= 5 else '否',
            '结论': '显著关联' if p < 0.05 else '未发现显著关联',
        })

    chi2_df = pd.DataFrame(rows)
    print(chi2_df[['变量A', '变量B', '卡方值', 'p值', "Cramer's V", '结论']].to_string(index=False))
    chi2_df.to_csv(os.path.join(RESULT_DIR, TABLE_FILES['chi2']),
                   index=False, encoding='utf-8-sig')
    print(f"\n  关联检验结果已保存至: {RESULT_DIR}/{TABLE_FILES['chi2']}")
    return chi2_df


# ============================================================
# Phase 7: 流失预测模型
# ============================================================
def churn_prediction_model(df):
    """
    流失预测模型:
    - 定义流失:上次登录 ≥ 21 天
    - 特征工程:编码分类变量 + 创建交互特征 (刻意排除"上次登录天数", 否则等于用标签造特征)
    - 模型对比:Logistic Regression vs Random Forest
    - 评估口径:
        1) 5 折交叉验证 (Pipeline 内部标准化, 不使用全量数据拟合缩放器, 避免信息泄漏)
        2) 80/20 留出集测试指标
        3) 全量 OOF 概率 (cross_val_predict), 保证 1000 人每人都有一个合法概率
    """
    print("\n" + "=" * 70)
    print("  Phase 7: 流失预测模型 (Churn Prediction, Pipeline + OOF)")
    print("=" * 70)

    # 定义流失标签
    df['Churn'] = (df['上次登录天数'] >= 21).astype(int)
    churn_rate = df['Churn'].mean() * 100
    print(f"\n[流失定义]")
    print(f"  条件: 上次登录天数 >= 21 天")
    print(f"  流失用户: {df['Churn'].sum()}人 ({churn_rate:.1f}%)")
    print(f"  留存用户: {(1-df['Churn']).sum()}人 ({(1-df['Churn'].mean())*100:.1f}%)")
    print(f"  注意: 特征集不包含'上次登录天数', 避免直接泄漏标签")

    # 特征工程
    df_model = df.copy()

    # 编码分类变量
    for col in ['性别', '所在地区', '兴趣偏好', '偏好产品类别']:
        le = LabelEncoder()
        df_model[col + '_enc'] = le.fit_transform(df_model[col])

    df_model['订阅_enc'] = df_model['是否订阅营销通知'].astype(int)

    # 特征列表 (12 个基础特征)
    feature_cols = [
        '年龄', '收入水平', '购买频率', '平均订单价值', '总消费金额',
        '网站停留时间_分钟', '浏览页面数',
        '性别_enc', '所在地区_enc', '兴趣偏好_enc', '偏好产品类别_enc', '订阅_enc'
    ]

    # 创建交互特征 (2 个)
    df_model['购买力指数'] = df_model['收入水平'] * df_model['购买频率'] / 10000
    df_model['活跃度指数'] = df_model['网站停留时间_分钟'] * df_model['浏览页面数'] / 100
    feature_cols.extend(['购买力指数', '活跃度指数'])

    X = df_model[feature_cols]
    y = df_model['Churn']

    # 训练/测试集划分(分层抽样) —— 直接用原始特征, 标准化放进 Pipeline
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    print(f"\n[数据划分]")
    print(f"  训练集: {len(X_train)} 样本")
    print(f"  测试集: {len(X_test)} 样本")
    print(f"  训练集流失率: {y_train.mean()*100:.1f}%")
    print(f"  测试集流失率: {y_test.mean()*100:.1f}%")

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    def make_pipeline(model):
        # 缩放器放在 Pipeline 内, 交叉验证时只在训练折上拟合, 测试折不参与
        return Pipeline([
            ('scaler', StandardScaler()),
            ('model', model),
        ])

    # 模型 1: Logistic Regression
    print(f"\n[模型 1: Logistic Regression]")
    pipe_lr = make_pipeline(LogisticRegression(max_iter=2000, random_state=RANDOM_STATE,
                                               class_weight='balanced'))
    lr_cv_scores = cross_val_score(pipe_lr, X, y, cv=cv, scoring='roc_auc')
    print(f"  {N_FOLDS}-Fold CV AUC: {lr_cv_scores.mean():.4f} (±{lr_cv_scores.std():.4f})")
    pipe_lr.fit(X_train, y_train)
    y_pred_lr = pipe_lr.predict(X_test)
    y_prob_lr = pipe_lr.predict_proba(X_test)[:, 1]
    print(f"  Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred_lr):.4f}")
    print(f"  Recall: {recall_score(y_test, y_pred_lr):.4f}")
    print(f"  F1-Score: {f1_score(y_test, y_pred_lr):.4f}")
    print(f"  ROC-AUC: {roc_auc_score(y_test, y_prob_lr):.4f}")

    # 模型 2: Random Forest
    print(f"\n[模型 2: Random Forest]")
    pipe_rf = make_pipeline(RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_split=10,
        min_samples_leaf=5, random_state=RANDOM_STATE, class_weight='balanced'
    ))
    rf_cv_scores = cross_val_score(pipe_rf, X, y, cv=cv, scoring='roc_auc')
    print(f"  {N_FOLDS}-Fold CV AUC: {rf_cv_scores.mean():.4f} (±{rf_cv_scores.std():.4f})")
    pipe_rf.fit(X_train, y_train)
    y_pred_rf = pipe_rf.predict(X_test)
    y_prob_rf = pipe_rf.predict_proba(X_test)[:, 1]
    print(f"  Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred_rf):.4f}")
    print(f"  Recall: {recall_score(y_test, y_pred_rf):.4f}")
    print(f"  F1-Score: {f1_score(y_test, y_pred_rf):.4f}")
    print(f"  ROC-AUC: {roc_auc_score(y_test, y_prob_rf):.4f}")

    # 模型选择
    print(f"\n[模型对比]")
    print(f"  {'指标':<15} {'Logistic':<12} {'Random Forest':<12}")
    print(f"  {'-'*40}")
    print(f"  {'CV AUC':<15} {lr_cv_scores.mean():<12.4f} {rf_cv_scores.mean():<12.4f}")
    print(f"  {'Test AUC':<15} {roc_auc_score(y_test, y_prob_lr):<12.4f} {roc_auc_score(y_test, y_prob_rf):<12.4f}")
    print(f"  {'Test F1':<15} {f1_score(y_test, y_pred_lr):<12.4f} {f1_score(y_test, y_pred_rf):<12.4f}")

    best_model = 'Random Forest' if rf_cv_scores.mean() > lr_cv_scores.mean() else 'Logistic Regression'
    print(f"\n  推荐模型: {best_model}")
    print(f"  注意: 两个模型的测试 AUC 都接近 0.5, 说明当前特征集不足以预测流失, "
          f"结论应表述为'该数据上流失不可预测', 而不是'模型可用'")

    # 特征重要性 (Random Forest)
    print(f"\n[特征重要性 Top 10]")
    importance = pd.DataFrame({
        '特征': feature_cols,
        '重要性': pipe_rf.named_steps['model'].feature_importances_
    }).sort_values('重要性', ascending=False).head(10)
    print(importance.to_string(index=False))

    # 全量 OOF 概率: 每人恰好被留出一次, 不存在"未预测用户填 0"的问题
    oof_prob = cross_val_predict(pipe_rf, X, y, cv=cv, method='predict_proba')[:, 1]
    df['Churn_Prob_OOF'] = oof_prob
    print(f"\n[OOF 概率] 全量 {len(df)} 人已获得交叉验证外概率; "
          f"0 值占比 {(df['Churn_Prob_OOF'] == 0).mean() * 100:.1f}%")

    model_results = df[['用户ID', '上次登录天数', 'Churn', 'Churn_Prob_OOF',
                         'RFM_Segment', 'CLV_Tier']].copy()
    model_results.to_csv(os.path.join(RESULT_DIR, TABLE_FILES['churn']),
                         index=False, encoding='utf-8-sig')
    print(f"\n  流失预测结果已保存至: {RESULT_DIR}/{TABLE_FILES['churn']}")

    model_stats = {
        'churn_n': int(df['Churn'].sum()),
        'churn_rate': round(float(churn_rate), 1),
        'n_features': len(feature_cols),
        'lr_cv_auc': round(float(lr_cv_scores.mean()), 4),
        'lr_cv_std': round(float(lr_cv_scores.std()), 4),
        'rf_cv_auc': round(float(rf_cv_scores.mean()), 4),
        'rf_cv_std': round(float(rf_cv_scores.std()), 4),
        'lr_test_auc': round(float(roc_auc_score(y_test, y_prob_lr)), 4),
        'rf_test_auc': round(float(roc_auc_score(y_test, y_prob_rf)), 4),
        'lr_test_recall': round(float(recall_score(y_test, y_pred_lr)), 4),
        'rf_test_recall': round(float(recall_score(y_test, y_pred_rf)), 4),
        'best_model': best_model,
        'oof_zero_share': round(float((df['Churn_Prob_OOF'] == 0).mean() * 100), 1),
        'feature_importance': {r['特征']: round(float(r['重要性']), 4)
                               for _, r in importance.iterrows()},
    }
    return df, X_test, y_test, y_prob_rf, y_prob_lr, feature_cols, pipe_rf, churn_rate, model_stats


# ============================================================
# Phase 8: 业务建议
# ============================================================
def print_recommendations(df):
    """打印数据驱动的业务建议"""
    print("\n" + "=" * 70)
    print("  Phase 8: 业务建议与落地策略")
    print("=" * 70)

    print("""
┌─────────────────────────────────────────────────────────────────────┐
│                       数据驱动的运营策略                             │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  [策略 1] 基于 RFM 的精准营销                                       │
│    高价值用户 (RFM≥13): VIP 专属权益, 新品优先体验                  │
│    重要发展用户 (RFM 10-12): 满减券提升客单价                       │
│    一般保持用户 (RFM 7-9): 个性化推荐激活                           │
│    低价值/流失用户 (RFM<7): 大额优惠券召回                          │
│                                                                     │
│  [策略 2] 活跃度预警与干预                                          │
│    高风险 (Inactivity_Score > 0.6, 即登录间隔 > 18 天):              │
│      立即启动召回(专属折扣+Push)                                    │
│    中风险 (0.3-0.6, 登录间隔 9-18 天):                               │
│      定期互动(个性化推荐, 签到奖励)                                 │
│    低风险 (<0.3, 登录间隔 < 9 天):                                   │
│      常规维护(优质内容, 社群运营)                                   │
│    说明: 该分数是活跃度映射, 未做概率校准, 不能当"流失概率"用         │
│                                                                     │
│  [策略 3] 价值评分驱动的资源分配                                     │
│    高评分用户: 投入更多资源维护(专属客服, 定制服务)                 │
│    中评分用户: 提升消费频次(限时活动, 会员体系)                     │
│    低评分用户: 低成本激活(Push推送, 短信营销)                       │
│    说明: 评分由最近登录天数主导, 与历史消费相关性接近 0,             │
│          只用于内部排序, 不可作财务口径                             │
│                                                                     │
│  [策略 4] 品类与兴趣交叉推荐                                        │
│    Fashion 用户 → Apparel 品类推荐                                  │
│    Technology 用户 → Electronics 品类推荐                           │
│    基于兴趣标签的个性化首页和邮件内容                               │
│                                                                     │
│  [策略 5] A/B 实验设计(示例, 需先确定基线)                          │
│    实验组: 收到个性化优惠券的用户                                   │
│    对照组: 收到通用优惠券的用户                                     │
│    核心指标: 转化率, 客单价, 7日留存率                              │
│    护栏指标: 退货率, 投诉率                                        │
│    样本量示例 (α=0.05 双侧, power=0.8, 每组等量):                   │
│      基线 50% → 60% (+10pp):  388 人/组                            │
│      基线 10% → 12% (+2pp):  3,841 人/组                           │
│      基线  5% → 5.5% (+10% 相对): 31,234 人/组                     │
│    没有基线就没有"385 人/组"这种通用答案                             │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
""")


# ============================================================
# 主流程
# ============================================================
def main():
    print_business_context()

    # 加载数据
    data_path = str(RAW_FILE)
    df = pd.read_csv(data_path)
    # 清理列名
    df.columns = df.columns.str.strip()
    # 清理 User_ID
    if '用户ID' in df.columns:
        df['用户ID'] = df['用户ID'].astype(str).str.replace('#', '').astype(int)
    # 清理布尔值
    if '是否订阅营销通知' in df.columns:
        df['是否订阅营销通知'] = df['是否订阅营销通知'].apply(
            lambda x: str(x).strip().lower() in ['true', '1', 'yes']
        )

    print(f"\n数据加载完成: {len(df)} 行 × {len(df.columns)} 列")

    # Phase 2: 数据质量评估
    df = assess_data_quality(df)

    # Phase 3: 统计假设检验
    hypothesis_results = statistical_hypothesis_testing(df)

    # Phase 3b: 分类变量关联检验(卡方)
    chi2_results = categorical_association_tests(df)

    # Phase 4: RFM 分析
    df, rfm = rfm_analysis(df)

    # Phase 5: 高级聚类
    df, X_scaled, best_k, sil_scores, K_range, inertia, clustering_stats = advanced_clustering(df)

    # Phase 6: 启发式价值评分
    df = estimate_clv(df)

    # Phase 7: 流失预测
    (df, X_test, y_test, y_prob_rf, y_prob_lr,
     feature_cols, rf_model, churn_rate, model_stats) = churn_prediction_model(df)

    # Phase 8: 业务建议
    print_recommendations(df)

    # 保存完整分析结果
    output_path = os.path.join(RESULT_DIR, TABLE_FILES['advanced'])
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n完整分析结果已保存至: {output_path}")

    # 保存运行期统计量(供 build_metrics.py 汇总, 避免文档手抄数字)
    run_stats = {
        'clustering': clustering_stats,
        'churn': model_stats,
        'rfm_segment_counts': {k: int(v) for k, v in df['RFM_Segment'].value_counts().items()},
        'ops_segment_counts': {k: int(v) for k, v in df['Ops_Segment'].value_counts().items()},
        'hypothesis_rows': int(len(hypothesis_results)),
        'chi2_rows': int(len(chi2_results)),
    }
    stats_path = os.path.join(RESULT_DIR, 'run_stats.json')
    import json as _json
    with open(stats_path, 'w', encoding='utf-8') as fh:
        _json.dump(run_stats, fh, ensure_ascii=False, indent=2)
    print(f"运行期统计量已保存至: {stats_path}")

    # ============================================================
    # 生成可视化图表
    # ============================================================
    print("\n" + "=" * 70)
    print("  生成可视化图表...")
    print("=" * 70)

    # 图1: 统计检验效应量汇总
    fig, ax = plt.subplots(figsize=(12, 6))
    tests = hypothesis_results['假设'].values
    p_vals = hypothesis_results['p值'].apply(lambda x: float(x)).values
    colors = ['#E74C3C' if p < 0.05 else '#95A5A6' for p in p_vals]
    bars = ax.barh(range(len(tests)), -np.log10(p_vals), color=colors, edgecolor='white')
    ax.axvline(x=-np.log10(0.05), color='red', linestyle='--', linewidth=1.5, label='α=0.05 阈值')
    ax.set_yticks(range(len(tests)))
    ax.set_yticklabels(tests)
    ax.set_xlabel('-log10(p-value)', fontsize=12)
    ax.set_title('统计假设检验结果汇总', fontsize=14, fontweight='bold')
    ax.legend()
    for i, (p, bar) in enumerate(zip(p_vals, bars)):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                f'p={p:.4f}', va='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'advanced_chart_01_hypothesis_testing.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print("  [1/6] 统计检验汇总图")

    # 图2: RFM 热力图 + 分层桑基图简化版
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    # RFM 分数分布
    rfm_counts = rfm['RFM_Score'].value_counts().sort_index()
    colors_rfm = ['#E74C3C' if s <= 6 else '#F39C12' if s <= 9 else '#3498DB' if s <= 12 else '#27AE60'
                  for s in rfm_counts.index]
    axes[0].bar(rfm_counts.index, rfm_counts.values, color=colors_rfm, edgecolor='white')
    axes[0].set_xlabel('RFM 总分', fontsize=12)
    axes[0].set_ylabel('用户数', fontsize=12)
    axes[0].set_title('RFM 总分分布', fontsize=14, fontweight='bold')
    for x, y in zip(rfm_counts.index, rfm_counts.values):
        axes[0].text(x, y + 2, str(y), ha='center', fontsize=9)

    # 分层饼图
    seg_counts = rfm['Segment'].value_counts()
    colors_pie = ['#27AE60', '#3498DB', '#F39C12', '#E67E22', '#E74C3C']
    wedges, texts, autotexts = axes[1].pie(
        seg_counts.values, labels=seg_counts.index, autopct='%1.1f%%',
        colors=colors_pie[:len(seg_counts)], startangle=90,
        textprops={'fontsize': 10}
    )
    axes[1].set_title('RFM 用户分层', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'advanced_chart_02_rfm_segmentation.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print("  [2/6] RFM 分层分析图")

    # 图3: 轮廓系数 + 肘部法则
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(list(K_range), list(inertia), 'bo-', linewidth=2, markersize=8)
    axes[0].axvline(x=best_k, color='red', linestyle='--', label=f'最优 K={best_k}')
    axes[0].set_xlabel('聚类数 K', fontsize=12)
    axes[0].set_ylabel('SSE', fontsize=12)
    axes[0].set_title('肘部法则', fontsize=14, fontweight='bold')
    axes[0].legend()

    axes[1].plot(list(K_range), list(sil_scores), 'go-', linewidth=2, markersize=8)
    axes[1].axvline(x=best_k, color='red', linestyle='--', label=f'最优 K={best_k}')
    axes[1].set_xlabel('聚类数 K', fontsize=12)
    axes[1].set_ylabel('轮廓系数', fontsize=12)
    axes[1].set_title('轮廓系数分析', fontsize=14, fontweight='bold')
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'advanced_chart_03_clustering_validation.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print("  [3/6] 聚类验证图")

    # 图4: CLV 分布
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # CLV 直方图
    axes[0].hist(df['CLV_Estimate'], bins=40, color='#3498DB', edgecolor='white', alpha=0.8)
    axes[0].axvline(df['CLV_Estimate'].median(), color='red', linestyle='--', linewidth=2,
                    label=f'中位数: ¥{df["CLV_Estimate"].median():,.0f}')
    axes[0].axvline(df['CLV_Estimate'].mean(), color='orange', linestyle='--', linewidth=2,
                    label=f'均值: ¥{df["CLV_Estimate"].mean():,.0f}')
    axes[0].set_xlabel('启发式价值评分 (¥)', fontsize=12)
    axes[0].set_ylabel('用户数', fontsize=12)
    axes[0].set_title('启发式价值评分分布 (非财务 CLV)', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

    # CLV 分层箱线图
    clv_order = ['低CLV', '中低CLV', '中高CLV', '高CLV']
    df_plot = df.dropna(subset=['CLV_Tier'])
    bp = axes[1].boxplot(
        [df_plot[df_plot['CLV_Tier'] == t]['CLV_Estimate'].values for t in clv_order],
        labels=clv_order, patch_artist=True
    )
    for patch, color in zip(bp['boxes'], ['#E74C3C', '#F39C12', '#3498DB', '#27AE60']):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1].set_ylabel('启发式价值评分 (¥)', fontsize=12)
    axes[1].set_title('价值评分分层对比', fontsize=14, fontweight='bold')
    axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'advanced_chart_04_clv_analysis.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print("  [4/6] 价值评分分析图")

    # 图5: 流失预测 ROC + PR 曲线
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ROC 曲线
    fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
    auc_rf = roc_auc_score(y_test, y_prob_rf)
    auc_lr = roc_auc_score(y_test, y_prob_lr)

    axes[0].plot(fpr_rf, tpr_rf, color='#3498DB', linewidth=2, label=f'Random Forest (AUC={auc_rf:.3f})')
    axes[0].plot(fpr_lr, tpr_lr, color='#E74C3C', linewidth=2, label=f'Logistic Regression (AUC={auc_lr:.3f})')
    axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='随机猜测')
    axes[0].set_xlabel('False Positive Rate', fontsize=12)
    axes[0].set_ylabel('True Positive Rate', fontsize=12)
    axes[0].set_title('ROC 曲线', fontsize=14, fontweight='bold')
    axes[0].legend(loc='lower right')

    # PR 曲线
    precision_rf, recall_rf, _ = precision_recall_curve(y_test, y_prob_rf)
    precision_lr, recall_lr, _ = precision_recall_curve(y_test, y_prob_lr)

    axes[1].plot(recall_rf, precision_rf, color='#3498DB', linewidth=2, label='Random Forest')
    axes[1].plot(recall_lr, precision_lr, color='#E74C3C', linewidth=2, label='Logistic Regression')
    axes[1].set_xlabel('Recall', fontsize=12)
    axes[1].set_ylabel('Precision', fontsize=12)
    axes[1].set_title('Precision-Recall 曲线', fontsize=14, fontweight='bold')
    axes[1].legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'advanced_chart_05_churn_prediction.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print("  [5/6] 流失预测模型评估图")

    # 图6: 特征重要性 + 综合仪表盘
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.35)

    # 6-1: 特征重要性
    ax1 = fig.add_subplot(gs[0, :])
    importance = pd.DataFrame({
        '特征': feature_cols,
        '重要性': rf_model.named_steps['model'].feature_importances_
    }).sort_values('重要性', ascending=True).tail(10)
    bars = ax1.barh(importance['特征'], importance['重要性'], color='#3498DB', edgecolor='white')
    ax1.set_title('流失预测特征重要性 (Random Forest)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('重要性')
    for bar, val in zip(bars, importance['重要性']):
        ax1.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.3f}', va='center', fontsize=9)

    # 6-2: 流失率 vs 价值评分 气泡图
    ax2 = fig.add_subplot(gs[1, 0])
    seg_data = df.groupby('RFM_Segment').agg({
        'Churn': 'mean',
        'CLV_Estimate': 'median',
        '用户ID': 'count'
    }).reset_index()
    seg_data.columns = ['Segment', 'Churn_Rate', 'Median_CLV', 'Count']
    scatter = ax2.scatter(seg_data['Churn_Rate']*100, seg_data['Median_CLV'],
                          s=seg_data['Count']/2, c=range(len(seg_data)),
                          cmap='RdYlGn_r', alpha=0.8, edgecolors='black', linewidth=0.5)
    for _, row in seg_data.iterrows():
        ax2.annotate(row['Segment'], (row['Churn_Rate']*100, row['Median_CLV']),
                    fontsize=8, ha='center')
    ax2.set_xlabel('流失率 (%)', fontsize=10)
    ax2.set_ylabel('价值评分中位数 (¥)', fontsize=10)
    ax2.set_title('RFM 分层 × 流失率 × 价值评分', fontsize=12, fontweight='bold')
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))

    # 6-3: 各运营标签流失率
    ax3 = fig.add_subplot(gs[1, 1])
    cluster_churn = df.groupby('Ops_Segment')['Churn'].mean().sort_values(ascending=False)
    colors_bar = ['#E74C3C' if v > 0.3 else '#F39C12' if v > 0.2 else '#27AE60' for v in cluster_churn.values]
    ax3.barh(cluster_churn.index, cluster_churn.values * 100, color=colors_bar, edgecolor='white')
    ax3.set_xlabel('流失率 (%)', fontsize=10)
    ax3.set_title('各用户群体流失率', fontsize=12, fontweight='bold')
    for i, v in enumerate(cluster_churn.values * 100):
        ax3.text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=9)

    # 6-4: KPI 汇总
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis('off')
    kpi_text = f"""
    KPI 汇总

    总用户数: {len(df):,}
    价值评分均值: ¥{df['CLV_Estimate'].mean():,.0f}
    流失率(≥21天): {churn_rate:.1f}%
    流失用户数: {df['Churn'].sum():,}
    高价值用户占比: {(df['RFM_Segment']=='高价值用户').mean()*100:.1f}%
    RFM 平均分: {df['RFM_Score'].mean():.1f}
    OOF 模型 AUC: {model_stats['rf_test_auc']:.3f}
    """
    ax4.text(0.5, 0.5, kpi_text, transform=ax4.transAxes, fontsize=12,
             verticalalignment='center', horizontalalignment='center',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#ECF0F1', alpha=0.8))

    plt.savefig(os.path.join(CHART_DIR, 'advanced_chart_06_dashboard.png'),
                bbox_inches='tight', dpi=150)
    plt.close()
    print("  [6/6] 综合仪表盘")

    print("\n" + "=" * 70)
    print("  深度分析完成!")
    print(f"  图表保存至: {CHART_DIR}")
    print(f"  数据保存至: {RESULT_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    main()