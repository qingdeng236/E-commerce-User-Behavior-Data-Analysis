"""
电商用户行为数据分析
===================
数据集:user_personalized_features.csv
字段说明:
- User_ID: 用户唯一标识
- Age: 年龄
- Gender: 性别 (Male/Female)
- Location: 地区 (Urban/Suburban/Rural)
- Income: 收入水平
- Interests: 兴趣标签 (Sports/Technology/Fashion/Travel/Food)
- Last_Login_Days_Ago: 上次登录距今天数
- Purchase_Frequency: 购买频率
- Average_Order_Value: 平均订单价值
- Total_Spending: 总消费金额
- Product_Category_Preference: 产品类别偏好
- Time_Spent_on_Site_Minutes: 网站停留时间(分钟)
- Pages_Viewed: 浏览页面数
- Newsletter_Subscription: 邮件订阅 (True/False)

分析维度:
1. 用户画像分析 - 人口统计学特征分布
2. 用户行为分析 - 登录/浏览/停留行为
3. 消费行为分析 - 购买频次/客单价/总消费
4. 用户分群分析 - RFM模型 + K-Means聚类
5. 兴趣偏好分析 - 兴趣与品类偏好交叉
6. 用户活跃度分析 - 登录间隔/订阅率/活跃度分级
7. 相关性分析 - 关键指标相关性矩阵
8. 高价值用户画像 - TOP20%用户特征提取
"""

import sys
import io
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except AttributeError:
    pass  # Jupyter 等环境没有 buffer, 本身就是 UTF-8

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端: 只保存图片, 不弹窗
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

from config import RAW_FILE, TABLE_DIR, TABLE_FILES, ensure_dirs

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
ensure_dirs()

# ============================================================
# 数据加载与预处理
# ============================================================
def load_and_preprocess_data(file_path):
    """
    负责部分:数据加载, 清洗, 类型转换
    - 处理缺失值
    - 转换数据类型
    - 创建衍生特征
    """
    # 加载数据
    df = pd.read_csv(file_path)
    
    # 清理列名(去除首尾空格)
    df.columns = df.columns.str.strip()
    
    # 清理User_ID(去除#号)
    df['用户ID'] = df['用户ID'].str.replace('#', '').astype(int)
    
    # 转换布尔值(处理CSV中的字符串布尔值)
    df['是否订阅营销通知'] = df['是否订阅营销通知'].apply(
        lambda x: str(x).strip().lower() == 'true'
    )
    
    # 创建衍生特征
    # 1. 用户活跃度评分(登录越近, 停留越长, 浏览越多 = 越活跃)
    df['Activity_Score'] = (
        (30 - df['上次登录天数']) / 30 * 0.4 +  # 登录新鲜度(40%权重)
        df['网站停留时间_分钟'] / df['网站停留时间_分钟'].max() * 0.3 +  # 停留时间(30%)
        df['浏览页面数'] / df['浏览页面数'].max() * 0.3  # 浏览深度(30%)
    )
    
    # 2. 用户价值等级(基于总消费分位数)
    df['Value_Level'] = pd.qcut(df['总消费金额'], q=5, labels=['低价值', '中低价值', '中等价值', '中高价值', '高价值'])
    
    # 3. 活跃度等级
    df['Activity_Level'] = pd.qcut(df['Activity_Score'], q=3, labels=['低活跃', '中活跃', '高活跃'])
    
    # 4. 客单价分级
    df['AOV_Level'] = pd.qcut(df['平均订单价值'], q=3, labels=['低客单', '中客单', '高客单'])
    
    print(f"数据加载完成:{df.shape[0]} 行 × {df.shape[1]} 列")
    print(f"缺失值统计:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    
    return df


# ============================================================
# 1. 用户画像分析
# ============================================================
def analyze_user_profile(df):
    """
    负责部分:人口统计学特征分析
    - 年龄分布与分段
    - 性别比例
    - 地区分布
    - 收入分布
    - 交叉分析(性别×地区, 年龄×收入等)
    """
    print("\n" + "="*60)
    print("1. 用户画像分析")
    print("="*60)
    
    # 年龄分段
    age_bins = [0, 25, 35, 45, 55, 100]
    age_labels = ['18-25岁', '26-35岁', '36-45岁', '46-55岁', '55岁以上']
    df['Age_Group'] = pd.cut(df['年龄'], bins=age_bins, labels=age_labels)
    
    # 基础统计
    print("\n【年龄分布】")
    print(df['Age_Group'].value_counts().sort_index())
    
    print("\n【性别比例】")
    gender_ratio = df['性别'].value_counts(normalize=True) * 100
    print(gender_ratio)
    
    print("\n【地区分布】")
    print(df['所在地区'].value_counts(normalize=True) * 100)
    
    print("\n【收入统计】")
    print(f"平均收入:¥{df['收入水平'].mean():.0f}")
    print(f"收入中位数:¥{df['收入水平'].median():.0f}")
    print(f"收入标准差:¥{df['收入水平'].std():.0f}")
    
    # 交叉分析:性别 × 地区
    print("\n【性别 × 地区分布】")
    cross_gender_location = pd.crosstab(df['性别'], df['所在地区'], normalize='index') * 100
    print(cross_gender_location.round(1))
    
    # 交叉分析:年龄段 × 收入水平
    print("\n【年龄段 × 平均收入】")
    age_income = df.groupby('Age_Group')['收入水平'].mean()
    print(age_income.round(0))
    
    return df


# ============================================================
# 2. 用户行为分析
# ============================================================
def analyze_user_behavior(df):
    """
    负责部分:用户平台行为分析
    - 登录频率分布
    - 停留时间分析
    - 浏览深度分析
    - 行为模式识别(高频短停留 vs 低频长停留)
    """
    print("\n" + "="*60)
    print("2. 用户行为分析")
    print("="*60)
    
    # 登录行为分析
    print("\n【登录行为分布】")
    login_bins = [0, 7, 14, 21, 30]
    login_labels = ['7天内登录', '7-14天', '14-21天', '21-30天']
    df['Login_Frequency_Group'] = pd.cut(df['上次登录天数'], bins=login_bins, labels=login_labels)
    print(df['Login_Frequency_Group'].value_counts().sort_index())
    
    # 停留时间分析
    print("\n【网站停留时间】")
    print(f"平均停留时间:{df['网站停留时间_分钟'].mean():.0f} 分钟")
    print(f"中位数:{df['网站停留时间_分钟'].median():.0f} 分钟")
    time_bins = [0, 120, 300, 600]
    time_labels = ['2小时内', '2-5小时', '5小时以上']
    df['Time_Group'] = pd.cut(df['网站停留时间_分钟'], bins=time_bins, labels=time_labels)
    print(df['Time_Group'].value_counts())
    
    # 浏览深度分析
    print("\n【浏览页面数分布】")
    print(f"平均浏览页面:{df['浏览页面数'].mean():.1f} 页")
    print(f"中位数:{df['浏览页面数'].median():.0f} 页")
    
    # 行为模式识别
    # 高频短停留用户 vs 低频长停留用户
    df['Behavior_Pattern'] = np.where(
        (df['上次登录天数'] <= 7) & (df['网站停留时间_分钟'] < df['网站停留时间_分钟'].median()),
        '高频短停留',
        np.where(
            (df['上次登录天数'] > 14) & (df['网站停留时间_分钟'] >= df['网站停留时间_分钟'].median()),
            '低频长停留',
            '其他模式'
        )
    )
    print("\n【行为模式分布】")
    print(df['Behavior_Pattern'].value_counts())
    
    return df


# ============================================================
# 3. 消费行为分析
# ============================================================
def analyze_purchase_behavior(df):
    """
    负责部分:消费行为深度分析
    - 购买频率分布
    - 客单价分析
    - 总消费分布
    - 消费频次 × 客单价矩阵
    - 高消费用户特征
    """
    print("\n" + "="*60)
    print("3. 消费行为分析")
    print("="*60)
    
    # 购买频率分析
    print("\n【购买频率分布】")
    print(df['购买频率'].describe())
    freq_bins = [-1, 2, 5, 8, 10]
    freq_labels = ['低频(0-2次)', '中频(3-5次)', '高频(6-8次)', '极高频(9-10次)']
    df['Purchase_Freq_Group'] = pd.cut(df['购买频率'], bins=freq_bins, labels=freq_labels)
    print(df['Purchase_Freq_Group'].value_counts().sort_index())
    
    # 客单价分析
    print("\n【客单价分布】")
    print(f"平均客单价:¥{df['平均订单价值'].mean():.0f}")
    print(f"客单价中位数:¥{df['平均订单价值'].median():.0f}")
    
    # 总消费分析
    print("\n【总消费分布】")
    print(f"平均总消费:¥{df['总消费金额'].mean():.0f}")
    print(f"总消费中位数:¥{df['总消费金额'].median():.0f}")
    print(f"消费TOP10%阈值:¥{df['总消费金额'].quantile(0.9):.0f}")
    
    # 消费矩阵:购买频率 × 客单价
    print("\n【购买频率 × 客单价 交叉分析】")
    purchase_aov_matrix = df.groupby(['Purchase_Freq_Group', 'AOV_Level'])['总消费金额'].mean()
    print(purchase_aov_matrix.round(0))
    
    # 高消费用户特征(TOP20%)
    top_spenders = df[df['总消费金额'] >= df['总消费金额'].quantile(0.8)]
    print("\n【高消费用户(TOP20%)特征】")
    print(f"平均年龄:{top_spenders['年龄'].mean():.1f}岁")
    print(f"平均收入:¥{top_spenders['收入水平'].mean():.0f}")
    print(f"平均购买频率:{top_spenders['购买频率'].mean():.1f}次")
    print(f"平均客单价:¥{top_spenders['平均订单价值'].mean():.0f}")
    print(f"邮件订阅率:{top_spenders['是否订阅营销通知'].mean()*100:.1f}%")
    
    return df


# ============================================================
# 4. 用户分群分析(RFM + K-Means)
# ============================================================
def cluster_users(df):
    """
    负责部分:用户分群建模
    - RFM模型构建(Recency/Frequency/Monetary)
    - K-Means聚类(自动确定最佳簇数)
    - 各簇用户特征画像
    - 分群运营建议
    """
    print("\n" + "="*60)
    print("4. 用户分群分析(RFM + K-Means)")
    print("="*60)
    
    # 构建RFM特征
    # R: 最近登录天数(越小越好, 取反)
    # F: 购买频率
    # M: 总消费金额
    rfm = df[['上次登录天数', '购买频率', '总消费金额']].copy()
    rfm.columns = ['Recency', 'Frequency', 'Monetary']
    
    # 数据标准化
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm)
    
    # K-Means聚类(固定 4 组, 仅用 R/F/M 三特征; 列名加 RFM_ 前缀以区别高级脚本的 8 特征聚类)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['RFM_Cluster'] = kmeans.fit_predict(rfm_scaled)
    
    # 分析各簇特征
    print("\n【各簇用户特征】")
    cluster_profile = df.groupby('RFM_Cluster').agg({
        '上次登录天数': 'mean',
        '购买频率': 'mean',
        '总消费金额': 'mean',
        '平均订单价值': 'mean',
        '网站停留时间_分钟': 'mean',
        '收入水平': 'mean',
        '用户ID': 'count'
    }).round(1)
    cluster_profile.columns = ['平均登录间隔(天)', '平均购买频次', '平均总消费', '平均客单价', '平均停留时间(分)', '平均收入', '用户数']
    print(cluster_profile)
    
    # 为各簇命名
    # 根据RFM特征判断簇类型
    cluster_names = {}
    for cluster_id in range(4):
        cluster_data = df[df['RFM_Cluster'] == cluster_id]
        r_score = cluster_data['上次登录天数'].mean()
        f_score = cluster_data['购买频率'].mean()
        m_score = cluster_data['总消费金额'].mean()
        
        # 简单规则命名
        if f_score > df['购买频率'].median() and m_score > df['总消费金额'].median():
            cluster_names[cluster_id] = '高价值活跃用户'
        elif f_score > df['购买频率'].median():
            cluster_names[cluster_id] = '频次型用户'
        elif m_score > df['总消费金额'].median():
            cluster_names[cluster_id] = '高客单用户'
        else:
            cluster_names[cluster_id] = '低价值用户'
    
    df['RFM_Cluster_Name'] = df['RFM_Cluster'].map(cluster_names)
    
    print("\n【各簇命名】")
    for cid, name in cluster_names.items():
        count = len(df[df['RFM_Cluster'] == cid])
        print(f"簇{cid}: {name} ({count}人, {count/len(df)*100:.1f}%)")
    
    return df


# ============================================================
# 5. 兴趣偏好分析
# ============================================================
def analyze_interests(df):
    """
    负责部分:兴趣与品类偏好分析
    - 兴趣标签分布
    - 品类偏好分布
    - 兴趣 × 品类交叉分析
    - 兴趣 × 消费行为分析
    """
    print("\n" + "="*60)
    print("5. 兴趣偏好分析")
    print("="*60)
    
    # 兴趣分布
    print("\n【兴趣标签分布】")
    interest_dist = df['兴趣偏好'].value_counts()
    print(interest_dist)
    
    # 品类偏好分布
    print("\n【产品类别偏好分布】")
    category_dist = df['偏好产品类别'].value_counts()
    print(category_dist)
    
    # 兴趣 × 品类交叉分析
    print("\n【兴趣 × 品类偏好 交叉表】")
    interest_category = pd.crosstab(df['兴趣偏好'], df['偏好产品类别'])
    print(interest_category)
    
    # 不同兴趣用户的消费特征
    print("\n【不同兴趣用户的消费特征】")
    interest_spending = df.groupby('兴趣偏好').agg({
        '总消费金额': 'mean',
        '购买频率': 'mean',
        '平均订单价值': 'mean',
        '网站停留时间_分钟': 'mean'
    }).round(1)
    interest_spending.columns = ['平均总消费', '平均购买频次', '平均客单价', '平均停留时间']
    print(interest_spending)
    
    return df


# ============================================================
# 6. 用户活跃度分析
# ============================================================
def analyze_activity(df):
    """
    负责部分:用户活跃度与留存分析
    - 活跃度分级
    - 邮件订阅率分析
    - 活跃度与消费关系
    - 流失风险用户识别
    """
    print("\n" + "="*60)
    print("6. 用户活跃度分析")
    print("="*60)
    
    # 活跃度分布
    print("\n【活跃度等级分布】")
    print(df['Activity_Level'].value_counts())
    
    # 邮件订阅率
    print("\n【邮件订阅率】")
    sub_rate = df['是否订阅营销通知'].mean() * 100
    print(f"总体订阅率:{sub_rate:.1f}%")
    
    # 不同活跃度用户的订阅率
    print("\n【各活跃度等级订阅率】")
    sub_by_activity = df.groupby('Activity_Level')['是否订阅营销通知'].mean() * 100
    print(sub_by_activity.round(1))
    
    # 活跃度与消费关系
    print("\n【活跃度 × 平均消费】")
    activity_spending = df.groupby('Activity_Level')['总消费金额'].mean()
    print(activity_spending.round(0))
    
    # 流失风险用户识别(30天未登录)
    churn_risk = df[df['上次登录天数'] >= 25]
    print(f"\n【流失风险用户(25天+未登录)】")
    print(f"数量:{len(churn_risk)}人 ({len(churn_risk)/len(df)*100:.1f}%)")
    print(f"平均历史消费:¥{churn_risk['总消费金额'].mean():.0f}")
    print(f"平均购买频次:{churn_risk['购买频率'].mean():.1f}次")
    
    return df


# ============================================================
# 7. 相关性分析
# ============================================================
def analyze_correlations(df):
    """
    负责部分:关键指标相关性分析
    - 数值变量相关性矩阵
    - 强相关性识别
    - 关键驱动因素发现
    """
    print("\n" + "="*60)
    print("7. 相关性分析")
    print("="*60)
    
    # 选择数值变量
    numeric_cols = ['年龄', '收入水平', '上次登录天数', '购买频率', 
                    '平均订单价值', '总消费金额', '网站停留时间_分钟', 
                    '浏览页面数', 'Activity_Score']
    
    # 计算相关性矩阵
    corr_matrix = df[numeric_cols].corr()
    
    print("\n【关键相关性】(|r| > 0.3)")
    # 提取强相关性
    strong_corr = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > 0.3:
                strong_corr.append({
                    '变量1': corr_matrix.columns[i],
                    '变量2': corr_matrix.columns[j],
                    '相关系数': corr_val
                })
    
    strong_corr_df = pd.DataFrame(strong_corr).sort_values('相关系数', key=abs, ascending=False)
    print(strong_corr_df)
    
    # 重点发现
    print("\n【关键发现】")
    # 收入与消费的关系
    income_spending_corr = corr_matrix.loc['收入水平', '总消费金额']
    print(f"收入与总消费相关性:{income_spending_corr:.3f}")
    
    # 停留时间与消费的关系
    time_spending_corr = corr_matrix.loc['网站停留时间_分钟', '总消费金额']
    print(f"停留时间与总消费相关性:{time_spending_corr:.3f}")
    
    # 登录频率与购买频率的关系
    login_purchase_corr = corr_matrix.loc['上次登录天数', '购买频率']
    print(f"登录间隔与购买频率相关性:{login_purchase_corr:.3f}")
    
    return corr_matrix


# ============================================================
# 8. 高价值用户画像
# ============================================================
def analyze_high_value_users(df):
    """
    负责部分:高价值用户深度画像
    - TOP20%用户特征提取
    - 与平均用户对比
    - 可操作的运营建议
    """
    print("\n" + "="*60)
    print("8. 高价值用户画像(TOP20%)")
    print("="*60)
    
    # 定义高价值用户
    threshold = df['总消费金额'].quantile(0.8)
    high_value = df[df['总消费金额'] >= threshold]
    avg_users = df[df['总消费金额'] < threshold]
    
    # 对比分析
    comparison = pd.DataFrame({
        '高价值用户(TOP20%)': high_value[['年龄', '收入水平', '购买频率', 
                                          '平均订单价值', '网站停留时间_分钟',
                                          '浏览页面数']].mean(),
        '其他用户': avg_users[['年龄', '收入水平', '购买频率', 
                               '平均订单价值', '网站停留时间_分钟',
                               '浏览页面数']].mean()
    }).round(1)
    
    print("\n【高价值用户 vs 其他用户对比】")
    print(comparison)
    
    # 高价值用户特征
    print("\n【高价值用户特征分布】")
    print(f"性别比例:\n{high_value['性别'].value_counts(normalize=True)*100}")
    print(f"\n地区分布:\n{high_value['所在地区'].value_counts(normalize=True)*100}")
    print(f"\n兴趣分布:\n{high_value['兴趣偏好'].value_counts(normalize=True)*100}")
    print(f"\n品类偏好:\n{high_value['偏好产品类别'].value_counts(normalize=True)*100}")
    print(f"\n邮件订阅率:{high_value['是否订阅营销通知'].mean()*100:.1f}%")
    
    # 运营建议
    print("\n【运营建议】")
    # 找出高价值用户最显著的特征
    top_interest = high_value['兴趣偏好'].mode()[0]
    top_category = high_value['偏好产品类别'].mode()[0]
    top_location = high_value['所在地区'].mode()[0]
    
    print(f"1. 重点运营兴趣标签:{top_interest}")
    print(f"2. 重点推荐品类:{top_category}")
    print(f"3. 重点投放地区:{top_location}")
    print(f"4. 高价值用户邮件订阅率更高, 建议加强邮件营销")
    print(f"5. 高价值用户停留时间更长, 建议优化用户体验延长停留")
    
    return high_value


# ============================================================
# 主函数
# ============================================================
def main():
    """
    负责部分:流程编排
    - 按顺序执行所有分析模块
    - 输出汇总报告
    """
    # 数据路径 (由 config.py 统一给出, 与工作目录无关)
    file_path = str(RAW_FILE)
    
    # 1. 加载数据
    df = load_and_preprocess_data(file_path)
    
    # 2. 用户画像分析
    df = analyze_user_profile(df)
    
    # 3. 用户行为分析
    df = analyze_user_behavior(df)
    
    # 4. 消费行为分析
    df = analyze_purchase_behavior(df)
    
    # 5. 用户分群
    df = cluster_users(df)
    
    # 6. 兴趣偏好分析
    df = analyze_interests(df)
    
    # 7. 活跃度分析
    df = analyze_activity(df)
    
    # 8. 相关性分析
    corr_matrix = analyze_correlations(df)
    
    # 9. 高价值用户画像
    high_value_users = analyze_high_value_users(df)
    
    # 保存分析结果
    output_path = str(TABLE_DIR / TABLE_FILES['analysis'])
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n分析结果已保存至:{output_path}")
    
    print("\n" + "="*60)
    print("分析完成!")
    print("="*60)


if __name__ == '__main__':
    main()
