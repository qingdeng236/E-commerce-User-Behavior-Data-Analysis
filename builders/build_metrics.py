# -*- coding: utf-8 -*-
"""
单一事实源: 汇总全部分析指标到 outputs/metrics.json

定位:
- 所有对外文档(README/项目报告/报告)里的数字只能从 metrics.json 取,
  不允许手工抄写;
- 指标来源分三类: 原始数据复算、派生表读取、运行期统计量(run_stats.json)。

前置: 先运行 ecommerce_analysis.py 与 advanced_analysis.py
用法: python builders/build_metrics.py
输出: outputs/metrics.json
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

# 分析代码在 scripts/, 生成代码在 builders/, 统一复用 scripts/config.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from config import (RAW_FILE, TABLE_DIR, METRICS_FILE, TABLE_FILES,
                    ensure_dirs, rel)

OUT = {}


def load_table(key):
    p = TABLE_DIR / TABLE_FILES[key]
    if not p.exists():
        raise FileNotFoundError(f"缺少派生表 {p}, 请先运行分析脚本")
    return pd.read_csv(p)


def build_profile():
    df = pd.read_csv(RAW_FILE)
    df.columns = df.columns.str.strip()
    df["用户ID"] = df["用户ID"].astype(str).str.replace("#", "").astype(int)

    num = [c for c in df.select_dtypes(include=[np.number]).columns if c != "用户ID"]
    iqr_out = {}
    for c in num:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        iqr_out[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())

    behavior = ["上次登录天数", "购买频率", "平均订单价值", "总消费金额",
                "网站停留时间_分钟", "浏览页面数", "是否订阅营销通知"]
    profile_fields = ["年龄", "性别", "所在地区", "收入水平", "兴趣偏好"]

    return {
        "n_users": int(len(df)),
        "n_columns_raw": int(df.shape[1]),
        "n_unique_id": int(df["用户ID"].nunique()),
        "n_non_id_attrs": int(len([c for c in df.columns if c not in ("Unnamed: 0", "用户ID")])),
        "n_behavior_fields": len(behavior),
        "n_profile_fields": len(profile_fields),
        "missing_total": int(df.isna().sum().sum()),
        "dup_rows": int(df.duplicated().sum()),
        "iqr_outlier_total": int(sum(iqr_out.values())),
        "max_abs_skew": round(float(max(abs(df[c].skew()) for c in num)), 4),
        "cardinality": {c: int(df[c].nunique()) for c in num},
        "spend_mean": round(float(df["总消费金额"].mean()), 2),
        "spend_median": round(float(df["总消费金额"].median()), 2),
        "spend_max": round(float(df["总消费金额"].max()), 2),
        "recency_range": [int(df["上次登录天数"].min()), int(df["上次登录天数"].max())],
        "freq_range": [int(df["购买频率"].min()), int(df["购买频率"].max())],
    }


def build_hypothesis():
    hyp = load_table("hypothesis")
    rows = []
    for _, r in hyp.iterrows():
        rows.append({
            "hypothesis": r["假设"],
            "method": r["检验方法"],
            "stat": str(r["统计量"]),
            "p": float(r["p值"]),
            "effect": str(r["效应量"]),
            "conclusion": r["结论"],
        })
    p_main = {x["hypothesis"]: x["p"] for x in rows if x["hypothesis"].startswith("H")}
    five = [v for k, v in p_main.items() if "(单调)" not in k]
    return {
        "rows": rows,
        "n_tests": len(rows),
        "n_hypotheses": 5,
        "n_significant": int(sum(1 for p in five if p < 0.05)),
        "n_not_significant": int(sum(1 for p in five if p >= 0.05)),
        "min_p": min(five),
        "h5_p": p_main.get("H5: 收入→消费(线性)"),
        "bonferroni_threshold": round(0.05 / 5, 4),
    }


def build_chi2():
    c = load_table("chi2")
    return {
        "n_pairs": int(len(c)),
        "rows": [{
            "a": r["变量A"], "b": r["变量B"],
            "chi2": float(r["卡方值"]), "p": float(r["p值"]),
            "cramers_v": float(r["Cramer's V"]),
            "min_expected": float(r["最小期望频数"]),
            "conclusion": r["结论"],
        } for _, r in c.iterrows()],
        "max_cramers_v": round(float(c["Cramer's V"].max()), 4),
        "min_p": round(float(c["p值"].min()), 4),
        "all_not_significant": bool((c["p值"] >= 0.05).all()),
    }


def build_rfm():
    r = load_table("rfm")
    bins = {
        "R": {int(k): int(v) for k, v in r["R_Score"].value_counts().sort_index().items()},
        "F": {int(k): int(v) for k, v in r["F_Score"].value_counts().sort_index().items()},
        "M": {int(k): int(v) for k, v in r["M_Score"].value_counts().sort_index().items()},
    }
    counts = {k: int(v) for k, v in r["Segment"].value_counts().items()}
    return {
        "bins": bins,
        "bins_equal": {k: (max(v.values()) - min(v.values())) <= 2 for k, v in bins.items()},
        "segment_counts": counts,
        "segment_share": {k: round(v / len(r) * 100, 1) for k, v in counts.items()},
        "mean_score": round(float(r["RFM_Score"].mean()), 2),
        "score_range": [int(r["RFM_Score"].min()), int(r["RFM_Score"].max())],
        "score_dist": {int(k): int(v) for k, v in r["RFM_Score"].value_counts().sort_index().items()},
    }


def build_value():
    clv = load_table("clv")
    spend_hi = clv[clv["RFM_Segment"] == "高价值用户"]
    spend_lo = clv[clv["RFM_Segment"] == "流失用户"]
    top = clv.nlargest(max(1, int(round(len(clv) * 0.06))), "CLV_Estimate")

    def safe_ratio(a, b):
        return round(float(a / b), 2) if b else None

    return {
        "clv_mean": round(float(clv["CLV_Estimate"].mean()), 2),
        "clv_median": round(float(clv["CLV_Estimate"].median()), 2),
        "clv_std": round(float(clv["CLV_Estimate"].std()), 2),
        "clv_max": round(float(clv["CLV_Estimate"].max()), 2),
        "clv_p95": round(float(clv["CLV_Estimate"].quantile(0.95)), 2),
        "clv_skew": round(float(clv["CLV_Estimate"].skew()), 2),
        "clv_zero_users": int((clv["CLV_Estimate"] == 0).sum()),
        "clv_corr_spend": round(float(clv["CLV_Estimate"].corr(clv["总消费金额"])), 4),
        "clv_corr_recency": round(float(clv["CLV_Estimate"].corr(clv["上次登录天数"])), 4),
        "lifespan_max": round(float(clv["Expected_Lifespan_Months"].max()), 2),
        "inactivity_max": round(float(clv["Inactivity_Score"].max()), 4),
        "top_n": int(len(top)),
        "top_clv_mean": round(float(top["CLV_Estimate"].mean()), 2),
        "top_clv_share": round(float(top["CLV_Estimate"].sum() / clv["CLV_Estimate"].sum() * 100), 1),
        "rfm_high_n": int(len(spend_hi)),
        "rfm_high_spend": round(float(spend_hi["总消费金额"].mean()), 2),
        "rfm_lost_n": int(len(spend_lo)),
        "rfm_lost_spend": round(float(spend_lo["总消费金额"].mean()), 2),
        "rfm_high_clv": round(float(spend_hi["CLV_Estimate"].mean()), 2),
        "rfm_lost_clv": round(float(spend_lo["CLV_Estimate"].mean()), 2),
        "ratio_spend_high_vs_lost": safe_ratio(spend_hi["总消费金额"].mean(), spend_lo["总消费金额"].mean()),
        "ratio_clv_high_vs_lost": safe_ratio(spend_hi["CLV_Estimate"].mean(), spend_lo["CLV_Estimate"].mean()),
        "tier_table": {
            str(k): {"mean": round(float(v["CLV_Estimate"].mean()), 1), "n": int(len(v))}
            for k, v in clv.groupby("CLV_Tier", observed=True)
        },
    }


def build_clustering(run_stats):
    c = load_table("cluster")
    cl = run_stats.get("clustering", {})
    counts = {k: int(v) for k, v in c["Cluster_K"].value_counts().sort_index().items()}
    return {
        "n_features": 8,
        "n_behavior_features": 6,
        "best_k": int(c["Cluster_K"].nunique()),
        "silhouette_by_k": cl.get("silhouette_by_k", {}),
        "kmeans_silhouette": cl.get("kmeans_silhouette"),
        "agglomerative_silhouette": cl.get("agglomerative_silhouette"),
        "k4_silhouette": cl.get("silhouette_by_k", {}).get("4"),
        "seed_ari": cl.get("seed_ari", []),
        "seed_ari_min": cl.get("seed_ari_min"),
        "cluster_sizes": counts,
        "ops_segment_counts": {k: int(v) for k, v in c["Ops_Segment"].value_counts().items()},
        "n_ops_segments": int(c["Ops_Segment"].nunique()),
    }


def build_churn(run_stats):
    ch = load_table("churn")
    cs = run_stats.get("churn", {})
    return {
        "label_rule": "上次登录天数 >= 21",
        "churn_n": int(ch["Churn"].sum()),
        "churn_rate": round(float(ch["Churn"].mean() * 100), 1),
        "n_features": cs.get("n_features"),
        "lr_cv_auc": cs.get("lr_cv_auc"),
        "lr_cv_std": cs.get("lr_cv_std"),
        "rf_cv_auc": cs.get("rf_cv_auc"),
        "rf_cv_std": cs.get("rf_cv_std"),
        "lr_test_auc": cs.get("lr_test_auc"),
        "rf_test_auc": cs.get("rf_test_auc"),
        "best_model": cs.get("best_model"),
        "oof_zero_share": round(float((ch["Churn_Prob_OOF"] == 0).mean() * 100), 1),
        "oof_n": int(ch["Churn_Prob_OOF"].notna().sum()),
        "feature_importance": cs.get("feature_importance", {}),
        "near_random": bool(max(cs.get("lr_test_auc", 0), cs.get("rf_test_auc", 0)) < 0.6),
    }


def build_ab():
    def n_per_group(p1, p2, alpha=0.05, power=0.8):
        za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
        pbar = (p1 + p2) / 2
        return int(np.ceil(((za * np.sqrt(2 * pbar * (1 - pbar))
                             + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2) / (p2 - p1) ** 2))

    return {
        "alpha": 0.05, "power": 0.8,
        "scenarios": {
            "基线 50% → 60% (+10pp)": n_per_group(0.50, 0.60),
            "基线 10% → 11% (+10% 相对)": n_per_group(0.10, 0.11),
            "基线 10% → 12% (+2pp)": n_per_group(0.10, 0.12),
            "基线 5% → 5.5% (+10% 相对)": n_per_group(0.05, 0.055),
        },
    }


def build_deliverables():
    charts = list((TABLE_DIR.parent / "charts").glob("*.png"))
    return {
        "n_charts": len(charts),
        "has_combined_chart": (TABLE_DIR.parent / "all_charts_combined.png").exists(),
        "tables": {k: v for k, v in TABLE_FILES.items()},
        "raw_file": rel(RAW_FILE),
        "data_source_name": "Kaggle - ecommerce-product-recommendation-collaborative",
        "data_source_url": "https://www.kaggle.com/datasets/kartikeybartwal/ecommerce-product-recommendation-collaborative",
    }


def main():
    ensure_dirs()
    stats_path = TABLE_DIR / "run_stats.json"
    run_stats = {}
    if stats_path.exists():
        run_stats = json.loads(stats_path.read_text(encoding="utf-8"))

    OUT["meta"] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
        "sklearn": __import__("sklearn").__version__,
        "source": "raw data + outputs/tables/*.csv + run_stats.json",
    }
    OUT["profile"] = build_profile()
    OUT["hypothesis"] = build_hypothesis()
    OUT["chi2"] = build_chi2()
    OUT["rfm"] = build_rfm()
    OUT["value"] = build_value()
    OUT["clustering"] = build_clustering(run_stats)
    OUT["churn"] = build_churn(run_stats)
    OUT["ab"] = build_ab()
    OUT["deliverables"] = build_deliverables()

    METRICS_FILE.write_text(json.dumps(OUT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"指标已写入: {METRICS_FILE}")
    print(f"  数据画像: {OUT['profile']['n_users']} 用户 / {OUT['profile']['n_non_id_attrs']} 个非 ID 属性")
    print(f"  假设检验: 显著 {OUT['hypothesis']['n_significant']}/{OUT['hypothesis']['n_hypotheses']}")
    print(f"  卡方检验: {OUT['chi2']['n_pairs']} 组, 全部不显著={OUT['chi2']['all_not_significant']}")
    print(f"  RFM 分层: {OUT['rfm']['segment_counts']}")
    print(f"  聚类: k={OUT['clustering']['best_k']}, 轮廓系数={OUT['clustering']['kmeans_silhouette']}")
    print(f"  流失模型: LR={OUT['churn']['lr_test_auc']}, RF={OUT['churn']['rf_test_auc']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
