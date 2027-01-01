# -*- coding: utf-8 -*-
"""
一致性校验: 断言 metrics.json 与派生物一致, 并扫描文档中的过时表述

两层校验:
  A. 数据层: 行数/唯一 ID/缺失/分箱人数/分层人数/模型指标范围/输出列清单
  B. 文档层: 禁用词黑名单扫描 (防止"18 倍""14 个行为特征""指数衰减"等旧口径回流)

用法: python builders/validate.py
退出码: 0 全部通过; 1 存在失败项
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

# 分析代码在 scripts/, 生成代码在 builders/, 统一复用 scripts/config.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from config import PROJECT_ROOT, TABLE_DIR, METRICS_FILE, TABLE_FILES

FAILS = []
PASSES = []


def check(name, cond, detail=""):
    if cond:
        PASSES.append((name, detail))
    else:
        FAILS.append((name, detail))


# ============================================================
# A. 数据层
# ============================================================
BANNED_DOC_PATTERNS = {
    "14 个行为特征": r"14\s*个行为特征",
    "14 个原始特征": r"14\s*个原始特征",
    "18 倍": r"18\s*倍",
    "指数衰减": r"指数衰减",
    "np.exp(": r"np\.exp\(",
    "固定 k=4 行为聚类": r"固定\s*[kK]\s*=\s*4",
    "所有假设均不显著": r"所有假设(检验)?(均|都)",
    "p 值均 > 0.05": r"p\s*值均\s*>\s*0\.05",
    "CLV 分布均匀": r"CLV\s*分布均匀",
    "385 人/组(无基线)": r"每组至少\s*385",
    "Churn_Prob > 0.6": r"Churn_Prob\s*>",
    "SHAP 可解释性": r"SHAP",
    "AUC 0.501(平均值)": r"0\.501",
}

# 逐用户表必须 1000 行; 汇总表按自身行数校验
PER_USER_TABLES = {"analysis", "rfm", "cluster", "clv", "churn", "advanced"}
AGGREGATE_ROWS = {"hypothesis": 6, "chi2": 5}

# 这些行属于"引用旧口径做对照", 不算违规
EXEMPT_KEYWORDS = ["禁止", "禁用", "不得", "不能说", "不能把", "旧版", "初版", "反例", "曾经", "LEGACY-QUOTE"]

# 整节豁免: 文件 -> [(起始正则, 结束正则或 None)]
EXEMPT_SECTIONS = {
    "口径说明.md": [(r"^## 三、禁用表述", r"^## 四、")],
    "项目报告.md": [(r"^## 附：与 2026-08 初版的差异", None)],
}


def validate_tables(metrics):
    for key, fname in TABLE_FILES.items():
        p = TABLE_DIR / fname
        check(f"派生表存在: {fname}", p.exists(), str(p))
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if key in PER_USER_TABLES:
            check(f"派生表行数=1000: {fname}", len(df) == 1000, f"实际 {len(df)}")
        elif key in AGGREGATE_ROWS:
            check(f"汇总表行数={AGGREGATE_ROWS[key]}: {fname}",
                  len(df) == AGGREGATE_ROWS[key], f"实际 {len(df)}")
        if "用户ID" in df.columns:
            check(f"用户 ID 唯一: {fname}", df["用户ID"].is_unique, f"重复 {df['用户ID'].duplicated().sum()}")

    # RFM 分箱必须等分
    rfm = pd.read_csv(TABLE_DIR / TABLE_FILES["rfm"])
    for col in ["R_Score", "F_Score", "M_Score"]:
        vc = rfm[col].value_counts()
        check(f"RFM 分箱等分: {col}", (vc.max() - vc.min()) <= 2, f"{sorted(vc.values.tolist())}")

    # 假设检验: 5 个假设 / 1 个显著
    hyp = pd.read_csv(TABLE_DIR / TABLE_FILES["hypothesis"])
    five = hyp[~hyp["假设"].str.contains("单调")]
    n_sig = int((five["p值"].astype(float) < 0.05).sum())
    check("假设检验: 5 个假设", len(five) == 5, f"实际 {len(five)}")
    check("假设检验: 显著数=1", n_sig == 1, f"实际 {n_sig}")

    # 卡方: 5 组且期望频数达标
    chi2 = pd.read_csv(TABLE_DIR / TABLE_FILES["chi2"])
    check("卡方: 5 组", len(chi2) == 5, f"实际 {len(chi2)}")
    check("卡方: 最小期望频数>=5", bool((chi2["最小期望频数"] >= 5).all()))

    # 流失概率列: 不允许出现占位 0
    churn = pd.read_csv(TABLE_DIR / TABLE_FILES["churn"])
    check("流失概率列无占位 0", "Churn_Prob_OOF" in churn.columns
          and float((churn["Churn_Prob_OOF"] == 0).mean()) < 0.5,
          f"0 值占比 {(churn['Churn_Prob_OOF'] == 0).mean() * 100:.1f}%")
    check("流失概率列覆盖全量", int(churn["Churn_Prob_OOF"].notna().sum()) == 1000)

    # 聚类列名区分: 不得再出现裸 Cluster / Cluster_Name
    adv = pd.read_csv(TABLE_DIR / TABLE_FILES["advanced"])
    check("不再有裸 Cluster 列", "Cluster" not in adv.columns and "Cluster_Name" not in adv.columns,
          f"现有列: {[c for c in adv.columns if 'Cluster' in c]}")
    check("运营标签列存在", "Ops_Segment" in adv.columns)

    # 价值评分口径
    clv = pd.read_csv(TABLE_DIR / TABLE_FILES["clv"])
    check("Inactivity_Score 存在", "Inactivity_Score" in clv.columns)
    check("CLV 更名为 CLV_Estimate", "CLV_Estimate" in clv.columns and "CLV" not in clv.columns)

    # metrics 与表一致
    check("metrics 行数一致", metrics["profile"]["n_users"] == len(rfm))
    check("metrics RFM 分层人数一致",
          sum(metrics["rfm"]["segment_counts"].values()) == len(rfm),
          str(metrics["rfm"]["segment_counts"]))


# ============================================================
# B. 文档层
# ============================================================
DOC_GLOBS = ["README.md", "项目报告.md", "口径说明.md"]


def _exempt_lines(name, lines):
    """计算整节豁免的行号集合"""
    exempt = set()
    for start_pat, end_pat in EXEMPT_SECTIONS.get(name, []):
        inside = False
        for i, line in enumerate(lines, 1):
            if not inside and re.search(start_pat, line):
                inside = True
                exempt.add(i)
                continue
            if inside:
                if end_pat and re.search(end_pat, line):
                    inside = False
                    continue
                exempt.add(i)
    return exempt


def validate_docs():
    for name in DOC_GLOBS:
        p = PROJECT_ROOT / name
        if not p.exists():
            check(f"文档存在: {name}", False, str(p))
            continue
        lines = p.read_text(encoding="utf-8").split("\n")
        exempt = _exempt_lines(name, lines)
        for label, pattern in BANNED_DOC_PATTERNS.items():
            hits = []
            for i, line in enumerate(lines, 1):
                if i in exempt:
                    continue
                if any(kw in line for kw in EXEMPT_KEYWORDS):
                    continue
                if re.search(pattern, line):
                    hits.append(i)
            check(f"文档禁用词 [{name}] {label}", len(hits) == 0, f"命中行: {hits}")
    check("展示页存在: 展示页.html", (PROJECT_ROOT / "展示页.html").exists(), "运行 python builders/build_dashboard.py")


def main():
    if not METRICS_FILE.exists():
        print("缺少 metrics.json, 请先运行 python builders/build_metrics.py")
        return 1
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))

    validate_tables(metrics)
    validate_docs()

    print("=" * 66)
    print("  一致性校验结果")
    print("=" * 66)
    for name, detail in PASSES:
        print(f"  [PASS] {name}")
    for name, detail in FAILS:
        print(f"  [FAIL] {name}   {detail}")
    print("-" * 66)
    print(f"  通过 {len(PASSES)} 项, 失败 {len(FAILS)} 项")
    print("=" * 66)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
