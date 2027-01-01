# -*- coding: utf-8 -*-
"""
流水线断言测试 (不依赖 pytest, 也可用 pytest 运行)

用法:
    python tests/test_pipeline.py
    pytest tests/test_pipeline.py -q
"""
import json
import os
import sys

import pandas as pd

# 让 tests/ 下的脚本能 import 到 scripts/config.py
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from config import RAW_FILE, TABLE_DIR, METRICS_FILE, TABLE_FILES  # noqa: E402


def _load(key):
    return pd.read_csv(TABLE_DIR / TABLE_FILES[key])


def test_raw_data_integrity():
    df = pd.read_csv(RAW_FILE)
    assert len(df) == 1000, f"原始数据应为 1000 行, 实际 {len(df)}"
    assert df.shape[1] == 15, f"原始数据应为 15 列, 实际 {df.shape[1]}"
    assert int(df.isna().sum().sum()) == 0, "原始数据不应有缺失值"


def test_no_duplicate_user_id():
    df = _load("analysis")
    assert df["用户ID"].is_unique, "用户 ID 必须唯一"


def test_all_tables_have_expected_rows():
    # 逐用户表 1000 行; 汇总表按自身行数
    per_user = ["analysis", "rfm", "cluster", "clv", "churn", "advanced"]
    for key in per_user:
        df = _load(key)
        assert len(df) == 1000, f"{TABLE_FILES[key]} 行数应为 1000, 实际 {len(df)}"
    assert len(_load("hypothesis")) == 6, "假设检验表应为 6 行 (H1-H4 + H5 两行)"
    assert len(_load("chi2")) == 5, "卡方表应为 5 行"


def test_rfm_bins_are_equal_frequency():
    rfm = _load("rfm")
    for col in ["R_Score", "F_Score", "M_Score"]:
        vc = rfm[col].value_counts()
        assert vc.max() - vc.min() <= 2, f"{col} 分箱不均: {sorted(vc.values.tolist())}"


def test_five_hypotheses_and_one_significant():
    hyp = _load("hypothesis")
    five = hyp[~hyp["假设"].str.contains("单调")]
    assert len(five) == 5, f"应有 5 个假设, 实际 {len(five)}"
    sig = int((five["p值"].astype(float) < 0.05).sum())
    assert sig == 1, f"应只有 1 个显著假设, 实际 {sig}"


def test_chi2_table_complete():
    chi2 = _load("chi2")
    assert len(chi2) == 5, f"卡方应有 5 组, 实际 {len(chi2)}"
    assert bool((chi2["最小期望频数"] >= 5).all()), "存在期望频数 < 5 的组合, 不适合皮尔逊卡方"


def test_churn_probability_has_no_placeholder_zero():
    churn = _load("churn")
    assert "Churn_Prob_OOF" in churn.columns, "缺少 OOF 概率列"
    zero_share = float((churn["Churn_Prob_OOF"] == 0).mean())
    assert zero_share < 0.5, f"疑似占位 0 填充, 0 值占比 {zero_share:.1%}"
    assert int(churn["Churn_Prob_OOF"].notna().sum()) == 1000, "OOF 概率未覆盖全量用户"


def test_cluster_columns_are_disambiguated():
    adv = _load("advanced")
    assert "Ops_Segment" in adv.columns, "缺少运营标签列"
    assert "Cluster" not in adv.columns, "不应再出现裸 Cluster 列"
    base = _load("analysis")
    assert "RFM_Cluster" in base.columns, "基础脚本应输出 RFM_Cluster"


def test_value_score_renamed():
    clv = _load("clv")
    assert "CLV_Estimate" in clv.columns, "缺少 CLV_Estimate"
    assert "Inactivity_Score" in clv.columns, "缺少 Inactivity_Score"


def test_metrics_consistent_with_tables():
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    assert metrics["profile"]["n_users"] == 1000
    assert sum(metrics["rfm"]["segment_counts"].values()) == 1000
    assert metrics["churn"]["churn_n"] == int(_load("churn")["Churn"].sum())


def test_charts_exist():
    charts = list((TABLE_DIR.parent / "charts").glob("*.png"))
    assert len(charts) >= 18, f"图表数量不足, 实际 {len(charts)}"


def test_dashboard_exists():
    p = TABLE_DIR.parent.parent / "展示页.html"
    assert p.exists(), "缺少 展示页.html, 请先运行 python builders/build_dashboard.py"
    text = p.read_text(encoding="utf-8")
    assert "data:image/png;base64," in text, "展示页未内嵌图表"


if __name__ == "__main__":
    failed, passed = 0, 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"[PASS] {name}")
                passed += 1
            except AssertionError as e:
                print(f"[FAIL] {name}: {e}")
                failed += 1
    print(f"\n通过 {passed} 项, 失败 {failed} 项")
    sys.exit(0 if failed == 0 else 1)
