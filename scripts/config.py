# -*- coding: utf-8 -*-
"""
全局路径配置

所有脚本通过本模块获取路径, 不再使用相对路径硬编码,
因此可以从任意工作目录运行 (python scripts/xxx.py 或 python builders/xxx.py)。
"""
from pathlib import Path

# 项目根目录 (scripts/ 的上一级)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_FILE = DATA_DIR / "user_personalized_features.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
CHART_DIR = OUTPUT_DIR / "charts"
METRICS_FILE = OUTPUT_DIR / "metrics.json"

NOTEBOOK_DIR = PROJECT_ROOT / "notebook"
TEST_DIR = PROJECT_ROOT / "tests"

# 派生结果表文件名 (单一事实源, 文档与校验脚本统一引用)
TABLE_FILES = {
    "analysis": "analysis_result.csv",
    "rfm": "rfm_analysis.csv",
    "cluster": "cluster_results.csv",
    "clv": "clv_analysis.csv",
    "hypothesis": "hypothesis_test_results.csv",
    "chi2": "chi2_results.csv",
    "churn": "churn_prediction.csv",
    "advanced": "advanced_analysis_result.csv",
}


def ensure_dirs():
    """创建全部输出目录"""
    for d in (DATA_DIR, TABLE_DIR, CHART_DIR):
        d.mkdir(parents=True, exist_ok=True)


def rel(path):
    """把绝对路径转成相对项目根目录的字符串, 便于写进文档

    只接受项目内路径; 项目外路径原样返回, 避免在生成文档时抛异常。
    """
    p = Path(path).resolve()
    try:
        return str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")
