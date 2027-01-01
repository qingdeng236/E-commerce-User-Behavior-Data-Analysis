# -*- coding: utf-8 -*-
"""
Notebook 生成器: 把 notebook 变成脚本的"薄封装可执行报告"

目的: 消除"notebook 内联实现 + scripts 实现"两套代码各自演化导致的版本漂移。
notebook 只负责调用与分析展示, 不再复制一份分析逻辑。

用法:
    python builders/build_notebook.py            # 只生成 .ipynb
    python builders/build_notebook.py --execute  # 生成并执行(嵌入输出)
"""
import sys
from pathlib import Path

import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

# 分析代码在 scripts/, 生成代码在 builders/, 统一复用 scripts/config.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from config import NOTEBOOK_DIR, PROJECT_ROOT

OUT = NOTEBOOK_DIR / "ecommerce_complete_analysis.ipynb"


def build():
    cells = []

    cells.append(new_markdown_cell(
        "# 电商用户行为数据分析 - 可执行报告\n"
        "\n"
        "> 本 Notebook 是 `scripts/` 的**薄封装**：分析逻辑只有一份实现（在 scripts 里），\n"
        "> 生成与校验代码在 `builders/`；这里只负责按顺序调用、展示结果表与图表，避免出现两套代码各自演化。\n"
        ">\n"
        "> 所有数字来自 `outputs/metrics.json`，与 README / 项目报告完全同源。\n"
        "\n"
        "## 运行方式\n"
        "\n"
        "```bash\n"
        "python builders/build_notebook.py --execute\n"
        "```"
    ))

    cells.append(new_markdown_cell("## 0. 环境准备"))
    cells.append(new_code_cell(
        "import os, sys\n"
        "from pathlib import Path\n"
        "\n"
        "# 定位项目根目录 (兼容在 notebook/ 或项目根目录启动)\n"
        "cwd = Path.cwd()\n"
        "ROOT = cwd.parent if cwd.name == 'notebook' else cwd\n"
        "sys.path.insert(0, str(ROOT / 'scripts'))\n"
        "sys.path.insert(0, str(ROOT / 'builders'))\n"
        "os.chdir(ROOT)\n"
        "\n"
        "import pandas as pd\n"
        "print('项目根目录:', ROOT)\n"
        "print('pandas', pd.__version__)"
    ))

    cells.append(new_markdown_cell(
        "## 1. 基础 EDA 与 RFM 聚类\n"
        "\n"
        "调用 `ecommerce_analysis.main()`：清洗、8 个模块的描述性分析、RFM 三特征 k=4 聚类，"
        "输出 `outputs/tables/analysis_result.csv`。"
    ))
    cells.append(new_code_cell(
        "import ecommerce_analysis as base\n"
        "base.main()"
    ))

    cells.append(new_markdown_cell(
        "## 2. 深度分析（统计检验 / 聚类 / 价值评分 / 流失模型）\n"
        "\n"
        "调用 `advanced_analysis.main()`，涵盖 CRISP-DM 的八个阶段，"
        "包括补做的卡方检验、rank 等分位 RFM、轮廓系数与随机种子稳定性、"
        "Pipeline 防泄漏的流失模型与全量 OOF 概率。"
    ))
    cells.append(new_code_cell(
        "import advanced_analysis as adv\n"
        "adv.main()"
    ))

    cells.append(new_markdown_cell("## 3. 图表生成（Agg 后端，只落盘不弹窗）"))
    cells.append(new_code_cell(
        "import visualization as viz\n"
        "viz.main()\n"
        "\n"
        "import combine_charts\n"
        "combine_charts.main()"
    ))

    cells.append(new_markdown_cell(
        "## 4. 汇总指标（单一事实源）\n"
        "\n"
        "`builders/build_metrics.py` 把原始数据、派生表、运行期统计量汇总成 `outputs/metrics.json`。"
    ))
    cells.append(new_code_cell(
        "import build_metrics\n"
        "build_metrics.main()\n"
        "\n"
        "import json\n"
        "M = json.loads((ROOT / 'outputs' / 'metrics.json').read_text(encoding='utf-8'))\n"
        "print('指标字段:', list(M.keys()))"
    ))

    cells.append(new_markdown_cell("## 5. 关键结果：假设检验与卡方关联检验"))
    cells.append(new_code_cell(
        "print('=== 5 个业务假设 ===')\n"
        "display(pd.read_csv('outputs/tables/hypothesis_test_results.csv'))\n"
        "print('=== 分类变量关联检验 ===')\n"
        "display(pd.read_csv('outputs/tables/chi2_results.csv'))"
    ))

    cells.append(new_markdown_cell("## 6. 关键结果：RFM 分层与聚类"))
    cells.append(new_code_cell(
        "rfm = pd.read_csv('outputs/tables/rfm_analysis.csv')\n"
        "print('分箱人数（应均为 200 人）:')\n"
        "for c in ['R_Score', 'F_Score', 'M_Score']:\n"
        "    print(' ', c, sorted(rfm[c].value_counts().values.tolist()))\n"
        "\n"
        "seg = rfm['Segment'].value_counts()\n"
        "print('\\nRFM 分层:')\n"
        "print(seg.to_string())\n"
        "\n"
        "cl = pd.read_csv('outputs/tables/cluster_results.csv')\n"
        "print('\\n聚类: k =', cl['Cluster_K'].nunique(), ', 运营标签 =', cl['Ops_Segment'].nunique())\n"
        "print(cl['Ops_Segment'].value_counts().to_string())"
    ))

    cells.append(new_markdown_cell(
        "## 7. 关键结果：价值评分与流失模型\n"
        "\n"
        "注意：`CLV_Estimate` 是启发式评分，不是财务 CLV。"
    ))
    cells.append(new_code_cell(
        "v = M['value']; c = M['churn']\n"
        "print(f\"评分均值 {v['clv_mean']:,} / 中位数 {v['clv_median']:,}\")\n"
        "print(f\"与总消费相关系数 {v['clv_corr_spend']}  (接近 0 → 不能当财务口径)\")\n"
        "print(f\"与上次登录天数相关系数 {v['clv_corr_recency']}\")\n"
        "print()\n"
        "print(f\"流失率 {c['churn_rate']}% ({c['churn_n']} 人)\")\n"
        "print(f\"LR  CV AUC {c['lr_cv_auc']}  测试 AUC {c['lr_test_auc']}\")\n"
        "print(f\"RF  CV AUC {c['rf_cv_auc']}  测试 AUC {c['rf_test_auc']}\")\n"
        "print(f\"OOF 概率覆盖 {c['oof_n']} 人, 0 值占比 {c['oof_zero_share']}%\")\n"
        "print('结论: 两个模型都接近随机, 该数据上流失不可预测')"
    ))

    cells.append(new_markdown_cell("## 8. 图表预览（inline 展示已生成的图片）"))
    cells.append(new_code_cell(
        "from IPython.display import Image, display\n"
        "from pathlib import Path\n"
        "\n"
        "charts = sorted((ROOT / 'outputs' / 'charts').glob('*.png'))\n"
        "print(f'共生成 {len(charts)} 张图表')\n"
        "for p in charts[:4]:\n"
        "    print(p.name)\n"
        "    display(Image(filename=str(p), width=900))"
    ))

    cells.append(new_markdown_cell(
        "## 9. 一致性校验\n"
        "\n"
        "`builders/validate.py` 会断言派生表结构、RFM 等分箱、假设检验显著数、"
        "OOF 概率无占位 0，并扫描文档中的禁用表述。"
    ))
    cells.append(new_code_cell(
        "import validate\n"
        "validate.main()"
    ))

    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def main():
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    nb = build()
    nbf.write(nb, str(OUT))
    print(f"已生成: {OUT}  ({len(nb.cells)} 个单元)")

    if "--execute" in sys.argv:
        from nbconvert.preprocessors import ExecutePreprocessor
        ep = ExecutePreprocessor(timeout=1200, kernel_name="python3")
        print("开始执行...")
        ep.preprocess(nb, {"metadata": {"path": str(NOTEBOOK_DIR)}})
        nbf.write(nb, str(OUT))
        errors = [o for c in nb.cells if c.cell_type == "code"
                  for o in c.get("outputs", []) if o.get("output_type") == "error"]
        print(f"执行完成, 输出已嵌入。报错单元数: {len(errors)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
