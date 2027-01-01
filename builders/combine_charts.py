# -*- coding: utf-8 -*-
"""
图表拼接脚本: 把 outputs/charts/ 下的单图按顺序拼成一张长图

用法: python builders/combine_charts.py
输出: outputs/all_charts_combined.png
"""
import os
import sys
from pathlib import Path

from PIL import Image

# 分析代码在 scripts/, 生成代码在 builders/, 统一复用 scripts/config.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from config import CHART_DIR, OUTPUT_DIR, ensure_dirs

# 拼接顺序: 先基础 12 张, 再深度 6 张
CHART_ORDER = [
    "chart_01_demographics.png",
    "chart_02_engagement.png",
    "chart_03_spending.png",
    "chart_04_product_preference.png",
    "chart_05_correlation.png",
    "chart_06_newsletter.png",
    "chart_07_segmentation.png",
    "chart_08_prediction.png",
    "chart_09_regression.png",
    "chart_10_interest_behavior.png",
    "chart_11_income_tier.png",
    "chart_12_gender_location.png",
    "advanced_chart_01_hypothesis_testing.png",
    "advanced_chart_02_rfm_segmentation.png",
    "advanced_chart_03_clustering_validation.png",
    "advanced_chart_04_clv_analysis.png",
    "advanced_chart_05_churn_prediction.png",
    "advanced_chart_06_dashboard.png",
]

TARGET_WIDTH = 1600
GAP = 24
BACKGROUND = (255, 255, 255)


def collect(chart_dir):
    """按固定顺序取存在的图, 缺失的跳过并提示"""
    found, missing = [], []
    for name in CHART_ORDER:
        p = os.path.join(chart_dir, name)
        if os.path.exists(p):
            found.append(p)
        else:
            missing.append(name)
    return found, missing


def main():
    ensure_dirs()
    chart_dir = str(CHART_DIR)
    files, missing = collect(chart_dir)
    if not files:
        print("未找到任何图表, 请先运行 ecommerce_analysis.py / visualization.py / advanced_analysis.py")
        return 1

    if missing:
        print(f"警告: {len(missing)} 张图缺失, 已跳过: {', '.join(missing)}")
        print("提示: 请先完整运行 ecommerce_analysis.py / visualization.py / advanced_analysis.py")

    images = []
    for p in files:
        img = Image.open(p).convert("RGB")
        # 统一宽度, 高度按比例缩放
        w, h = img.size
        if w != TARGET_WIDTH:
            img = img.resize((TARGET_WIDTH, int(h * TARGET_WIDTH / w)), Image.LANCZOS)
        images.append(img)

    total_h = sum(i.size[1] for i in images) + GAP * (len(images) + 1)
    canvas = Image.new("RGB", (TARGET_WIDTH, total_h), BACKGROUND)

    y = GAP
    for img in images:
        canvas.paste(img, (0, y))
        y += img.size[1] + GAP

    out = os.path.join(str(OUTPUT_DIR), "all_charts_combined.png")
    canvas.save(out, optimize=True)
    print(f"拼接完成: {len(images)} 张图 -> {out}")
    print(f"画布尺寸: {canvas.size[0]} x {canvas.size[1]} px")

    # 缺图时返回非零, 避免自动化链路把不完整的长图当成功
    if missing:
        print(f"失败: 长图不完整, 缺少 {len(missing)}/{len(CHART_ORDER)} 张图")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
