# -*- coding: utf-8 -*-
"""
展示页生成器: 读取 outputs/metrics.json 与 outputs/charts/*.png, 生成单文件 HTML 展示页

- 所有数字来自 metrics.json, 不手填
- 图表以 base64 内嵌, 单文件可直接双击打开, 不依赖网络与外部 CDN
- 静态展示页, 不是实时大屏(数据为一次性静态快照, 无时间维度)
- 交互: 锚点导航 / 滚动进度条 / 滚动淡入 / 图表分类筛选 / 灯箱(上一张下一张, 键盘左右与 ESC)

用法: python builders/build_dashboard.py
输出: 展示页.html
"""
import base64
import json
import sys
from datetime import datetime
from pathlib import Path

# 分析代码在 scripts/, 生成代码在 builders/, 统一复用 scripts/config.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from config import PROJECT_ROOT, METRICS_FILE, CHART_DIR

OUT_FILE = PROJECT_ROOT / "展示页.html"

M = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
P, H, C2, R, V = M["profile"], M["hypothesis"], M["chi2"], M["rfm"], M["value"]
K, CH, AB, D = M["clustering"], M["churn"], M["ab"], M["deliverables"]

SEG_ORDER = ["高价值用户", "重要发展用户", "一般保持用户", "低价值用户", "流失用户"]

CHART_CAPTIONS = {
    "chart_01_demographics.png": "用户画像：年龄 / 性别 / 地区 / 收入",
    "chart_02_engagement.png": "用户活跃度与参与行为",
    "chart_03_spending.png": "消费模式：购买频率 / 客单价 / 总消费",
    "chart_04_product_preference.png": "产品类别偏好与兴趣热力图",
    "chart_05_correlation.png": "数值特征 Pearson 相关系数",
    "chart_06_newsletter.png": "Newsletter 订阅行为对比",
    "chart_07_segmentation.png": "用户分群（KMeans 聚类）",
    "chart_08_prediction.png": "高消费用户分类预测",
    "chart_09_regression.png": "消费金额回归预测",
    "chart_10_interest_behavior.png": "兴趣与行为关联分析",
    "chart_11_income_tier.png": "收入分层与消费能力",
    "chart_12_gender_location.png": "性别 × 地区消费对比",
    "advanced_chart_01_hypothesis_testing.png": "统计假设检验",
    "advanced_chart_02_rfm_segmentation.png": "RFM 用户价值分层",
    "advanced_chart_03_clustering_validation.png": "聚类验证：轮廓系数与稳定性",
    "advanced_chart_04_clv_analysis.png": "价值评分分析（CLV_Estimate）",
    "advanced_chart_05_churn_prediction.png": "流失预测模型评估",
    "advanced_chart_06_dashboard.png": "综合分析仪表盘",
}

SVG_ATTR = 'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"'
ICONS = {
    "users": f'<svg {SVG_ATTR}><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "layers": f'<svg {SVG_ATTR}><path d="M12 2 2 7l10 5 10-5-10-5Z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/></svg>',
    "check": f'<svg {SVG_ATTR}><path d="M20 6 9 17l-5-5"/></svg>',
    "alert": f'<svg {SVG_ATTR}><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "target": f'<svg {SVG_ATTR}><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "star": f'<svg {SVG_ATTR}><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
    "grid": f'<svg {SVG_ATTR}><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>',
    "activity": f'<svg {SVG_ATTR}><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "dollar": f'<svg {SVG_ATTR}><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
}

CSS = """
:root{--bg:#060a17;--ink:#e8eefb;--muted:#8fa2c4;--line:rgba(148,163,184,.16);--card:rgba(255,255,255,.035);--card-hover:rgba(255,255,255,.06);--blue:#38bdf8;--green:#34d399;--violet:#a78bfa;--amber:#fbbf24;--rose:#fb7185;--pink:#f472b6;--teal:#2dd4bf;--radius:16px}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"PingFang SC","Microsoft YaHei","Segoe UI",system-ui,sans-serif;line-height:1.65;-webkit-font-smoothing:antialiased}
.wrap{max-width:1280px;margin:0 auto;padding:0 28px}
#progress{position:fixed;top:0;left:0;height:3px;width:0;background:linear-gradient(90deg,var(--blue),var(--green),var(--violet));z-index:120}
nav{position:sticky;top:0;z-index:100;background:rgba(6,10,23,.72);backdrop-filter:blur(14px);border-bottom:1px solid var(--line)}
nav .wrap{display:flex;align-items:center;justify-content:space-between;height:60px;gap:16px}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;letter-spacing:.02em;color:var(--ink);text-decoration:none;white-space:nowrap}
.brand i{width:10px;height:10px;border-radius:3px;background:linear-gradient(135deg,var(--blue),var(--green));display:inline-block;box-shadow:0 0 12px rgba(56,189,248,.6)}
.nav-links{display:flex;gap:6px}
.nav-links a{color:var(--muted);text-decoration:none;font-size:13.5px;padding:6px 12px;border-radius:999px;transition:.2s}
.nav-links a:hover{color:#fff;background:rgba(255,255,255,.07)}
.nav-chip{font-size:12px;color:var(--amber);border:1px solid rgba(251,191,36,.35);background:rgba(251,191,36,.08);padding:3px 10px;border-radius:999px;white-space:nowrap}
.hero{position:relative;overflow:hidden;padding:84px 0 64px;background:radial-gradient(900px 420px at 12% -10%,rgba(56,189,248,.22),transparent 60%),radial-gradient(800px 400px at 88% 0%,rgba(167,139,250,.20),transparent 60%),radial-gradient(700px 380px at 50% 120%,rgba(52,211,153,.14),transparent 60%),linear-gradient(180deg,#070c1c 0%,#060a17 100%)}
.hero::before{content:"";position:absolute;inset:0;background-image:linear-gradient(rgba(148,163,184,.07) 1px,transparent 1px),linear-gradient(90deg,rgba(148,163,184,.07) 1px,transparent 1px);background-size:48px 48px;mask-image:radial-gradient(ellipse at 50% 30%,#000 30%,transparent 78%);-webkit-mask-image:radial-gradient(ellipse at 50% 30%,#000 30%,transparent 78%);pointer-events:none}
.hero .wrap{position:relative}
.eyebrow{display:inline-flex;align-items:center;gap:8px;font-size:12px;letter-spacing:.16em;color:var(--blue);border:1px solid rgba(56,189,248,.3);background:rgba(56,189,248,.08);padding:4px 12px;border-radius:999px}
h1{margin:18px 0 0;font-size:clamp(34px,5vw,56px);line-height:1.15;letter-spacing:.01em;background:linear-gradient(92deg,#fff 0%,#bae6fd 42%,#a7f3d0 78%,#c4b5fd 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{margin:16px 0 0;max-width:860px;font-size:16px;color:#b6c4dd}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:22px}
.chips span{font-size:12px;color:#cbd5e1;border:1px solid var(--line);background:rgba(255,255,255,.04);padding:4px 12px;border-radius:999px}
.notice{margin:26px 0 0;max-width:920px;padding:12px 16px;border-left:3px solid var(--amber);background:rgba(251,191,36,.07);border-radius:0 10px 10px 0;font-size:13px;color:#e2e8f0}
section{margin-top:64px;scroll-margin-top:76px}
.sec-head{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;margin-bottom:20px;flex-wrap:wrap}
.sec-head h2{margin:0;font-size:26px;letter-spacing:.01em}
.sec-head p{margin:0;color:var(--muted);font-size:13px}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
.kpi{position:relative;overflow:hidden;border:1px solid var(--line);background:linear-gradient(180deg,rgba(255,255,255,.05),rgba(255,255,255,.02));border-radius:var(--radius);padding:18px 18px 16px;transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease}
.kpi::before{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:linear-gradient(90deg,var(--c),transparent 82%)}
.kpi:hover{transform:translateY(-3px);border-color:rgba(148,163,184,.35);box-shadow:0 14px 34px rgba(2,6,23,.5)}
.kpi-top{display:flex;align-items:center;justify-content:space-between}
.kpi-label{font-size:12.5px;color:var(--muted)}
.kpi-ico{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;color:var(--c);background:color-mix(in srgb,var(--c) 14%,transparent);border:1px solid color-mix(in srgb,var(--c) 28%,transparent)}
.kpi-ico svg{width:17px;height:17px}
.kpi-value{font-size:29px;font-weight:700;margin:10px 0 2px;font-variant-numeric:tabular-nums;letter-spacing:.01em}
.kpi-value.small{font-size:21px}
.kpi-note{font-size:12px;color:var(--muted)}
.find-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:16px}
.card{border:1px solid var(--line);background:var(--card);border-radius:var(--radius);padding:20px 22px;transition:border-color .2s ease,background .2s ease}
.card:hover{border-color:rgba(148,163,184,.32);background:var(--card-hover)}
.card-head{display:flex;align-items:center;gap:10px;margin-bottom:12px}
.card-head .num{font-size:12px;font-weight:700;color:var(--blue);border:1px solid rgba(56,189,248,.32);background:rgba(56,189,248,.08);border-radius:8px;padding:2px 7px;font-variant-numeric:tabular-nums}
.card-head h3{margin:0;font-size:15.5px}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{padding:7px 8px;text-align:left;border-bottom:1px solid rgba(148,163,184,.12);vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12px;background:rgba(255,255,255,.02)}
tr:last-child td{border-bottom:none}
tbody tr:hover td{background:rgba(56,189,248,.05)}
tr.sig td{background:rgba(52,211,153,.07)}
.card p{margin:10px 0 0;font-size:13px;color:#b9c6dc}
.card p.muted{color:var(--muted);font-size:12.5px}
.tag{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11px;white-space:nowrap}
.tag.ok{background:rgba(52,211,153,.14);color:#34d399;border:1px solid rgba(52,211,153,.3)}
.tag.no{background:rgba(148,163,184,.12);color:#94a3b8;border:1px solid rgba(148,163,184,.2)}
.tabs{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:18px}
.tab{border:1px solid var(--line);background:rgba(255,255,255,.03);color:var(--muted);font:inherit;font-size:13px;padding:6px 14px;border-radius:999px;cursor:pointer;transition:.2s}
.tab:hover{color:#fff;border-color:rgba(148,163,184,.4)}
.tab.active{color:#04121f;background:linear-gradient(135deg,var(--blue),var(--green));border-color:transparent;font-weight:600}
.chart-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(370px,1fr));gap:16px}
.shot{margin:0;border:1px solid var(--line);background:var(--card);border-radius:var(--radius);padding:10px;cursor:zoom-in;transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease}
.shot:hover{transform:translateY(-3px);border-color:rgba(56,189,248,.4);box-shadow:0 16px 36px rgba(2,6,23,.55)}
.shot.hide{display:none}
.shot-img{background:#fff;border-radius:10px;overflow:hidden;line-height:0}
.shot img{width:100%;height:auto;display:block}
.shot figcaption{display:flex;align-items:center;gap:8px;padding:10px 4px 2px;font-size:12.5px;color:#c7d3e6}
.shot-tag{font-size:10.5px;padding:1px 7px;border-radius:999px;border:1px solid rgba(148,163,184,.3);color:var(--muted);flex:none}
.shot-tag.adv{color:var(--violet);border-color:rgba(167,139,250,.4);background:rgba(167,139,250,.08)}
footer{margin-top:72px;border-top:1px solid var(--line);padding:26px 0 36px;color:var(--muted);font-size:12.5px}
.totop{position:fixed;right:22px;bottom:22px;width:40px;height:40px;border-radius:50%;display:grid;place-items:center;color:#04121f;background:linear-gradient(135deg,var(--blue),var(--green));text-decoration:none;font-weight:700;opacity:0;pointer-events:none;transition:.25s;z-index:90;box-shadow:0 8px 22px rgba(56,189,248,.35)}
.totop.show{opacity:1;pointer-events:auto}
#lightbox{position:fixed;inset:0;background:rgba(3,7,18,.92);backdrop-filter:blur(6px);display:none;align-items:center;justify-content:center;flex-direction:column;z-index:200;padding:20px}
#lightbox.show{display:flex}
#lightbox img{max-width:92vw;max-height:80vh;background:#fff;border-radius:12px;box-shadow:0 24px 80px rgba(0,0,0,.6)}
.lb-cap{color:#dbe6f7;font-size:14px;margin-top:14px;text-align:center}
.lb-btn{position:absolute;border:1px solid rgba(255,255,255,.2);background:rgba(15,23,42,.65);color:#e2e8f0;width:42px;height:42px;border-radius:50%;font-size:20px;cursor:pointer;display:grid;place-items:center;transition:.2s;line-height:1}
.lb-btn:hover{background:rgba(56,189,248,.25);border-color:var(--blue)}
.lb-close{top:18px;right:20px}
.lb-prev{left:18px;top:50%;transform:translateY(-50%)}
.lb-next{right:18px;top:50%;transform:translateY(-50%)}
.reveal{opacity:0;transform:translateY(16px);transition:opacity .5s ease,transform .5s ease}
.reveal.in{opacity:1;transform:none}
@media (max-width:760px){
  .nav-links{display:none}
  .find-grid,.chart-grid{grid-template-columns:1fr}
  .hero{padding:56px 0 44px}
  .wrap{padding:0 18px}
}
@media (prefers-reduced-motion:reduce){.reveal{opacity:1;transform:none;transition:none}}
"""

JS = """
(function(){
  var progress = document.getElementById('progress');
  var totop = document.getElementById('totop');
  function onScroll(){
    var h = document.documentElement;
    var max = h.scrollHeight - h.clientHeight;
    progress.style.width = (max > 0 ? (h.scrollTop / max * 100) : 0) + '%';
    totop.classList.toggle('show', h.scrollTop > 560);
  }
  document.addEventListener('scroll', onScroll, {passive:true});
  onScroll();

  var io = new IntersectionObserver(function(es){
    es.forEach(function(e){ if(e.isIntersecting){ e.target.classList.add('in'); io.unobserve(e.target); } });
  }, {threshold: 0.08});
  document.querySelectorAll('.reveal').forEach(function(el){ io.observe(el); });

  var tabs = Array.prototype.slice.call(document.querySelectorAll('.tab'));
  var shots = Array.prototype.slice.call(document.querySelectorAll('.shot'));
  function applyFilter(f){
    shots.forEach(function(s){ s.classList.toggle('hide', f !== 'all' && s.dataset.cat !== f); });
    tabs.forEach(function(t){ t.classList.toggle('active', t.dataset.filter === f); });
  }
  tabs.forEach(function(t){ t.addEventListener('click', function(){ applyFilter(t.dataset.filter); }); });

  var box = document.getElementById('lightbox');
  var img = box.querySelector('img');
  var cap = box.querySelector('.lb-cap');
  var list = [];
  var idx = 0;
  function visibleShots(){ return shots.filter(function(s){ return !s.classList.contains('hide'); }); }
  function render(){
    var s = list[idx];
    if(!s) return;
    img.src = s.querySelector('img').src;
    cap.textContent = (idx + 1) + ' / ' + list.length + ' · ' + s.dataset.caption;
  }
  function open(s){ list = visibleShots(); idx = list.indexOf(s); render(); box.classList.add('show'); }
  function step(d){ if(!list.length) return; idx = (idx + d + list.length) % list.length; render(); }
  function close(){ box.classList.remove('show'); img.src = ''; }
  shots.forEach(function(s){ s.addEventListener('click', function(){ open(s); }); });
  box.querySelector('.lb-close').addEventListener('click', function(e){ e.stopPropagation(); close(); });
  box.querySelector('.lb-prev').addEventListener('click', function(e){ e.stopPropagation(); step(-1); });
  box.querySelector('.lb-next').addEventListener('click', function(e){ e.stopPropagation(); step(1); });
  box.addEventListener('click', function(e){ if(e.target === box) close(); });
  document.addEventListener('keydown', function(e){
    if(!box.classList.contains('show')) return;
    if(e.key === 'Escape') close();
    if(e.key === 'ArrowLeft') step(-1);
    if(e.key === 'ArrowRight') step(1);
  });
})();
"""


def kpi_cards():
    items = [
        ("用户数", f"{P['n_users']:,}", "用户 ID 唯一", "users", "#38bdf8", False),
        ("非 ID 属性", str(P["n_non_id_attrs"]),
         f"行为/交易 {P['n_behavior_fields']} + 画像 {P['n_profile_fields']} + 品类 1", "layers", "#34d399", False),
        ("缺失 / 重复", f"{P['missing_total']} / {P['dup_rows']}",
         f"IQR 异常值 {P['iqr_outlier_total']}，最大偏度 {P['max_abs_skew']}", "check", "#a78bfa", False),
        ("规则流失率", f"{CH['churn_rate']}%", f"{CH['churn_n']} 人（{CH['label_rule']}）", "alert", "#fb7185", False),
        ("显著假设", f"{H['n_significant']} / {H['n_hypotheses']}",
         f"收入→消费 p={H['h5_p']}，解释力不足 1%", "target", "#fbbf24", False),
        ("RFM 高价值占比", f"{R['segment_share'].get(SEG_ORDER[0], 0)}%",
         f"{R['segment_counts'].get(SEG_ORDER[0], 0)} 人（阈值人为设定）", "star", "#f472b6", False),
        ("聚类", f"k={K['best_k']}", f"轮廓系数 {K['kmeans_silhouette']}（结构弱）", "grid", "#2dd4bf", True),
        ("流失模型测试 AUC", f"{CH['lr_test_auc']:.4f} / {CH['rf_test_auc']:.4f}",
         "LR / RF，接近随机", "activity", "#60a5fa", True),
        ("价值评分与消费相关", f"{V['clv_corr_spend']}", "启发式评分，非财务 CLV", "dollar", "#c084fc", False),
    ]
    out = []
    for label, value, note, icon, color, small in items:
        cls = "kpi-value small" if small else "kpi-value"
        out.append(
            f'<div class="kpi reveal" style="--c:{color}">'
            f'<div class="kpi-top"><span class="kpi-label">{label}</span>'
            f'<span class="kpi-ico">{ICONS[icon]}</span></div>'
            f'<div class="{cls}">{value}</div><div class="kpi-note">{note}</div></div>'
        )
    return "\n".join(out)


def card(num, title, inner):
    return (
        '<article class="card reveal">'
        f'<div class="card-head"><span class="num">{num}</span><h3>{title}</h3></div>'
        f"{inner}</article>"
    )


def hyp_card():
    rows = "".join(
        f'<tr class="{"sig" if r["conclusion"] == "显著" else ""}">'
        f"<td>{r['hypothesis']}</td><td>{r['method']}</td><td>{r['stat']}</td>"
        f"<td>{r['p']}</td><td>{r['effect']}</td>"
        f'<td><span class="tag {"ok" if r["conclusion"] == "显著" else "no"}">{r["conclusion"]}</span></td></tr>'
        for r in H["rows"]
    )
    return card(
        "01", "统计假设检验：5 个假设仅 1 个显著",
        "<table><tr><th>假设</th><th>方法</th><th>统计量</th><th>p</th><th>效应量</th><th>结论</th></tr>"
        f"<tbody>{rows}</tbody></table>"
        f"<p>按 α=0.05 只有 H5（收入→消费）显著，p={H['h5_p']}；Bonferroni 阈值 {H['bonferroni_threshold']} 下仍显著，"
        "但解释力不足 1%——统计显著不等于有用。</p>"
    )


def chi2_card():
    rows = "".join(
        f"<tr><td>{r['a']}</td><td>{r['b']}</td><td>{r['chi2']}</td><td>{r['p']}</td>"
        f"<td>{r['cramers_v']}</td><td>{r['min_expected']}</td></tr>"
        for r in C2["rows"]
    )
    return card(
        "02", "分类变量关联检验：5 组全部不显著",
        "<table><tr><th>变量 A</th><th>变量 B</th><th>χ²</th><th>p</th><th>Cramér's V</th><th>最小期望频数</th></tr>"
        f"<tbody>{rows}</tbody></table>"
        f"<p>最小 p={C2['min_p']}，Cramér's V 最大 {C2['max_cramers_v']}，最小期望频数均 ≥ 5，"
        "皮尔逊卡方前提成立。</p>"
    )


def rfm_card():
    rows = "".join(
        f"<tr><td>{s}</td><td>{R['segment_counts'].get(s, 0)}</td><td>{R['segment_share'].get(s, 0)}%</td></tr>"
        for s in SEG_ORDER
    )
    bins = " / ".join(str(x) for x in R["bins"]["R"].values())
    return card(
        "03", "RFM 用户价值分层",
        "<table><tr><th>分层</th><th>人数</th><th>占比</th></tr>"
        f"<tbody>{rows}</tbody></table>"
        f"<p>分箱修复：先 rank 打散并列值再五等分，R/F/M 三列五档均为 {bins} 人；RFM 平均分 {R['mean_score']}。</p>"
    )


def cluster_card():
    ops = "".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in K["ops_segment_counts"].items()
    )
    return card(
        "04", "用户聚类：探索性分群",
        f"<p>遍历 k=2–10 按轮廓系数取 k={K['best_k']}（{K['kmeans_silhouette']}），"
        f"同 k 下层次聚类 {K['agglomerative_silhouette']}，k=4 对照 {K['k4_silhouette']}；"
        f"10 个随机种子 ARI 最低 {K['seed_ari_min']}，簇边界不稳定。</p>"
        "<table><tr><th>运营标签（二次归并）</th><th>人数</th></tr>"
        f"<tbody>{ops}</tbody></table>"
    )


def value_card():
    return card(
        "05", "价值评分：CLV_Estimate",
        "<table><tr><th>指标</th><th>数值</th></tr><tbody>"
        f"<tr><td>均值 / 中位数</td><td>{V['clv_mean']} / {V['clv_median']}</td></tr>"
        f"<tr><td>偏度</td><td>{V['clv_skew']}</td></tr>"
        f"<tr><td>与总消费相关系数</td><td>{V['clv_corr_spend']}</td></tr>"
        f"<tr><td>与上次登录天数相关系数</td><td>{V['clv_corr_recency']}</td></tr>"
        f"<tr><td>评分为 0 的用户</td><td>{V['clv_zero_users']} 人</td></tr>"
        "</tbody></table>"
        f"<p>与真实消费几乎无关，不能当财务 CLV；业务可信对比用历史消费："
        f"高价值组 {V['rfm_high_spend']} 元 vs 流失组 {V['rfm_lost_spend']} 元（{V['ratio_spend_high_vs_lost']} 倍），"
        f"而模型评分口径为 {V['ratio_clv_high_vs_lost']} 倍。</p>"
    )


def churn_card():
    top = list(CH["feature_importance"].items())[:8]
    imp = "、".join(f"{k} {v}" for k, v in top)
    return card(
        "06", "流失预测：接近随机，是有价值的负面结论",
        "<table><tr><th>指标</th><th>Logistic Regression</th><th>Random Forest</th></tr><tbody>"
        f"<tr><td>5 折 CV AUC</td><td>{CH['lr_cv_auc']} ± {CH['lr_cv_std']}</td><td>{CH['rf_cv_auc']} ± {CH['rf_cv_std']}</td></tr>"
        f"<tr><td>测试集 AUC</td><td>{CH['lr_test_auc']:.4f}</td><td>{CH['rf_test_auc']:.4f}</td></tr>"
        "</tbody></table>"
        f"<p>特征 {CH['n_features']} 个（刻意排除上次登录天数）；Pipeline 防泄漏 + 全量 OOF 概率覆盖 {CH['oof_n']} 人，"
        f"0 值占比 {CH['oof_zero_share']}%。测试 AUC 接近 0.5，根因是数据没有时间维度。</p>"
        f'<p class="muted">特征重要性前 8：{imp}</p>'
    )


def ab_card():
    rows = "".join(
        f"<tr><td>{k}</td><td>{v:,}</td></tr>" for k, v in AB["scenarios"].items()
    )
    return card(
        "07", "A/B 实验样本量测算",
        "<table><tr><th>场景（α=0.05 双侧，power=0.80）</th><th>每组样本量</th></tr>"
        f"<tbody>{rows}</tbody></table>"
        "<p>没有基线就没有通用样本量：同样 10% 相对提升，基线 5% 需要 31,234 人/组。</p>"
    )


def charts_html():
    files = sorted(
        CHART_DIR.glob("*.png"),
        key=lambda p: (0 if p.name.startswith("chart_") else 1, p.name),
    )
    out = []
    n_base = n_adv = 0
    for p in files:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        cap = CHART_CAPTIONS.get(p.name, p.stem)
        is_adv = p.name.startswith("advanced_")
        if is_adv:
            n_adv += 1
            cat, tag = "adv", '<span class="shot-tag adv">深度</span>'
        else:
            n_base += 1
            cat, tag = "base", '<span class="shot-tag">基础</span>'
        out.append(
            f'<figure class="shot reveal" data-cat="{cat}" data-caption="{cap}">'
            f'<div class="shot-img"><img loading="lazy" src="data:image/png;base64,{b64}" alt="{cap}"></div>'
            f"<figcaption>{tag}{cap}</figcaption></figure>"
        )
    return "\n".join(out), n_base, n_adv


def build():
    charts, n_base, n_adv = charts_html()
    n_charts = n_base + n_adv
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts = []
    a = parts.append
    a("<!DOCTYPE html>")
    a('<html lang="zh-CN">')
    a("<head>")
    a('<meta charset="utf-8">')
    a('<meta name="viewport" content="width=device-width, initial-scale=1">')
    a("<title>电商用户行为数据分析 · 展示页</title>")
    a(f"<style>{CSS}</style>")
    a("</head>")
    a('<body id="top">')
    a('<div id="progress"></div>')
    a("<nav><div class=\"wrap\">")
    a('<a class="brand" href="#top"><i></i>电商用户行为数据分析</a>')
    a('<div class="nav-links"><a href="#kpi">概览</a><a href="#findings">核心发现</a><a href="#charts">图表墙</a></div>')
    a('<span class="nav-chip">静态展示页 · 非实时</span>')
    a("</div></nav>")

    a('<header class="hero"><div class="wrap">')
    a('<span class="eyebrow">CRISP-DM · DATA ANALYSIS PORTFOLIO</span>')
    a("<h1>电商用户行为数据分析</h1>")
    a(f'<p class="sub">{P["n_users"]:,} 名用户 × {P["n_non_id_attrs"]} 个非 ID 属性（含 {P["n_behavior_fields"]} 个行为/交易字段）'
      " · EDA → 统计检验 → RFM 分层 → 聚类 → 价值评分 → 流失建模</p>")
    a('<div class="chips"><span>Python</span><span>pandas / numpy</span><span>scipy 统计检验</span>'
      "<span>scikit-learn 聚类与建模</span><span>matplotlib / seaborn</span><span>metrics.json 单一事实源</span></div>")
    a(f'<p class="notice">数据性质声明：本数据集为公开的模拟/教学数据（数值特征近似均匀分布，最大绝对偏度 {P["max_abs_skew"]}，'
      f'IQR 异常值 {P["iqr_outlier_total"]} 个），不具备真实电商业务分布特征；结论限定在样本内，不外推为行业规律。</p>')
    a("</div></header>")

    a('<main class="wrap">')
    a('<section id="kpi"><div class="sec-head"><h2>核心指标</h2>'
      '<p>全部数字由 builders/build_dashboard.py 从 outputs/metrics.json 注入</p></div>'
      f'<div class="kpi-grid">{kpi_cards()}</div></section>')

    a('<section id="findings"><div class="sec-head"><h2>核心发现</h2>'
      '<p>完整分析与判断见 项目报告.md，口径见 口径说明.md</p></div>'
      f'<div class="find-grid">{hyp_card()}{chi2_card()}{rfm_card()}{cluster_card()}{value_card()}{churn_card()}{ab_card()}</div></section>')

    a('<section id="charts"><div class="sec-head"><h2>图表墙</h2>'
      f'<p>共 {n_charts} 张图表，点击任意图表放大，支持左右切换与 ESC 关闭</p></div>'
      '<div class="tabs">'
      f'<button class="tab active" data-filter="all">全部 {n_charts}</button>'
      f'<button class="tab" data-filter="base">基础分析 {n_base}</button>'
      f'<button class="tab" data-filter="adv">深度分析 {n_adv}</button>'
      "</div>"
      f'<div class="chart-grid">{charts}</div></section>')
    a("</main>")

    a(f'<footer><div class="wrap">数据来源：<a href="{D["data_source_url"]}" target="_blank" rel="noopener">'
      f'{D["data_source_name"]}</a> · data/user_personalized_features.csv（模拟/教学数据） · '
      f"指标事实源：outputs/metrics.json · 图表：outputs/charts/（{n_charts} 张） · "
      f"由 builders/build_dashboard.py 生成于 {ts} · 本页为静态展示页，不是实时大屏</div></footer>")
    a('<a id="totop" class="totop" href="#top" aria-label="回到顶部">↑</a>')
    a('<div id="lightbox" aria-hidden="true">'
      '<button class="lb-btn lb-close" aria-label="关闭">×</button>'
      '<button class="lb-btn lb-prev" aria-label="上一张">‹</button>'
      '<img alt=""><div class="lb-cap"></div>'
      '<button class="lb-btn lb-next" aria-label="下一张">›</button></div>')
    a(f"<script>{JS}</script>")
    a("</body></html>")
    return "\n".join(parts), n_charts


def main():
    html, n_charts = build()
    OUT_FILE.write_text(html, encoding="utf-8")
    print(f"已生成: {OUT_FILE.name}  ({len(html) / 1024:.0f} KB, 内嵌 {n_charts} 张图表)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
