"""Escaped, script-free Gradio dashboard fragments. All styles live in workspace.css."""
from datetime import datetime
from html import escape

from rag_system.analytics import LATENCY_BANDS, OUTCOMES


def _ratio(a, b):
    return f"{a / b:.1%}" if b else "—"


def _duration(ms):
    if ms is None:
        return "—"
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.2f} 秒"


def _chart(trend: dict) -> str:
    peak = max(4, max(v[0] for v in trend.values()))
    top = ((peak + 3) // 4) * 4
    def y(value):
        return 146 - value * 132 / top

    grid = ""
    for i in range(5):
        n = i * top // 4
        grid += (f'<path d="M45 {y(n)}H650" stroke="var(--edge)"/>'
                 f'<text x="35" y="{y(n)+4}" text-anchor="end">{n}</text>')
    totals, misses = [], []
    labels = ""
    markers = ""
    for i, (day, (value, refused)) in enumerate(trend.items()):
        x = round(45 + 605 * i / (len(trend) - 1), 2)
        totals.append(f"{x},{y(value):.1f}")
        misses.append(f"{x},{y(refused):.1f}")
        ticks = list(range(7)) if len(trend) == 7 else [0, 5, 10, 15, 20, 25, 29]
        if i in ticks:
            cls = "qa-minor" if ticks.index(i) % 2 else ""
            labels += f'<text class="{cls}" x="{x}" y="171" text-anchor="middle">{day[5:].replace("-", "/")}</text>'
        for count, color in ((value, "var(--accent)"), (refused, "var(--warn)")):
            markers += (f'<circle cx="{x}" cy="{y(count)}" r="{3.5 if len(trend)==7 else 2.5}" '
                        f'fill="{color}" stroke="var(--surface)"><title>{day}，提问 {value} 次，拒答 {refused} 次</title></circle>')
    return f"""
    <svg viewBox="0 0 680 180" role="img" aria-label="每日提问量和拒答量趋势">
      <defs><linearGradient id="qa-fill" x2="0" y2="1">
        <stop stop-color="var(--accent)" stop-opacity=".22"/>
        <stop offset="1" stop-color="var(--accent)" stop-opacity=".02"/>
      </linearGradient></defs>
      {grid}
      <polygon points="45,146 {' '.join(totals)} 650,146" fill="url(#qa-fill)"/>
      <polyline points="{' '.join(totals)}" stroke="var(--accent)" fill="none" stroke-width="2.6"/>
      <polyline points="{' '.join(misses)}" stroke="var(--warn)" stroke-dasharray="5 4" fill="none" stroke-width="2"/>
      {markers}{labels}
    </svg>"""


def _gap(item):
    if item["no_hits"] == item["misses"]:
        action = "检查资料是否入库、关键词和检索范围"
    else:
        action = "核对现行条款，确认是否需要补充资料"
    examples = "".join(f'<div class="qa-example">{escape(q)} · {count} 次拒答</div>'
                       for q, count in item["examples"])
    return f"""<details class="qa-gap"><summary><b>{escape(item['topic'])}</b>
        <span>{item['total']} 次提问 · {item['misses']} 次拒答</span></summary>
        <div class="qa-action">{action}</div>{examples}</details>"""


def render_dashboard(data: dict) -> str:
    n = data["count"]
    refused = data["refused"]
    counts = data["outcomes"]
    metrics = [
        ("提问总量", f"{n:,}", f"今日 {data['today']:,} 次"),
        ("活跃账号", f"{data['active']:,}", "按提问账号去重"),
        ("拒答率", _ratio(refused, n), f"拒答 {refused} 次"),
        ("带引用占比", _ratio(data["cited"], data["tracked"]), f"{data['cited']} / {data['tracked']} 条提问"),
        ("平均响应时间", _duration(data["mean"]), f"P95　{_duration(data['p95'])}"),
    ]
    cards = "".join(f'<div><span>{label}</span><strong>{value}</strong><small>{note}</small></div>'
                    for label, value, note in metrics)
    bars = "".join(f'<div class="qa-band"><span>{name}</span><i><em style="width:{100 * data["bands"][name] / max(n,1):.2f}%"></em></i>'
                   f'<b>{data["bands"][name]}</b></div>' for name in LATENCY_BANDS)
    chart = _chart(data["trend"]) if n else '<div class="qa-empty">这个时间段还没有提问</div>'
    gaps = "".join(_gap(g) for g in data["gaps"]) or '<div class="qa-empty">暂无重复拒答的主题</div>'
    frequent = "".join(f'<div class="qa-item"><i>{i:02}</i><span>{escape(g["text"])}</span>'
                       f'<b>{g["count"]} 次</b></div>' for i, g in enumerate(data["frequent"], 1))
    recent_rows = [f'<div class="qa-item"><small>{when[5:]}</small><span>{escape(q)}</span>'
                   f'<small>{"限定资料 · " if scoped else ""}{OUTCOMES[kind]}</small></div>'
                   for when, q, kind, scoped in data["refusals"]]
    recent = "".join(recent_rows[:3])
    if len(recent_rows) > 3:
        recent += (f'<details class="qa-more"><summary>查看更多拒答（{len(recent_rows)-3}）</summary>'
                   + "".join(recent_rows[3:]) + "</details>")
    legend = "".join(f'<span>{label} <b>{counts[kind]}</b></span>'
                     for kind, label in OUTCOMES.items() if counts[kind])
    first, last = next(iter(data["trend"])), next(reversed(data["trend"]))
    return f"""
    <div class="qa-board">
      <div class="qa-strip">
        <div>账号 <b>{data['users']:,}</b>　文档 <b>{data['documents']:,}</b>　知识片段 <b>{data['chunks']:,}</b>　累计提问 <b>{data['lifetime']:,}</b></div>
        <small>{first} 至 {last}　·　{datetime.now():%H:%M} 更新</small>
      </div>
      <div class="qa-kpis">{cards}</div>
      <div class="qa-row">
        <section><div class="qa-title">提问趋势 <small><i></i>提问　<i class="qa-amber"></i>拒答</small></div>
          <div class="qa-chart">{chart}</div></section>
        <section><div class="qa-title">响应时间分布 <small>单位 · 次</small></div>
          <div class="qa-bands">{bars}</div></section>
      </div>
      <div class="qa-row qa-lists">
        <section><div class="qa-title">潜在知识缺口 <small>展开查看原问题</small></div>
          <div class="qa-sub">仅分析全库提问，至少 2 次拒答，排除已知的引用校验失败。</div>{gaps}</section>
        <section><div class="qa-title">高频问题 <small>最多 5 项</small></div>
          {frequent or '<div class="qa-empty">暂无重复提问</div>'}</section>
      </div>
      <section><div class="qa-title">问答结果 <small>最近拒答 · 最多 10 条</small></div>
        <div class="qa-summary">{legend or "暂无问答记录"}</div>
        {recent or '<div class="qa-empty">本期暂无拒答</div>'}</section>
      <details class="qa-notes"><summary>查看统计口径与限制</summary>
        <p>按服务器本地自然日统计已保存的提问，包含管理员。累计提问覆盖全部历史。失败且未入库的请求不计入耗时。P95 为按耗时排序后第 95 百分位。</p>
        <p>拒答率按全部提问计算，包含未检出资料、明确依据不足及引用校验拦截。澄清和带引用的部分答复不算整题拒答。旧记录仅确认固定拒答语，其余未分类。解释性拒答可能漏计。</p>
        <p>带引用占比按有快照记录的提问计算，非空快照算带引用。缺少记录的 {n-data['tracked']} 条未计入。该比例不评判答案正确性。</p>
        <p>缺口分析排除限定资料的拒答（{data['scoped_misses']} 次）和引用校验失败。按重复问题或共享词项归组，可能误合并或漏分。每条提问最多归入一个主题。建议先核对原文及检索情况。</p>
      </details>
    </div>"""
