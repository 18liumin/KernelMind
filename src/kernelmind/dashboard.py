import argparse
import json
from html import escape
from pathlib import Path


def render(root, state):
    rows = state["rows"]
    valid = [r for r in rows if r.get("us")]
    best = min(valid, key=lambda r: r["us"]) if valid else None
    status = f"#{best['id']} · {best['us']:.3f} μs" if best else "尚无合格方案"
    title = escape(state["task"]) + " / " + escape(state["backend"])
    items = []
    for r in rows:
        i = r["id"]
        s = r["schedule"]
        desc = f"{s['blocks']} 核 · {s['layout']} · {s['reduction']}" + (
            " · 省略 Y" if s["skip_y"] else ""
        )
        parents = " + ".join(f'<a href="#c{p}">#{p}</a>' for p in r["parents"]) or "—"
        metric = (
            f'<div style="--w:{100 * best["us"] / r["us"]:.1f}%">{r["us"]:.3f} μs</div>'
            if r.get("us")
            else "未通过"
        )
        error = escape(r.get("error", ""))
        advice = ""
        if "decision" in r:
            detail = escape(json.dumps(r["decision"], indent=2, ensure_ascii=False))
            advice = f"<details><summary>决策依据</summary><pre>{detail}</pre></details>"
        items.append(f"""<tr id="c{i}" data-ok="{int(bool(r.get("us")))}"><td>#{i}</td>
        <td>{escape(r["action"])}<br>{parents}</td><td>{escape(desc)}</td><td>{metric}</td>
        <td><a href="{i}/kernel.cpp">源码</a> · <a href="{i}/trial.json">{escape(r["stage"])}</a>
        <details><summary>诊断</summary><pre>{error or escape(str(r.get("samples", [])))}</pre></details>{advice}</td></tr>""")
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
    <title>KernelMind · 实验记录</title><style>
    body{font:15px/1.6 system-ui;color:#162f38;background:#f3f6f5;margin:5% auto;width:92%;max-width:1120px}
    small,a{color:#006e66}h1{font-size:34px;margin:6px 0}article{display:flex;gap:40px;flex-wrap:wrap}
    b{font-size:23px}table{width:100%;border-collapse:collapse;background:white}
    td,th{text-align:left;padding:14px;border-bottom:1px solid #e1e9e9}
    th{background:#173943;color:white}tr:target{background:#fff1b9}
    div{min-width:118px;background:linear-gradient(to right,#b5ebd8 var(--w),#edf3f2 var(--w));padding:5px}
    pre{white-space:pre-wrap;overflow-wrap:anywhere;max-width:310px}summary,select{cursor:pointer}
    section{overflow:auto}select{padding:6px;margin:12px 0}</style>"""
    block = ""
    c = state.get("confirmation")
    if c and "widths" in c:
        status_text = "各宽度均通过" if c["accepted"] else "未确认跨宽度优势"
        block = f"<h3>基线 #{c['baseline']} 与候选 #{c['challenger']} · {status_text}</h3><article>"
        for n, result in c["widths"].items():
            block += f"<span>宽度 {int(n)} · 胜 {result['wins']}/5<br><b>{result['median_ratio']:.3f} ×</b></span>"
        block += "</article><small>基线耗时 ÷ 候选耗时，超过 1 表示候选更快。</small>"
    html += f"""<small>KERNELMIND / 03</small><h1>{title}</h1>
    <article><span>通过 / 已测<br><b>{len(valid)} / {len(rows)}</b></span>
    <span>本轮最低延迟<br><b>{status}</b></span></article>{block}
    <p>8 × 512 · FP32 · 七批均值的中位数 · 条形越长越快。CPU 模拟耗时不能预测 NPU 性能。</p>
    <a href="state.json">实验数据</a>　<select onchange="for(const r of document.querySelectorAll('tbody tr'))r.hidden=this.value!='all'&&r.dataset.ok!=this.value">
    <option value="all">全部候选</option><option value="1">只看通过</option><option value="0">只看失败</option></select>
    <section><table><thead><tr><th>编号</th><th>操作 / 父代</th><th>调度</th><th>延迟</th><th>文件</th></tr></thead>
    <tbody>{"".join(items)}</tbody></table></section>"""
    (root / "index.html").write_text(html)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    d = p.parse_args().directory
    render(d, json.loads((d / "state.json").read_text()))
