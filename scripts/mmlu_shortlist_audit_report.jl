# Only display aggregate numbers and fixed labels, never question IDs or answers.
function write_html(io, result)
    (; audit, before, evaluation) = result
    policy = audit.policy
    answers = policy.audit
    pct(x) = MMLUTriage.MMLUMarginAudit.audit_percent(x)
    title = audit.passed ? "候选审核通过" : "暂不展示候选"
    reason = if audit.status === :no_shortlists
        "审核组没有符合展示条件的候选，无法估计遗漏率。"
    elseif audit.passed
        "遗漏率的单侧置信上界未超过预设上限，可以沿用原有提示规则。"
    else
        "遗漏率的单侧置信上界超过预设上限，原本有提示的题改为无提示复核。"
    end
    function row(label, q)
        hits = iszero(q.shortlisted) ? "未定义" : "$(q.shortlist_hits) / $(q.shortlisted)"
        return """<tr><th scope="row">$(label)</th><td>$(q.answered)</td>
        <td>$(q.shortlisted)</td><td>$(hits)</td><td>$(q.reviewed)</td></tr>"""
    end
    answer_text = iszero(evaluation.answered) ?
        "没有自动作答的题，作答错误率未定义。" :
        "自动作答规则保持不变，答错 $(evaluation.errors) 题，作答错误率为 $(pct(evaluation.risk))。"
    removed_hits = before.shortlist_hits - evaluation.shortlist_hits
    removed_misses = before.shortlisted - evaluation.shortlisted - removed_hits
    effect = before.shortlisted == evaluation.shortlisted ? "审核前后的候选提示相同。" :
        "隐藏的提示中，$(removed_hits) 份含正确答案，$(removed_misses) 份漏掉了正确答案。"
    measure = isnothing(audit.upper_miss) ? "" : """
    <div class="scale" aria-hidden="true">
    <div style="width:$(100 * audit.upper_miss)%"></div>
    <i style="left:$(100 * audit.max_miss)%"></i></div>
    <small>色条表示单侧置信上界，竖线表示预设上限。刻度从 0% 到 100%。</small>"""
    println(io, """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LifeAI · MMLU 候选审核</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f6f6;color:#183644;font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:900px;margin:auto;padding:36px 22px;overflow-wrap:anywhere}
header{border-top:4px solid #087962;padding:16px 0 4px}
header b{color:#096755;letter-spacing:.08em}
h1{font-size:clamp(26px,5vw,38px);line-height:1.3;margin:10px 0}
p{margin:6px 0;color:#465e6b}
section{background:white;border:1px solid #d5dfe1;border-radius:14px;padding:22px;margin:16px 0}
h2{font-size:20px;line-height:1.4;margin:0 0 10px}
dl{display:grid;grid-template-columns:repeat(3,1fr);margin:18px 0;gap:12px}
dt,small,footer{color:#465e6b;font-size:14px}
dd{font-size:clamp(19px,4vw,28px);font-weight:700;margin:0}
.scale{position:relative;background:#e3ecee;height:14px;margin:14px 0 10px;border-radius:3px}
.scale div{height:100%;background:#27758a;border-radius:3px}
.scale i{position:absolute;width:3px;top:-5px;bottom:-5px;background:#a53d14;transform:translateX(-50%)}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;margin:6px 0 12px}
td,th{padding:9px;border-bottom:1px solid #d9e3e6}th:first-child{text-align:left}thead{background:#eff5f5}
@media(max-width:580px){main{padding:18px 12px}section{padding:14px}dl{grid-template-columns:1fr}dl div{display:flex;align-items:center;justify-content:space-between}}
@media print{main{padding:0}body{background:white}section{break-inside:avoid}.scale{print-color-adjust:exact}}
</style></head><body><main>
<header><b>LifeAI / MMLU</b><h1>$(title)</h1><p>$(reason)</p></header>
<section><h2>审核组的 $(audit.count) 道题</h2>
<p>按原规则会展示 $(audit.shortlisted) 份候选，其中 $(audit.misses) 份漏掉了正确答案。只用这些展示机会估计遗漏率。</p>
<dl><div><dt>观测遗漏率</dt><dd>$(pct(audit.miss_rate))</dd></div>
<div><dt>$(pct(audit.confidence)) 单侧置信上界</dt><dd>$(pct(audit.upper_miss))</dd></div>
<div><dt>允许的遗漏率上限</dt><dd>$(pct(audit.max_miss))</dd></div></dl>
$(measure)</section>
<section><h2>另取 $(evaluation.count) 道留出题比较</h2>
<div class="scroll" role="region" tabindex="0" aria-label="候选审核前后对照">
<table><thead><tr><th>提示规则</th><th>自动作答</th><th>提供候选</th><th>命中 / 展示</th><th>无提示复核</th></tr></thead>
<tbody>$(row("审核前", before))$(row("审核后", evaluation))</tbody></table></div>
<p>$(effect)最终有 $(evaluation.count - evaluation.answered) 道题需要人工判断。</p>
<p>$(answer_text)</p></section>
<footer>先用 $(answers.fit.count) 题选择作答门槛，另用 $(answers.count) 题审核作答。再从 $(policy.count) 题中取 $(policy.calibration_count) 道拒答题校准集合。
目标覆盖率 $(pct(policy.coverage)) 适用于筛选展示前的集合。候选审核使用独立的第四组题，最终对照使用第五组题。分母为零时比率未定义。</footer>
</main></body></html>""")
end
