function plan_percent(x)
    isnothing(x) && return "—"
    x == 1 && return "100%"
    x == 0 && return "0%"
    pct = round(100x; sigdigits=5)
    pct == 100 && return "&lt;100%"
    return isinteger(pct) ? string(Int(pct), "%") : string(pct, "%")
end

function plan_row(p, scale)
    hints = something(p.required_shortlists, "—")
    comparison = haskey(p, :observed_questions) ?
        "<small>按观测值 $(something(p.observed_questions, "—")) 题</small>" : ""
    text = if p.status === :ready
        "$(p.questions) 题"
    elseif p.status === :impossible
        "有限样本无法证明零遗漏"
    elseif p.status === :no_shortlists
        haskey(p, :pilot_questions) ? "展示率下界为零" : "展示率为零"
    elseif p.status === :unattainable
        "无法保证一定收齐"
    elseif isnothing(p.required_shortlists)
        "所需候选份数超过搜索上限"
    else
        "所需题数超过搜索上限"
    end
    bar = isnothing(p.questions) ? "" :
        """<div aria-hidden="true" class="bar"><i style="width:$(100 * p.questions / scale)%"></i></div>"""
    return """<tr><th scope="row" data-label="遗漏次数">$(p.misses)</th>
        <td data-label="至少需要的候选份数">$(hints)</td>
        <td data-label="遗漏率上界">$(plan_percent(p.upper_miss))</td>
        <td data-label="至少准备的题数"><strong>$(text)</strong>$(bar)$(comparison)</td>
        <td data-label="收齐概率">$(plan_percent(p.probability))</td></tr>"""
end

function write_html(io, plans)
    p = first(plans)
    scale = maximum(r -> something(r.questions, 0), plans)
    rows = join((plan_row(row, scale) for row in plans), "\n")
    pilot = haskey(p, :pilot_questions)
    rate_label = pilot ? "展示率单侧下界" : "假设展示率"
    confidence_label = pilot ? "遗漏率单侧置信水平" : "单侧置信水平"
    pilot_note = pilot ? """
        <p>独立先导样本中，$(p.pilot_questions) 道题有 $(p.pilot_shortlisted) 道展示候选，
        观测展示率为 $(plan_percent(p.observed_rate))。按 $(plan_percent(p.pilot_confidence))
        单侧置信水平估计展示率下界，用下界规划新题数。表中同时给出直接按观测值计算的题数。</p>
        <p>展示率和遗漏率分别估计。收齐概率按展示率下界计算。先导题不得计入新一轮审核。</p>""" : ""
    println(io, """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LifeAI · 候选审核样本量规划</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#183644;background:#f3f6f6;font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:960px;padding:36px 22px;margin:auto}
header{border-top:4px solid #087962;padding:18px 0 10px}
header b{color:#096755;letter-spacing:.1em}
h1{font-size:clamp(25px,5vw,38px);line-height:1.3;margin:10px 0}
h2{font-size:20px;margin:0 0 12px}
p{margin:6px 0;color:#405b68}
section{background:white;border:1px solid #d5dfe1;border-radius:14px;margin:16px 0;padding:22px}
dl{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0 0}
dt,footer,small{color:#465e6b;font-size:14px}
dd{margin:0;font-size:clamp(19px,3.4vw,26px);font-weight:700}
.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;font-size:15px;text-align:right;white-space:nowrap}
thead{background:#eff5f5}th,td{border-bottom:1px solid #dce6e7;padding:12px}
th:first-child{text-align:left}td:nth-child(4),th:nth-child(4){text-align:left;min-width:150px}
.bar{height:7px;background:#e2eeed;margin-top:5px;border-radius:3px}
i{display:block;height:100%;background:#087962;border-radius:3px}
small{display:block;margin:12px 0 0}
@media screen and (max-width:700px){
main{padding:18px 12px}section{padding:14px}dl{grid-template-columns:1fr 1fr}
h1{text-wrap:balance;font-size:clamp(22px,6.2vw,30px)}
table,tbody,tr{display:block}
thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tr+tr{margin-top:18px}
th,td,td:nth-child(4){display:grid;grid-template-columns:auto 1fr;gap:4px 12px;padding:8px;
    text-align:right;white-space:normal;overflow-wrap:anywhere}
th:first-child{background:#eff5f5;text-align:right}
[data-label]::before{content:attr(data-label);text-align:left}
td:nth-child(4) strong{color:#087962}
.bar,td small{grid-column:1/-1;margin-top:2px}
}
@media print{main{padding:0}body{background:white}section{break-inside:avoid}.bar,i{print-color-adjust:exact}}
</style></head><body><main>
<header><b>LifeAI / 样本量规划</b><h1>审核候选提示要准备多少道题？</h1>
<p>每道题可能自动作答、提供候选或交给人工直接复核。只有会展示候选的题才计入候选审核。</p></header>
<section><h2>规划假设</h2>
<dl><div><dt>允许的遗漏率上限</dt><dd>$(plan_percent(p.max_miss))</dd></div>
<div><dt>$(confidence_label)</dt><dd>$(plan_percent(p.confidence))</dd></div>
<div><dt>$(rate_label)</dt><dd>$(plan_percent(p.shortlist_rate))</dd></div>
<div><dt>希望收齐的概率</dt><dd>$(plan_percent(p.assurance))</dd></div></dl>$(pilot_note)</section>
<section><h2>按遗漏次数选择样本量</h2>
<div class="scroll" role="region" aria-label="各情形的最少题数" tabindex="0">
<table><thead><tr><th>遗漏次数</th><th>至少需要的候选份数</th><th>遗漏率上界</th>
<th>至少准备的题数</th><th>收齐概率</th></tr></thead><tbody>$(rows)</tbody></table></div>
<small>条长按各行所需题数的最大值缩放。搜索上限为 $(p.max_count) 题。横线表示该项没有可用结果。</small>
<p>遗漏指候选中没有正确答案。遗漏率上界按该行的遗漏次数和最少候选份数计算。</p></section>
<footer><strong>收齐概率只衡量能否收集到足够的候选。</strong>
审核能否通过还取决于实际遗漏次数。这里假定各题相互独立，展示率固定。请在采集前选定题数，完成后按实际结果审核一次。</footer>
</main></body></html>""")
end
