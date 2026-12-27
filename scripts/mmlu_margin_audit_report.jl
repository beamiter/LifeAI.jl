# The offline report only receives aggregate numbers and fixed labels.
function audit_percent(rate)
    isnothing(rate) && return "未定义"
    pct = 100 * rate
    isinteger(pct) && return string(Int(pct), "%")
    return string(round(pct; sigdigits=5), "%")
end

function write_audit_sample(io, label, sample)
    (; count, answered, correct, errors, risk) = sample
    println(io, """<article>
<h3>$(label)<span>作答 <b>$(answered) / $(count)</b></span></h3>
<div class="bar" aria-hidden="true"><i style="width:$(100 * correct / count)%"></i><i style="width:$(100 * errors / count)%"></i></div>
<ul><li>答对 <b>$(correct)</b></li><li>答错 <b>$(errors)</b></li><li>拒答 <b>$(count - answered)</b></li>
<li>作答错误率 <b>$(audit_percent(risk))</b></li></ul>
</article>""")
end

function write_html(io, result)
    (; fit, audit, baseline, evaluation) = result
    title = audit.passed ? "独立审核通过" : "独立审核未通过"
    color = audit.passed ? "#096755" : "#a23c22"
    threshold = isnothing(fit.min_margin) ? "未找到达标门槛" : "最小分差为 $(fit.min_margin)"
    explanation = if audit.status === :no_threshold
        "校准集没有可用门槛，所有题目均拒答。"
    elseif audit.status === :no_answers
        "审核集没有作答，无法估计错误率，留出集全部拒答。"
    elseif audit.passed
        "作答错误率的单侧上界未超过限制，保留原门槛。"
    else
        "作答错误率的单侧上界超过限制，留出集全部拒答。"
    end
    println(io, """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LifeAI · MMLU 独立审核</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f6f6;color:#183644;font:16px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:900px;padding:40px 24px;margin:auto;overflow-wrap:anywhere}
header{border-top:4px solid #087962;padding:16px 0 8px}
small{font-weight:700;letter-spacing:.12em;color:#096755}
h1{margin:8px 0;font-size:clamp(26px,5vw,36px);color:$(color)}
p{margin:6px 0;color:#465e6b}
section{padding:20px 24px;background:white;border:1px solid #d5dfe1;border-radius:14px;margin:16px 0}
h2{font-size:20px;margin:0 0 8px}
dl{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0 0}
dt,span,ul,footer{color:#465e6b;font-size:14px;font-weight:400}
dd{margin:0;font-weight:700;font-size:clamp(22px,4vw,30px)}
dl div:last-child dd{color:$(color)}
article{border-top:1px solid #e3e9ed;margin-top:16px;padding-top:14px}
h3{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px;margin:0;font-size:17px}
.bar{display:flex;height:18px;background:#d9e1e6;border-radius:4px;overflow:hidden;margin:10px 0}
ul{display:flex;flex-wrap:wrap;gap:6px 20px;list-style:none;margin:0;padding:0}
li:not(:last-child)::before{content:"";display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;background:#d9e1e6}
.bar i:first-child,li:first-child::before{background:#087962}
.bar i:last-child,li:nth-child(2)::before{background:#c44c33}
li:last-child{margin-left:auto}b{color:#183644}
@media(max-width:600px){main{padding:18px 12px}section{padding:16px}dl,ul{display:block}
dl div,li{display:flex;align-items:center;gap:6px;padding:3px 0}dd,b{margin-left:auto;font-size:inherit}}
@media print{main{padding:0}body{background:white}section{break-inside:avoid}.bar{print-color-adjust:exact}}
</style></head><body><main>
<header><small>LifeAI / MMLU</small><h1>$(title)</h1><p>$(explanation)</p></header>
<section><h2>校准与独立审核</h2>
<p>在 $(fit.count) 道校准题上选取分差门槛，$(threshold)。</p>
<p>独立审核集共 $(audit.count) 题，作答 $(audit.answered) 题，答错 $(audit.errors) 题。</p>
<dl><div><dt>允许的错误率</dt><dd>$(audit_percent(fit.max_risk))</dd></div>
<div><dt>审核集作答错误率</dt><dd>$(audit_percent(audit.risk))</dd></div>
<div><dt>$(audit_percent(audit.confidence)) 单侧上界</dt><dd>$(audit_percent(audit.upper_risk))</dd></div></dl></section>
<section><h2>留出集上的作答变化</h2>
<p>两次评估使用相同的 $(baseline.count) 道题。这些题不参与门槛选择或审核。</p>""")
    write_audit_sample(io, "审核前", baseline)
    write_audit_sample(io, "审核后", evaluation)
    println(io, """</section>
<footer>条形图按全部留出题计算比例。作答错误率只统计已作答的题目，零作答时未定义。审核采用 Clopper–Pearson 单侧上界，需在审核前固定门槛并使用独立同分布的样本。</footer>
</main></body></html>""")
end
