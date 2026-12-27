# Offline summary. Only aggregate numbers enter the markup, including
# when the score files contain untrusted question IDs.
function margin_percent(rate)
    isnothing(rate) && return "未定义"
    value = 100 * rate
    return isinteger(value) ? string(Int(value), "%") : string(round(value; sigdigits=6), "%")
end

function write_sample(io, title, n, point)
    (; answered, errors, risk) = point
    correct = answered - errors
    skipped = n - answered
    println(io, """<section aria-label="$title">
<h2>$title <small>共 $n 题</small></h2>
<div class="pair"><div>作答率<strong>$(margin_percent(answered / n))</strong></div>
<div>作答错误率<strong>$(margin_percent(risk))</strong></div></div>
<div class="bar" aria-hidden="true"><i style="width:$(100 * correct / n)%"></i><i style="width:$(100 * errors / n)%"></i></div>
<ul><li>答对 <b>$correct</b></li><li>答错 <b>$errors</b></li><li>拒答 <b>$skipped</b></li></ul>
<p>共作答 $answered 题。$(iszero(answered) ? "没有作答，错误率未定义。" : "其中 $errors 题答错。")</p>
</section>""")
end

function write_html(io, fit, evaluation)
    limit = margin_percent(fit.max_risk)
    threshold = isnothing(fit.min_margin) ? "没有达标门槛，全部拒答" :
                "选定的最小分差为 $(fit.min_margin)"
    rows = evaluation.results
    tied = count(r -> r.reason === :tie, rows)
    low = count(r -> r.reason === :low_margin, rows)
    missing = count(r -> r.reason === :no_threshold, rows)
    println(io, """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LifeAI · MMLU 作答与拒答</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f6f6;color:#193443;font:16px/1.65 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:960px;margin:auto;padding:48px 24px}
header{border-top:4px solid #087962;padding-top:20px}
header b{color:#086550;letter-spacing:.1em;font-size:14px}
h1{font-size:clamp(24px,4vw,36px);line-height:1.35;margin:12px 0}
p{margin:8px 0;color:#465e6b;overflow-wrap:anywhere}
.samples,.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.samples{margin:26px 0 18px}
section,details{background:white;border:1px solid #d5dfe1;border-radius:14px;padding:22px}
h2{display:flex;align-items:center;justify-content:space-between;font-size:21px;margin:0 0 16px}
small,.pair,section p,ul{font-size:14px;font-weight:400;color:#465e6b}
strong{display:block;color:#163746;font-size:clamp(23px,3vw,32px);overflow-wrap:anywhere}
.bar{height:18px;display:flex;background:#d9e1e6;border-radius:5px;overflow:hidden;margin:18px 0 12px}
ul{display:flex;gap:8px 18px;flex-wrap:wrap;padding:0;list-style:none;margin:0 0 16px}
li::before{content:"";display:inline-block;width:11px;height:11px;background:#d9e1e6;border-radius:2px;margin-right:6px}
i:first-child,li:first-child::before{background:#087962}
i:last-child,li:nth-child(2)::before{background:#c44c33}
details{padding:16px 22px}summary{font-weight:600;cursor:pointer}summary:focus-visible{outline:2px solid #087962}
footer{font-size:14px;color:#465e6b;margin-top:20px}
@media(max-width:720px){main{padding:24px 14px}.samples{grid-template-columns:1fr}section{padding:16px}}
</style></head><body><main>
<header><b>LifeAI / MMLU</b><h1>模型答了多少题，答错了多少？</h1>
<p>校准时将作答错误率上限设为 $(limit)，在达标的分差门槛中选择作答最多的一档。</p>
<p>$(threshold)。留出集沿用同一规则，实际错误率可能超过上限。</p></header>
<div class="samples">""")
    write_sample(io, "校准集", fit.count, calibration_point(fit))
    write_sample(io, "留出集", evaluation.count, evaluation)
    println(io, """</div>
<details><summary>查看留出集的拒答原因</summary>
<p>首选并列 $tied 题，分差低于门槛 $low 题，因校准时没有达标门槛而拒答 $missing 题。</p>
<p>首选并列优先计入并列。其余题目在前两名的分差达到门槛时作答。</p></details>
<footer>作答率按全部题目计算。作答错误率只统计已经作答的题目。条形图按各自题集的总题数归一化。</footer>
</main></body></html>""")
end
