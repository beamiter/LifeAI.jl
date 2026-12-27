# Use only aggregate statistics. The report contains no IDs, choices or labels.
function write_html(io, result)
    (; policy, evaluation) = result
    (; audit, calibration_count, coverage) = policy
    (; count, answered, correct, errors, risk, shortlisted, shortlist_hits,
       shortlist_coverage, mean_shortlist_size, reviewed) = evaluation
    pct(rate) = MMLUMarginAudit.audit_percent(rate)
    share(n) = pct(n / count)
    audit_text = audit.passed ? "独立审核通过，达到分差门槛时可自动作答。" :
                                "独立审核未通过，本次不自动作答。"
    candidates = iszero(calibration_count) ? "没有可用于校准的拒答题，拒答时交由人工复核。" :
        "其中 $(calibration_count) 题未自动作答，用于校准候选集合。"
    hits = iszero(shortlisted) ? "未定义" : "$(shortlist_hits) / $(shortlisted)"
    size_text = isnothing(mean_shortlist_size) ? "未定义" :
                string(round(mean_shortlist_size; digits=2), " 项")
    println(io, """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LifeAI · MMLU 作答与复核</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f6f6;color:#183644;font:16px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:940px;margin:auto;padding:40px 24px;overflow-wrap:anywhere}
header{border-top:4px solid #087962;padding:18px 0 6px}
small{font-weight:700;letter-spacing:.12em;color:#096755}
h1{font-size:clamp(26px,5vw,36px);line-height:1.35;margin:10px 0}
p{margin:6px 0;color:#465e6b}
section{background:white;border:1px solid #d5dfe1;border-radius:14px;padding:22px;margin:16px 0}
h2{font-size:20px;margin:0 0 10px}
.bar{display:flex;height:22px;overflow:hidden;border-radius:5px;margin:16px 0 20px}
.a{--ink:#087962}.b{--ink:#3e62ad}.c{--ink:#647584}
i,h3::before{background:var(--ink)}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:22px}
h3{display:flex;align-items:center;gap:8px;margin:0;font-size:16px}
h3::before{content:"";width:11px;height:11px;border-radius:3px}
strong{display:block;font-size:28px;margin:4px 0}
span,article p,footer{color:#465e6b;font-size:14px;font-weight:400}
b{color:#183644}
ol{margin:0;padding-left:24px;color:#465e6b}
li{padding:4px 0}li::marker{font-weight:700;color:#096755}
@media(max-width:700px){main{padding:18px 12px}section{padding:16px}.grid{display:block}
article{border-top:1px solid #dfe8eb;padding:12px 0}strong{font-size:22px}article p{margin:2px 0}}
@media print{main{padding:0}body{background:white}section{break-inside:avoid}.bar,h3::before{print-color-adjust:exact}}
</style></head><body><main>
<header><small>LifeAI / MMLU</small><h1>作答与复核</h1><p>$(audit_text)</p></header>
<section><h2>$(count) 道留出题的处理结果</h2>
<div class="bar" aria-hidden="true"><i class="a" style="width:$(100 * answered / count)%"></i><i class="b" style="width:$(100 * shortlisted / count)%"></i><i class="c" style="width:$(100 * reviewed / count)%"></i></div>
<div class="grid">
<article class="a"><h3>自动作答</h3><strong>$(answered) 题 <span>$(share(answered))</span></strong>
<p>答对 $(correct) 题，答错 $(errors) 题</p><p>作答错误率 <b>$(pct(risk))</b></p></article>
<article class="b"><h3>提供候选</h3><strong>$(shortlisted) 题 <span>$(share(shortlisted))</span></strong>
<p>候选含正确答案 <b>$(hits)</b></p><p>实测覆盖率 <b>$(pct(shortlist_coverage))</b></p>
<p>平均候选数 $(size_text)</p></article>
<article class="c"><h3>人工复核</h3><strong>$(reviewed) 题 <span>$(share(reviewed))</span></strong>
<p>请核对原题和全部选项。模型不提供候选。</p></article>
</div></section>
<section><h2>四组题各自的用途</h2><ol>
<li>用 $(audit.fit.count) 题选择分差门槛，作答错误率上限为 $(pct(audit.fit.max_risk))。</li>
<li>用 $(audit.count) 题独立审核，作答 $(audit.answered) 题，错误率的 $(pct(audit.confidence)) 单侧上界为 $(pct(audit.upper_risk))。</li>
<li>另取 $(policy.count) 题。$(candidates)</li>
<li>在最后 $(count) 题上评估。拒答时，仅展示含两项或三项的候选集合，按原选项顺序排列。即使仅剩一个候选，也交由人工复核。</li>
</ol></section>
<footer>目标覆盖率 $(pct(coverage)) 适用于拒答题在展示筛选前的预测集合。筛选后展示的候选不保证达到该目标。作答错误率只统计自动作答题，候选实测覆盖率只统计展示候选的题。分母为零时相应指标未定义。</footer>
</main></body></html>""")
end
