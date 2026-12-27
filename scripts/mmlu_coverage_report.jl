# Included by mmlu_coverage_curve.jl. Only aggregate numeric values enter
# this offline report. Neither item IDs nor prompt text are embedded.
function coverage_percent(x)
    pct = 100 * x
    return isinteger(pct) ? string(Int(pct), "%") : string(round(pct; sigdigits=6), "%")
end

function write_html(io, curve)
    (; count, group_count, temperature) = curve
    rounds = group_count - 1
    println(io, """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LifeAI · MMLU 覆盖率与候选数量</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f6f6;color:#142f3b;font:16px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;margin:auto;padding:48px 28px}
header{border-top:4px solid #157761;padding-top:22px}
small{font-weight:700;letter-spacing:.08em;color:#136750}
h1{font-size:clamp(24px,4vw,38px);line-height:1.25;margin:16px 0 8px}
p{margin:8px 0 16px;color:#445d6b}
section{background:white;border:1px solid #d5e0e2;border-radius:14px;overflow:hidden;margin:24px 0 16px}
.key{display:flex;flex-wrap:wrap;gap:8px 18px;padding:20px;font-size:14px}
.key span{display:flex;align-items:center;gap:6px}
.key i{width:12px;height:12px;border-radius:3px}
.a{background:#097962}.b{background:#8fd2c3}.c{background:#adbfca}.d{background:#f1b64b}.e{background:#a95a56}
.grid{display:grid;align-items:center;gap:16px;grid-template-columns:85px 175px 1fr 90px 90px 14px}
.head{background:#ecf2f3;padding:10px 20px;color:#42596a;font-size:13px}
details{border-top:1px solid #dde7e8}
summary{list-style:none;cursor:pointer;padding:16px 20px}
summary::-webkit-details-marker{display:none}
summary:hover,details[open] summary{background:#f3faf8}
summary:focus-visible{outline:3px solid #097962;outline-offset:-3px}
summary::after{content:"+";font-size:18px;color:#157761}
details[open] summary::after{content:"−"}
.bar{height:18px;display:flex;border-radius:4px;overflow:hidden}
strong{font-size:18px;color:#097962}
.info{padding:12px 20px 18px;font-size:14px;color:#42596a}
.info b{color:#142f3b}
.mobile{display:none}
@media(max-width:820px){
 main{padding:20px 12px}.grid{grid-template-columns:1fr auto 18px;gap:6px 12px;font-size:14px}
 .head{display:none}summary{padding:14px}.bar{grid-row:2;grid-column:1/-1}
 summary::after{grid-row:1;grid-column:3}.mobile{display:inline;font-size:12px;color:#466272}
 .key,.info{padding:14px}strong{font-size:16px}
}
@media print{body{background:white}main{padding:0}details{break-inside:avoid}*{print-color-adjust:exact}}
</style></head><body><main>
<header><small>LIFEAI &nbsp; / &nbsp; MMLU &nbsp; · &nbsp; 212</small>
<h1>保留正确答案，还能排除几个选项？</h1>
<p>共 $(count) 题，分 $(group_count) 组轮换校准。每题评估 $(rounds) 次，温度固定为 $(temperature)。</p></header>
<section aria-label="覆盖率对照">
<div class="key"><span><i class="a"></i>每次命中且排除选项</span>
<span><i class="b"></i>每次命中，部分轮次全选</span><span><i class="c"></i>每次全选</span>
<span><i class="d"></i>部分轮次命中</span><span><i class="e"></i>从未命中</span></div>
<div class="grid head"><span>目标覆盖率</span><span>各组实测覆盖率</span><span>全部题目的结果分布</span>
<span>命中且排除</span><span>平均排除数</span></div>""")
    for p in curve.points
        narrow, full = p.always_narrow_hit, p.always_keep_all
        sometimes_full = p.always_hit - narrow - full
        counts = (narrow, sometimes_full, full, p.hit_changed, p.never_hit)
        println(io, """<details data-target="$(p.target)">
<summary class="grid"><b title="目标值 $(p.target)">$(coverage_percent(p.target))</b>
<span>$(coverage_percent(p.min_coverage)) – $(coverage_percent(p.max_coverage))</span>
<span class="bar" aria-hidden="true">""")
        for (class, value) in zip(("a", "b", "c", "d", "e"), counts)
            println(io, """<i class="$(class)" style="width:$(100 * value / count)%"></i>""")
        end
        println(io, """</span><span><span class="mobile">每次命中且排除选项 </span><strong>$(narrow)</strong></span>
<span><span class="mobile">平均排除 </span>$(round(p.mean_excluded; digits=4))</span></summary>
<div class="info"><b>$(p.below_target_groups) 组低于目标。</b>平均保留 $(round(p.mean_size; digits=4)) 项。
有 $(p.always_hit) 题每次都命中，其中 $(narrow) 题每次都排除了选项，$(sometimes_full) 题有时全选，$(full) 题每次都全选。
另有 $(p.hit_changed) 题仅部分轮次命中，$(p.never_hit) 题从未命中。
$(p.size_changed) 题的集合大小有变化，$(p.always_empty) 题每次都得到空集。</div></details>""")
    end
    println(io, """</section><p>展开任意一行查看题数和未达标组数。命中指保留的选项中包含正确答案。
平均排除数按每题每轮计算。排除正确答案也计入这个均值，需要同时查看命中情况。</p>
<p>不同目标重复使用同一批题目。若据此选择目标，请用另一批独立题目检验。</p>
</main></body></html>""")
end
