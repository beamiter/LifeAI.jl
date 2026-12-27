# All labels are fixed strings or typed values from the bundled task fixture.
function route_map(row)
    # Use a constant canvas so differently shaped grids align in the gallery.
    width, height = 40 * row.width, 40 * row.height
    canvas = IOBuffer()
    xy(p) = (40p[1] - 20, 40p[2] - 20)
    points(path) = join((join(xy(p), ",") for p in path), " ")
    println(canvas, """<svg viewBox="-5 -5 $(width+10) $(height+10)" role="img"
        aria-label="$(row.task) 路线，起点为圆圈，目标为方块">""")
    for y in 1:row.height, x in 1:row.width
        fill = (x, y) in row.walls ? "#425667" : "#eaf0f1"
        println(canvas, """<rect x="$(40x-39)" y="$(40y-39)" width="38" height="38" rx="5" fill="$fill"/>""")
    end
    if row.after > 0
        prefix = [p.position for p in row.checkpoints[1:(row.after + 1)]]
        println(canvas, """<polyline points="$(points(prefix))" fill="none" stroke="#cc7b13"
            stroke-linecap="round" stroke-width="4" stroke-dasharray="4 6"/>""")
    end
    if length(row.path) > 1
        println(canvas, """<polyline points="$(points(row.path))" fill="none" stroke="#007864"
            stroke-linejoin="round" stroke-width="5"/>""")
        for p in row.path[2:end-1]
            x, y = xy(p)
            println(canvas, """<circle cx="$x" cy="$y" r="4.5" fill="#007864"/>""")
        end
    end
    x, y = xy(row.start)
    println(canvas, """<circle cx="$x" cy="$y" r="8" fill="#fff" stroke="#173751" stroke-width="4"/>""")
    x, y = xy(row.goal)
    println(canvas, """<rect x="$(x-8)" y="$(y-8)" width="16" height="16" rx="3" fill="#007864"/>""")
    if row.after > 0
        x, y = xy(first(row.path))
        println(canvas, """<circle cx="$x" cy="$y" r="5" fill="#cc7b13"/>""")
    end
    return String(take!(canvas)) * "</svg>"
end

function route_card(row)
    plan = row.plan
    directions = Dict("north"=>"北", "east"=>"东", "south"=>"南", "west"=>"西")
    status = if plan.status === :ready
        join((directions[s.direction] for s in plan.steps), " → ")
    elseif plan.status === :succeeded
        "已在目标位置"
    elseif plan.status === :exhausted
        "原轨迹已耗尽步数"
    else
        "剩余步数不足，未派发动作"
    end
    verdict = row.success ? "到达目标" : "未到达"
    original = row.original_success ? "到达目标" : "未到达"
    detail = isnothing(row.first_infeasible) ? "" :
        """<p class="notice">原轨迹走完第 $(row.first_infeasible - 1) 步后仍能纠偏。
        第 $(row.first_infeasible) 步后，剩余预算首次低于已知路线所需步数。</p>"""
    return """<article><h2>$(row.task)<span class="$(row.success ? "ok" : "warn")">$verdict</span></h2>
    <div class="map">$(route_map(row))</div>
    <p class="directions">$status</p>
    <p>接手时还需 $(plan.required_steps) 步，剩余 $(plan.remaining_actions) 步</p>
    <p>原轨迹$(original)，尝试 $(row.original_actions) 步，受阻 $(row.original_blocked) 次</p>
    $detail</article>"""
end

function write_html(io, report)
    after = first(report.results).after
    intro = after == 0 ? "从起点沿已验证的历史路线规划。" :
        "先复现前 $after 个动作，再从模拟器提供的当前位置规划。原模型当时看不到中途位置。橙色虚线为已走路线，橙点为接手位置。"
    println(io, """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LifeAI · GridWorld 记忆路线</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f6f6;color:#183644;font:16px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1240px;margin:auto;padding:32px 22px}
header{border-top:4px solid #087962;padding:16px 0}header b{color:#096755;letter-spacing:.09em}
h1,h2,p,dl,dd{margin:0}h1{font-size:clamp(24px,4vw,36px);margin:6px 0}
p,dt,footer{font-size:14px;color:#465c67}
dl{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;background:#173751;border-radius:14px;padding:18px 24px}
dt{color:#cce3e5}dd{font-weight:650;font-size:28px;color:white}
.legend{margin:18px 2px 12px}
section{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:15px}
article{background:white;padding:18px;border-radius:14px;border:1px solid #d5dfe1;break-inside:avoid}
article:only-child{grid-column:1/-1;max-width:560px;width:100%;justify-self:center}
h2{display:flex;align-items:center;justify-content:space-between;font-size:18px;font-weight:650}
h2 span{font-size:13px;border-radius:15px;padding:2px 10px}
.ok{background:#ddf3ec;color:#0a6552}.warn,.notice{background:#fff3dc;color:#804109}
.map{display:grid;height:182px;place-items:center;margin:8px auto}svg{height:174px;max-width:100%}
.directions{font-weight:600;color:#173751;margin-bottom:6px;text-wrap:balance;word-spacing:-1px}
@media(min-width:1161px){article:not(:only-child) .directions{font-size:13px;word-spacing:-2px}}
.notice{padding:8px 10px;border-radius:8px;margin-top:10px}footer{margin-top:18px}
@media(max-width:1160px){section{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:645px){section{grid-template-columns:1fr}}
@media(max-width:550px){main{padding:18px 12px}dl{gap:8px;padding:14px 12px}dt{font-size:13px}dd{font-size:21px}}
@media print{body{background:white}main{padding:0}section{grid-template-columns:1fr 1fr}dl{print-color-adjust:exact}}
</style></head><body><main><header><b>LifeAI / GridWorld</b><h1>用已验证的记忆路线导航</h1>
<p>$(intro)结果来自确定性模拟环境。原轨迹来自第 42 章已检索到相关记忆的实验组。</p></header>
<dl><div><dt>原轨迹成功</dt><dd>$(report.original_successes) / $(report.total)</dd></div>
<div><dt>重新规划成功</dt><dd>$(report.successes) / $(report.total)</dd></div>
<div><dt>已核验动作</dt><dd>$(report.verified_outcomes)</dd></div></dl>
<p class="legend">空心圆为起点，绿色方块为目标，深灰格为墙。绿线标出规划路线。地图仅供事后查看。</p>
<section>$(join(route_card.(report.results)))</section>
<footer>规划只使用同一任务中已验证走通的边。动作在独立环境内通过安全适配器执行，计数包含接手前复现的动作。
本次离线回放没有调用模型，也没有改写历史记忆。</footer></main></body></html>""")
end
