"""Writes the sample report from output/run.json, so that its numbers cannot drift from the test. Run: python experiments/forecast_check/report.py OUT.html"""
import json
import sys
from pathlib import Path

d = json.loads((Path(__file__).parent / "output" / "run.json").read_text())
simple, tool = d["simple"], d["tool"]
LABEL = {simple: "Simple average, last 7 days", tool: "Prophet, set up with care", "AutoETS": "AutoETS, as installed", "average of 28 days": "Simple average, last 28 days",
         "same day last week": "Same day last week", "Prophet as installed": "Prophet, as installed"}
BASIC = {simple, "average of 28 days", "same day last week"}
m, c = d["methods"], d["against"]
wrong = lambda n: f"{m[n]['wrong']:.0f}"
shops = [a / b for a, b in zip(d["per_shop"][tool], d["per_shop"][simple])]
better, worse = (round(100 * sum(t) / len(shops)) for t in ([r < 0.95 for r in shops], [r > 1.05 for r in shops]))

W, LEFT, ROW = 640, 190, 30
bars = []
for i, n in enumerate(sorted(m, key=lambda n: m[n]["wrong"])):
    w, y = (W - LEFT - 60) * m[n]["wrong"] / 40, 8 + i * ROW
    bars.append(f'<text x="{LEFT - 10}" y="{y + 14}" text-anchor="end">{LABEL[n]}</text>'
                f'<path d="M{LEFT} {y}h{w - 4:.1f}q4 0 4 4v12q0 4 -4 4h-{w - 4:.1f}z" fill="{"#257de0" if n in BASIC else "#f47230"}"/>'
                f'<text x="{LEFT + w + 8:.1f}" y="{y + 14}" class="v">{m[n]["wrong"]:.1f}%</text>')
H = 8 + len(m) * ROW
chart = f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Forecast error of six methods">{"".join(bars)}<path d="M{LEFT} 0V{H - 4}" stroke="#999"/></svg>'

html = f"""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Sample report: does the forecasting tool beat a simple average?</title>
<style>
@page {{ size: A4; margin: 17mm 20mm 15mm }}
body {{ font: 10.6pt/1.46 Helvetica, Arial, sans-serif; color: #191919; margin: 0 auto; max-width: 170mm }}
h1 {{ font-size: 20pt; line-height: 1.2; margin: 2mm 0 3mm }} h2 {{ font-size: 12.5pt; margin: 6mm 0 1.5mm }} p, ul {{ margin: 0 0 2.5mm }} ul {{ padding-left: 5mm }} li {{ margin-bottom: 1mm }}
.top, .small {{ color: #666; font-size: 9pt }} .answer {{ border-left: 4px solid #191919; padding: 1mm 0 1mm 5mm; margin: 4mm 0; font-size: 12pt }}
svg {{ width: 100%; font: 12px Helvetica, Arial, sans-serif; fill: #191919; margin-top: 2mm }} .v {{ font-weight: bold }}
.key i {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 5px 0 12px }} .page2 {{ break-before: page }}
table {{ border-collapse: collapse; width: 100%; font-size: 9.8pt; margin: 2mm 0 3mm }} th, td {{ text-align: left; padding: 1.4mm 2mm 1.4mm 0; border-bottom: 1px solid #ddd; vertical-align: top }}
</style>
<p class="top">SAMPLE REPORT · public data, no client involved · January 2027 · [your name and contact]</p>
<h1>Does the forecasting tool beat a simple average?</h1>
<p>Imagine a shop that orders fresh goods every day and wants to know how much will sell next week. Would a well-known free forecasting tool, Prophet, do better than an average that fits in a spreadsheet?</p>
<div class="answer"><b>Not in this test.</b> As installed, the tool was clearly worse. Set up with care, it did about as well as the simple average. Keep the average, unless the tool saves work or does something else you need.</div>
<h2>What we found</h2>
<p>Units forecast wrongly, for every 100 sold. Lower is better. Average of {d['shops']} real shops.</p>
<p class="small key"><i style="background:#257de0;margin-left:0"></i>fits in a spreadsheet<i style="background:#f47230"></i>forecasting tool</p>
{chart}
<ul>
<li><b>The tool as installed missed by {wrong("Prophet as installed")} units in every 100; the simple average by {wrong(simple)}.</b> That is {c["Prophet as installed"]["more"]:.0f}% more error. The average won in {100 - c["Prophet as installed"]["better_in"]:.0f}% of shops.</li>
<li><b>Careful set-up closed the gap.</b> The remaining difference, {c[tool]["more"]:.1f}%, is too small to call: the true figure could be anywhere from {-c[tool]["low"]:.0f}% better to {c[tool]["high"]:.0f}% worse.</li>
<li><b>Which simple rule you compare with matters.</b> Against "the same day last week", a common yardstick, the carefully set-up tool looks {100 * (1 - m[tool]["wrong"] / m["same day last week"]["wrong"]):.0f}% better. Against the better average, that advantage is gone.</li>
<li><b>Shops differ.</b> The well set-up tool was at least 5% better in {better}% of shops and at least 5% worse in {worse}%. Part of that is luck, so choosing shop by shop would need its own test.</li>
</ul>
<h2>What we would do</h2>
<ul>
<li>Use the 7-day average, adjusted for the day of the week.</li>
<li>Do not use the tool with its standard settings on goods like these.</li>
<li>If a supplier offers something better, ask for the same test: your own records, a fair simple rule, and weeks that the tool has not seen.</li>
</ul>
<div class="page2"></div>
<h2>How we tested</h2>
<table>
<tr><th style="width:27%">Data</th><td>Daily sales of one fresh product in each of {d['shops']} shops of a Chinese grocery retailer, over about two years. Published by Dingdong for anyone to use.</td></tr>
<tr><th>The test</th><td>We went back to 13 dates spread over the last year. Each time, every method saw only the sales up to that day and forecast the next seven. Then we compared with what sold: {d['days']:,} days in all.</td></tr>
<tr><th>Simple average</th><td>Average sales of the last seven days, adjusted for how this shop usually sells on that weekday. It was the best of eight simple rules we tried.</td></tr>
<tr><th>The tool</th><td>Prophet 1.6.0, once with its standard settings and once with the best of eight other set-ups we tried. The tuned version also knew discounts and holidays, including those of the week ahead. We also ran a second free tool, AutoETS.</td></tr>
<tr><th>Fair play</th><td>All settings were picked on 154 other shops. We wrote down the yardstick and the rule for the verdict before scoring these {d['shops']}, and changed nothing afterwards.</td></tr>
<tr><th>The rule</th><td>We recommend a tool only if it cuts the error by at least 5% and luck is an unlikely explanation.</td></tr>
</table>
<h2>What this does not show</h2>
<ul>
<li><b>It is not a verdict on Prophet in general.</b> It is meant for sales with strong, regular seasons. Fresh goods change from week to week, which suits a short average. Other products may give another answer.</li>
<li><b>Days when the product sold out are left out,</b> because nobody knows how much would have sold. Those tend to be busy days.</li>
<li><b>It says nothing about money.</b> That depends on what waste and empty shelves cost you. With your figures, we would include it.</li>
<li><b>One retailer, one product per shop.</b> We had used sales from these shops before, for a different test. No forecasting tool had been run on them.</li>
</ul>
<h2>What you would get for your own shop</h2>
<ul>
<li>A report like this one, on your records and your tool, with a plain answer: keep it, change it or drop it.</li>
<li>The calculation itself, so that someone else can check it.</li>
<li>The same answer whoever it suits. We sell no software and take nothing from those who do.</li>
</ul>
<p>We would need an export of daily sales for a year or more, the days you ran out, and the tool's past forecasts if you have them. No customer details.</p>
<p class="small" style="margin-top:6mm">An AI assistant wrote the code and drafted this text. [Your name] checked it and answers for it. Client records go into an AI tool only with the client's written permission. Code and full results: github.com/Mfoniso-Jackson/TransIntelligence, folder experiments/forecast_check. Data: FreshRetailNet-LT, Dingdong-Inc, licence CC BY 4.0; we selected shops and products and calculated the errors.</p>
</html>"""
Path(sys.argv[1]).write_text(html)
