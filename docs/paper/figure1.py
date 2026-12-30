"""Draws figure1.svg from numbers recorded in the experiments' output files.
Intervals for real networks are those of the ratio, from docs/milestone12/audit/rerun_units.txt.

Run: python docs/paper/figure1.py
"""
from pathlib import Path

# where, rival, difference, low, high (percent of the rival's regret), significant after correction
GROUPS = [
    ("At home, in the first simulator", [
        ("linear (33)", "discounted LinUCB", -42, -44, -40, True),
        ("nonlinear (33)", "discounted LinUCB", -81, -83, -79, True)]),
    ("Other simulated domains", [
        ("sources (33)", "discounted LinUCB", 113, 88, 138, True),
        ("congestion (33)", "discounted LinUCB", 58, 44, 72, True),
        ("order routing (33)", "discounted LinUCB", 28, 11, 46, True)]),
    ("Generated domains, after a redesign", [
        ("six kinds of change (34)", "LinUCB, retuned", -10, -17, -1, False),
        ("ten kinds of change (35)", "LinUCB, retuned", -20, -22, -18, True)]),
    ("Real network links and routes", [
        ("one region (37)", "LinUCB as named", -30, -38, -20, True),
        ("one region (37)", "LinUCB, second setting", 49, 30, 68, True),
        ("four regions, revised (38)", "LinUCB, second setting", -38, -68, 6, False),
        ("four regions, revised (38)", "LinUCB, long memory", -34, -67, 12, False),
        ("four other regions (42)", "LinUCB, second setting", -14, -48, 42, False),
        ("four other regions (42)", "LinUCB, long memory", 2, -35, 60, False),
        ("four more, repaired (43)", "LinUCB, second setting", -68, -75, -54, True),
        ("four more, repaired (43)", "LinUCB, long memory", -62, -72, -38, True),
        ("independent networks (44)", "LinUCB, second setting", -32, -60, -15, True),
        ("independent networks (44)", "LinUCB, long memory", -34, -62, -18, True)]),
    ("Fresh food in 179 shops: cost, not regret", [
        ("daily orders (48)", "LinUCB, retuned", 6, 5.7, 6.5, True)]),
]
SURFACE, INK, MUTED, GRID, MARK = "#ffffff", "#191919", "#666666", "#e3e3e3", "#257de0"
LEFT, RIGHT, LOW, HIGH, ROW, WIDTH = 400, 860, -105, 150, 26, 960


def x(value: float) -> float:
    return LEFT + (value - LOW) / (HIGH - LOW) * (RIGHT - LEFT)


def text(px: float, py: float, words: str, size: int = 13, ink: str = INK, anchor: str = "start", weight: str = "400") -> str:
    return f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" fill="{ink}" text-anchor="{anchor}" font-weight="{weight}">{words}</text>'


def draw() -> str:
    top, y, body = 84, 84, []
    for title, rows in GROUPS:
        y += 14
        body.append(text(24, y + 4, title, weight="600"))
        y += ROW - 4
        for where, rival, d, low, high, sure in rows:
            body += [text(36, y + 4, where), text(208, y + 4, "vs " + rival, ink=MUTED),
                     f'<line x1="{x(low):.1f}" x2="{x(high):.1f}" y1="{y}" y2="{y}" stroke="{MARK}" stroke-width="2" stroke-linecap="round"/>',
                     f'<circle cx="{x(d):.1f}" cy="{y}" r="5" fill="{MARK if sure else SURFACE}" stroke="{MARK if not sure else SURFACE}" stroke-width="2"/>',
                     text(WIDTH - 24, y + 4, f"{d:+d}%".replace("-", "\u2212"), anchor="end")]
            y += ROW
    bottom = y - 8
    axis = []
    for v in range(-100, HIGH + 1, 50):
        axis += [f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{top}" y2="{bottom}" stroke="{MUTED if v == 0 else GRID}" stroke-width="1"/>',
                 text(x(v), bottom + 18, f"{v:+d}%".replace("-", "\u2212") if v else "0", 12, MUTED, "middle")]
    head = [text(24, 28, "The advantage did not travel in a straight line", 17, weight="600"),
            text(24, 48, "Regret of our method relative to each rival, with 95% intervals. Experiment numbers in brackets.", 13, MUTED),
            text(x(0) - 10, 74, "\u2190 ours better", 12, MUTED, "end"), text(x(0) + 10, 74, "rival better \u2192", 12, MUTED)]
    ly = bottom + 44
    key = [f'<circle cx="30" cy="{ly}" r="5" fill="{MARK}"/>', text(42, ly + 4, "significant after correction", 12, MUTED),
           f'<circle cx="222" cy="{ly}" r="5" fill="{SURFACE}" stroke="{MARK}" stroke-width="2"/>', text(234, ly + 4, "not significant", 12, MUTED)]
    height = ly + 22
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" '
            f'aria-label="Regret of our method relative to each rival, by test" font-family="Helvetica, Arial, sans-serif">'
            f'<rect width="100%" height="100%" fill="{SURFACE}"/>' + "\n".join(head + axis + body + key) + "</svg>\n")


if __name__ == "__main__":
    Path(__file__).with_name("figure1.svg").write_text(draw(), encoding="utf8")
