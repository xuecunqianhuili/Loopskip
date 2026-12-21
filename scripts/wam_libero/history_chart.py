"""Standalone SVG for the fixed-path LIBERO comparison. No plotting dependency."""
import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[2] / "results/libero/history"


def chart():
    with (OUT / "runs.csv").open() as f:
        runs = {r["run"][2:]: r for r in csv.DictReader(f) if r["run"].startswith("B.")}
    with (OUT / "r08b_cost.csv").open() as f:
        times = {r["id"]: float(r["b4_ms_p50"]) for r in csv.DictReader(f)}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="886" viewBox="0 0 1120 886">',
           '<title>R08-B 固定路径的整批延迟与相对 A4 的净胜局数</title>',
           '<desc>每组 2000 局。A1 延迟最低，A5 和 A7 总分并列第一，V2 的 Long 成功数最高。</desc>',
           '<rect width="1120" height="886" rx="16" fill="#f7f9fc"/>',
           '<g font-family="Inter,DejaVu Sans,Noto Sans CJK SC,Microsoft YaHei,sans-serif">']

    def text(x, y, value, size=16, color="#162d48", anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def bar(x, y, w, h, fill):
        svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" rx="3" fill="{fill}"/>')

    text(32, 44, "R08-B   固定路径的速度与得失", 26, weight=700)
    text(32, 76, "按整批中位延迟排列。右侧均以 A4 为对照，蓝绿色表示挽回多于新败，橙色表示新败更多。", 16, "#425e74")
    for x, title in [(32, "路径"), (126, "B4 中位延迟 · ms"), (491, "成功 / 2,000"),
                     (670, "全量净胜 · 局"), (890, "Long 净胜 · 局")]:
        text(x, 119, title, 16, "#425e74", weight=600)
    for i, case in enumerate(sorted(times, key=times.get)):
        y = 153 + i * 40
        row = runs[case]
        if case == "A4" or i % 2 == 0:
            bar(20, y - 25, 1080, 38, "#dce9f9" if case == "A4" else "#ffffff")
        text(32, y, case, 17, weight=700)
        bar(126, y - 13, 275, 13, "#e5edf7")
        bar(126, y - 13, times[case] * 275 / 900, 13, "#386baa")
        text(468, y, f"{times[case]:.1f}", anchor="end")
        text(548, y, f'{int(row["success"]):,}', 17, anchor="middle", weight=600)
        for field, x, scale, label in [("success", 800, 3.3, 866), ("long", 1007, 6, 1080)]:
            delta = int(row[field]) - int(runs["A4"][field])
            color = "#007667" if delta > 0 else "#ac431e" if delta < 0 else "#425e74"
            if delta:
                bar(x + min(delta, 0) * scale, y - 13, abs(delta) * scale, 13, color)
            bar(x - 0.75, y - 19, 1.5, 25, "#8296aa")
            text(label, y, f"{delta:+d}" if delta else "0", 16, color, "end", 600)
    text(32, 854, "A4 为 1,929 胜，Long 为 461 胜。两列净胜的横轴尺度不同。计时来自共享设备上的正式四槽波次。", 15, "#425e74")
    svg.append("</g></svg>")
    return ("\n".join(svg) + "\n").encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = OUT / "r08b_tradeoffs.svg"
    if args.check:
        if target.read_bytes() != chart():
            raise SystemExit("Stale chart")
    else:
        target.write_bytes(chart())
