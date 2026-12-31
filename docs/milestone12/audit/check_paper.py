"""Does each number quoted in docs/paper/draft.md stand in the saved output it comes from? Reads files only.

Each row: what the paper says, the output file, and a pattern that must match one line of it.
Run: python docs/milestone12/audit/check_paper.py
"""
import re
import sys
from pathlib import Path

E = Path(__file__).resolve().parents[3] / "experiments"
D = {k: next(E.glob(f"exp{k}_*")) / "output" for k in range(33, 49) if k != 47}
ROWS = [
    ("33 home -42%", 33, "main.txt", r"linear +mean .*-41\.8%"), ("33 +28%", 33, "main.txt", r"H4 .*order_routing.* 27\.9%"),
    ("33 +58%", 33, "main.txt", r"H4 .*congestion.* 58\.4%"), ("33 +113%", 33, "main.txt", r"H4 .*sources.* 113\.1%"),
    ("35 -20 [-22,-18]", 35, "main.txt", r"linucb.*-\s*(19\.[5-9]|20\.[0-4])%.*-2[12]\.\d%.*-1[78]\.\d%"),
    ("34 -10 [-17,-1]", 34, "main.txt", r"linucb.*-(9\.[5-9]|10\.[0-4])%.*-1[67]\.\d%.*-[01]\.\d%"),
    ("34 no drift, almost three times", 34, "main.txt", r"no_drift"),
    ("36 5.6", 36, "main.txt", r"^agent .* 5\.6 \[5\.1, 6\.2\]"), ("36 64.8", 36, "main.txt", r"^no_planning .* 64\.8"),
    ("36 22.0", 36, "main.txt", r"^no_probing .* 22\.0"), ("36 16.9", 36, "main.txt", r"^no_drift .* 16\.9"),
    ("36 9.1", 36, "main.txt", r"^no_structure .* 9\.1"), ("36 8.9", 36, "main.txt", r"^everything .* 8\.9"),
    ("36 7.6", 36, "hindsight.txt", r"0\.99, 0\.25\).* 7\.6"),
    ("36 costs", 36, "main.txt", r"no_probing - agent, six.*16\.43 \[ 11\.24,  22\.62\]"),
    ("37 -30", 37, "run.txt", r"H1 links.*-30\.3% \[ -42\.7%,  -17\.5%\]"), ("37 +49", 37, "run.txt", r"linucb_away +48\.6% \[  29\.7%,   69\.0%\]"),
    ("38 -38", 38, "run.txt", r"H1.*linucb_away +-37\.6% \[ -84\.8%,    4\.2%\]"), ("38 -34", 38, "run.txt", r"H1.*linucb_long +-34\.4% \[ -87\.6%,    9\.2%\]"),
    ("42 -14", 42, "results.txt", r"H2.*linucb_away +-13\.7% \[ -56\.6%,   39\.5%\]"), ("42 +2", 42, "results.txt", r"H2.*linucb_long +2\.5%"),
    ("42 GLR -75", 42, "results.txt", r"H1.*glr +-74\.5% \[-118\.7%,  -38\.0%\]"), ("42 GLR -46", 42, "results.txt", r"H3.*glr +-46\.3%"),
    ("42 GLR hindsight domains -45", 42, "hindsight_shares.txt", r"glr.*-45\.2% \[ -50\.9%,  -39\.4%\]"),
    ("42 GLR hindsight routes -13 [-43,31]", 42, "hindsight.txt", r"robust - glr.*-1[23]\.\d% \[ -4[23]\.\d%,   3[01]\.\d%\]"),
    ("42 LinUCB -31", 42, "results.txt", r"H4.*-31\.4% \[ -38\.8%,  -24\.0%\]"), ("42 hindsight -17", 42, "hindsight_shares.txt", r"linucb.*-16\.8% \[ -23\.3%,  -10\.1%\]"),
    ("42 hindsight +16", 42, "hindsight.txt", r"robust - linucb .*15\.9% \[ -30\.1%,   81\.2%\]"),
    ("45 -58", 45, "domains.txt", r"^doubting - dal 4\.0 1\.0 forced +-58\.4%"), ("45 -43", 45, "domains.txt", r"^doubting - dal 4\.0 1\.0 all +-43\.2%"),
    ("45 -11", 45, "domains.txt", r"^doubting.*hindsight\) +-11\.1% \[ -17\.6%,   -4\.6%\]"), ("45 -25", 45, "routes42.txt", r"^robust - dal 4\.0 1\.0 forced +-24\.9%.*0\.0725"),
    ("45 -6", 45, "routes42.txt", r"^robust.*hindsight\) +-6\.3%"), ("45 -34", 45, "routes43.txt", r"^floored.*hindsight\) +-33\.5%"),
    ("45 -37 p .22", 45, "routes43.txt", r"^floored - dal 4\.0 1\.0 forced +-37\.2%.*0\.2193"), ("45 -26 p .12", 45, "atlas.txt", r"^floored.*-25\.5% \[ -50\.6%,   -2\.4%\]  p=0\.1207"),
    ("43 -47", 43, "results.txt", r"H1.*-47\.4% \[ -64\.4%,  -31\.0%\]"), ("43 +2 domains", 43, "results.txt", r"H2.*1\.9% \[  -1\.4%,    5\.1%\]"),
    ("43 -68", 43, "results.txt", r"H4.*0\.995 +-67\.7% \[-104\.4%,  -33\.5%\]"), ("43 -62", 43, "results.txt", r"H4.*0\.998 +-61\.6% \[-111\.9%,  -20\.7%\]"),
    ("43 hindsight -49", 43, "checks_new.txt", r"0\.995 2\.0 +-48\.9% \[ -79\.4%,  -22\.1%\]"), ("46 wider grid -40", 46, "routes43.txt", r"optimism 0\.999 2\.0 \(best.*-39\.5% \[ -70\.8%,  -11\.2%\]"),
    ("44 -32", 44, "results.txt", r"H1.*0\.995 +-32\.0% \[ -47\.8%,  -16\.8%\]"), ("44 -34", 44, "results.txt", r"H1.*0\.998 +-33\.7%"),
    ("44 -28", 44, "results.txt", r"H2.*linucb tuned +-28\.0% \[ -46\.7%,  -10\.8%\]"), ("44 -36", 44, "results.txt", r"H2.*window tuned +-36\.2%"),
    ("44 repair -55", 44, "results.txt", r"H3.*-55\.3% \[-164\.1%,   11\.7%\]"), ("44 hindsight LinUCB 26, p .04", 44, "checks.txt", r"floored - linucb.*-2[56]\.\d%.*p=0\.0[34]"),
    ("44 hindsight window 28, p .04", 44, "checks.txt", r"floored - window.*-2[78]\.\d%.*p=0\.0[34]"), ("44 without short route, p .09", 44, "checks.txt", r"p=0\.0(8[5-9]|9[0-4])"),
    ("46 domains", 46, "replicates_domains.txt", r"-21\.1%"), ("46 domains", 46, "replicates_domains.txt", r"-23\.5%"), ("46 44 to 75", 46, "replicates_routes43.txt", r"-44\.1%"),
    ("46 44 to 75", 46, "replicates_atlas.txt", r"-74\.5%"), ("46 hindsight 18", 46, "replicates_domains.txt", r"hindsight\) +-17\.6%"), ("46 hindsight 41", 46, "replicates_routes43.txt", r"hindsight\) +-40\.9%"),
    ("39 +0.32", 39, "run.txt", r"H1.*\+0\.32 \[-0\.65, \+1\.55\]"), ("39 +2.44", 39, "run.txt", r"H2.*\+2\.44 \[\+1\.80, \+3\.18\]"),
    ("40 +0.59", 40, "run.txt", r"H2.*\+0\.59 \[\+0\.32, \+0\.87\]"), ("40 +0.62", 40, "run.txt", r"H1.*\+0\.62 \[\+0\.19, \+1\.08\]"),
    ("41 +0.49", 41, "run.txt", r"H1.*commit +\+0\.49 \[-0\.24, \+1\.30\]"), ("41 +2.77", 41, "run.txt", r"H2.*commit +\+2\.77"), ("41 +0.41", 41, "run.txt", r"H3.*\+0\.41"),
    ("41 follow-up +0.28", 41, "followup_test.txt", r"H1.*retest, learning +\+0\.28"), ("41 follow-up +0.50 p .20", 41, "followup_test.txt", r"H2.*retest, learning +\+0\.50.*0\.2045"),
    ("48 +6.1 [5.7,6.5]", 48, "run.txt", r"\+?6\.1%? ?\[ ?\+?5\.7%?, ?\+?6\.5"), ("48 12.5", 48, "run.txt", r"12\.5"),
]


def main() -> int:
    bad = 0
    for name, k, file, pattern in ROWS:
        lines = [x for x in (D[k] / file).read_text().splitlines() if re.search(pattern, x)]
        bad += not lines
        print("ok     " if lines else "MISSING", f"{name:<40} exp{k}/{file:<24}", lines[0].strip()[:95] if lines else "")
    print(len(ROWS), "numbers checked,", bad, "not found by the pattern")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
