"""Fetches the AWS link measurements of experiments 37, 38, 42 and 43 (CALM, docs/real-data.md) and thins them to one line per link and
ten seconds: number of the ten seconds, packets, first round trip, mean, largest, in microseconds.

One archive holds about 10 GB (1.9 GB for ap-southeast-1) and needs several times that while it is unpacked. Archives are fetched one at a time and removed. Needs curl, awk
and the package py7zr. Archives are data from outside: run with `python -I`, and into an empty directory.

Run: python -I experiments/real_data_screening/fetch_calm.py OUT_DIRECTORY SET [PATH_TO_PY7ZR]
     SET is one of links (experiment 37), exp38, exp42, exp43, or the path of one archive below aws_dataset/, without .7z
"""
import os
import shutil
import subprocess
import sys
from functools import partial
from multiprocessing import Pool

SOURCE = "https://huggingface.co/datasets/iqbalha/CALM_Availability_and_Latency_Data/resolve/main/aws_dataset/"
SETS = {
    "links": ["inter-az/us-east-1_interaz"],
    "exp38": ["inter-region/London/London", "inter-region/Ohio/Ohio", "inter-region/Singapore/Singapore", "inter-region/Saopaulo/Saopaulo"],
    "exp42": ["inter-region/Central/Central", "inter-region/Frankfurt/Frankfurt", "inter-region/NorthCalifornia/NorthCalifornia", "inter-region/Tokyo/Tokyo"],
    "exp43": ["inter-region/Ireland/Ireland", "inter-region/Mumbai/Mumbai", "inter-region/NorthVirginia/NorthVirginia", "inter-region/Oregon/Oregon"],
}
THIN = ('NR>1{m=int($1/10000000); if(m!=p){if(NR>2)print p","n","f","s/n","mx; p=m;n=0;s=0;mx=0;f=$8} n++; s+=$8; if($8>mx)mx=$8} '
        'END{print p","n","f","s/n","mx}')


def thin(out: str, archive: str, name: str) -> str:
    import py7zr
    base = os.path.basename(name)
    folder = os.path.join(out, "unpacking_" + base)
    with py7zr.SevenZipFile(archive) as z:
        z.extract(path=folder, targets=[name])
    with open(os.path.join(out, base.replace(".csv", ".10s")), "w") as f:
        subprocess.run(["awk", "-F,", THIN, os.path.join(folder, name)], stdout=f, check=True)
    shutil.rmtree(folder)
    return base


def main() -> None:
    out, wanted = os.path.abspath(sys.argv[1]), sys.argv[2]
    sys.path[:0] = sys.argv[3:4]
    import py7zr
    os.makedirs(out, exist_ok=True)
    archive = os.path.join(out, "archive.7z")
    for name in SETS.get(wanted, [wanted]):
        subprocess.run(["curl", "-sSL", "--fail", "--retry", "4", "-o", archive, SOURCE + name + ".7z"], check=True)
        with py7zr.SevenZipFile(archive) as z:
            files = [f.filename for f in z.list() if f.filename.endswith(".csv") and not os.path.basename(f.filename).startswith("._")]
        if any(os.path.isabs(f) or ".." in f.split("/") for f in files):
            raise SystemExit("the archive names files outside its folder")
        with Pool(2) as pool:
            for done in pool.imap_unordered(partial(thin, out, archive), files, 1):
                print("done", done, flush=True)
        os.remove(archive)


if __name__ == "__main__":
    main()
