"""AFS の標本を判断用LLMで採点し、レベルごとの統合の基準線を決める。

python run_afs.py --afs-dir path/to/afs --out probs.json            # 採点（API を使う）→ 線を決める
python run_afs.py --afs-dir path/to/afs --out probs.json --no-api   # 保存済みの採点だけで線を決める
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from merge_threshold import afs, judge, tune


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afs-dir", required=True, help="ArgPairs_*.csv を置いたフォルダ")
    ap.add_argument("--out", default="probs.json", help="採点の確率を保存するファイル（あれば使い回す）")
    ap.add_argument("--criteria", default="v3", choices=sorted(judge.CRITERIA))
    ap.add_argument("--root-rule", action="store_true", help="起点の投稿を共通の対象に数えない指示を足す")
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-api", action="store_true")
    a = ap.parse_args()

    pairs = afs.sample(afs.load(a.afs_dir))
    out = Path(a.out)
    if out.exists():
        probs = json.loads(out.read_text(encoding="utf-8"))
        assert len(probs) == len(pairs), "保存済みの採点と標本の数が合わない"
    elif a.no_api:
        raise SystemExit(f"{out} がない（--no-api では採点しない）")
    else:
        with ThreadPoolExecutor(a.workers) as ex:
            probs = list(ex.map(lambda x: judge.score(afs.state_of(x, a.root_rule), a.root_rule, a.criteria), pairs))
        out.write_text(json.dumps(probs), encoding="utf-8")

    tau = tune.tune(probs, pairs, beta=a.beta)
    print(f"標本 {len(pairs)} 組、採点できなかった組 {sum(p is None for p in probs)}")
    for k, v in tau.items():
        print(f"レベル {k}: 線 {v['tau']}（F{a.beta} {v['f_beta']}、適合率 {v['precision']}、再現率 {v['recall']}）")


if __name__ == "__main__":
    main()
