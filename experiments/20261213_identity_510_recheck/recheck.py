"""Re-check of the 510-file output identity between the fast embedding path of the fork and stock pyannote.audio 4.0.7.

The six runs `20260830-17xx_bcdver_*` (fast path, changes B-D, 2026-08-30) are compared with the six stock runs
`20260830-*_p1_baseline_*` of the same corpora. For every file, the SHA-256 of the RTTM and of the exclusive RTTM is
compared. The hashes are taken from the files when the `rttm/` and `rttm_exclusive/` folders are present and from
`rttm_manifest.json` / `rttm_exclusive_manifest.json` otherwise (the manifests are what is published).

Usage: python recheck.py [experiments folder]     (default: the parent of this folder)
Writes summary.json next to this script and, when the RTTM folders are present, the two versions of every exclusive
RTTM that differs.

The per-chunk cluster assignments (`emb/<corpus>/<uri>.hard_clusters.npy`) are compared as well when they are at hand
(needs numpy). These arrays are not published; without them the result stored in summary.json is carried over.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent

# corpus, fast run (changes B-D on), stock run
RUNS = [
    ("VoxConverse dev", "20260830-1733_bcdver_voxdev", "20260830-1115_p1_baseline_voxdev"),
    ("VoxConverse test", "20260830-1739_bcdver_voxtest", "20260830-1641_p1_baseline_voxtest"),
    ("AMI dev", "20260830-1737_bcdver_amidev", "20260830-1630_p1_baseline_amidev"),
    ("AMI test", "20260830-1747_bcdver_amitest", "20260830-1634_p1_baseline_amitest"),
    ("AISHELL-4 test", "20260830-1748_bcdver_aishell4", "20260830-1700_p1_baseline_aishell4"),
    ("AliMeeting Eval", "20260830-1751_bcdver_alimeet", "20260830-1706_p1_baseline_alimeeting"),
]
KINDS = {"rttm": "rttm_manifest.json", "rttm_exclusive": "rttm_exclusive_manifest.json"}


def hashes(run: Path, kind: str) -> tuple[dict[str, str], str]:
    """uri -> sha256 of one output kind of one run, and where the hashes came from."""
    folder = run / kind
    if folder.is_dir():
        out = {p.relative_to(folder).with_suffix("").as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(folder.rglob("*.rttm"))}
        return out, "files"
    return json.loads((run / KINDS[kind]).read_text(encoding="utf-8")), "manifest"


def hard_clusters(fast: Path, stock: Path):
    """Compare the stored hard cluster arrays of two runs; None when the fast run has none at hand."""
    a, b = fast / "emb", stock / "emb"
    files = sorted(a.rglob("*.hard_clusters.npy")) if a.is_dir() else []
    if not files:
        return None
    import numpy as np
    out = {"n_files": len(files), "not_stored_in_stock_run": 0, "identical": 0, "different": {}}
    for p in files:
        q = b / p.relative_to(a)
        if not q.is_file():
            out["not_stored_in_stock_run"] += 1
            continue
        x, y = np.load(p), np.load(q)
        if x.shape == y.shape and np.array_equal(x, y):
            out["identical"] += 1
        else:
            uri = p.relative_to(a).as_posix()[: -len(".hard_clusters.npy")]
            out["different"][uri] = (f"{int((x != y).sum())} of {x.size} entries" if x.shape == y.shape
                                     else f"shapes {x.shape} and {y.shape}")
    return out


def main() -> int:
    old = HERE / "summary.json"
    carried = {r["corpus"]: r.get("hard_clusters") for r in json.loads(old.read_text(encoding="utf-8"))["corpora"]} \
        if old.is_file() else {}
    rows, total = [], {k: [0, 0] for k in KINDS}
    for corpus, fast, stock in RUNS:
        meta = json.loads((EXP / fast / "meta.json").read_text(encoding="utf-8"))
        row = {"corpus": corpus, "fast_run": fast, "stock_run": stock, "purpose_of_fast_run": meta.get("purpose")}
        for kind in KINDS:
            a, src_a = hashes(EXP / fast, kind)
            b, src_b = hashes(EXP / stock, kind)
            assert set(a) == set(b), (corpus, kind, sorted(set(a) ^ set(b))[:5])
            different = sorted(u for u in a if a[u] != b[u])
            row[kind] = {"n_files": len(a), "identical": len(a) - len(different), "different": different,
                         "hash_source": sorted({src_a, src_b})}
            total[kind][0] += len(a) - len(different)
            total[kind][1] += len(a)
            for uri in different:   # keep the two versions and their diff when the files are at hand
                fa, fb = EXP / fast / kind / f"{uri}.rttm", EXP / stock / kind / f"{uri}.rttm"
                if fa.is_file() and fb.is_file():
                    name = uri.replace("/", "_")
                    (HERE / f"{name}.{kind}.fast.rttm").write_bytes(fa.read_bytes())
                    (HERE / f"{name}.{kind}.stock.rttm").write_bytes(fb.read_bytes())
                for tag in ("fast", "stock"):
                    assert (HERE / f"{uri.replace('/', '_')}.{kind}.{tag}.rttm").is_file(), "differing file not kept"
                la = (HERE / f"{uri.replace('/', '_')}.{kind}.fast.rttm").read_text(encoding="utf-8").splitlines()
                lb = (HERE / f"{uri.replace('/', '_')}.{kind}.stock.rttm").read_text(encoding="utf-8").splitlines()
                row[kind].setdefault("diff_stock_to_fast", {})[uri] = list(
                    difflib.unified_diff(lb, la, "stock", "fast", lineterm="", n=1))
        hc = hard_clusters(EXP / fast, EXP / stock)
        row["hard_clusters"] = hc if hc is not None else carried.get(corpus)
        rows.append(row)
        print(f"{corpus:17s} RTTM {row['rttm']['identical']}/{row['rttm']['n_files']}   "
              f"exclusive RTTM {row['rttm_exclusive']['identical']}/{row['rttm_exclusive']['n_files']}   "
              f"{row['rttm_exclusive']['different'] or ''}")
    summary = {
        "what": "per-file SHA-256 comparison of the fast embedding path (changes B-D) with stock pyannote.audio 4.0.7",
        "conditions": "speaker-diarization-community-1, fast_embeddings on, segmentation batch 32 (stock value; change E "
                      "is not part of this check), audio in memory, fp32, RTX 5090, number of speakers not given; "
                      "fork code of 2026-08-30",
        "total": {k: f"{v[0]}/{v[1]}" for k, v in total.items()},
        "hard_clusters_note": "per-chunk cluster assignments, compared where the stock run stored them; where they "
                              "differ, two speaker slots of a chunk are swapped and the RTTM is unchanged",
        "corpora": rows,
    }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                                       newline="\n")
    print("TOTAL", summary["total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
