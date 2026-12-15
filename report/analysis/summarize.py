"""Reproduce the data tables and recall ceilings. Run with Python 3.10+ from any directory.

The input directory is report/document/build/data by default. Use the manual preparation manifest,
<repo>_filtered.pkl from the saved splits and <repo>_anchor.json from each
test repository (rename anchor_node.json). This script requires only the standard library.
"""
from pathlib import Path
import statistics as stats
import json
import pickle
import sys

here = Path(__file__).resolve().parent
base = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "document/build/data"
keys = ["Hit@1", "Hit@5", "Hit@10", "Hit@20"]


def load(name):
    return json.loads((base / name).read_text(encoding="utf-8"))


class SplitReader(pickle.Unpickler):
    def find_class(self, *args):
        raise ValueError("Only plain split records are supported")


def summarize(labels):
    return dict(issues=len(labels), mean_nodes=stats.mean(labels),
                median_nodes=stats.median(labels), single=labels.count(1),
                above10=sum(n > 10 for n in labels),
                ceilings={k: stats.mean(min(1, int(k[4:]) / n) for n in labels) for k in keys})


def group(n):
    return "1" if n == 1 else "2-3" if n <= 3 else "4-5" if n <= 5 else "6+"


def main():
    config = here.parents[1] / "configs/repos"
    train = (config / "manual_train_59.txt").read_text().split()
    test = (config / "manual_eval_9.txt").read_text().split()
    m = load("prepared_manual.json")
    assert len(set(train + test)) == 68 and train + test == m["repos"] and test == m["eval_repos"]
    counts = {row["repo"]: row for row in m["counts"]}
    output = {"train_issues": sum(counts[r]["gat_train"] for r in train),
              "test": {}}
    sizes = []
    for repo in test:
        with (base / (repo + "_filtered.pkl")).open("rb") as f:
            split = SplitReader(f).load()
        ids = set(split["test_issue_ids"])
        assert not split["train_issue_ids"] and len(ids) == counts[repo]["validation"]
        labels = load(repo + "_anchor.json")
        truth = {i: {n for n in labels[str(i)]["patch_related_node_ids"]
                     if 0 <= n < counts[repo]["nodes"]} for i in ids}
        ns = [len(g) for g in truth.values()]
        assert min(ns) > 0
        sizes.extend(ns)
        output["test"][repo] = dict(summarize(ns), nodes=counts[repo]["nodes"], raw=len(labels))
    output["all_test"] = summarize(sizes)
    output["fix_size"] = {name: sum(group(n) == name for n in sizes)
                          for name in ("1", "2-3", "4-5", "6+")}
    (here / "dataset_statistics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
