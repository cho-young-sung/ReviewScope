"""Recompute ReviewScope results with Python's standard library."""
import csv
import json
import math
import re
import unicodedata
from collections import Counter
from itertools import combinations, zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset-experiments-v3"
RESULTS = ROOT / "results"
LABELS = ("positive", "negative", "mixed", "not_mentioned")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def scores(matrix):
    f1 = []
    for label in LABELS:
        tp = matrix[label, label]
        actual = sum(matrix[label, other] for other in LABELS)
        predicted = sum(matrix[other, label] for other in LABELS)
        f1.append(2 * tp / (actual + predicted) if actual + predicted else 0)
    return f1, sum(f1) / len(f1)


def split_info(path, meta):
    ids, texts, counts = set(), set(), Counter()
    seen = set()
    for row in rows(path):
        key = row["review_id"], row["aspect"]
        assert key not in seen and row["aspect"] in meta["by_aspect"]
        seen.add(key)
        ids.add(row["review_id"])
        text = unicodedata.normalize("NFKC", row["text"])
        texts.add(re.sub(r"\s+", "", text).casefold())
        counts[row["label"]] += 1
    assert len(ids) == len(texts) == meta["reviews"], path
    assert counts == meta["label_counts"], path
    assert sum(counts.values()) == len(ids) * 5, path
    return ids, texts, counts



def main():
    manifest = read_json(DATA / "split-manifest.json")
    splits = {}
    index = {}
    for row in rows(DATA / "review-index.csv"):
        key = row["review_id"]
        assert key not in index
        index[key] = row

    for name in ("train-e.csv", "valid.csv", "test.csv"):
        meta = manifest["splits"][name]
        ids, texts, counts = split_info(DATA / name, meta)
        assert len(ids) * 5 == meta["pairs"]
        assert all(index[key]["splits"] == Path(name).stem for key in ids)
        assert Counter(index[key]["game"] for key in ids) == meta["by_game"]
        splits[name] = ids, texts, counts
        print(f"{name}: {len(ids):,} reviews / {meta['pairs']:,} pairs")

    for a, b in combinations(splits, 2):
        for i in (0, 1):
            assert splits[a][i].isdisjoint(splits[b][i]), (a, b)
    assert sum(len(s[0]) for s in splits.values()) == len(index) == 43838
    print("PASS: 43,838 reviews / 219,190 pairs. ID and normalized text overlap = 0")

    run = RESULTS / "klue-v3-experiment-e"
    state = read_json(run / "trainer_state.json")
    epochs = [row for row in state["log_history"] if "eval_macro_f1" in row]
    best = max(epochs, key=lambda row: row["eval_macro_f1"])
    assert math.isclose(best["eval_macro_f1"], state["best_metric"])
    print(f"Validation Macro F1 {best['eval_macro_f1']:.2%} at epoch {best['epoch']:g}")
    train_counts = splits["train-e.csv"][2]
    baseline, n = train_counts.most_common(1)[0]
    assert baseline == "not_mentioned"
    size = sum(train_counts.values())
    print(f"Train: not mentioned {n/size:.2%}, mixed among mentions {train_counts['mixed']/(size-n):.2%}")
    baselines = {}
    for name in ("valid.csv", "test.csv"):
        counts = splits[name][2]
        _, baselines[name] = scores(Counter({(label, baseline): count for label, count in counts.items()}))
        print(f"Baseline {name}: {baselines[name]:.2%}")

    folder = run / "test-evaluation"
    matrix = Counter()
    for truth, pred in zip_longest(rows(DATA / "test.csv"), rows(folder / "predictions.csv")):
        assert truth and pred and all(truth[k] == pred[k] for k in ("review_id", "aspect", "text", "label"))
        assert pred["prediction"] in LABELS
        matrix[truth["label"], pred["prediction"]] += 1
    f1, macro = scores(matrix)
    saved = read_json(folder / "metrics.json")
    assert math.isclose(saved["macro avg"]["f1-score"], macro)
    for label, value in zip(LABELS, f1):
        assert math.isclose(saved[label]["f1-score"], value)
        print(f"{label} F1 {value:.2%}")
    print(f"Test Macro F1 {macro:.2%}, baseline gap {(macro-baselines['test.csv'])*100:+.2f} pp, target gap {(macro-.8)*100:+.2f} pp")
    total = sum(matrix["mixed", label] for label in LABELS)
    errors = total - matrix["mixed", "mixed"]
    polar = matrix["mixed", "positive"] + matrix["mixed", "negative"]
    print("Mixed predictions:", {label: matrix["mixed", label] for label in LABELS})
    print(f"Mixed to positive or negative {polar}/{total} ({polar/total:.2%}), all mixed errors {errors}/{total} ({errors/total:.2%})")


if __name__ == "__main__":
    main()
