import argparse
import csv
import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from train import MAX_LENGTH

ROOT = Path(__file__).resolve().parent



def evaluate(model_path, csv_path, prediction_path=None, unfinetuned=False, seed=42):
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    source = model_path.as_posix() if unfinetuned else model_path
    overrides = {}
    if unfinetuned:
        from train import V2_LABELS
        set_seed(seed)
        overrides = dict(num_labels=len(V2_LABELS),
                         id2label=dict(enumerate(V2_LABELS)),
                         label2id={v: i for i, v in enumerate(V2_LABELS)})
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(source, local_files_only=True, **overrides).to(device).eval()
    if unfinetuned:
        print('UNFINETUNED: random classification head; this is not a trained review classifier.', flush=True)
    labels = tuple(model.config.id2label[i] for i in range(model.config.num_labels))
    label_to_id = {label: i for i, label in enumerate(labels)}
    if not rows or set(r['label'] for r in rows) - set(labels):
        raise ValueError('Empty dataset or labels incompatible with model config')
    if getattr(model.config, 'review_aspects', None):
        assert set(r['aspect'] for r in rows) <= set(model.config.review_aspects)
    print(f'Evaluating {len(rows)} pairs on {device}; labels={labels}', flush=True)
    predictions = []
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        inputs = tokenizer([r["text"] for r in batch], [r["aspect"] for r in batch],
                           padding=True, truncation="only_first", max_length=MAX_LENGTH,
                           return_tensors="pt").to(device)
        with torch.inference_mode():
            predictions.extend(model(**inputs).logits.argmax(-1).tolist())
        if start % 4096 == 0:
            print(f'Progress: {len(predictions)}/{len(rows)}', flush=True)
    truth = [label_to_id[r["label"]] for r in rows]
    report = classification_report(truth, predictions, labels=list(range(len(labels))),
                                   target_names=list(labels), output_dict=True, zero_division=0)
    report["confusion_matrix_label_order"] = list(labels)
    report["confusion_matrix"] = confusion_matrix(
        truth, predictions, labels=list(range(len(labels)))
    ).tolist()
    report["model_path"] = str(model_path)
    report["unfinetuned_random_classification_head"] = unfinetuned
    if unfinetuned:
        report["initialization_seed"] = seed
        report["limitation"] = "Random task head without fine-tuning; scores do not measure pretrained language understanding."
    report["test_file"] = str(csv_path)
    report["reviews"] = len({r['review_id'] for r in rows})
    report["by_aspect"] = {}
    for aspect in dict.fromkeys(r['aspect'] for r in rows):
        indices = [i for i, r in enumerate(rows) if r['aspect'] == aspect]
        report["by_aspect"][aspect] = classification_report(
            [truth[i] for i in indices], [predictions[i] for i in indices],
            labels=list(range(len(labels))), target_names=list(labels),
            output_dict=True, zero_division=0)
    if prediction_path:
        with prediction_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["review_id", "text", "aspect", "label", "prediction"])
            writer.writeheader()
            for row, prediction in zip(rows, predictions):
                writer.writerow({**row, "prediction": labels[prediction]})
    del model
    torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "klue-v3-experiment-e/model")
    parser.add_argument("--test-file", type=Path, default=ROOT / "dataset-experiments-v3/test.csv")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--unfinetuned", action="store_true",
                        help="Evaluate a pretrained base with a random schema-v2 task head.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    destination = args.output_dir or args.test_file.parent / "evaluation"
    destination.mkdir(parents=True, exist_ok=True)
    report = evaluate(args.model, args.test_file, destination / "predictions.csv",
                      unfinetuned=args.unfinetuned, seed=args.seed)
    (destination / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({label: report[label] for label in (*report['confusion_matrix_label_order'], "macro avg")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
