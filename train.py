import argparse
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from datasets import load_dataset
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parent
BASE_MODEL = "klue/bert-base"
SAVED_MODEL = ROOT / "steam-review-bert"
MAX_LENGTH = 256
LABELS = ("positive", "negative", "neutral", "not_mentioned")
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
V2_LABELS = ("positive", "negative", "mixed", "not_mentioned")


def make_balanced_loss(class_labels, missing_weight):
    class_count = len(class_labels)
    missing_id = class_labels.index("not_mentioned")

    def loss_function(outputs, labels, num_items_in_batch=None):
        logits = outputs.logits.float()
        weights = torch.ones(class_count, device=logits.device)
        weights[missing_id] = missing_weight
        return (cross_entropy(logits, labels, reduction="none") * weights[labels]).mean()

    return loss_function


def compute_metrics(result, labels=LABELS):
    label_to_id = {label: index for index, label in enumerate(labels)}
    predictions = result.predictions.argmax(axis=-1)
    scores = f1_score(
        result.label_ids,
        predictions,
        labels=list(range(len(labels))),
        average=None,
        zero_division=0,
    )
    return {
        "macro_f1": float(scores.mean()),
        **{f"f1_{label}": float(score) for label, score in zip(labels, scores)},
        **{
            f"{metric}_{label}": float(
                score(result.label_ids, predictions, labels=[label_to_id[label]],
                      average="macro", zero_division=0)
            )
            for metric, score in (("precision", precision_score), ("recall", recall_score))
            for label in ("positive", "negative")
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--base-model", default=BASE_MODEL,
                        help="Hugging Face model ID or local pretrained model directory.")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--schema-v2", action="store_true",
                        help="Use five aspects and positive/negative/mixed/not_mentioned; exclude neutral.")
    parser.add_argument("--schema-v3", action="store_true",
                        help="Use developer-facing v3 aspects without price/monetization or neutral.")
    parser.add_argument("--balance-mentions", action="store_true",
                        help="Give mentioned and not_mentioned rows equal total loss weight.")
    parser.add_argument("--run-dir", type=Path, help="Save this run separately.")
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--train-file", default="train.csv")
    args = parser.parse_args()
    if args.schema_v2 and args.schema_v3:
        parser.error("Choose only one schema version.")
    if args.schema_v3 and not args.run_dir:
        parser.error("--schema-v3 requires --run-dir to preserve earlier models.")
    if args.base_model != BASE_MODEL and not args.run_dir:
        parser.error("A different base model requires --run-dir to save its run separately.")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive.")
    if args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        parser.error("Batch size and gradient accumulation steps must be positive.")
    if not 0 <= args.warmup_ratio <= 1 or args.weight_decay < 0:
        parser.error("Warmup ratio must be in [0, 1]; weight decay must be nonnegative.")
    labels = V2_LABELS if args.schema_v2 or args.schema_v3 else LABELS
    label_to_id = {label: index for index, label in enumerate(labels)}
    checkpoints = args.run_dir / "checkpoints" if args.run_dir else ROOT / "checkpoints"
    saved_model = args.run_dir / "model" if args.run_dir else SAVED_MODEL
    set_seed(args.seed)

    data = load_dataset(
        "csv",
        data_files={"train": str(args.data_dir / args.train_file),
                    "validation": str(args.data_dir / "valid.csv")},
        encoding="utf-8-sig",
        keep_in_memory=True,
    )
    if set(data["train"]["review_id"]) & set(data["validation"]["review_id"]):
        raise ValueError("train.csv와 valid.csv에 같은 review_id가 있습니다.")
    for split in data:
        unknown = set(data[split]["label"]) - set(labels)
        if unknown:
            raise ValueError(f"{split}: unsupported labels {sorted(unknown)}; select the correct schema for mixed.")
    if args.schema_v2 or args.schema_v3:
        if args.schema_v3:
            from annotation_schema_v3 import ASPECTS
        else:
            from annotation_schema_v2 import ASPECTS
        for split in data:
            if set(data[split]["aspect"]) != set(ASPECTS):
                raise ValueError(f"{split}: schema aspects do not match.")

    loss_function = None
    if args.balance_mentions:
        missing = sum(label == "not_mentioned" for label in data["train"]["label"])
        mentioned = len(data["train"]) - missing
        if not missing or not mentioned:
            parser.error("--balance-mentions requires both mentioned and not_mentioned rows.")
        missing_weight = mentioned / missing
        print(f"not_mentioned loss weight: {missing_weight:.3f}")

        loss_function = make_balanced_loss(labels, missing_weight)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    def encode(batch):
        tokens = tokenizer(
            batch["text"], batch["aspect"], truncation="only_first", max_length=MAX_LENGTH
        )
        tokens["labels"] = [label_to_id[label] for label in batch["label"]]
        return tokens

    encoded = data.map(encode, batched=True, remove_columns=data["train"].column_names,
                       keep_in_memory=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, label2id=label_to_id, id2label=dict(enumerate(labels))
    )
    if args.schema_v2 or args.schema_v3:
        model.config.review_aspects = ASPECTS
        model.config.review_schema_version = 3 if args.schema_v3 else 2
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(checkpoints),
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=4,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            warmup_ratio=args.warmup_ratio,
            weight_decay=args.weight_decay,
            seed=args.seed,
            data_seed=args.seed,
            num_train_epochs=args.epochs,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            save_only_model=True,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            report_to="none",
        ),
        train_dataset=encoded["train"],
        eval_dataset=encoded["validation"],
        processing_class=tokenizer,
        compute_metrics=lambda result: compute_metrics(result, labels),
        compute_loss_func=loss_function,
    )
    print(f"Base model: {args.base_model}; learning rate: {args.learning_rate}")
    print(f"Batch per device: {args.batch_size}; gradient accumulation: {args.gradient_accumulation_steps}")
    print(f"Training device: {trainer.args.device}")
    trainer.train()
    trainer.save_model(str(saved_model))
    print(f"Saved model: {saved_model}")


if __name__ == "__main__":
    main()
