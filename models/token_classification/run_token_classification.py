import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForTokenClassification, AutoTokenizer

from common import (
    ID2LABEL,
    LABEL2ID,
    OUTPUT_DIR,
    decode_predictions,
    error_counts,
    load,
    metric,
    price_value,
)
from data import WindowDataset, collate
from lora import (
    attach_lora,
    load_adapter_state,
    load_lora_config,
    save_checkpoint,
    trainable_parameter_counts,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cointegrated/rubert-tiny2")
    parser.add_argument("--mode", choices=("fresh", "resume"), default="fresh")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--fit-on-validation",
        "--fit-train-and-val",
        dest="fit_on_validation",
        action="store_true",
        help="обучить отдельную validation_model только на val и предсказать test",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--full-finetune", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr-patience", type=int, default=1)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_model(model_source, local_files_only=False, dropout=None):
    config_overrides = {}
    if dropout is not None:
        config_overrides = {
            "hidden_dropout_prob": dropout,
            "attention_probs_dropout_prob": dropout,
            "classifier_dropout": dropout,
        }
    return AutoModelForTokenClassification.from_pretrained(
        model_source,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
        local_files_only=local_files_only,
        **config_overrides,
    )


def initialize_model(
    model_source,
    local_files_only,
    lora_config,
    dropout=None,
    adapter_checkpoint=None,
):
    model = create_model(
        model_source,
        local_files_only=local_files_only,
        dropout=dropout,
    )
    if lora_config is not None:
        attach_lora(model, **lora_config)
        if adapter_checkpoint is not None:
            load_adapter_state(model, adapter_checkpoint)
    return model


def train_epoch(model, dataset, tokenizer, optimizer, device, batch_size, description):
    model.train()
    order = np.random.permutation(len(dataset))
    losses = []
    class_weights = torch.tensor([0.2, 1.0, 1.0], device=device)
    starts = range(0, len(order), batch_size)
    progress = tqdm(starts, total=len(starts), desc=description, unit="batch")
    for start in progress:
        items = [dataset[int(index)] for index in order[start:start + batch_size]]
        batch = collate(items, tokenizer, include_labels=True)
        labels = batch.pop("labels").to(device)
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        logits = model(**batch).logits
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            weight=class_weights,
            ignore_index=-100,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            1.0,
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        progress.set_postfix(
            examples=min(start + len(items), len(order)),
            total=len(order),
            loss=f"{losses[-1]:.4f}",
        )
    return float(np.mean(losses)) if losses else 0.0


def spans_from_window(text, offsets, probabilities):
    label_ids = probabilities.argmax(axis=1)
    current_start = None
    current_end = None
    current_scores = []
    found = []

    def flush():
        nonlocal current_start, current_end, current_scores
        if current_start is not None and current_end > current_start:
            raw = text[current_start:current_end].strip(" \t\r\n?")
            if raw:
                found.append(
                    (current_start, current_end, raw, float(np.mean(current_scores)))
                )
        current_start = None
        current_end = None
        current_scores = []

    for label_id, (start, end), token_probs in zip(label_ids, offsets, probabilities):
        label_id = int(label_id)
        if start == end:
            continue
        if label_id == LABEL2ID["B-PRICE"]:
            flush()
            current_start = start
            current_end = end
            current_scores = [float(token_probs[label_id])]
        elif label_id == LABEL2ID["I-PRICE"]:
            if current_start is None:
                current_start = start
                current_end = end
                current_scores = [float(token_probs[label_id])]
            else:
                current_end = end
                current_scores.append(float(token_probs[label_id]))
        else:
            flush()
    flush()
    return found


@torch.no_grad()
def predict_candidates(model, dataset, tokenizer, device, batch_size):
    model.eval()
    candidates = [[] for _ in dataset.texts]
    for start in range(0, len(dataset), batch_size):
        items = [dataset[index] for index in range(start, min(start + batch_size, len(dataset)))]
        batch = collate(items, tokenizer)
        batch = {key: value.to(device) for key, value in batch.items()}
        probabilities = torch.softmax(model(**batch).logits, dim=-1).cpu().numpy()
        for offset, item in enumerate(items):
            row_index = item["row_index"]
            text = dataset.texts[row_index]
            spans = spans_from_window(
                text,
                item["offset_mapping"],
                probabilities[offset, :len(item["offset_mapping"])],
            )
            for char_start, char_end, phrase, confidence in spans:
                key = (char_start, char_end)
                candidates[row_index].append(
                    (key, phrase, confidence, price_value(phrase))
                )

    normalized = []
    for row_candidates in candidates:
        best_by_span = {}
        for key, phrase, confidence, value in row_candidates:
            if key not in best_by_span or confidence > best_by_span[key][1]:
                best_by_span[key] = (phrase, confidence, value)
        normalized.append(
            [(phrase, confidence, value) for phrase, confidence, value in best_by_span.values()]
        )
    return normalized


def choose_validation_rule(frame, candidates):
    best = None
    print("\nМетрики на val:")
    for mode in ("prob", "maxval"):
        for threshold in (0.25, 0.4, 0.5, 0.6, 0.75, 0.8, 0.9):
            pred = decode_predictions(frame, candidates, threshold, mode)
            scores = metric(frame, pred)
            print(f"  {mode:7s} thr={threshold}: {scores}")
            if best is None or scores["macro"] > best[0]:
                best = (scores["macro"], mode, threshold, pred, scores)
    return best


def main():
    args = parse_args()
    if args.stride >= args.max_length:
        raise ValueError("stride должен быть меньше max-length")
    if args.patience < 1 or args.lr_patience < 0:
        raise ValueError("patience должен быть >= 1, lr-patience должен быть >= 0")
    if not 0 < args.dropout < 1 or not 0 < args.lora_dropout < 1:
        raise ValueError("Значения dropout должны находиться между 0 и 1")
    if not 0 < args.lr_factor < 1:
        raise ValueError("lr-factor должен находиться между 0 и 1")
    seed_everything(args.seed)
    model_source = args.model
    if args.fit_on_validation and args.mode == "resume":
        raise ValueError(
            "Для обучения отдельной модели только на val используйте --mode fresh"
        )
    if args.mode == "resume":
        model_source = args.checkpoint or str(OUTPUT_DIR / "train_model")
        if not Path(model_source).is_dir():
            raise FileNotFoundError(
                f"Для --mode resume нужен локальный чекпойнт: {model_source}"
            )
        scope_path = Path(model_source) / "training_scope.json"
        if scope_path.exists():
            with scope_path.open(encoding="utf-8") as file:
                scope = json.load(file).get("fit_scope")
            if scope != "train":
                raise ValueError(
                    "Этот чекпойнт уже обучался на val. Для resume используйте "
                    "validation_model, обученный только на train."
                )
    saved_lora_config = load_lora_config(model_source) if args.mode == "resume" else None
    if saved_lora_config is not None and args.full_finetune:
        raise ValueError("Чекпойнт содержит LoRA; продолжайте с адаптером без --full-finetune")
    if saved_lora_config is not None:
        lora_config = saved_lora_config
    elif args.mode == "resume" or args.full_finetune:
        lora_config = None
    else:
        lora_config = {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
        }
    print(
        f"Режим: {args.mode}; модель: {model_source}; "
        f"обучение: {'LoRA' if lora_config else 'full fine-tuning'}"
    )
    train, val, test = load()
    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        use_fast=True,
        local_files_only=args.local_files_only or args.mode == "resume",
    )
    if not tokenizer.is_fast:
        raise ValueError("Выбранный токенизатор не поддерживает offset_mapping")

    print("Подготавливаю BIO-разметку и окна...")
    train_data = WindowDataset(train, tokenizer, args.max_length, args.stride, training=True)
    val_data = WindowDataset(val, tokenizer, args.max_length, args.stride, training=True)
    print("train:", train_data.diagnostics())
    print("val:  ", val_data.diagnostics())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Устройство:", device)
    adapter_checkpoint = model_source if saved_lora_config is not None else None
    model_dropout = args.dropout if args.mode == "fresh" else None
    model = initialize_model(
        model_source,
        args.local_files_only or args.mode == "resume",
        lora_config,
        model_dropout,
        adapter_checkpoint,
    ).to(device)
    trainable, total = trainable_parameter_counts(model)
    print(f"Обучаемые параметры: {trainable:,} из {total:,}")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.lr_factor,
        patience=args.lr_patience,
        min_lr=args.min_learning_rate,
    )
    best = None
    best_candidates = None
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    for epoch in range(args.epochs):
        loss = train_epoch(
            model,
            train_data,
            tokenizer,
            optimizer,
            device,
            args.batch_size,
            f"Train epoch {epoch + 1}/{args.epochs}",
        )
        print(f"\nЭпоха {epoch + 1}/{args.epochs}, loss={loss:.5f}")
        val_candidates = predict_candidates(
            model, val_data, tokenizer, device, args.batch_size
        )
        result = choose_validation_rule(val, val_candidates)
        scheduler.step(result[0])
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Learning rate: {current_lr:.2e}")
        if best is None or result[0] > best[0]:
            best = result
            best_candidates = val_candidates
            best_epoch = epoch + 1
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= args.patience:
            break

    _, best_mode, best_threshold, best_pred, best_scores = best
    val_errors = error_counts(val, best_pred, best_candidates)
    print("\nЛучшее правило на val:", {"mode": best_mode, "threshold": best_threshold})
    print("Итоговые метрики val:", best_scores)
    print("Разбор ошибок на val:", val_errors)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(best_state)
    train_model_dir = OUTPUT_DIR / "train_model"
    save_checkpoint(model, tokenizer, train_model_dir, lora_config)
    with (train_model_dir / "training_scope.json").open("w", encoding="utf-8") as file:
        json.dump({"fit_scope": "train", "best_epoch": best_epoch}, file, indent=2)
    print(f"\nЧекпойнт, обученный только на train: {train_model_dir}")

    with (OUTPUT_DIR / "validation_summary.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model": model_source,
                "mode": args.mode,
                "lora": lora_config,
                "dropout": model_dropout,
                "patience": args.patience,
                "lr_patience": args.lr_patience,
                "lr_factor": args.lr_factor,
                "best_mode": best_mode,
                "best_threshold": best_threshold,
                "validation_metrics": best_scores,
                "validation_errors": val_errors,
                "epochs": best_epoch,
                "final_fit_scope": "val" if args.fit_on_validation else "train",
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    if not args.fit_on_validation:
        print("\nОбучение на val пропущено; предсказания test не создавались.")
        print("Для обучения отдельной модели только на val и предсказания test добавьте --fit-on-validation")
        return

    test_data = WindowDataset(test, tokenizer, args.max_length, args.stride, training=False)
    print("test: ", test_data.diagnostics())

    print(f"\nОбучаю validation_model только на val, эпох: {best_epoch}")
    validation_model = initialize_model(
        args.model,
        args.local_files_only,
        lora_config,
        args.dropout,
    ).to(device)
    validation_optimizer = torch.optim.AdamW(
        [parameter for parameter in validation_model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )
    for epoch_index in range(best_epoch):
        loss = train_epoch(
            validation_model,
            val_data,
            tokenizer,
            validation_optimizer,
            device,
            args.batch_size,
            f"Validation-only epoch {epoch_index + 1}/{best_epoch}",
        )
        print(f"  epoch {epoch_index + 1}/{best_epoch}, loss={loss:.5f}")

    test_candidates = predict_candidates(
        validation_model, test_data, tokenizer, device, args.batch_size
    )
    test_pred = decode_predictions(test, test_candidates, best_threshold, best_mode)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    validation_model_dir = OUTPUT_DIR / "validation_model"
    save_checkpoint(validation_model, tokenizer, validation_model_dir, lora_config)
    with (validation_model_dir / "training_scope.json").open("w", encoding="utf-8") as file:
        json.dump({"fit_scope": "val", "epochs": best_epoch}, file, indent=2)
    answer = pd.DataFrame({"chat_id": test["chat_id"], "target_price": test_pred})
    answer.to_csv(OUTPUT_DIR / "answer.csv", index=False, encoding="utf-8")
    check = pd.read_csv(OUTPUT_DIR / "answer.csv", dtype=str)
    print(
        "\nanswer.csv:",
        check.shape,
        "| уникальных chat_id:", check.chat_id.nunique(),
        "| пустых:", int(check.target_price.isna().sum()),
        "| доля с ценой:", round(float((check.target_price != "NONE").mean()), 3),
    )
if __name__ == "__main__":
    main()
