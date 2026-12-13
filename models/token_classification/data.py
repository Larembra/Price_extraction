import numpy as np

from common import LABEL2ID, serialize_dialogue


class WindowDataset:
    def __init__(self, frame, tokenizer, max_length=512, stride=128, training=False):
        if not tokenizer.is_fast:
            raise ValueError("Нужен fast-токенизатор с offset_mapping")
        self.windows = []
        self.texts = []
        self.targets = frame["target"].tolist() if "target" in frame else ["NONE"] * len(frame)
        self.match_counts = []
        self.window_rows = []
        for row_index, row in enumerate(frame.itertuples(index=False)):
            text, spans = serialize_dialogue(row)
            self.texts.append(text)
            self.match_counts.append(len(spans))
            encoded = tokenizer(
                text,
                max_length=max_length,
                stride=stride,
                truncation=True,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding=False,
            )
            for window_index, input_ids in enumerate(encoded["input_ids"]):
                offsets = [tuple(offset) for offset in encoded["offset_mapping"][window_index]]
                item = {
                    "input_ids": input_ids,
                    "attention_mask": encoded["attention_mask"][window_index],
                    "offset_mapping": offsets,
                    "row_index": row_index,
                }
                if "token_type_ids" in encoded:
                    item["token_type_ids"] = encoded["token_type_ids"][window_index]
                if training:
                    labels = [LABEL2ID["O"]] * len(input_ids)
                    for span_start, span_end in spans:
                        token_indices = [
                            index
                            for index, (start, end) in enumerate(offsets)
                            if end > start and start < span_end and end > span_start
                        ]
                        if token_indices:
                            labels[token_indices[0]] = LABEL2ID["B-PRICE"]
                            for index in token_indices[1:]:
                                labels[index] = LABEL2ID["I-PRICE"]
                    item["labels"] = labels
                self.window_rows.append(row_index)
                self.windows.append(item)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index]

    def diagnostics(self):
        positive = sum(target != "NONE" for target in self.targets)
        missing = sum(
            target != "NONE" and count == 0
            for target, count in zip(self.targets, self.match_counts)
        )
        multiple = sum(count > 1 for count in self.match_counts)
        return {
            "dialogs": len(self.texts),
            "windows": len(self.windows),
            "positive_targets": positive,
            "positive_targets_without_match": missing,
            "dialogs_with_multiple_matches": multiple,
            "price_spans": int(sum(self.match_counts)),
        }


def collate(items, tokenizer, include_labels=False):
    model_inputs = []
    for item in items:
        model_inputs.append(
            {
                key: item[key]
                for key in tokenizer.model_input_names
                if key in item
            }
        )
    batch = tokenizer.pad(model_inputs, padding=True, return_tensors="pt")
    if include_labels:
        max_length = int(batch["input_ids"].shape[1])
        labels = np.full((len(items), max_length), -100, dtype=np.int64)
        for index, item in enumerate(items):
            labels[index, :len(item["labels"])] = item["labels"]
        import torch

        batch["labels"] = torch.as_tensor(labels)
    return batch
