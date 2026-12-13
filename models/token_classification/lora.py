import json
from pathlib import Path

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16, dropout=0.05):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_A = nn.Linear(base.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_B.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad = False

    def forward(self, inputs):
        return self.base(inputs) + self.lora_B(self.lora_A(self.dropout(inputs))) * self.scale


def attach_lora(model, rank=8, alpha=16, dropout=0.05):
    for parameter in model.parameters():
        parameter.requires_grad = False
    replacements = []
    for module_name, module in model.named_modules():
        if module_name.endswith((".attention.self.query", ".attention.self.value")):
            replacements.append(module_name)
    if not replacements:
        raise ValueError("Не нашёл BERT query/value linear layers для LoRA")
    for module_name in replacements:
        parent_name, child_name = module_name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, child_name, LoRALinear(getattr(parent, child_name), rank, alpha, dropout))
    classifier = getattr(model, "classifier", None)
    if classifier is not None:
        for parameter in classifier.parameters():
            parameter.requires_grad = True
    return {"rank": rank, "alpha": alpha, "dropout": dropout}


def adapter_state_dict(model):
    return {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if ".lora_A." in name or ".lora_B." in name
    }


def load_adapter_state(model, checkpoint_dir):
    adapter_path = Path(checkpoint_dir) / "lora_adapter.pt"
    state = torch.load(adapter_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_adapters = [name for name in missing if ".lora_A." in name or ".lora_B." in name]
    if missing_adapters or unexpected:
        raise RuntimeError(
            f"Не удалось загрузить LoRA адаптер: missing={missing_adapters}, unexpected={unexpected}"
        )


def load_lora_config(checkpoint_dir):
    config_path = Path(checkpoint_dir) / "lora_config.json"
    if not config_path.exists():
        return None
    with config_path.open(encoding="utf-8") as file:
        return json.load(file)


def save_checkpoint(model, tokenizer, checkpoint_dir, lora_config=None):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if lora_config is None:
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
        for stale_file in ("lora_adapter.pt", "lora_config.json"):
            path = checkpoint_dir / stale_file
            if path.exists():
                path.unlink()
        return

    adapter_state = adapter_state_dict(model)
    wrappers = []
    for module_name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            parent_name, child_name = module_name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            wrappers.append((parent, child_name, module))
            setattr(parent, child_name, module.base)
    try:
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
    finally:
        for parent, child_name, wrapper in wrappers:
            setattr(parent, child_name, wrapper)
    torch.save(adapter_state, checkpoint_dir / "lora_adapter.pt")
    with (checkpoint_dir / "lora_config.json").open("w", encoding="utf-8") as file:
        json.dump(lora_config, file, ensure_ascii=False, indent=2)


def trainable_parameter_counts(model):
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    return trainable, total
