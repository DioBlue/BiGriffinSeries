"""Unified leakage-free dev-protocol evaluation script for BiGriffin and GBL.

Usage:
    python evaluate.py --config configs/gbl_restaurant14.yaml
    python evaluate.py --config configs/bigriffin_bert.yaml --dataset restaurant14
    python evaluate.py --config configs/gbl_laptop.yaml --seeds 1000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset
from transformers import BertModel, get_linear_schedule_with_warmup


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def compute_metrics(targets: list[int] | np.ndarray, preds: list[int] | np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(targets, preds)) * 100.0,
        "macro_f1": float(f1_score(targets, preds, labels=[0, 1, 2], average="macro", zero_division=0)) * 100.0,
    }


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def summarize_seeds(records: list[dict[str, Any]]) -> dict[str, Any]:
    accs = [float(r["held_out_test"]["accuracy"]) for r in records]
    f1s = [float(r["held_out_test"]["macro_f1"]) for r in records]
    ddof = 1 if len(records) > 1 else 0
    return {
        "n_seeds": len(records),
        "seeds": [int(r["seed"]) for r in records],
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs, ddof=ddof)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s, ddof=ddof)),
        "per_seed": records,
    }


# ---------------------------------------------------------------------------
# GBL family (Paper Section IV-J, Tables IV-V)
# ---------------------------------------------------------------------------

def _build_gbl_opt(cfg: dict[str, Any], device: torch.device) -> SimpleNamespace:
    return SimpleNamespace(
        model_name=cfg["model_name"],
        dataset=cfg["dataset"],
        pretrained_bert_name=cfg.get("pretrained_bert_name", "bert-base-uncased"),
        bert_dim=int(cfg.get("bert_dim", 768)),
        lru_width=int(cfg.get("lru_width", 768)),
        window_size=int(cfg.get("window_size", 4)),
        max_seq_len=int(cfg.get("max_seq_len", 85)),
        polarities_dim=int(cfg.get("polarities_dim", 3)),
        local_context_focus=cfg.get("local_context_focus", "cdm"),
        SRD=int(cfg.get("SRD", 3)),
        dropout=float(cfg.get("dropout", 0.1)),
        lr=float(cfg.get("lr", 2e-5)),
        extra_lr=float(cfg.get("extra_lr", 3e-4)),
        l2reg=float(cfg.get("l2reg", 1e-5)),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.0)),
        initializer=cfg.get("initializer", "xavier_uniform_"),
        epochs=int(cfg.get("epochs", 15)),
        batch_size=int(cfg.get("batch_size", 16)),
        eval_batch_size=int(cfg.get("eval_batch_size", 32)),
        device=device,
    )


def _reset_non_bert(model: nn.Module, initializer_name: str) -> None:
    init_fn = getattr(nn.init, initializer_name)
    for child in model.children():
        if isinstance(child, BertModel) or getattr(child, "preserve_initialization", False):
            continue
        for param in child.parameters():
            if not param.requires_grad:
                continue
            if param.ndim > 1:
                init_fn(param)
            else:
                bound = 1.0 / math.sqrt(param.shape[0])
                nn.init.uniform_(param, a=-bound, b=bound)


@torch.no_grad()
def _eval_gbl_loader(model: nn.Module, loader: DataLoader, input_cols: list[str], device: torch.device) -> dict[str, float]:
    model.eval()
    targets_all, preds_all = [], []
    for batch in loader:
        inputs = [batch[col].to(device) for col in input_cols]
        logits = model(inputs)
        targets_all.extend(batch["polarity"].tolist())
        preds_all.extend(torch.argmax(logits, dim=-1).cpu().tolist())
    return compute_metrics(targets_all, preds_all)


def run_gbl_seed(cfg: dict[str, Any], seed: int, device: torch.device, out_dir: Path) -> dict[str, Any]:
    from GBL import INPUT_COLUMNS, MODEL_CLASSES
    from GBL.data import ABSADataset, MAMSDataset, Tokenizer4Bert, load_or_create_split

    set_seed(seed)
    opt = _build_gbl_opt(cfg, device)
    model_cls = MODEL_CLASSES[opt.model_name]
    tokenizer = Tokenizer4Bert(opt.max_seq_len, opt.pretrained_bert_name)

    data_cfg = cfg["data"]
    sel_cfg = cfg.get("selection", {})
    use_official_val = bool(sel_cfg.get("use_official_val", opt.dataset.lower() == "mams"))

    if use_official_val:
        trainset = MAMSDataset(data_cfg["train"], tokenizer)
        valset = MAMSDataset(data_cfg["val"], tokenizer)
        test_cls = MAMSDataset
        split_info = {"strategy": "official_validation_partition"}
    else:
        full_train = ABSADataset(data_cfg["train"], tokenizer)
        train_idx, dev_idx, split_info = load_or_create_split(
            full_train,
            dataset_name=opt.dataset,
            split_manifest=sel_cfg.get("split_manifest"),
            val_ratio=float(sel_cfg.get("val_ratio", 0.10)),
            split_seed=int(sel_cfg.get("split_seed", 2026)),
        )
        trainset = Subset(full_train, train_idx)
        valset = Subset(full_train, dev_idx)
        test_cls = ABSADataset

    bert = BertModel.from_pretrained(opt.pretrained_bert_name)
    model = model_cls(bert, opt).to(device)
    _reset_non_bert(model, opt.initializer)

    bert_ids = {id(p) for p in model.bert.parameters()}
    extra_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bert_ids]
    optimizer = torch.optim.Adam(
        [
            {"params": model.bert.parameters(), "lr": opt.lr},
            {"params": extra_params, "lr": opt.extra_lr},
        ],
        weight_decay=opt.l2reg,
    )

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(trainset, batch_size=opt.batch_size, shuffle=True, generator=gen)
    dev_loader = DataLoader(valset, batch_size=opt.eval_batch_size, shuffle=False)

    scheduler = None
    if opt.warmup_ratio > 0:
        total_steps = len(train_loader) * opt.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * opt.warmup_ratio),
            num_training_steps=total_steps,
        )

    criterion = nn.CrossEntropyLoss()
    metric_key = sel_cfg.get("metric", "macro_f1")
    ckpt_path = out_dir / "checkpoints" / f"{opt.model_name}_{opt.dataset}_seed{seed}_best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_score = -float("inf")
    best_epoch = -1
    best_dev = {}

    for epoch in range(1, opt.epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            inputs = [batch[col].to(device) for col in INPUT_COLUMNS]
            targets = batch["polarity"].to(device)
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        dev_metrics = _eval_gbl_loader(model, dev_loader, INPUT_COLUMNS, device)
        # Strictly greater ('>') implements keep_first tie-breaking.
        if dev_metrics[metric_key] > best_score:
            best_score = dev_metrics[metric_key]
            best_epoch = epoch
            best_dev = dev_metrics
            torch.save(model.state_dict(), ckpt_path)
        print(
            f"[GBL | {opt.dataset} | seed {seed}] epoch {epoch:02d}/{opt.epochs} | "
            f"dev_acc={dev_metrics['accuracy']:.2f} | dev_f1={dev_metrics['macro_f1']:.2f}"
        )

    # Load held-out test set ONLY after checkpoint selection completes.
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    testset = test_cls(data_cfg["test"], tokenizer)
    test_loader = DataLoader(testset, batch_size=opt.eval_batch_size, shuffle=False)
    test_metrics = _eval_gbl_loader(model, test_loader, INPUT_COLUMNS, device)
    print(
        f"[GBL | {opt.dataset} | seed {seed}] best_epoch={best_epoch} | "
        f"test_acc={test_metrics['accuracy']:.2f} | test_f1={test_metrics['macro_f1']:.2f}"
    )

    return {
        "family": "gbl",
        "model": opt.model_name,
        "dataset": opt.dataset,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_dev": best_dev,
        "held_out_test": test_metrics,
        "checkpoint": str(ckpt_path),
        "split_strategy": split_info.get("strategy", "grouped_dev"),
    }


# ---------------------------------------------------------------------------
# Standalone BiGriffin family (Paper Section IV-J, Table II)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_bigriffin_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    targets_all, preds_all = [], []
    for batch in loader:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        outputs = model(**batch)
        targets_all.extend(batch["labels"].cpu().tolist())
        preds_all.extend(outputs["logits"].argmax(dim=-1).cpu().tolist())
    return compute_metrics(targets_all, preds_all)


def run_bigriffin_seed(cfg: dict[str, Any], seed: int, device: torch.device, out_dir: Path) -> dict[str, Any]:
    from BiGriffin.data import ABSADataCollator, ABSADataset, SimpleWordTokenizer, load_absa_examples, split_train_dev
    from BiGriffin.model import (
        GloveBackbone,
        MinimalABSCModel,
        build_bert_backbone,
        build_context_encoder,
        build_or_load_glove_cache,
        build_tokenizer,
    )

    set_seed(seed)
    dataset_name = cfg["dataset"]
    data_cfg = cfg["datasets"][dataset_name] if "datasets" in cfg else cfg["data"]
    sel_cfg = cfg.get("selection", {})
    use_official_val = bool(data_cfg.get("use_official_val", dataset_name.lower() == "mams"))

    if use_official_val:
        train_examples = load_absa_examples(data_cfg["train"])
        dev_examples = load_absa_examples(data_cfg["val"])
        split_strategy = "official_validation_partition"
    else:
        full_examples = load_absa_examples(data_cfg["train"])
        train_examples, dev_examples, meta = split_train_dev(
            full_examples,
            dev_ratio=float(sel_cfg.get("val_ratio", 0.10)),
            seed=int(sel_cfg.get("split_seed", 2026)),
            split_manifest=data_cfg.get("split_manifest"),
        )
        split_strategy = meta.get("strategy", "grouped_dev")

    backbone_kind = cfg["backbone"].lower()
    max_length = int(cfg.get("max_length", 128))
    if backbone_kind == "bert":
        pretrained = cfg.get("pretrained_model", "bert-base-uncased")
        tokenizer = build_tokenizer(pretrained)
        backbone = build_bert_backbone(pretrained)
        hidden_size = int(backbone.config.hidden_size)
    elif backbone_kind == "glove":
        test_preview = load_absa_examples(data_cfg["test"])
        glove_cache = build_or_load_glove_cache(
            train_examples=train_examples,
            eval_examples=dev_examples,
            test_examples=test_preview,
            dataset=dataset_name,
            glove_path=cfg["glove_path"],
            embedding_dim=int(cfg.get("glove_dim", 300)),
            cache_dir=cfg.get("glove_cache_dir", "cache"),
        )
        tokenizer = SimpleWordTokenizer(glove_cache["token_to_id"])
        backbone = GloveBackbone(
            embedding_matrix=glove_cache["embedding_matrix"],
            dropout=float(cfg.get("dropout", 0.1)),
            freeze_embeddings=bool(cfg.get("freeze_backbone", True)),
        )
        hidden_size = int(backbone.config.hidden_size)
    else:
        raise ValueError(f"Unsupported backbone: {backbone_kind}")

    encoder = build_context_encoder(
        encoder_name=cfg.get("encoder", "bigriffin"),
        hidden_size=hidden_size,
        num_heads=int(cfg.get("num_heads", 8)),
        window_size=int(cfg.get("window_size", 5)),
        dropout=float(cfg.get("dropout", 0.1)),
        griffin_lru_width=int(cfg.get("lru_width", hidden_size)),
    )
    model = MinimalABSCModel(
        backbone=backbone,
        context_encoder=encoder,
        num_labels=3,
        classifier_hidden_dim=int(cfg.get("classifier_hidden_dim", 128)),
        dropout=float(cfg.get("dropout", 0.1)),
        freeze_backbone=bool(cfg.get("freeze_backbone", backbone_kind == "glove")),
    ).to(device)

    collator = ABSADataCollator(tokenizer=tokenizer, backbone=backbone_kind, max_length=max_length)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        ABSADataset(train_examples),
        batch_size=int(cfg.get("batch_size", 16)),
        shuffle=True,
        generator=gen,
        collate_fn=collator,
    )
    dev_loader = DataLoader(
        ABSADataset(dev_examples),
        batch_size=int(cfg.get("eval_batch_size", 32)),
        shuffle=False,
        collate_fn=collator,
    )

    head_lr = float(cfg.get("learning_rate", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    if backbone_kind == "bert" and not bool(cfg.get("freeze_backbone", False)):
        backbone_lr = float(cfg.get("backbone_lr", 2e-5))
        param_groups = [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": backbone_lr},
            {
                "params": [
                    p
                    for name, p in model.named_parameters()
                    if p.requires_grad and not name.startswith("backbone.")
                ],
                "lr": head_lr,
            },
        ]
    else:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": head_lr}]

    optimizer = torch.optim.Adam(param_groups, weight_decay=weight_decay)
    grad_clip = float(cfg.get("gradient_clip", 1.0))
    epochs = int(cfg.get("epochs", 15))
    metric_key = sel_cfg.get("metric", "macro_f1")

    encoder_tag = cfg.get("encoder", "bigriffin")
    ckpt_path = out_dir / "checkpoints" / f"{backbone_kind}_{encoder_tag}_{dataset_name}_seed{seed}_best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_score = -float("inf")
    best_epoch = -1
    best_dev = {}

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch)["loss"]
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        dev_metrics = _eval_bigriffin_loader(model, dev_loader, device)
        if dev_metrics[metric_key] > best_score:
            best_score = dev_metrics[metric_key]
            best_epoch = epoch
            best_dev = dev_metrics
            torch.save(model.state_dict(), ckpt_path)
        print(
            f"[BiGriffin-{backbone_kind} | {encoder_tag} | {dataset_name} | seed {seed}] "
            f"epoch {epoch:02d}/{epochs} | dev_acc={dev_metrics['accuracy']:.2f} | dev_f1={dev_metrics['macro_f1']:.2f}"
        )

    # Load held-out test split ONLY after checkpoint selection completes.
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_examples = load_absa_examples(data_cfg["test"])
    test_loader = DataLoader(
        ABSADataset(test_examples),
        batch_size=int(cfg.get("eval_batch_size", 32)),
        shuffle=False,
        collate_fn=collator,
    )
    test_metrics = _eval_bigriffin_loader(model, test_loader, device)
    print(
        f"[BiGriffin-{backbone_kind} | {encoder_tag} | {dataset_name} | seed {seed}] "
        f"best_epoch={best_epoch} | test_acc={test_metrics['accuracy']:.2f} | test_f1={test_metrics['macro_f1']:.2f}"
    )

    return {
        "family": "bigriffin",
        "backbone": backbone_kind,
        "model": encoder_tag,
        "dataset": dataset_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_dev": best_dev,
        "held_out_test": test_metrics,
        "checkpoint": str(ckpt_path),
        "split_strategy": split_strategy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified dev-protocol evaluation for BiGriffin and GBL.")
    parser.add_argument("--config", required=True, help="Path to YAML configuration file.")
    parser.add_argument("--dataset", default=None, help="Optional dataset override.")
    parser.add_argument("--model", default=None, help="Optional model_name (GBL) or encoder (BiGriffin) override.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Optional training seed override.")
    parser.add_argument("--output_dir", default=None, help="Optional output directory override.")
    parser.add_argument("--device", default=None, help="Device override (e.g. cuda:0 or cpu).")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.dataset is not None:
        cfg["dataset"] = args.dataset
    if args.model is not None:
        if cfg["family"] == "gbl":
            cfg["model_name"] = args.model
        else:
            cfg["encoder"] = args.model
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg.get("output_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in cfg.get("seeds", [1000, 1001, 1002, 1003, 1004])]
    runner = run_gbl_seed if cfg["family"] == "gbl" else run_bigriffin_seed

    records = [runner(cfg, seed, device, out_dir) for seed in seeds]
    summary = summarize_seeds(records)
    summary["config"] = str(args.config)

    summary_path = out_dir / f"summary_{cfg['dataset']}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n=== Summary ({cfg['dataset']}, n={summary['n_seeds']}, ddof=1) ===\n"
        f"Accuracy : {summary['accuracy_mean']:.2f} ({summary['accuracy_std']:.2f})\n"
        f"Macro-F1 : {summary['macro_f1_mean']:.2f} ({summary['macro_f1_std']:.2f})\n"
        f"Saved to : {summary_path}"
    )


if __name__ == "__main__":
    main()
