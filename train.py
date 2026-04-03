"""
train.py — Train SkillLM skill embeddings on a skill-selection dataset.

Mirrors ToolkenGPT's train_llama.py but uses HuggingFace models.
Only skill_embed is trained; the base LLM is completely frozen.

Usage:
    python train.py \
        --model gpt2 \
        --data_dir data/synthetic \
        --num_epochs 20 \
        --lr 1e-3
"""

import os
import sys
import json
import random
import argparse
import numpy as np
import torch
from tqdm import tqdm
from collections import defaultdict
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from model.skill_lm import SkillLM
from data.skill_dataset import SkillDataset


def collate_fn(batch):
    # batch: list of {"input_ids": (1,T), "labels": (1,T)}
    # Each sample may have different T; we return them individually (bsz=1)
    assert len(batch) == 1, "Only batch_size=1 is supported (variable length sequences)"
    return batch[0]


def compute_metrics(results, skill_list):
    metrics = {}
    all_tp = all_pred = all_true = 0
    for i, name in enumerate(skill_list):
        tp   = sum(r[i] for r in results["tp"])
        pred = sum(r[i] for r in results["pred"])
        true = sum(r[i] for r in results["true"])
        p = tp / (pred + 1e-8)
        r = tp / (true + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        metrics[name] = {"precision": p, "recall": r, "f1": f1}
        all_tp   += tp
        all_pred += pred
        all_true += true
    p  = all_tp / (all_pred + 1e-8)
    r  = all_tp / (all_true + 1e-8)
    f1 = 2 * p * r / (p + r + 1e-8)
    metrics["overall"] = {"precision": p, "recall": r, "f1": f1}
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",         default="gpt2")
    parser.add_argument("--data_dir",      default="data/synthetic")
    parser.add_argument("--save_dir",      default="checkpoints")
    parser.add_argument("--lr",            type=float, default=1e-3)
    parser.add_argument("--num_epochs",    type=int,   default=20)
    parser.add_argument("--max_length",    type=int,   default=256)
    parser.add_argument("--only_skilltoken", action="store_true",
                        help="Only compute loss on skill token positions")
    parser.add_argument("--log_every",     type=int,   default=50)
    parser.add_argument("--seed",          type=int,   default=1)
    parser.add_argument("--use_wandb",     action="store_true")
    parser.add_argument("--allow_skill_context_gradient", action="store_true",
                        help="Allow subsequent token losses to backprop into injected skill embeddings")
    args = parser.parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load skill dict
    skill_dict_path = os.path.join(args.data_dir, "skill_dict.json")
    skill_dict = json.load(open(skill_dict_path))
    skill_list = list(skill_dict.keys())
    print(f"Skills ({len(skill_dict)}): {skill_list}")

    # Build model
    print(f"Loading base model: {args.model}")
    model = SkillLM(
        args.model,
        skill_dict,
        device=device,
        allow_skill_context_gradient=args.allow_skill_context_gradient,
    )
    print(f"  vocab_size={model.vocab_size}, hidden_dim={model.model.config.hidden_size}")
    print(f"  skill_embed params: {model.skill_embed.weight.numel():,}")

    # Dataset
    train_dataset = SkillDataset(
        os.path.join(args.data_dir, "train.jsonl"),
        model.tokenizer, skill_dict,
        max_length=args.max_length,
        only_skilltoken=args.only_skilltoken,
    )
    test_dataset = SkillDataset(
        os.path.join(args.data_dir, "test.jsonl"),
        model.tokenizer, skill_dict,
        max_length=args.max_length,
    )
    print(f"Train: {len(train_dataset)}  Test: {len(test_dataset)}")

    # Only train skill_embed
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    if args.use_wandb:
        import wandb
        wandb.init(project="skillsgen", config=vars(args))

    save_dir = os.path.join(args.save_dir, args.model.replace("/", "_"))
    os.makedirs(save_dir, exist_ok=True)

    for epoch in range(args.num_epochs):
        model.train()
        indices = list(range(len(train_dataset)))
        random.shuffle(indices)

        train_results = defaultdict(list)
        total_loss = 0.0

        for step, idx in enumerate(tqdm(indices, desc=f"Epoch {epoch+1}/{args.num_epochs}")):
            batch = train_dataset[idx]
            optimizer.zero_grad()
            loss, result = model.get_loss(batch, only_skilltoken=args.only_skilltoken)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            for k, v in result.items():
                train_results[k].append(v)

            if (step + 1) % args.log_every == 0:
                metrics = compute_metrics(train_results, skill_list)
                avg_loss = total_loss / args.log_every
                print(f"  [step {step+1}] loss={avg_loss:.4f}  "
                      f"overall F1={metrics['overall']['f1']:.3f}  "
                      f"P={metrics['overall']['precision']:.3f}  "
                      f"R={metrics['overall']['recall']:.3f}")
                if args.use_wandb:
                    import wandb
                    wandb.log({"train/loss": avg_loss,
                               "train/f1":  metrics["overall"]["f1"],
                               "train/precision": metrics["overall"]["precision"],
                               "train/recall":    metrics["overall"]["recall"]})
                train_results = defaultdict(list)
                total_loss = 0.0

        # Validation
        model.eval()
        val_results = defaultdict(list)
        val_loss = 0.0
        with torch.no_grad():
            for idx in range(len(test_dataset)):
                batch = test_dataset[idx]
                loss, result = model.get_loss(batch)
                val_loss += loss.item()
                for k, v in result.items():
                    val_results[k].append(v)

        val_metrics = compute_metrics(val_results, skill_list)
        print(f"\nEpoch {epoch+1} — val loss={val_loss/len(test_dataset):.4f}  "
              f"overall F1={val_metrics['overall']['f1']:.3f}  "
              f"P={val_metrics['overall']['precision']:.3f}  "
              f"R={val_metrics['overall']['recall']:.3f}")
        for name in skill_list:
            m = val_metrics[name]
            print(f"  {name:20s}  F1={m['f1']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}")

        if args.use_wandb:
            import wandb
            wandb.log({"val/f1": val_metrics["overall"]["f1"],
                       "val/loss": val_loss / len(test_dataset)})

        # Save checkpoint
        ckpt_path = os.path.join(save_dir, f"epoch_{epoch+1}.pth")
        torch.save(model.skill_embed.state_dict(), ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}\n")


if __name__ == "__main__":
    main()
