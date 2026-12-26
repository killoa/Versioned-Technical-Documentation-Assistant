"""Fine-tune the reranker on questions about these docs. Same command on CPU and GPU.

    python src/train_reranker.py --time-check        measure speed on this machine, train nothing
    python src/train_reranker.py                     settings that suit a laptop CPU
    python src/train_reranker.py --epochs 3 --batch 16 --max-length 384      for the RTX 4060

How it works
  The model reads a question together with ONE passage and outputs one number: how well they match.
  Each training example is a group: a question, its right passage and four wrong ones. We score all
  five and use softmax cross-entropy, which pushes the right passage's score above the others.
  The starting point already knows general web search (MS MARCO), so a small learning rate and few
  epochs are enough. Too much training would make it forget what it knew.

  After each epoch we score validation questions about sections that are not in the training part.
  The best epoch is kept. The 60 evaluation questions are never used here.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config
from search import format_pair

VERSION_TAGS = True     # both texts start with "Python 3.x: ", see search.format_pair


def load_groups(split: str) -> list[dict]:
    rows = [json.loads(line) for line in config.PAIRS_PATH.read_text("utf-8").splitlines()]
    groups = []
    for r in rows:
        if r["split"] == split:
            passages = [r["positive"], *r["negatives"]]         # the right passage is always first
            groups.append({
                "source": r["source"],
                "texts": [format_pair(r["question"], r["version"], p["version"], p["text"], VERSION_TAGS)
                          for p in passages],
                "wrong_version": [p["version"] != r["version"] for p in passages]})
    return groups


def make_batches(groups: list[dict], size: int, rng: random.Random) -> list[list[dict]]:
    """Random batches of groups with similar length, so little time is wasted on padding."""
    order = groups[:]
    rng.shuffle(order)
    batches = []
    for i in range(0, len(order), size * 16):
        window = sorted(order[i:i + size * 16], key=lambda g: max(len(t[1]) for t in g["texts"]))
        batches += [window[j:j + size] for j in range(0, len(window), size)]
    rng.shuffle(batches)
    return batches


class Trainer:
    def __init__(self, args: argparse.Namespace):
        torch.manual_seed(args.seed)
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        source = config.model_path(config.RERANK_MODEL)
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(source, num_labels=1).to(self.device)

    def scores(self, groups: list[dict]) -> torch.Tensor:
        """One row per group, one score per passage.

        Passages of similar length go through the model together. Padding all of them to the
        longest one gives the same scores but wastes about a third of the time."""
        pairs = [t for g in groups for t in g["texts"]]
        encoded = self.tokenizer([q for q, _ in pairs], [p for _, p in pairs], truncation="only_second",
                                 max_length=self.args.max_length)
        order = sorted(range(len(pairs)), key=lambda i: len(encoded["input_ids"][i]))
        parts = []
        for start in range(0, len(order), 10):
            rows = order[start:start + 10]
            batch = self.tokenizer.pad({k: [v[i] for i in rows] for k, v in encoded.items()},
                                       return_tensors="pt").to(self.device)
            with torch.autocast("cuda", enabled=self.device == "cuda"):
                parts.append(self.model(**batch).logits.float().flatten())
        back = torch.tensor(np.argsort(order), device=self.device)
        return torch.cat(parts)[back].view(len(groups), -1)

    def validate(self, groups: list[dict]) -> dict[str, float]:
        self.model.eval()
        first, reciprocal, version_right, version_total = 0, 0.0, 0, 0
        with torch.inference_mode():
            for i in range(0, len(groups), 8):
                part = groups[i:i + 8]
                for group, row in zip(part, self.scores(part).cpu().numpy()):
                    rank = 1 + int((row[1:] >= row[0]).sum())
                    first += rank == 1
                    reciprocal += 1 / rank
                    for score, wrong in zip(row[1:], group["wrong_version"][1:]):
                        version_total += wrong
                        version_right += bool(wrong and row[0] > score)
        return {"right_passage_first": first / len(groups), "mrr": reciprocal / len(groups),
                "right_version_preferred": version_right / max(version_total, 1)}

    def train(self, train: list[dict], validation: list[dict]) -> dict:
        args, rng = self.args, random.Random(self.args.seed)
        steps = args.epochs * -(-len(train) // args.batch)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=0.01)
        schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
        scaler = torch.amp.GradScaler(enabled=self.device == "cuda")
        history = [{"epoch": 0, **self.validate(validation)}]
        print(f"before training: {pretty(history[0])}", flush=True)
        best, best_weights, start, step = history[0]["mrr"], None, time.time(), 0

        for epoch in range(1, args.epochs + 1):
            self.model.train()
            losses = []
            for batch in make_batches(train, args.batch, rng):
                scores = self.scores(batch)
                target = torch.zeros(len(batch), dtype=torch.long, device=self.device)   # index of the right one
                loss = torch.nn.functional.cross_entropy(scores, target)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                optimizer.zero_grad()
                losses.append(loss.item())
                step += 1
                if step % 20 == 0:
                    left = (time.time() - start) / step * (steps - step)
                    print(f"  step {step}/{steps}  loss {np.mean(losses[-20:]):.3f}  about {left / 60:.1f} min left",
                          flush=True)
            history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **self.validate(validation)})
            print(f"after epoch {epoch}: {pretty(history[-1])}", flush=True)
            if history[-1]["mrr"] > best:
                best = history[-1]["mrr"]
                best_weights = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        return {"history": history, "improved": best_weights is not None, "weights": best_weights,
                "seconds": round(time.time() - start)}


def pretty(row: dict) -> str:
    return ", ".join(f"{k.replace('_', ' ')} {v:.3f}" for k, v in row.items() if k != "epoch")


def time_check(trainer: Trainer, train: list[dict], steps: int = 6) -> None:
    """Run a few real steps on a throwaway copy of the model and project the full run."""
    trainer.model.train()
    batches = make_batches(train, trainer.args.batch, random.Random(0))[:steps + 1]
    times = []
    for batch in batches:
        start = time.time()
        loss = torch.nn.functional.cross_entropy(
            trainer.scores(batch), torch.zeros(len(batch), dtype=torch.long, device=trainer.device))
        loss.backward()
        trainer.model.zero_grad()
        times.append(time.time() - start)
    per_step = float(np.mean(times[1:]))            # the first step includes start-up costs
    per_epoch = per_step * -(-len(train) // trainer.args.batch) / 60
    print(f"{trainer.device}: {per_step:.2f}s per step of {trainer.args.batch} questions; "
          f"{len(train)} questions = {per_epoch:.1f} min per epoch")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8, help="questions per step; each brings 5 passages")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256, help="word pieces per question + passage")
    parser.add_argument("--max-questions", type=int, default=0, help="use only this many training questions")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--time-check", action="store_true")
    args = parser.parse_args()

    trainer = Trainer(args)
    train, validation = load_groups("train"), load_groups("validation")
    if args.max_questions:
        train = random.Random(args.seed).sample(train, min(args.max_questions, len(train)))
    if args.time_check:
        time_check(trainer, train)
        return

    print(f"{len(train)} training and {len(validation)} validation questions on {trainer.device}", flush=True)
    result = trainer.train(train, validation)
    weights = result.pop("weights")
    if weights is None:
        print("No epoch beat the original model on validation. Keeping the last epoch for comparison only.")
    else:
        trainer.model.load_state_dict(weights)
    trainer.model.save_pretrained(config.FINETUNED_DIR)
    trainer.tokenizer.save_pretrained(config.FINETUNED_DIR)
    info = {"base_model": config.RERANK_MODEL, "version_tags": VERSION_TAGS, "device": trainer.device,
            "training_questions": len(train), "validation_questions": len(validation),
            # The search uses the new model only if it won on validation, not on the final evaluation.
            "use_in_search": result["improved"], "settings": vars(args), **result}
    (config.FINETUNED_DIR / "training_info.json").write_text(json.dumps(info, indent=2), "utf-8")
    print(f"saved to {config.FINETUNED_DIR} after {result['seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
