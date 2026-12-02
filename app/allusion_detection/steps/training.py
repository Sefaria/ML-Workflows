"""Fine-tune BEREL 3.0 as an allusion-verdict classifier (num_labels taken from the dataset's own label_map.json,
so this works unchanged for the original 6-way scheme or a collapsed binary one) on the GCS-mirrored dataset built by
experiments/allusion_classifier/ in Sefaria/translation-engine (see dataset_card.md there and at the GCS dataset
root). Uses AdamW (HF Trainer's default) -- a research pass in that same experiment looked at the IVON variational
optimizer and deferred it to a later follow-up comparison run rather than this one, since it needs real
training-loop surgery (per-step weight sampling) with unverified Trainer-checkpoint-resume compatibility, and the
dataset here is small and severely imbalanced -- not the place to debug an unproven optimizer."""
import math
import time
from pathlib import Path
from typing import Optional

import torch
from transformers import DataCollatorWithPadding, TrainingArguments

from encoder_pretraining.steps.training.callbacks import SlackEvalCallback, ThroughputCallback
from encoder_pretraining.steps.training.checkpoints import GcsCheckpointCallback, restore_latest_checkpoint

from .data import PairDataset, class_weights, label_map, load_rows
from .evaluation import compute_metrics_fn
from .model import WeightedClassificationTrainer, build_model, save_model

# Trainer's own step-based saving is pushed out of reach; GcsCheckpointCallback decides when to save (same trick as
# error_detection/roshei_tevot: spot nodes can disappear with 30 seconds notice, so saves are wall-clock-paced).
NEVER_SAVE_STEPS = 10**9


def run_training(
    base_model_path: str,
    output_dir: str,
    checkpoint_bucket: str,
    checkpoint_prefix: str,
    workflow_name: str,
    dataset_repo: str,
    max_length: int,
    epochs: float,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    warmup_ratio: float,
    checkpoint_minutes: float,
    seed: int,
    dataloader_num_workers: int,
    max_train_rows: Optional[int] = None,
) -> dict:
    id2label = {v: k for k, v in label_map(dataset_repo).items()}
    num_labels = len(id2label)
    model, tokenizer = build_model(base_model_path, num_labels, id2label)

    started = time.monotonic()
    train_rows = load_rows("train", dataset_repo, max_train_rows)
    val_rows = load_rows("val", dataset_repo)
    train_dataset = PairDataset(train_rows, tokenizer, max_length)
    eval_dataset = PairDataset(val_rows, tokenizer, max_length)
    weights = class_weights(train_rows, num_labels)
    print(f"Loaded {len(train_rows)} train / {len(val_rows)} val rows in {time.monotonic() - started:.0f}s; "
          f"class weights (sqrt-inverse-frequency, by label id)={[round(w, 2) for w in weights.tolist()]}")

    steps_per_epoch = max(1, math.ceil(len(train_dataset) / batch_size))
    total_steps = max(1, round(epochs * steps_per_epoch))

    checkpoint_dir = Path(output_dir) / "trainer"
    resume_path = restore_latest_checkpoint(checkpoint_bucket, checkpoint_prefix, str(checkpoint_dir))

    args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        max_grad_norm=1.0,
        lr_scheduler_type="linear",
        warmup_steps=math.ceil(warmup_ratio * total_steps),
        bf16=torch.cuda.is_available(),
        tf32=torch.cuda.is_available(),
        optim="adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch",
        logging_steps=20,
        eval_strategy="epoch",  # per-epoch validation, reported to Slack by SlackEvalCallback -- explicit project requirement
        save_strategy="steps",
        save_steps=NEVER_SAVE_STEPS,
        save_total_limit=2,
        report_to="none",
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=dataloader_num_workers,
        remove_unused_columns=False,
        disable_tqdm=True,
    )
    throughput = ThroughputCallback(batch_size * max_length)
    trainer = WeightedClassificationTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics_fn(id2label),
        class_weights=weights,
        callbacks=[
            GcsCheckpointCallback(checkpoint_bucket, checkpoint_prefix, checkpoint_minutes * 60),
            throughput,
            SlackEvalCallback(workflow_name, epochs, base_model_path,
                              metric_keys=("eval_loss", "eval_macro_f1", "eval_accuracy")),
        ],
    )
    result = trainer.train(resume_from_checkpoint=resume_path)
    last_eval = trainer.evaluate()
    restored = trainer.restore_best()
    best_eval = trainer.evaluate(metric_key_prefix="best") if restored else last_eval

    final_dir = Path(output_dir) / "final"
    save_model(trainer.model, tokenizer, str(final_dir), {
        "base_model": base_model_path, "dataset_repo": dataset_repo, "max_length": max_length,
        "label_map": label_map(dataset_repo), "class_weights": [round(w, 4) for w in weights.tolist()],
        "best_step": trainer.best_step,
    })
    return {
        "plan": {"steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "train_rows": len(train_rows), "val_rows": len(val_rows)},
        "resumed_from_checkpoint": resume_path,
        "train_metrics": result.metrics,
        "last_eval": last_eval,
        "best_eval": best_eval,
        "best_step": trainer.best_step,
        "mean_tokens_per_second": throughput.mean_tokens_per_second(),
        "final_model_dir": str(final_dir),
        "cuda_peak_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
    }
