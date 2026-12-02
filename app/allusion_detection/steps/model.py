"""BEREL 3.0 as a sequence-pair classifier for allusion verdicts (num_labels set by the caller from the dataset's own
label_map.json). `<mention>`/`</mention>` mark the matched
span on each side; they're added as new special tokens (BEREL has no spare vocab slots -- same precedent as
`roshei_tevot`'s `<abbr>`/`</abbr>`), and their new embeddings start at the mean of the quote/apostrophe embeddings
(the closest existing bracket-like punctuation), not at random, following that same precedent."""
import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

CONFIG_FILE = "allusion_classifier_config.json"
OPEN_MARKER = "<mention>"
CLOSE_MARKER = "</mention>"
MARKERS = [OPEN_MARKER, CLOSE_MARKER]


def add_markers(tokenizer) -> int:
    """Register the marker tokens. Returns how many were new (0 when the tokenizer already has them)."""
    return tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})


def marker_ids(tokenizer) -> tuple[int, int]:
    open_id, close_id = tokenizer.convert_tokens_to_ids(MARKERS)
    if tokenizer.unk_token_id in (open_id, close_id):
        raise ValueError("Marker tokens are not in the tokenizer; call add_markers first.")
    return open_id, close_id


def build_model(base_model_path: str, num_labels: int, id2label: dict[int, str]):
    """BEREL with a num_labels-way sequence classification head. Dicta's card warns BertTokenizer gives bad results
    with BEREL 3.0, so load the fast tokenizer (same note as error_detection's build_model)."""
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, use_fast=True)
    add_markers(tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path, num_labels=num_labels, id2label=id2label, label2id={v: k for k, v in id2label.items()})
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        embeddings = model.get_input_embeddings().weight
        anchors = [i for i in tokenizer.convert_tokens_to_ids(['"', "'"]) if i != tokenizer.unk_token_id]
        with torch.no_grad():
            start = embeddings[torch.tensor(anchors)].mean(0) if anchors else embeddings.mean(0)
            for token_id in marker_ids(tokenizer):
                embeddings[token_id] = start
    return model, tokenizer


class WeightedClassificationTrainer(Trainer):
    """Cross-entropy with class weights (sqrt-inverse-frequency, see steps.data.class_weights -- about 96% of
    examples are false-other). Keeps the weights with the best validation macro-F1 in CPU memory; after a restart
    the best is tracked again from the resumed point (same pattern as error_detection's WeightedTokenTrainer, keyed
    on macro_f1 instead of pr_auc since this is multi-class, not binary)."""

    def __init__(self, *args, class_weights: Optional[torch.Tensor] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.best_metric: Optional[float] = None
        self.best_step: Optional[int] = None
        self._best_state: Optional[dict] = None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = self.class_weights.to(outputs.logits.device) if self.class_weights is not None else None
        loss = F.cross_entropy(outputs.logits.float(), labels, weight=weight)
        return (loss, outputs) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        score = metrics.get(f"{metric_key_prefix}_macro_f1")
        if score is not None and (self.best_metric is None or score > self.best_metric):
            self.best_metric, self.best_step = score, self.state.global_step
            self._best_state = {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()}
        return metrics

    def restore_best(self) -> bool:
        if self._best_state is None:
            return False
        self.model.load_state_dict(self._best_state)
        return True


def save_model(model, tokenizer, directory: str, extra: Optional[dict] = None) -> None:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    (out / CONFIG_FILE).write_text(json.dumps(extra or {}, indent=2, ensure_ascii=False))


def load_for_inference(path: str, device: str = "cuda"):
    """id2label/label2id are restored from the saved model config itself (set at train time in build_model), not
    from a separate file, so evaluation never depends on the dataset's label_map.json being available or in sync."""
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    config_file = Path(path) / CONFIG_FILE
    config = json.loads(config_file.read_text()) if config_file.exists() else {}
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return model, tokenizer, id2label, config
