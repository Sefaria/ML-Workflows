"""Multi-class metrics for the allusion classifier: macro-F1 (primary -- see dataset_card.md), per-class
precision/recall/F1, accuracy (reference only; meaningless alone at ~96% majority class), and a confusion matrix."""
import numpy as np


def confusion_matrix(preds: np.ndarray, labels: np.ndarray, num_labels: int) -> np.ndarray:
    cm = np.zeros((num_labels, num_labels), dtype=int)
    for p, y in zip(preds, labels):
        cm[int(y), int(p)] += 1
    return cm


def per_class_prf(cm: np.ndarray) -> list[dict]:
    num_labels = cm.shape[0]
    out = []
    for c in range(num_labels):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = int(cm[c, :].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.append({"precision": precision, "recall": recall, "f1": f1, "support": support})
    return out


def classification_metrics(preds: np.ndarray, labels: np.ndarray, num_labels: int, id2label: dict[int, str]) -> dict:
    cm = confusion_matrix(preds, labels, num_labels)
    per_class = per_class_prf(cm)
    macro_f1 = float(np.mean([c["f1"] for c in per_class]))
    accuracy = float((preds == labels).mean()) if len(labels) else 0.0
    return {
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "per_class": {id2label[i]: per_class[i] for i in range(num_labels)},
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": [id2label[i] for i in range(num_labels)],
    }


def compute_metrics_fn(id2label: dict[int, str]):
    """`compute_metrics` for the Trainer: macro_f1 is the key metric (the Trainer prefixes give eval_macro_f1 /
    best_macro_f1), per-class F1 is flattened as f1_<label> for Slack/report visibility, and accuracy is logged for
    reference only -- never used to judge progress or pick a checkpoint (see dataset_card.md)."""
    num_labels = len(id2label)

    def compute(eval_pred) -> dict:
        logits, labels = eval_pred
        logits, labels = np.asarray(logits), np.asarray(labels)
        preds = logits.argmax(-1)
        report = classification_metrics(preds, labels, num_labels, id2label)
        flat = {"macro_f1": report["macro_f1"], "accuracy": report["accuracy"]}
        for name, scores in report["per_class"].items():
            flat[f"f1_{name}"] = scores["f1"]
        return flat

    return compute
