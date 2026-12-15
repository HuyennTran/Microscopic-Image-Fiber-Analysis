# Evaluation metrics: accuracy, macro precision/recall/F1, confusion matrix.
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
)


def calculate_metrics(y_true, y_pred, classes):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))),
        average="macro", zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f1),
    }


def full_report(y_true, y_pred, classes):
    return {
        "summary": calculate_metrics(y_true, y_pred, classes),
        "per_class": classification_report(
            y_true, y_pred, labels=list(range(len(classes))),
            target_names=classes, output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(len(classes)))
        ).tolist(),
    }
