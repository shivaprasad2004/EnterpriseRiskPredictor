# src/evaluate.py
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix
import numpy as np
import tensorflow as tf

def evaluate_models(models, preprocessor, X_test, y_test):
    print("\n=== Model Evaluation Results ===")
    X_test_proc = preprocessor.transform(X_test)

    # Base models evaluation
    for name, model in models.items():
        if name == "FinRiskNet":
            continue  # Skip ensemble for now
        print(f"\n{name} Results:")
        if name == "ANN":
            y_pred_proba = model.predict(X_test_proc)
            y_pred = (y_pred_proba > 0.5).astype(int)
        else:
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        mcc = matthews_corrcoef(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn)
        fnr = fn / (fn + tp)

        print(f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")
        print(f"MCC: {mcc:.4f}, FPR: {fpr:.4f}, FNR: {fnr:.4f}")

    # ----- Evaluate FinRiskNet -----
    print("\nFinRiskNet Ensemble Results:")
    # Get base predictions
    lr_pred = models["LogisticRegression"].predict_proba(X_test)[:, 1].reshape(-1, 1)
    svm_pred = models["SVM"].predict_proba(X_test)[:, 1].reshape(-1, 1)
    ann_pred = models["ANN"].predict(X_test_proc)
    if ann_pred.ndim == 2:
        ann_pred = ann_pred.reshape(-1, 1)
    X_stack = np.hstack([lr_pred, svm_pred, ann_pred])

    y_pred = models["FinRiskNet"].predict(X_stack)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn)
    fnr = fn / (fn + tp)

    print(f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")
    print(f"MCC: {mcc:.4f}, FPR: {fpr:.4f}, FNR: {fnr:.4f}")

# # src/evaluate.py
# import joblib
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix
# import numpy as np
# import tensorflow as tf

# def evaluate_models(models, preprocessor, X_test, y_test):
#     print("\n=== Model Evaluation Results ===")
#     X_test_proc = preprocessor.transform(X_test)

#     for name, model in models.items():
#         print(f"\n{name} Results:")

#         if name == "ANN":
#             y_pred_proba = model.predict(X_test_proc)
#             y_pred = (y_pred_proba > 0.5).astype(int)
#         else:
#             y_pred = model.predict(X_test)
#             y_pred_proba = model.predict_proba(X_test)[:, 1]

#         acc = accuracy_score(y_test, y_pred)
#         prec = precision_score(y_test, y_pred)
#         rec = recall_score(y_test, y_pred)
#         f1 = f1_score(y_test, y_pred)
#         mcc = matthews_corrcoef(y_test, y_pred)
#         cm = confusion_matrix(y_test, y_pred)
#         tn, fp, fn, tp = cm.ravel()
#         fpr = fp / (fp + tn)
#         fnr = fn / (fn + tp)

#         print(f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")
#         print(f"MCC: {mcc:.4f}, FPR: {fpr:.4f}, FNR: {fnr:.4f}")
