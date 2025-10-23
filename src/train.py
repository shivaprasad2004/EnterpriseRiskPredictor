# src/train.py
import joblib
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression as LRMeta
from src.models import build_lr, build_svm, build_ann
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping

def train_models(preprocessor, X_train, y_train, config):
    trained_models = {}

    # ----- Logistic Regression -----
    lr = Pipeline([("preprocessor", preprocessor), ("model", build_lr())])
    lr.fit(X_train, y_train)
    trained_models["LogisticRegression"] = lr
    joblib.dump(lr, config["models"]["lr_path"])

    # ----- SVM -----
    svm = Pipeline([("preprocessor", preprocessor), ("model", build_svm())])
    svm.fit(X_train, y_train)
    trained_models["SVM"] = svm
    joblib.dump(svm, config["models"]["svm_path"])

    # ----- ANN -----
    X_train_proc = preprocessor.fit_transform(X_train)
    ann = build_ann(X_train_proc.shape[1])
    early_stop = EarlyStopping(monitor="loss", patience=3, restore_best_weights=True)
    ann.fit(X_train_proc, y_train, epochs=20, batch_size=32, callbacks=[early_stop], verbose=0)
    ann.save(config["models"]["ann_path"])
    trained_models["ANN"] = ann

    # ----- Ensemble: FinRiskNet -----
    # Get predictions from base models
    lr_pred = lr.predict_proba(X_train)[:, 1].reshape(-1, 1)
    svm_pred = svm.predict_proba(X_train)[:, 1].reshape(-1, 1)
    ann_pred = ann.predict(X_train_proc)
    if ann_pred.ndim == 2:  # ANN returns (n,1)
        ann_pred = ann_pred.reshape(-1, 1)

    # Stack predictions
    X_stack = np.hstack([lr_pred, svm_pred, ann_pred])

    # Meta-classifier (Logistic Regression)
    meta_clf = LRMeta()
    meta_clf.fit(X_stack, y_train)
    trained_models["FinRiskNet"] = meta_clf
    joblib.dump(meta_clf, config["models"]["finrisknet_path"])

    return trained_models


# # src/train.py
# import joblib
# from sklearn.pipeline import Pipeline
# from src.models import build_lr, build_svm, build_ann
# import numpy as np
# from tensorflow.keras.callbacks import EarlyStopping

# def train_models(preprocessor, X_train, y_train, config):
#     trained_models = {}

#     # Logistic Regression
#     lr = Pipeline([("preprocessor", preprocessor), ("model", build_lr())])
#     lr.fit(X_train, y_train)
#     trained_models["LogisticRegression"] = lr
#     joblib.dump(lr, config["models"]["lr_path"])

#     # SVM
#     svm = Pipeline([("preprocessor", preprocessor), ("model", build_svm())])
#     svm.fit(X_train, y_train)
#     trained_models["SVM"] = svm
#     joblib.dump(svm, config["models"]["svm_path"])

#     # ANN
#     X_train_proc = preprocessor.fit_transform(X_train)
#     ann = build_ann(X_train_proc.shape[1])
#     early_stop = EarlyStopping(monitor="loss", patience=3, restore_best_weights=True)
#     ann.fit(X_train_proc, y_train, epochs=20, batch_size=32, callbacks=[early_stop], verbose=0)
#     ann.save(config["models"]["ann_path"])
#     trained_models["ANN"] = ann

#     return trained_models
