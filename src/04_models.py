import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix,)

# file paths / constants 
INPUT_PATH = os.path.join("data", "processed_stocks.csv") # clean feature dataset
FIGURES_DIR = os.path.join("outputs", "figures") # folder where confusion matrixpng saved
TABLES_DIR = os.path.join("outputs", "tables") # folder where results and error-analysis csvs will be saved 
SYMBOLS = ["AAPL", "AMZN", "MSFT", "SPY"] # exact list of 4 symbols in the study
#  defining the three feature sets outline in sec 4.5 to test whether engineered features improve accuracy 
FEATURE_GROUPS = {
    "Group A (Raw)": ["open", "high", "low", "close", "volume"],
    "Group B (Engineered)": [ # percentage based engineered price & volume featyres only
        "daily_return",
        "daily_price_range",
        "open_to_close_change",
        "volume_change",
    ],
    "Group C (Combined)": [ # all 9 raw and engineered attributes combined 
        "open",
        "high",
        "low",
        "close",
        "volume",
        "daily_return",
        "daily_price_range",
        "open_to_close_change",
        "volume_change",
    ],
}
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    # comput the four section 7.2 metrics -> up as positive 
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4), # share of all days predicted correct 
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4), # of all predicted up days, share that actually rose 
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4), # of actual up days share the mode lcaught 
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 4), # mean of precision aand recall 
    }
def tune_and_evaluate_lr(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray):
    # time logidtic regression regularization
    tscv = TimeSeriesSplit(n_splits=5) # splits training period
    best_c = None # tracks c hyperparameter 
    best_cv_f1 = -1.0 # tracks highest average validation f1 seen so far 

    for c_val in [0.01, 0.1, 1, 10]:
        fold_f1s = []
        for tr_idx, val_idx in tscv.split(X_train):
            scaler = MinMaxScaler()
            X_tr_scaled = scaler.fit_transform(X_train[tr_idx])
            X_val_scaled = scaler.transform(X_train[val_idx])

            clf = LogisticRegression(C=c_val, l1_ratio=0, solver="lbfgs", max_iter=1000, random_state=42)
            clf.fit(X_tr_scaled, y_train[tr_idx])
            preds = clf.predict(X_val_scaled)
            fold_f1s.append(f1_score(y_train[val_idx], preds, zero_division=0))

        avg_f1 = float(np.mean(fold_f1s))
        if avg_f1 > best_cv_f1:
            best_cv_f1 = avg_f1
            best_c = c_val
    # fit minmaxscaler on the entire 80% training set and transform both train and final 20% sets
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    # retrain the winning logistic regression model on the full 80% training period
    final_model = LogisticRegression(C=best_c, l1_ratio=0, solver="lbfgs", max_iter=1000, random_state=42)
    final_model.fit(X_train_scaled, y_train)

    train_preds = final_model.predict(X_train_scaled)
    test_preds = final_model.predict(X_test_scaled)
    return final_model, f"C={best_c}", train_preds, test_preds


def tune_and_evaluate_dt(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray):
    # times decision tree depth, leaf size, and split criterion ... 
    tscv = TimeSeriesSplit(n_splits=5)
    best_params = None
    best_cv_f1 = -1.0

    for depth in [2, 3, 4, 5]:
        for min_leaf in [5, 10, 20]:
            for crit in ["gini", "entropy"]:
                fold_f1s = []
                for tr_idx, val_idx in tscv.split(X_train):
                    clf = DecisionTreeClassifier(
                        max_depth=depth,
                        min_samples_leaf=min_leaf,
                        criterion=crit,
                        random_state=42,
                    )
                    clf.fit(X_train[tr_idx], y_train[tr_idx])
                    preds = clf.predict(X_train[val_idx])
                    fold_f1s.append(f1_score(y_train[val_idx], preds, zero_division=0))

                avg_f1 = float(np.mean(fold_f1s))
                if avg_f1 > best_cv_f1:
                    best_cv_f1 = avg_f1
                    best_params = {"max_depth": depth, "min_samples_leaf": min_leaf, "criterion": crit}
    # retrain the best decision tree configuration on the full 80% training set 
    final_model = DecisionTreeClassifier(**best_params, random_state=42)
    final_model.fit(X_train, y_train)

    train_preds = final_model.predict(X_train) # training set predicitions for overfitting comparison 
    test_preds = final_model.predict(X_test) # final test set for predictions 
    param_str = f"depth={best_params['max_depth']}, leaf={best_params['min_samples_leaf']}, {best_params['criterion']}"
    return final_model, param_str, train_preds, test_preds


def plot_best_confusion_matrices(best_cm_info: dict) -> None:
    # plot a 2c2 grid of confusion matrices for the best performing model of  each stock
    fig, axes = plt.subplots(2, 2, figsize=(10, 8)) # create 2x2 subplot layout one panel per symbol 
    axes = axes.flatten() # flatten 2d axes array to iterate cleanly 
    # retreieve best model label and 2x2 confusion matrix for this stock 
    for idx, symbol in enumerate(SYMBOLS):
        info = best_cm_info[symbol]
        cm = info["cm"]
        ax = axes[idx]

        im = ax.imshow(cm, cmap="Blues") 
        ax.set_title(f"{symbol} Best Model\n({info['label']})", fontsize=10, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Down (0)", "Pred Up (1)"])
        ax.set_yticklabels(["Actual Down (0)", "Actual Up (1)"])
        # write tn, fp, fn, tp integer counts inside each of the 4 matrix cells 
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13, fontweight="bold")

    fig.suptitle("Confusion Matrices for Best-Performing Model per Stock (Test Set)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_confusion_matrices.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)
    # load cleaned, feature-enginered datset and enforce chronologicalyl order per stock 
    df = pd.read_csv(INPUT_PATH)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    all_results = [] # collect test metrics 
    error_rows = [] # collects train vs test accuracy and class prediction skey 
    best_cm_per_stock = {}
    # run for each symbol; 
    for symbol in SYMBOLS:
        sub = df[df["symbol"] == symbol].reset_index(drop=True) # isolate single stocks 255 rows
        split_idx = int(len(sub) * 0.8) # compute chronological 80% cutoff index (204/51)
        # split into 80% and 20% training and test sets
        train_df = sub.iloc[:split_idx].reset_index(drop=True)
        test_df = sub.iloc[split_idx:].reset_index(drop=True)

        y_train = train_df["target"].values # bianry target vector for training days
        y_test = test_df["target"].values # binary target vector for testing
        # always predicts most comm class 
        majority_class = int(pd.Series(y_train).mode()[0])
        maj_preds = np.full_like(y_test, fill_value=majority_class)
        all_results.append(
            {
                "Stock": symbol,
                "Model": f"Baseline: Majority ({majority_class})",
                "Feature Group": "None",
                "Best Params": "-",
                **metrics(y_test, maj_preds),
            }
        )

        # persitence baseline 
        pers_preds = (test_df["daily_return"].values > 0).astype(int)
        all_results.append(
            {
                "Stock": symbol,
                "Model": "Baseline: Persistence",
                "Feature Group": "None",
                "Best Params": "-",
                **metrics(y_test, pers_preds),
            }
        )

        best_stock_f1 = -1.0

         #logistic Regression and decision tree across feature groups A, B, C#
        for group_name, cols in FEATURE_GROUPS.items():
            X_train = train_df[cols].values
            X_test = test_df[cols].values

            # train/tune logistic regression
            lr_model, lr_params, lr_tr_preds, lr_te_preds = tune_and_evaluate_lr(X_train, y_train, X_test, y_test)
            lr_metrics = metrics(y_test, lr_te_preds)
            all_results.append(
                {
                    "Stock": symbol,
                    "Model": "Logistic Regression",
                    "Feature Group": group_name,
                    "Best Params": lr_params,
                    **lr_metrics,
                }
            )
            # record train accuracy vs test accuray and % of 'UP' predicitons for section 7.5 error analysis
            error_rows.append(
                {
                    "Stock": symbol,
                    "Model": "Logistic Regression",
                    "Feature Group": group_name,
                    "Train Acc": round(accuracy_score(y_train, lr_tr_preds), 4),
                    "Test Acc": lr_metrics["Accuracy"],
                    "Pred Up (%)": round(lr_te_preds.mean() * 100, 1),
                }
            )
            # update this stock's best confusion matrix if this lr run achieved highest f1
            if lr_metrics["F1"] > best_stock_f1:
                best_stock_f1 = lr_metrics["F1"]
                best_cm_per_stock[symbol] = {
                    "label": f"LR | {group_name}",
                    "cm": confusion_matrix(y_test, lr_te_preds, labels=[0, 1]),
                }

            # training + tuning decision tree 
            dt_model, dt_params, dt_tr_preds, dt_te_preds = tune_and_evaluate_dt(X_train, y_train, X_test, y_test)
            dt_metrics = metrics(y_test, dt_te_preds)
            all_results.append(
                {
                    "Stock": symbol,
                    "Model": "Decision Tree",
                    "Feature Group": group_name,
                    "Best Params": dt_params,
                    **dt_metrics,
                }
            )
            # record train vs. test accuracy and % of 'up' predictions
            error_rows.append(
                {
                    "Stock": symbol,
                    "Model": "Decision Tree",
                    "Feature Group": group_name,
                    "Train Acc": round(accuracy_score(y_train, dt_tr_preds), 4),
                    "Test Acc": dt_metrics["Accuracy"],
                    "Pred Up (%)": round(dt_te_preds.mean() * 100, 1),
                }
            )
            # update this stocks best confusion matrix if dt run got highest f1  
            if dt_metrics["F1"] > best_stock_f1:
                best_stock_f1 = dt_metrics["F1"]
                best_cm_per_stock[symbol] = {
                    "label": f"DT | {group_name}",
                    "cm": confusion_matrix(y_test, dt_te_preds, labels=[0, 1]),
                }
    # convert collected results dicts into df and export csv 
    results_df = pd.DataFrame(all_results)
    error_df = pd.DataFrame(error_rows)

    results_csv = os.path.join(TABLES_DIR, "model_results.csv")
    error_csv = os.path.join(TABLES_DIR, "error_analysis.csv")
    results_df.to_csv(results_csv, index=False)
    error_df.to_csv(error_csv, index=False)
    # gen adn save confusiomn matrix 2x2 grid 
    plot_best_confusion_matrices(best_cm_per_stock)
    # print 
    print("=== Section 7.4 Model Evaluation Results ===")
    print(results_df.to_string(index=False))
    print("\n=== Section 7.5 Train vs. Test & Class Balance Check ===")
    print(error_df.to_string(index=False))
    print(f"\ndone -> saved results to {results_csv}, {error_csv}, and {FIGURES_DIR}/fig6_confusion_matrices.png")