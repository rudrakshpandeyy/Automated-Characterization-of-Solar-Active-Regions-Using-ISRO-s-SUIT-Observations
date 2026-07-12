import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
import warnings

def train_and_evaluate(dataset_path="features/clustered_features.csv", models_dir="models", results_dir="results", figs_dir="figures"):
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figs_dir, exist_ok=True)
    
    df = pd.read_csv(dataset_path)
    
    if len(df) < 50:
        print("Dataset too small for robust ML training. Proceeding anyway but results may vary.")
        
    feature_cols = [
        "Area", "Perimeter", "Circularity", "Compactness", "Solidity", 
        "Aspect_Ratio", "BBox_Width", "BBox_Height", "Dist_From_Center", 
        "Mean_Intensity", "Max_Intensity", "Std_Intensity", 
        "Edge_Density", "Texture_Contrast", "Texture_Homogeneity"
    ]
    
    X = df[feature_cols]
    y = df['Cluster_ID']
    groups = df['Filename']
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
    }
    
    # Store metrics for each fold
    fold_metrics = {name: {"Accuracy": [], "Precision": [], "Recall": [], "F1_Score": []} for name in models.keys()}
    
    # Store overall predictions for confusion matrix
    all_y_true = {name: [] for name in models.keys()}
    all_y_pred = {name: [] for name in models.keys()}
    
    gkf = GroupKFold(n_splits=5)
    
    fold = 1
    for train_idx, test_idx in gkf.split(X, y, groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        for name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            # Metrics
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fold_metrics[name]["Accuracy"].append(accuracy_score(y_test, y_pred))
                fold_metrics[name]["Precision"].append(precision_score(y_test, y_pred, average='weighted', zero_division=0))
                fold_metrics[name]["Recall"].append(recall_score(y_test, y_pred, average='weighted', zero_division=0))
                fold_metrics[name]["F1_Score"].append(f1_score(y_test, y_pred, average='weighted', zero_division=0))
            
            all_y_true[name].extend(y_test)
            all_y_pred[name].extend(y_pred)
            
        fold += 1
        
    # Final models trained on ALL data for saving and feature importance
    scaler_full = StandardScaler()
    X_scaled_full = scaler_full.fit_transform(X)
    joblib.dump(scaler_full, os.path.join(models_dir, "scaler.pkl"))
    
    final_results = []
    
    for name, model in models.items():
        # Train on all data
        model.fit(X_scaled_full, y)
        joblib.dump(model, os.path.join(models_dir, f"{name.replace(' ', '_')}.pkl"))
        
        # Calculate mean +/- std
        acc_mean = np.mean(fold_metrics[name]["Accuracy"])
        acc_std = np.std(fold_metrics[name]["Accuracy"])
        prec_mean = np.mean(fold_metrics[name]["Precision"])
        prec_std = np.std(fold_metrics[name]["Precision"])
        rec_mean = np.mean(fold_metrics[name]["Recall"])
        rec_std = np.std(fold_metrics[name]["Recall"])
        f1_mean = np.mean(fold_metrics[name]["F1_Score"])
        f1_std = np.std(fold_metrics[name]["F1_Score"])
        
        final_results.append({
            "Model": name,
            "Accuracy_Mean": acc_mean,
            "Accuracy_Std": acc_std,
            "Precision_Mean": prec_mean,
            "Precision_Std": prec_std,
            "Recall_Mean": rec_mean,
            "Recall_Std": rec_std,
            "F1_Score_Mean": f1_mean,
            "F1_Score_Std": f1_std,
            # Keeping the old flat names for compatibility with dashboard script
            "Accuracy": acc_mean,
            "Precision": prec_mean,
            "Recall": rec_mean,
            "F1_Score": f1_mean
        })
        
        # Confusion Matrix (aggregated over folds)
        cm = confusion_matrix(all_y_true[name], all_y_pred[name])
        plt.figure(figsize=(6, 5))
        class_names = sorted(df['Cluster_Name'].unique())
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.title(f"{name} Grouped CV Confusion Matrix")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.savefig(os.path.join(figs_dir, f"{name.replace(' ', '_')}_CM.png"), dpi=150, bbox_inches='tight')
        plt.close()
        
    results_df = pd.DataFrame(final_results)
    results_df.to_csv(os.path.join(results_dir, "model_comparison.csv"), index=False)
    
    # Feature Importance for Random Forest
    rf_model = models["Random Forest"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    ranked_features = []
    for f in range(X.shape[1]):
        ranked_features.append({"Feature": feature_cols[indices[f]], "Importance": importances[indices[f]]})
        
    feat_df = pd.DataFrame(ranked_features)
    feat_df.to_csv(os.path.join(results_dir, "feature_importance.csv"), index=False)
    
    # Plot Feature Importance
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Importance", y="Feature", data=feat_df)
    plt.title("Random Forest Feature Importance")
    plt.savefig(os.path.join(figs_dir, "Feature_Importance.png"), dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Grouped Model training and evaluation complete.")
    print("Results summary (Mean over 5 Folds):")
    display_df = results_df[["Model", "Accuracy_Mean", "Accuracy_Std", "F1_Score_Mean", "F1_Score_Std"]]
    print(display_df.to_string())

if __name__ == "__main__":
    train_and_evaluate()
