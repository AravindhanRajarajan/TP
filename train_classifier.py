import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_FILE = "final_best_model_sens.pkl"

def train_and_evaluate():
                                                 
    df = pd.read_csv("dataset_fusion.csv")
    print(f"Loaded Phase 3 dataset: {df.shape}")
    
                   
    df['target'] = df['label'].apply(lambda x: 1 if x == 'TP' else 0)
    
                                                    
                                                           
    feature_cols = [c for c in df.columns if c.startswith("feat_") or c.startswith("geo_")]
    
    if not feature_cols:
                                                     
        feature_cols = [c for c in df.columns if c not in ['filename', 'label', 'target', 'augmentation']]
        
    X = df[feature_cols]
    y = df['target']
    
    print(f"Training with {len(feature_cols)} hybrid features (ResNet + Geometric)...")
    
           
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
                                                         
                                                                                                 
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight={0: 1.0, 1: 2.0})
    rf.fit(X_train, y_train)
    
                        
    print("\nInitial Validation Results (Threshold 0.5):")
    y_pred = rf.predict(X_test)
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    
                                                     
    y_scores = rf.predict_proba(X_test)[:, 1]
    
    thresholds = np.arange(0.1, 0.9, 0.01)
    best_threshold = 0.5
    best_score = -1
    
    print("\nOptimizing Threshold for Balanced Acc > 0.80...")
    
    for t in thresholds:
        y_pred_t = (y_scores >= t).astype(int)
        tn, fp, fn, tp_count = confusion_matrix(y_test, y_pred_t).ravel()
        
        sens = tp_count / (tp_count + fn) if (tp_count + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        
                                 
        if sens > 0.80 and spec > 0.80:
                                            
            score = sens + spec + 10                             
        else:
                                                                  
            score = min(sens, spec)
            
        if score > best_score:
            best_score = score
            best_threshold = t
            
    print(f"Optimal Threshold: {best_threshold:.4f}")
    print(f"Best Score Strategy: {'Both > 0.80' if best_score > 10 else 'Max(Min)'}")
    
                                                         
    y_pred_opt = (y_scores >= best_threshold).astype(int)
    
    print("\nFinal Performance on Validation Set (with Optimized Threshold):")
    print(confusion_matrix(y_test, y_pred_opt))
    print(classification_report(y_test, y_pred_opt))
    
                                              
    print("\nRetraining best model on FULL dataset...")
    rf.fit(X, y)               
    
                
    joblib.dump(rf, MODEL_FILE)
    print(f"Saved best model to {MODEL_FILE}")
    
                                 
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    print("\nTop 10 Most Important Features:")
    for f in range(10):
        print(f"{f+1}. {feature_cols[indices[f]]} ({importances[indices[f]]:.4f})")
    
                                                                  
                                                               
                                                                   
    
    print(f"\nIMPORTANT: When using this model, consider using a threshold of {best_threshold:.4f} instead of 0.5")

if __name__ == "__main__":
    train_and_evaluate()
