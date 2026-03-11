

import os
import sys
import time


sys.path.insert(0, os.path.dirname(__file__))

from data_preprocessing import run_preprocessing
from feature_selection  import run_feature_selection
from model_training     import run_model_training
from evaluation         import run_evaluation


def main():
    
    print("AI-BASED NETWORK TRAFFIC CLASSIFICATION SYSTEM ")
   

    pipeline_start = time.time()

    
    X_train, X_test, y_train, y_test, feature_names, scaler, encoders = run_preprocessing()

    
    X_train_sel, X_test_sel, selected_features, fs_scores = run_feature_selection(
        X_train, X_test, y_train, feature_names
    )

    
    trained_models = run_model_training(X_train_sel, y_train)

    
    all_metrics = run_evaluation(trained_models, X_test_sel, y_test, selected_features)

    
    elapsed = time.time() - pipeline_start
    
    print(f"Pipeline complete in {elapsed:.2f}s")
    print(f"Plots saved to: outputs/")
    

    return trained_models, all_metrics, selected_features


if __name__ == "__main__":
    main()
