import time
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def train_and_evaluate_all(X_train, X_test, y_train, y_test, label_names):
    """
    Trains SVM, Random Forest, and MLP classifiers.
    Compares their accuracies and returns the best model and its performance report.
    """
    # Define classifiers to test
    # We set probability=True for SVM to enable prediction confidence scores in the API
    classifiers = {
        'SVM (RBF)': SVC(C=10.0, kernel='rbf', probability=True, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42),
        'Multi-Layer Perceptron': MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
    }
    
    results = {}
    best_acc = -1
    best_model_name = None
    best_model = None
    
    for name, clf in classifiers.items():
        print(f"\n--- Training {name} ---")
        start_time = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        # Evaluate inference speed
        start_time = time.time()
        preds = clf.predict(X_test)
        inference_time = (time.time() - start_time) / len(X_test)
        
        acc = accuracy_score(y_test, preds)
        print(f"{name} Test Accuracy: {acc:.4f} (Train time: {train_time:.2f}s, Inference: {inference_time*1000:.3f}ms/img)")
        
        results[name] = {
            'model': clf,
            'accuracy': acc,
            'train_time': train_time,
            'inference_time': inference_time,
            'preds': preds
        }
        
        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model = clf
            
    print(f"\nBest model selected: {best_model_name} with {best_acc:.4f} accuracy.")
    
    # Generate detailed reports for the best model
    best_preds = results[best_model_name]['preds']
    class_report = classification_report(
        y_test, 
        best_preds, 
        target_names=label_names, 
        output_dict=True
    )
    
    # Generate confusion matrix data
    conf_mat = confusion_matrix(y_test, best_preds)
    
    return best_model, best_model_name, results, class_report, conf_mat

def plot_confusion_matrix(conf_mat, label_names, output_path='confusion_matrix.png'):
    """
    Plots and saves a beautiful confusion matrix heat map using seaborn.
    """
    plt.figure(figsize=(8, 6))
    
    # Use custom sleek dark-mode harmonious coloring or nice blue/purple gradient
    sns.heatmap(
        conf_mat, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=label_names, 
        yticklabels=label_names,
        cbar=True,
        square=True
    )
    
    plt.title('Confusion Matrix - Best Gesture Model', fontsize=14, pad=15)
    plt.ylabel('Actual Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    # Ensure folder path exists
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Confusion matrix plot saved to {output_path}")

def save_model(model, name, categories, label_names, img_size=(120, 120), output_path='gesture_model.joblib'):
    """
    Saves the trained model along with metadata required for server-side inference.
    """
    payload = {
        'model': model,
        'model_name': name,
        'categories': categories,
        'label_names': label_names,
        'img_size': img_size,
        'saved_at': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    joblib.dump(payload, output_path)
    print(f"Model saved successfully to {output_path}")
