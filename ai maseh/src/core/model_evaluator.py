"""
Model Evaluator - Quick model training and evaluation for data sanity check
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Literal
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                            accuracy_score, f1_score, roc_auc_score, classification_report)
import time
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Quick model evaluation for data quality checking"""
    
    def __init__(self, df: pd.DataFrame, target_col: str, task: Literal['regression', 'classification']):
        self.df = df
        self.target_col = target_col
        self.task = task
        self.results = {}
        
        # Prepare data
        self.X = df.drop(columns=[target_col])
        self.y = df[target_col]
        
        # Handle non-numeric features
        self.X = self._prepare_features(self.X)
        
    def _prepare_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Convert features to numeric (simple preprocessing)"""
        X = X.copy()
        
        # Encode categorical columns
        for col in X.select_dtypes(include=['object', 'category']).columns:
            X[col] = pd.Categorical(X[col]).codes
        
        # Fill missing values
        X = X.fillna(X.mean())
        
        return X
    
    def evaluate_model(self,
                      model_name: Literal['random_forest', 'gradient_boosting', 
                                         'linear', 'neural_network'],
                      cv_folds: int = 5,
                      test_size: float = 0.2,
                      random_state: int = 42) -> Dict:
        """
        Train and evaluate a model
        
        Args:
            model_name: Model type to evaluate
            cv_folds: Number of cross-validation folds
            test_size: Test set size
            random_state: Random seed
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        
        # Select model
        if self.task == 'regression':
            model = self._get_regressor(model_name)
            scoring = 'neg_mean_squared_error'
        else:
            model = self._get_classifier(model_name)
            scoring = 'accuracy'
        
        # Train and time
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Cross-validation
        cv_scores = cross_val_score(model, self.X, self.y, cv=cv_folds, scoring=scoring)
        
        # Calculate metrics
        if self.task == 'regression':
            metrics = {
                'model': model_name,
                'task': 'regression',
                'train_time': train_time,
                'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
                'test_mae': mean_absolute_error(y_test, y_pred),
                'test_r2': r2_score(y_test, y_pred),
                'cv_scores': cv_scores.tolist(),
                'cv_mean': -cv_scores.mean(),  # Negative because of neg_mean_squared_error
                'cv_std': cv_scores.std(),
                'n_features': X_train.shape[1],
                'n_samples_train': len(X_train),
                'n_samples_test': len(X_test)
            }
        else:
            # Classification
            y_pred_proba = None
            try:
                y_pred_proba = model.predict_proba(X_test)
            except:
                pass
            
            metrics = {
                'model': model_name,
                'task': 'classification',
                'train_time': train_time,
                'test_accuracy': accuracy_score(y_test, y_pred),
                'test_f1': f1_score(y_test, y_pred, average='weighted'),
                'cv_scores': cv_scores.tolist(),
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'n_features': X_train.shape[1],
                'n_samples_train': len(X_train),
                'n_samples_test': len(X_test)
            }
            
            # Add AUC for binary classification
            if len(np.unique(self.y)) == 2 and y_pred_proba is not None:
                metrics['test_auc'] = roc_auc_score(y_test, y_pred_proba[:, 1])
        
        self.results[model_name] = metrics
        return metrics
    
    def _get_regressor(self, model_name: str):
        """Get regression model"""
        if model_name == 'random_forest':
            return RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        elif model_name == 'gradient_boosting':
            return GradientBoostingRegressor(n_estimators=100, random_state=42)
        elif model_name == 'linear':
            return LinearRegression()
        elif model_name == 'neural_network':
            return MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def _get_classifier(self, model_name: str):
        """Get classification model"""
        if model_name == 'random_forest':
            return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        elif model_name == 'gradient_boosting':
            return GradientBoostingClassifier(n_estimators=100, random_state=42)
        elif model_name == 'linear':
            return LogisticRegression(max_iter=1000, random_state=42)
        elif model_name == 'neural_network':
            return MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
        else:
            raise ValueError(f"Unknown model: {model_name}")
    
    def evaluate_all_models(self, cv_folds: int = 5) -> Dict:
        """Evaluate all available models"""
        models = ['random_forest', 'gradient_boosting', 'linear', 'neural_network']
        
        all_results = {}
        for model_name in models:
            try:
                result = self.evaluate_model(model_name, cv_folds=cv_folds)
                all_results[model_name] = result
                print(f"Completed: {model_name}")
            except Exception as e:
                print(f"Failed {model_name}: {str(e)}")
                all_results[model_name] = {'error': str(e)}
        
        return all_results
    
    def get_best_model(self) -> Tuple[str, Dict]:
        """Get best performing model"""
        if not self.results:
            return None, {}
        
        if self.task == 'regression':
            # Best = lowest cv_mean (RMSE)
            best_model = min(self.results.items(), key=lambda x: x[1].get('cv_mean', float('inf')))
        else:
            # Best = highest cv_mean (accuracy)
            best_model = max(self.results.items(), key=lambda x: x[1].get('cv_mean', 0))
        
        return best_model[0], best_model[1]
    
    def get_summary_report(self) -> str:
        """Generate text summary of all evaluations"""
        if not self.results:
            return "No models evaluated yet."
        
        report = []
        report.append("=" * 60)
        report.append("MODEL EVALUATION SUMMARY")
        report.append("=" * 60)
        report.append(f"Task: {self.task}")
        report.append(f"Target: {self.target_col}")
        report.append(f"Features: {self.X.shape[1]}")
        report.append(f"Samples: {len(self.df)}")
        report.append("")
        
        for model_name, metrics in self.results.items():
            if 'error' in metrics:
                report.append(f"{model_name}: ERROR - {metrics['error']}")
                continue
            
            report.append(f"Model: {model_name.upper()}")
            report.append("-" * 40)
            report.append(f"  Training Time: {metrics['train_time']:.3f}s")
            
            if self.task == 'regression':
                report.append(f"  Test RMSE: {metrics['test_rmse']:.4f}")
                report.append(f"  Test MAE: {metrics['test_mae']:.4f}")
                report.append(f"  Test R²: {metrics['test_r2']:.4f}")
                report.append(f"  CV RMSE: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
            else:
                report.append(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")
                report.append(f"  Test F1: {metrics['test_f1']:.4f}")
                if 'test_auc' in metrics:
                    report.append(f"  Test AUC: {metrics['test_auc']:.4f}")
                report.append(f"  CV Accuracy: {metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}")
            
            report.append("")
        
        best_name, best_metrics = self.get_best_model()
        if best_name:
            report.append("=" * 60)
            report.append(f"BEST MODEL: {best_name.upper()}")
            report.append("=" * 60)
        
        return "\n".join(report)
    
    def export_results(self, filepath: str):
        """Export results to JSON"""
        import json
        with open(filepath, 'w') as f:
            json.dump(self.results, f, indent=2)