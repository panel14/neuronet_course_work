import numpy as np
from typing import Dict, List, Optional, Tuple
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split, cross_validate
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import joblib
import os
import shap


class FusionClassifier:
    def __init__(self, model_path: Optional[str] = None):
        self.scaler = StandardScaler()
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
            eval_metric='logloss',
            reg_alpha=1.0,
            reg_lambda=1.0,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.2
        )
        self.optimal_threshold = 0.5
        self.is_trained = False
        self.model_path = model_path
        self.feature_names = []
        self.explainer = None
        
        if model_path: #and os.path.exists(model_path):
            print(f"Loading model from {model_path}")
            self.load(model_path)
            self.is_trained = True
    
    def fuse_features(self, morphology_features: Dict, 
                     graphology_features: Dict, 
                     video_features: Dict,
                     personality_type: Optional[str] = None) -> np.ndarray:
        feature_dict = {}
        feature_dict.update(morphology_features)
        feature_dict.update(graphology_features)
        feature_dict.update(video_features)
        
        if personality_type:
            personality_encoded = self._encode_personality(personality_type)
            feature_dict.update(personality_encoded)
        
        feature_names = sorted(feature_dict.keys())
        feature_vector = np.array([feature_dict[name] for name in feature_names])
        
        if not self.feature_names:
            self.feature_names = feature_names
        
        return feature_vector
    
    def _encode_personality(self, personality_type: str) -> Dict:
        encoding = {
            'choleric': [1, 0, 0, 0],
            'sanguine': [0, 1, 0, 0],
            'melancholic': [0, 0, 1, 0],
            'phlegmatic': [0, 0, 0, 1]
        }
        
        personality_lower = personality_type.lower()
        if personality_lower in encoding:
            return {
                'personality_choleric': encoding[personality_lower][0],
                'personality_sanguine': encoding[personality_lower][1],
                'personality_melancholic': encoding[personality_lower][2],
                'personality_phlegmatic': encoding[personality_lower][3]
            }
        else:
            return {
                'personality_choleric': 0.0,
                'personality_sanguine': 0.0,
                'personality_melancholic': 0.0,
                'personality_phlegmatic': 0.0
            }
    
    def train(self, feature_vectors: List[np.ndarray], labels: List[int],
              use_cross_validation: bool = True, test_size: float = 0.2) -> Dict:
        X = np.array(feature_vectors)
        y = np.array(labels)
        
        if X.shape[0] != len(labels):
            raise ValueError("Number of feature vectors must match number of labels")
        
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        
        unique_labels = np.unique(y)
        metrics = {}
        
        if len(unique_labels) < 2:
            print(f"  Warning: Only {len(unique_labels)} class found. Need at least 2 classes for training.")
            print(f"  Saving feature extractor only (no classifier trained).")
            self.scaler.fit(X)
            self.is_trained = False
            metrics['status'] = 'insufficient_classes'
            metrics['samples'] = len(y)
            metrics['unique_labels'] = len(unique_labels)
            if self.model_path:
                self.save(self.model_path)
            return metrics
        
        if len(y) < 4:
            print(f"  Warning: Only {len(y)} samples. Training without cross-validation and test split.")
            use_cross_validation = False
            test_size = 0.0
        
        if test_size > 0 and len(y) >= 4:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=test_size, 
                random_state=42, 
                stratify=y,
                shuffle=True
            )
            print(f"  Split: {len(X_train)} train samples, {len(X_test)} test samples")
        else:
            X_train, X_test, y_train, y_test = X, np.array([]), y, np.array([])
            print(f"  Using all {len(X_train)} samples for training (no test split)")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        class_counts = np.bincount(y_train)
        print(f"  Class distribution before oversampling: {dict(zip(range(len(class_counts)), class_counts))}")
        
        if len(class_counts) >= 2 and min(class_counts) < max(class_counts):
            try:
                smote = SMOTE(random_state=42, k_neighbors=min(5, min(class_counts) - 1))
                X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
                resampled_counts = np.bincount(y_train_resampled)
                print(f"  Class distribution after SMOTE: {dict(zip(range(len(resampled_counts)), resampled_counts))}")
                print(f"  Oversampled from {len(X_train_scaled)} to {len(X_train_resampled)} samples")
            except Exception as e:
                print(f"  Warning: SMOTE failed ({e}), using original data")
                X_train_resampled, y_train_resampled = X_train_scaled, y_train
        else:
            X_train_resampled, y_train_resampled = X_train_scaled, y_train
        
        class_counts_after = np.bincount(y_train_resampled)
        if len(class_counts_after) >= 2:
            scale_pos_weight = class_counts_after[0] / class_counts_after[1] if class_counts_after[1] > 0 else 1.0
            scale_pos_weight = max(scale_pos_weight, 2.0)
            self.model.set_params(scale_pos_weight=scale_pos_weight)
            print(f"  XGBoost scale_pos_weight set to {scale_pos_weight:.2f}")
        
        if len(X_test) > 0 and len(y_test) > 0:
            X_train_fit, X_train_val, y_train_fit, y_train_val = train_test_split(
                X_train_resampled, y_train_resampled,
                test_size=0.2,
                random_state=42,
                stratify=y_train_resampled,
                shuffle=True
            )
            try:
                self.model.fit(
                    X_train_fit, y_train_fit,
                    eval_set=[(X_train_val, y_train_val)],
                    verbose=False
                )
            except TypeError:
                self.model.fit(X_train_fit, y_train_fit)
            y_train_val_proba = self.model.predict_proba(X_train_val)[:, 1]
            self.optimal_threshold = self._find_optimal_threshold(y_train_val, y_train_val_proba)
            print(f"  Optimal threshold for F1: {self.optimal_threshold:.4f}")
            self.model.fit(X_train_resampled, y_train_resampled)
        else:
            self.model.fit(X_train_resampled, y_train_resampled)
            y_train_proba_temp = self.model.predict_proba(X_train_resampled)[:, 1]
            self.optimal_threshold = self._find_optimal_threshold(y_train_resampled, y_train_proba_temp)
            print(f"  Optimal threshold for F1: {self.optimal_threshold:.4f}")
        
        self.is_trained = True
        
        if use_cross_validation and len(y_train_resampled) >= 10:
            n_splits = min(5, len(y_train_resampled) // 2)
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            
            scoring = {
                'accuracy': 'accuracy',
                'precision': make_scorer(precision_score, average='binary', zero_division=0),
                'recall': make_scorer(recall_score, average='binary', zero_division=0),
                'f1': make_scorer(f1_score, average='binary', zero_division=0)
            }
            
            cv_results = cross_validate(
                self.model, X_train_resampled, y_train_resampled,
                cv=cv,
                scoring=scoring,
                return_train_score=False
            )
            
            metrics['cv_accuracy_mean'] = float(np.mean(cv_results['test_accuracy']))
            metrics['cv_accuracy_std'] = float(np.std(cv_results['test_accuracy']))
            metrics['cv_precision_mean'] = float(np.mean(cv_results['test_precision']))
            metrics['cv_precision_std'] = float(np.std(cv_results['test_precision']))
            metrics['cv_recall_mean'] = float(np.mean(cv_results['test_recall']))
            metrics['cv_recall_std'] = float(np.std(cv_results['test_recall']))
            metrics['cv_f1_mean'] = float(np.mean(cv_results['test_f1']))
            metrics['cv_f1_std'] = float(np.std(cv_results['test_f1']))
        
        y_train_pred = self.model.predict(X_train_resampled)
        y_train_proba = self.model.predict_proba(X_train_resampled) if hasattr(self.model, 'predict_proba') else None
        
        metrics['train_accuracy'] = float(accuracy_score(y_train_resampled, y_train_pred))
        metrics['train_precision'] = float(precision_score(y_train_resampled, y_train_pred, average='binary', zero_division=0))
        metrics['train_recall'] = float(recall_score(y_train_resampled, y_train_pred, average='binary', zero_division=0))
        metrics['train_f1'] = float(f1_score(y_train_resampled, y_train_pred, average='binary', zero_division=0))
        metrics['train_samples'] = len(y_train_resampled)
        
        if len(X_test) > 0:
            X_test_scaled = self.scaler.transform(X_test)
            y_test_proba = self.model.predict_proba(X_test_scaled) if hasattr(self.model, 'predict_proba') else None
            
            if y_test_proba is not None:
                y_test_pred_default = self.model.predict(X_test_scaled)
                y_test_pred_optimal = (y_test_proba[:, 1] >= self.optimal_threshold).astype(int)
                
                metrics['test_accuracy'] = float(accuracy_score(y_test, y_test_pred_optimal))
                metrics['test_precision'] = float(precision_score(y_test, y_test_pred_optimal, average='binary', zero_division=0))
                metrics['test_recall'] = float(recall_score(y_test, y_test_pred_optimal, average='binary', zero_division=0))
                metrics['test_f1'] = float(f1_score(y_test, y_test_pred_optimal, average='binary', zero_division=0))
                
                metrics['test_accuracy_default'] = float(accuracy_score(y_test, y_test_pred_default))
                metrics['test_precision_default'] = float(precision_score(y_test, y_test_pred_default, average='binary', zero_division=0))
                metrics['test_recall_default'] = float(recall_score(y_test, y_test_pred_default, average='binary', zero_division=0))
                metrics['test_f1_default'] = float(f1_score(y_test, y_test_pred_default, average='binary', zero_division=0))
                
                metrics['test_samples'] = len(y_test)
                metrics['y_pred'] = y_test_pred_optimal.tolist()
                metrics['y_pred_default'] = y_test_pred_default.tolist()
                metrics['y_true'] = y_test.tolist()
                metrics['y_proba'] = y_test_proba.tolist()
            else:
                y_test_pred = self.model.predict(X_test_scaled)
                metrics['test_accuracy'] = float(accuracy_score(y_test, y_test_pred))
                metrics['test_precision'] = float(precision_score(y_test, y_test_pred, average='binary', zero_division=0))
                metrics['test_recall'] = float(recall_score(y_test, y_test_pred, average='binary', zero_division=0))
                metrics['test_f1'] = float(f1_score(y_test, y_test_pred, average='binary', zero_division=0))
                metrics['test_samples'] = len(y_test)
                metrics['y_pred'] = y_test_pred.tolist()
                metrics['y_true'] = y_test.tolist()
        else:
            metrics['y_pred'] = y_train_pred.tolist()
            metrics['y_true'] = y_train_resampled.tolist()
            if y_train_proba is not None:
                metrics['y_proba'] = y_train_proba.tolist()
        
        metrics['samples'] = len(y)
        
        if self.model_path:
            self.save(self.model_path)
        
        return metrics
    
    def predict(self, feature_vector: np.ndarray, use_optimal_threshold: bool = True) -> Dict:
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        feature_vector = feature_vector.reshape(1, -1)
        feature_vector_scaled = self.scaler.transform(feature_vector)
        
        probabilities = self.model.predict_proba(feature_vector_scaled)[0]
        
        if use_optimal_threshold and len(probabilities) > 1:
            prediction = 1 if probabilities[1] >= self.optimal_threshold else 0
        else:
            prediction = self.model.predict(feature_vector_scaled)[0]
        
        confidence = max(probabilities) * 100
        
        result = {
            'prediction': int(prediction),
            'confidence': float(confidence),
            'probabilities': {
                'truth': float(probabilities[0]),
                'lie': float(probabilities[1]) if len(probabilities) > 1 else 0.0
            }
        }
        
        return result
    
    def predict_with_explanation(self, feature_vector: np.ndarray, 
                                morphology_features: Dict,
                                graphology_features: Dict,
                                video_features: Dict) -> Dict:
        prediction = self.predict(feature_vector)
        
        if self.explainer is None and self.is_trained:
            try:
                X_sample = self.scaler.transform(np.array([feature_vector]))
                self.explainer = shap.TreeExplainer(self.model)
            except:
                pass
        
        module_contributions = {
            'morphology': self._estimate_module_contribution(morphology_features),
            'graphology': self._estimate_module_contribution(graphology_features),
            'video': self._estimate_module_contribution(video_features)
        }
        
        prediction['module_contributions'] = module_contributions
        
        return prediction
    
    def _find_optimal_threshold(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        thresholds = np.arange(0.1, 0.9, 0.01)
        best_threshold = 0.5
        best_score = 0.0
        
        for threshold in thresholds:
            y_pred = (y_proba >= threshold).astype(int)
            recall = recall_score(y_true, y_pred, average='binary', zero_division=0)
            precision = precision_score(y_true, y_pred, average='binary', zero_division=0)
            
            if recall == 0:
                continue
            
            f2_score = (1 + 2**2) * (precision * recall) / (2**2 * precision + recall) if (2**2 * precision + recall) > 0 else 0
            
            if f2_score > best_score:
                best_score = f2_score
                best_threshold = threshold
        
        if best_score == 0.0:
            for threshold in np.arange(0.1, 0.5, 0.01):
                y_pred = (y_proba >= threshold).astype(int)
                recall = recall_score(y_true, y_pred, average='binary', zero_division=0)
                if recall > 0:
                    best_threshold = threshold
                    break
        
        return best_threshold
    
    def _estimate_module_contribution(self, features: Dict) -> float:
        if not features:
            return 0.0
        
        feature_values = np.array(list(features.values()))
        non_zero_features = np.sum(feature_values != 0)
        total_features = len(feature_values)
        
        if total_features == 0:
            return 0.0
        
        contribution = non_zero_features / total_features
        avg_magnitude = np.mean(np.abs(feature_values))
        
        return float(contribution * avg_magnitude)
    
    def evaluate(self, feature_vectors: List[np.ndarray], labels: List[int]) -> Dict:
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        X = np.array(feature_vectors)
        y = np.array(labels)
        
        X_scaled = self.scaler.transform(X)
        y_pred = self.model.predict(X_scaled)
        y_proba = self.model.predict_proba(X_scaled)
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
        
        metrics = {
            'accuracy': float(accuracy_score(y, y_pred)),
            'precision': float(precision_score(y, y_pred, average='binary', zero_division=0)),
            'recall': float(recall_score(y, y_pred, average='binary', zero_division=0)),
            'f1_score': float(f1_score(y, y_pred, average='binary', zero_division=0)),
            'confusion_matrix': confusion_matrix(y, y_pred).tolist()
        }
        
        return metrics
    
    def save(self, model_path: str):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'is_trained': self.is_trained,
            'feature_names': self.feature_names,
            'optimal_threshold': self.optimal_threshold
        }, model_path)
    
    def load(self, model_path: str):
        data = joblib.load(model_path)
        self.model = data['model']
        self.scaler = data['scaler']
        self.is_trained = data['is_trained']
        self.feature_names = data.get('feature_names', [])
        self.optimal_threshold = data.get('optimal_threshold', 0.5)

