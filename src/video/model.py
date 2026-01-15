import numpy as np
from typing import Dict, List
from .pose import PoseEstimator
from .motion import MotionAnalyzer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os


class VideoModel:
    def __init__(self, model_path: str = None):
        self.pose_estimator = PoseEstimator()
        self.motion_analyzer = MotionAnalyzer()
        self.scaler = StandardScaler()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        self.is_trained = False
        self.model_path = model_path
        
        if model_path and os.path.exists(model_path):
            self.load(model_path)
    
    def extract_features(self, video_path: str) -> np.ndarray:
        frames_data = self.pose_estimator.process_video(video_path)
        features_dict = self.motion_analyzer.analyze_motion(frames_data)
        feature_names = sorted(features_dict.keys())
        feature_vector = np.array([features_dict[name] for name in feature_names])
        return feature_vector, feature_names
    
    def train(self, video_paths: List[str], labels: List[int]):
        feature_vectors = []
        feature_names = None
        
        for video_path in video_paths:
            features, names = self.extract_features(video_path)
            if feature_names is None:
                feature_names = names
            feature_vectors.append(features)
        
        X = np.array(feature_vectors)
        y = np.array(labels)
        
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
        
        if self.model_path:
            self.save(self.model_path)
    
    def predict(self, video_path: str) -> Dict:
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        features, _ = self.extract_features(video_path)
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        prediction = self.model.predict(features_scaled)[0]
        probabilities = self.model.predict_proba(features_scaled)[0]
        confidence = max(probabilities) * 100
        
        return {
            'prediction': int(prediction),
            'confidence': float(confidence),
            'probabilities': {
                'truth': float(probabilities[0]),
                'lie': float(probabilities[1]) if len(probabilities) > 1 else 0.0
            }
        }
    
    def predict_batch(self, video_paths: List[str]) -> List[Dict]:
        return [self.predict(video_path) for video_path in video_paths]
    
    def save(self, model_path: str):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'is_trained': self.is_trained
        }, model_path)
    
    def load(self, model_path: str):
        data = joblib.load(model_path)
        self.model = data['model']
        self.scaler = data['scaler']
        self.is_trained = data['is_trained']
    
    def release(self):
        self.pose_estimator.release()

