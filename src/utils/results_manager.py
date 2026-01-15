import json
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import hashlib


class ResultsManager:
    def __init__(self, results_dir: str = "data/results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        self.features_dir = self.results_dir / "features"
        self.features_dir.mkdir(exist_ok=True)
        
        self.runs_dir = self.results_dir / "runs"
        self.runs_dir.mkdir(exist_ok=True)
        
        self.cache_file = self.results_dir / "cache_index.json"
        self.cache = self._load_cache()
    
    def _load_cache(self) -> Dict:
        if self.cache_file.exists():
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def _save_cache(self):
        with open(self.cache_file, 'w', encoding='utf-8') as f:
            json.dump(self.cache, f, ensure_ascii=False, indent=2)
    
    def _get_sample_hash(self, sample_id: str, file_paths: List[str]) -> str:
        content = sample_id + "|" + "|".join(sorted(file_paths))
        return hashlib.md5(content.encode()).hexdigest()[:16]
    
    def get_cached_features(self, sample_id: str, file_paths: List[str] = None) -> Optional[Dict]:
        cache_key = sample_id
        if cache_key in self.cache:
            features_file = self.features_dir / f"{sample_id}.pkl"
            if features_file.exists():
                with open(features_file, 'rb') as f:
                    return pickle.load(f)
        return None
    
    def save_features(self, sample_id: str, features: Dict, metadata: Dict = None):
        features_file = self.features_dir / f"{sample_id}.pkl"
        
        data = {
            'sample_id': sample_id,
            'features': features,
            'metadata': metadata or {},
            'timestamp': datetime.now().isoformat()
        }
        
        with open(features_file, 'wb') as f:
            pickle.dump(data, f)
        
        self.cache[sample_id] = {
            'file': str(features_file),
            'timestamp': data['timestamp']
        }
        self._save_cache()
    
    def start_run(self, run_name: str = None) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = run_name or f"run_{timestamp}"
        
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(exist_ok=True)
        
        return run_id
    
    def save_run_results(self, run_id: str, results: Dict):
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(exist_ok=True)
        
        results_file = run_dir / "results.json"
        
        serializable = {}
        for key, value in results.items():
            if isinstance(value, np.ndarray):
                serializable[key] = value.tolist()
            elif isinstance(value, (np.int64, np.float64)):
                serializable[key] = float(value)
            else:
                serializable[key] = value
        
        serializable['timestamp'] = datetime.now().isoformat()
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
    
    def save_training_data(self, run_id: str, feature_vectors: List, labels: List, sample_ids: List):
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(exist_ok=True)
        
        data = {
            'feature_vectors': [fv.tolist() if isinstance(fv, np.ndarray) else fv for fv in feature_vectors],
            'labels': labels,
            'sample_ids': sample_ids,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(run_dir / "training_data.pkl", 'wb') as f:
            pickle.dump(data, f)
    
    def load_training_data(self, run_id: str) -> Optional[Dict]:
        run_dir = self.runs_dir / run_id
        data_file = run_dir / "training_data.pkl"
        
        if data_file.exists():
            with open(data_file, 'rb') as f:
                return pickle.load(f)
        return None
    
    def get_all_runs(self) -> List[Dict]:
        runs = []
        for run_dir in self.runs_dir.iterdir():
            if run_dir.is_dir():
                results_file = run_dir / "results.json"
                if results_file.exists():
                    with open(results_file, 'r', encoding='utf-8') as f:
                        results = json.load(f)
                    runs.append({
                        'run_id': run_dir.name,
                        'results': results
                    })
        return sorted(runs, key=lambda x: x['results'].get('timestamp', ''), reverse=True)
    
    def export_features_to_csv(self, output_path: str = None):
        output_path = output_path or str(self.results_dir / "all_features.csv")
        
        all_data = []
        for pkl_file in self.features_dir.glob("*.pkl"):
            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)
            
            row = {'sample_id': data['sample_id']}
            row.update(data.get('metadata', {}))
            
            features = data.get('features', {})
            for key, value in features.items():
                if isinstance(value, (int, float)):
                    row[f"feat_{key}"] = value
            
            all_data.append(row)
        
        if all_data:
            df = pd.DataFrame(all_data)
            df.to_csv(output_path, index=False, encoding='utf-8')
            return output_path
        return None
    
    def clear_cache(self, sample_id: str = None):
        if sample_id:
            if sample_id in self.cache:
                del self.cache[sample_id]
                features_file = self.features_dir / f"{sample_id}.pkl"
                if features_file.exists():
                    features_file.unlink()
                self._save_cache()
        else:
            self.cache = {}
            for f in self.features_dir.glob("*.pkl"):
                f.unlink()
            self._save_cache()
