import sys
import warnings
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

warnings.filterwarnings('ignore', category=RuntimeWarning, module='navec')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='slovnet')
warnings.filterwarnings('ignore', message='Mean of empty slice')
warnings.filterwarnings('ignore', message='invalid value encountered in scalar divide')

from src.utils.data_loader import DataLoader
from src.utils.results_manager import ResultsManager
from src.morphology.features import MorphologyFeatureExtractor
from src.graphology.features import GraphologyFeatureExtractor
from src.video.model import VideoModel
from src.fusion.classifier import FusionClassifier
import numpy as np
from tqdm import tqdm


def aggregate_features(features_list: list) -> dict:
    if not features_list:
        return {}
    
    aggregated = {}
    all_keys = set()
    for f in features_list:
        all_keys.update(f.keys())
    
    for key in all_keys:
        values = [f.get(key) for f in features_list if key in f and f[key] is not None]
        if not values:
            aggregated[key] = 0.0
        elif isinstance(values[0], (int, float)):
            if len(values) > 0:
                aggregated[key] = np.mean(values)
            else:
                aggregated[key] = 0.0
        else:
            aggregated[key] = values[0]
    
    return aggregated


def train_fusion_model(metadata_path: str, data_dir: str = "data/raw", 
                      model_save_path: str = "data/models/fusion_model.pkl",
                      use_cache: bool = True, run_name: str = None):
    print("Loading data...")
    loader = DataLoader(data_dir)
    metadata = loader.load_metadata(metadata_path)
    
    results_manager = ResultsManager()
    run_id = results_manager.start_run(run_name)
    print(f"Run ID: {run_id}")
    
    print("Initializing feature extractors...")
    morphology_extractor = MorphologyFeatureExtractor()
    graphology_extractor = GraphologyFeatureExtractor()
    video_model = VideoModel()
    
    from src.video.motion import MotionAnalyzer
    motion_analyzer = MotionAnalyzer()
    
    print("Extracting features...")
    feature_vectors = []
    labels = []
    sample_ids = []
    
    for idx, row in tqdm(metadata.iterrows(), total=len(metadata)):
        try:
            sample_id = row['id']
            
            segments = loader.load_video_segments(sample_id)
            
            if not segments:
                print(f"\n  [{sample_id}] No video segments found")
                continue
            
            print(f"\n  [{sample_id}] Processing {len(segments)} video segments...")
            
            for segment in segments:
                segment_id = segment['segment_id']
                
                if use_cache:
                    cached = results_manager.get_cached_features(segment_id)
                    if cached:
                        print(f"    [{segment_id}] Using cached features")
                        features = cached['features']
                        feature_vectors.append(np.array(features['fused']))
                        labels.append(features['label'])
                        sample_ids.append(segment_id)
                        continue
                
                text_content = segment.get('text_content')
                image = segment.get('image')
                video_path = segment.get('video_path')
                timecodes = segment.get('video_segment', {}).get('timecodes', [])
                
                if not text_content:
                    print(f"    [{segment_id}] No text found, skipping")
                    continue
                
                if image is None:
                    print(f"    [{segment_id}] No image found, skipping")
                    continue
                
                print(f"    [{segment_id}] Processing segment (label: {'lie' if segment['label'] == 1 else 'truth'})...")
                
                morphology_features = morphology_extractor.extract_all_features(text_content)
                
                graphology_features = graphology_extractor.extract_all_features(image)
                
                video_features = {}
                if video_path and timecodes:
                    try:
                        start_sec = timecodes[0].get('start_sec', 0)
                        end_sec = timecodes[-1].get('end_sec', None)
                        frames_data = video_model.pose_estimator.process_video_segment(
                            video_path, start_sec, end_sec
                        )
                        if frames_data:
                            video_features = motion_analyzer.analyze_motion(frames_data)
                    except Exception as e:
                        print(f"      Error processing video segment: {e}")
                        video_features = {}
                
                classifier = FusionClassifier()
                fused = classifier.fuse_features(
                    morphology_features,
                    graphology_features,
                    video_features,
                    segment.get('personality_type')
                )
                
                results_manager.save_features(segment_id, {
                    'morphology': morphology_features,
                    'graphology': graphology_features,
                    'video': video_features,
                    'fused': fused.tolist(),
                    'label': segment['label']
                }, metadata={
                    'author_name': segment.get('author_name', ''),
                    'personality_type': segment.get('personality_type', ''),
                    'json_filename': segment.get('json_filename', '')
                })
                
                feature_vectors.append(fused)
                labels.append(segment['label'])
                sample_ids.append(segment_id)
            
        except Exception as e:
            print(f"Error processing sample {row['id']}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    video_model.release()
    
    if len(feature_vectors) == 0:
        print("No valid samples found!")
        return
    
    results_manager.save_training_data(run_id, feature_vectors, labels, sample_ids)
    
    print(f"\nTraining on {len(feature_vectors)} samples...")
    classifier = FusionClassifier(model_path=model_save_path)
    metrics = classifier.train(feature_vectors, labels, use_cross_validation=True)
    
    results_manager.save_run_results(run_id, {
        'metrics': metrics,
        'num_samples': len(feature_vectors),
        'sample_ids': sample_ids,
        'model_path': model_save_path
    })
    
    print("\nTraining metrics:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    print(f"\nModel saved to {model_save_path}")
    print(f"Results saved to data/results/runs/{run_id}/")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train fusion model")
    parser.add_argument("--metadata", type=str, required=True,
                       help="Path to metadata CSV or JSON file")
    parser.add_argument("--data-dir", type=str, default="data/raw",
                       help="Directory with raw data")
    parser.add_argument("--model-path", type=str, default="data/models/fusion_model.pkl",
                       help="Path to save trained model")
    parser.add_argument("--no-cache", action="store_true",
                       help="Disable feature caching (reprocess all)")
    parser.add_argument("--run-name", type=str, default=None,
                       help="Custom name for this run")
    
    args = parser.parse_args()
    train_fusion_model(args.metadata, args.data_dir, args.model_path,
                      use_cache=not args.no_cache, run_name=args.run_name)

