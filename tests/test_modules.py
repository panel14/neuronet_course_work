import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import cv2
from src.morphology.features import MorphologyFeatureExtractor
from src.graphology.features import GraphologyFeatureExtractor
from src.fusion.classifier import FusionClassifier


def test_morphology_module():
    print("Testing morphology module...")
    extractor = MorphologyFeatureExtractor()
    
    test_text = "Я очень люблю программирование. Это мое хобби. Я занимаюсь этим уже много лет."
    features = extractor.extract_all_features(test_text)
    
    assert len(features) > 0
    print(f"✓ Morphology features extracted: {len(features)} features")
    return features


def test_graphology_module():
    print("Testing graphology module...")
    extractor = GraphologyFeatureExtractor()
    
    test_image = np.ones((200, 400, 3), dtype=np.uint8) * 255
    cv2.putText(test_image, "Test text", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    features = extractor.extract_all_features(test_image)
    
    assert len(features) > 0
    print(f"✓ Graphology features extracted: {len(features)} features")
    return features


def test_fusion_classifier():
    print("Testing fusion classifier...")
    classifier = FusionClassifier()
    
    morphology_features = {
        'noun_ratio': 0.3,
        'verb_ratio': 0.2,
        'avg_sentence_length': 10.5
    }
    
    graphology_features = {
        'avg_slant': 15.0,
        'avg_char_height': 20.0,
        'pressure_intensity': 0.8
    }
    
    video_features = {
        'hand_speed_mean': 50.0,
        'hand_tremor': 0.1,
        'head_movement_amplitude': 5.0
    }
    
    fused = classifier.fuse_features(
        morphology_features,
        graphology_features,
        video_features
    )
    
    assert len(fused) > 0
    print(f"✓ Features fused: {len(fused)} total features")
    return fused


def run_all_tests():
    print("=" * 50)
    print("Running module tests...")
    print("=" * 50)
    
    try:
        morphology_features = test_morphology_module()
        graphology_features = test_graphology_module()
        fused_features = test_fusion_classifier()
        
        print("=" * 50)
        print("✓ All tests passed!")
        print("=" * 50)
        return True
    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    run_all_tests()

