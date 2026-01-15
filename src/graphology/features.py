import cv2
import numpy as np
from typing import Dict, List
from scipy import stats
from .preprocessing import GraphologyPreprocessor


class GraphologyFeatureExtractor:
    def __init__(self):
        self.preprocessor = GraphologyPreprocessor()
    
    def extract_all_features(self, image: np.ndarray) -> Dict[str, float]:
        binary = self.preprocessor.preprocess_image(image)
        lines = self.preprocessor.extract_lines(binary)
        
        if len(lines) == 0:
            return self._get_empty_features()
        
        features = {}
        
        features.update(self._extract_slant_features(binary, lines))
        features.update(self._extract_size_features(lines))
        features.update(self._extract_pressure_features(binary))
        features.update(self._extract_spacing_features(lines))
        features.update(self._extract_line_straightness_features(lines))
        features.update(self._extract_connectivity_features(binary, lines))
        
        return features
    
    def _get_empty_features(self) -> Dict[str, float]:
        return {
            'avg_slant': 0.0,
            'slant_std': 0.0,
            'avg_char_height': 0.0,
            'char_height_std': 0.0,
            'avg_char_width': 0.0,
            'char_width_std': 0.0,
            'pressure_intensity': 0.0,
            'pressure_variance': 0.0,
            'avg_letter_spacing': 0.0,
            'avg_word_spacing': 0.0,
            'line_straightness': 0.0,
            'line_straightness_std': 0.0,
            'connectivity_ratio': 0.0
        }
    
    def _extract_slant_features(self, binary: np.ndarray, lines: List[Dict]) -> Dict[str, float]:
        slants = []
        
        for line_info in lines:
            line_img = line_info['image']
            edges = cv2.Canny(line_img, 50, 150)
            
            lines_hough = cv2.HoughLines(edges, 1, np.pi / 180, threshold=50)
            
            if lines_hough is not None:
                angles = []
                for line in lines_hough[:10]:
                    rho, theta = line[0]
                    angle_deg = np.degrees(theta) - 90
                    if -45 <= angle_deg <= 45:
                        angles.append(angle_deg)
                
                if angles:
                    avg_angle = np.mean(angles)
                    slants.append(avg_angle)
        
        if len(slants) == 0:
            return {'avg_slant': 0.0, 'slant_std': 0.0}
        
        return {
            'avg_slant': np.mean(slants),
            'slant_std': np.std(slants) if len(slants) > 1 else 0.0
        }
    
    def _extract_size_features(self, lines: List[Dict]) -> Dict[str, float]:
        char_heights = []
        char_widths = []
        
        for line_info in lines:
            line_img = line_info['image']
            words = self.preprocessor.extract_words(line_img)
            
            for word_info in words:
                word_img = word_info['image']
                chars = self.preprocessor.extract_characters(word_img)
                
                for char_info in chars:
                    char_img = char_info['image']
                    h, w = char_img.shape
                    
                    if h > 0 and w > 0:
                        char_heights.append(h)
                        char_widths.append(w)
        
        if len(char_heights) == 0:
            return {
                'avg_char_height': 0.0,
                'char_height_std': 0.0,
                'avg_char_width': 0.0,
                'char_width_std': 0.0
            }
        
        return {
            'avg_char_height': np.mean(char_heights),
            'char_height_std': np.std(char_heights) if len(char_heights) > 1 else 0.0,
            'avg_char_width': np.mean(char_widths),
            'char_width_std': np.std(char_widths) if len(char_widths) > 1 else 0.0
        }
    
    def _extract_pressure_features(self, binary: np.ndarray) -> Dict[str, float]:
        if binary.dtype != np.uint8:
            binary = (binary * 255).astype(np.uint8)
        
        intensity_values = binary[binary > 0]
        
        if len(intensity_values) == 0:
            return {
                'pressure_intensity': 0.0,
                'pressure_variance': 0.0
            }
        
        return {
            'pressure_intensity': np.mean(intensity_values) / 255.0,
            'pressure_variance': np.var(intensity_values) / (255.0 ** 2)
        }
    
    def _extract_spacing_features(self, lines: List[Dict]) -> Dict[str, float]:
        letter_spacings = []
        word_spacings = []
        
        for line_info in lines:
            line_img = line_info['image']
            words = self.preprocessor.extract_words(line_img)
            
            for i, word_info in enumerate(words):
                word_img = word_info['image']
                chars = self.preprocessor.extract_characters(word_img)
                
                for j in range(len(chars) - 1):
                    spacing = chars[j + 1]['x_start'] - chars[j]['x_end']
                    letter_spacings.append(spacing)
                
                if i < len(words) - 1:
                    spacing = words[i + 1]['x_start'] - words[i]['x_end']
                    word_spacings.append(spacing)
        
        return {
            'avg_letter_spacing': np.mean(letter_spacings) if letter_spacings else 0.0,
            'avg_word_spacing': np.mean(word_spacings) if word_spacings else 0.0
        }
    
    def _extract_line_straightness_features(self, lines: List[Dict]) -> Dict[str, float]:
        straightness_scores = []
        
        for line_info in lines:
            line_img = line_info['image']
            h, w = line_img.shape
            
            baseline_y = self.preprocessor.get_line_baseline(line_img)
            
            top_pixels = []
            for x in range(w):
                col = line_img[:, x]
                top_idx = np.argmax(col)
                if col[top_idx] > 0:
                    top_pixels.append(top_idx)
            
            if len(top_pixels) > 1:
                deviations = [abs(y - baseline_y) for y in top_pixels]
                if len(deviations) > 0:
                    avg_deviation = np.mean(deviations)
                    max_deviation = max(deviations) if deviations else 0
                    straightness = 1.0 / (1.0 + avg_deviation / h) if h > 0 else 0.0
                    straightness_scores.append(straightness)
        
        if len(straightness_scores) == 0:
            return {
                'line_straightness': 0.0,
                'line_straightness_std': 0.0
            }
        
        return {
            'line_straightness': np.mean(straightness_scores),
            'line_straightness_std': np.std(straightness_scores) if len(straightness_scores) > 1 else 0.0
        }
    
    def _extract_connectivity_features(self, binary: np.ndarray, lines: List[Dict]) -> Dict[str, float]:
        total_pixels = binary.size
        connected_pixels = np.sum(binary > 0)
        
        if total_pixels == 0:
            return {'connectivity_ratio': 0.0}
        
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(binary, kernel, iterations=1)
        connected_components = cv2.connectedComponentsWithStats(dilated, connectivity=8)
        num_components = connected_components[0] - 1
        
        connectivity_ratio = connected_pixels / total_pixels if total_pixels > 0 else 0.0
        
        return {
            'connectivity_ratio': connectivity_ratio
        }

