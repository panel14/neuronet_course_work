import cv2
import numpy as np
from typing import List, Tuple, Dict
from scipy import ndimage


class GraphologyPreprocessor:
    def __init__(self):
        pass
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return binary
    
    def extract_lines(self, binary_image: np.ndarray) -> List[Dict]:
        h, w = binary_image.shape
        horizontal_projection = np.sum(binary_image, axis=1)
        
        if len(horizontal_projection) == 0:
            return []
        
        threshold = np.mean(horizontal_projection) * 0.3
        line_regions = []
        in_line = False
        start = 0
        
        for i, proj_val in enumerate(horizontal_projection):
            if proj_val > threshold and not in_line:
                start = i
                in_line = True
            elif proj_val <= threshold and in_line:
                end = i
                if end - start > 10:
                    line_regions.append({
                        'y_start': start,
                        'y_end': end,
                        'height': end - start
                    })
                in_line = False
        
        if in_line:
            line_regions.append({
                'y_start': start,
                'y_end': h - 1,
                'height': h - 1 - start
            })
        
        lines = []
        for region in line_regions:
            if region['height'] <= 0:
                continue
            line_img = binary_image[region['y_start']:region['y_end'], :]
            if line_img.size == 0 or line_img.shape[0] == 0:
                continue
            lines.append({
                'image': line_img,
                'y_start': region['y_start'],
                'y_end': region['y_end'],
                'height': region['height']
            })
        
        return lines
    
    def extract_words(self, line_image: np.ndarray) -> List[Dict]:
        h, w = line_image.shape
        vertical_projection = np.sum(line_image, axis=0)
        
        if len(vertical_projection) == 0:
            return []
        
        threshold = np.mean(vertical_projection) * 0.2
        word_regions = []
        in_word = False
        start = 0
        
        for i, proj_val in enumerate(vertical_projection):
            if proj_val > threshold and not in_word:
                start = i
                in_word = True
            elif proj_val <= threshold and in_word:
                end = i
                if end - start > 5:
                    word_regions.append({
                        'x_start': start,
                        'x_end': end,
                        'width': end - start
                    })
                in_word = False
        
        if in_word:
            word_regions.append({
                'x_start': start,
                'x_end': w - 1,
                'width': w - 1 - start
            })
        
        words = []
        for region in word_regions:
            if region['width'] <= 0:
                continue
            word_img = line_image[:, region['x_start']:region['x_end']]
            if word_img.size == 0 or word_img.shape[1] == 0:
                continue
            words.append({
                'image': word_img,
                'x_start': region['x_start'],
                'x_end': region['x_end'],
                'width': region['width']
            })
        
        return words
    
    def extract_characters(self, word_image: np.ndarray) -> List[Dict]:
        h, w = word_image.shape
        vertical_projection = np.sum(word_image, axis=0)
        
        if len(vertical_projection) == 0:
            return []
        
        threshold = np.mean(vertical_projection) * 0.3
        char_regions = []
        in_char = False
        start = 0
        
        for i, proj_val in enumerate(vertical_projection):
            if proj_val > threshold and not in_char:
                start = i
                in_char = True
            elif proj_val <= threshold and in_char:
                end = i
                if end - start > 2:
                    char_regions.append({
                        'x_start': start,
                        'x_end': end,
                        'width': end - start
                    })
                in_char = False
        
        if in_char:
            char_regions.append({
                'x_start': start,
                'x_end': w - 1,
                'width': w - 1 - start
            })
        
        chars = []
        for region in char_regions:
            if region['width'] <= 0:
                continue
            char_img = word_image[:, region['x_start']:region['x_end']]
            if char_img.size == 0 or char_img.shape[1] == 0:
                continue
            chars.append({
                'image': char_img,
                'x_start': region['x_start'],
                'x_end': region['x_end'],
                'width': region['width']
            })
        
        return chars
    
    def get_line_baseline(self, line_image: np.ndarray) -> float:
        h, w = line_image.shape
        
        if h == 0 or w == 0:
            return 0.0
        
        if np.sum(line_image) == 0:
            return float(h) / 2.0
        
        reversed_image = line_image[::-1, :]
        if reversed_image.size == 0 or reversed_image.shape[0] == 0:
            return float(h) / 2.0
        
        bottom_pixels = []
        for col_idx in range(w):
            col = reversed_image[:, col_idx]
            if len(col) > 0 and np.sum(col) > 0:
                max_idx = np.argmax(col)
                if col[max_idx] > 0:
                    bottom_pixels.append(max_idx)
        
        if len(bottom_pixels) == 0:
            return float(h) / 2.0
        
        baseline_y = h - np.median(bottom_pixels)
        return baseline_y

