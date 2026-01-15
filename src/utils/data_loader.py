import pandas as pd
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


class DataLoader:
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.metadata = None
        
    def load_metadata(self, metadata_path: str) -> pd.DataFrame:
        if metadata_path.endswith('.csv'):
            self.metadata = pd.read_csv(metadata_path)
        elif metadata_path.endswith('.json'):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.metadata = pd.DataFrame(data)
        else:
            raise ValueError("Metadata must be CSV or JSON")
        return self.metadata
    
    def _find_files(self, folder: Path, extensions: List[str]) -> List[Path]:
        files = []
        if folder.exists():
            for ext in extensions:
                files.extend(folder.glob(f"*.{ext}"))
                files.extend(folder.glob(f"*.{ext.upper()}"))
        return sorted(files)
    
    def _extract_file_number(self, filename: str) -> Optional[str]:
        match = re.match(r'^(\d+)_', filename)
        if match:
            return match.group(1)
        return None
    
    def load_video_segments(self, sample_id: str) -> List[Dict]:
        if self.metadata is None:
            raise ValueError("Metadata not loaded. Call load_metadata() first")
        
        sample = self.metadata[self.metadata['id'] == sample_id].iloc[0]
        author_dir = self.data_dir / str(sample_id)
        
        segments = []
        
        videos_dir = author_dir / 'videos'
        if not videos_dir.exists():
            videos_dir = author_dir / 'video'
        
        video_files = self._find_files(videos_dir, ['mp4', 'avi', 'mov', 'mkv'])
        video_path = str(video_files[0]) if video_files else None
        
        if not video_path:
            return segments
        
        json_files = self._find_files(videos_dir, ['json'])
        
        images_dir = author_dir / 'images'
        if not images_dir.exists():
            images_dir = author_dir / 'image'
        
        texts_dir = author_dir / 'texts'
        if not texts_dir.exists():
            texts_dir = author_dir / 'text'
        
        all_image_files = self._find_files(images_dir, ['jpg', 'jpeg', 'png', 'bmp'])
        all_text_files = self._find_files(texts_dir, ['txt'])
        
        for json_path in json_files:
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
                
                json_filename = json_path.name
                file_number = self._extract_file_number(json_filename)
                
                label_str = json_data.get('label', '').lower()
                if label_str == 'truth':
                    label = 0
                elif label_str == 'lie':
                    label = 1
                else:
                    continue
                
                timecodes = json_data.get('timecodes', [])
                
                segment = {
                    'segment_id': f"{sample_id}_{json_path.stem}",
                    'author_id': sample_id,
                    'json_path': str(json_path),
                    'json_filename': json_filename,
                    'file_number': file_number,
                    'label': label,
                    'video_path': video_path,
                    'video_segment': {
                        'timecodes': timecodes,
                        'label': label_str
                    },
                    'personality_type': sample.get('personality_type', None),
                    'author_name': sample.get('author_name', ''),
                    'birth_year': sample.get('birth_year', None),
                    'isu_number': sample.get('isu_number', ''),
                }
                
                text_path = None
                text_content = None
                image_path = None
                image = None
                
                if file_number:
                    for txt_file in all_text_files:
                        if txt_file.stem.startswith(f"{file_number}_"):
                            text_path = str(txt_file)
                            with open(txt_file, 'r', encoding='utf-8') as f:
                                text_content = f.read()
                            break
                    
                    for img_file in all_image_files:
                        if img_file.stem.startswith(f"{file_number}_"):
                            image_path = str(img_file)
                            img_array = np.fromfile(str(img_file), dtype=np.uint8)
                            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                            if img is not None:
                                image = img
                            break
                
                if 'sheet' in json_data:
                    sheet_data = json_data.get('sheet', {})
                    if 'text_path' in sheet_data and not text_content:
                        sheet_text_path = videos_dir / sheet_data['text_path']
                        if sheet_text_path.exists():
                            text_path = str(sheet_text_path)
                            with open(sheet_text_path, 'r', encoding='utf-8') as f:
                                text_content = f.read()
                    
                    if 'scan_path' in sheet_data and image is None:
                        sheet_scan_path = videos_dir / sheet_data['scan_path']
                        if sheet_scan_path.exists():
                            image_path = str(sheet_scan_path)
                            img_array = np.fromfile(str(sheet_scan_path), dtype=np.uint8)
                            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                            if img is not None:
                                image = img
                
                if not text_content and all_text_files:
                    with open(all_text_files[0], 'r', encoding='utf-8') as f:
                        text_content = f.read()
                
                if image is None and all_image_files:
                    img_array = np.fromfile(str(all_image_files[0]), dtype=np.uint8)
                    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                    if img is not None:
                        image = img
                
                segment['text_path'] = text_path
                segment['text_content'] = text_content
                segment['image_path'] = image_path
                segment['image'] = image
                
                segments.append(segment)
                
            except Exception as e:
                print(f"Error loading segment from {json_path}: {e}")
                continue
        
        return segments
    
    def load_sample(self, sample_id: str) -> Dict:
        if self.metadata is None:
            raise ValueError("Metadata not loaded. Call load_metadata() first")
        
        sample = self.metadata[self.metadata['id'] == sample_id].iloc[0]
        author_dir = self.data_dir / str(sample_id)
        
        metadata_label = sample.get('label', None)
        if metadata_label is not None:
            try:
                metadata_label = int(metadata_label)
            except (ValueError, TypeError):
                metadata_label = None
        
        result = {
            'id': sample_id,
            'author_name': sample.get('author_name', ''),
            'birth_year': sample.get('birth_year', None),
            'isu_number': sample.get('isu_number', ''),
            'personality_type': sample.get('personality_type', None),
            'label': metadata_label
        }
        
        images_dir = author_dir / 'images'
        if not images_dir.exists():
            images_dir = author_dir / 'image'
        image_files = self._find_files(images_dir, ['jpg', 'jpeg', 'png', 'bmp'])
        result['handwritten_images'] = []
        result['handwritten_image_paths'] = []
        for img_path in image_files:
            img_array = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img is not None:
                result['handwritten_images'].append(img)
                result['handwritten_image_paths'].append(str(img_path))
        
        texts_dir = author_dir / 'texts'
        if not texts_dir.exists():
            texts_dir = author_dir / 'text'
        text_files = self._find_files(texts_dir, ['txt'])
        result['digitized_texts'] = []
        for txt_path in text_files:
            with open(txt_path, 'r', encoding='utf-8') as f:
                result['digitized_texts'].append(f.read())
        
        videos_dir = author_dir / 'videos'
        if not videos_dir.exists():
            videos_dir = author_dir / 'video'
        
        video_files = self._find_files(videos_dir, ['mp4', 'avi', 'mov', 'mkv'])
        json_files = self._find_files(videos_dir, ['json'])
        
        result['video_path'] = str(video_files[0]) if video_files else None
        
        result['video_annotations'] = []
        video_labels = []
        for json_path in json_files:
            with open(json_path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
                label_str = raw.get('label', '').lower()
                annotation = {
                    'label': label_str,
                    'timecodes': raw.get('timecodes', [])
                }
                result['video_annotations'].append(annotation)
                if label_str:
                    video_labels.append(label_str)
        
        if video_labels:
            lie_count = video_labels.count('lie')
            truth_count = video_labels.count('truth')
            if lie_count > truth_count:
                result['label'] = 1
            else:
                result['label'] = 0
        elif result['label'] is None:
            result['label'] = 0
        else:
            result['label'] = int(result['label'])
        
        return result
    
    def load_all_samples(self) -> List[Dict]:
        if self.metadata is None:
            raise ValueError("Metadata not loaded. Call load_metadata() first")
        
        samples = []
        for sample_id in self.metadata['id']:
            try:
                sample = self.load_sample(sample_id)
                samples.append(sample)
            except Exception as e:
                print(f"Error loading sample {sample_id}: {e}")
                continue
        
        return samples
    
    def save_sample(self, sample: Dict, output_dir: str = "data/processed"):
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        sample_id = sample['id']
        sample_dir = output_path / sample_id
        sample_dir.mkdir(exist_ok=True)
        
        images_dir = sample_dir / 'images'
        images_dir.mkdir(exist_ok=True)
        for i, img in enumerate(sample.get('handwritten_images', [])):
            if img is not None:
                img_path = str(images_dir / f'{i+1}.png')
                is_success, im_buf_arr = cv2.imencode(".png", img)
                if is_success:
                    im_buf_arr.tofile(img_path)
        
        texts_dir = sample_dir / 'texts'
        texts_dir.mkdir(exist_ok=True)
        for i, text in enumerate(sample.get('digitized_texts', [])):
            with open(texts_dir / f'{i+1}.txt', 'w', encoding='utf-8') as f:
                f.write(text)
        
        metadata = {
            'id': sample_id,
            'author_name': sample.get('author_name', ''),
            'birth_year': sample.get('birth_year', None),
            'isu_number': sample.get('isu_number', ''),
            'personality_type': sample.get('personality_type', None),
            'label': sample.get('label', None)
        }
        
        with open(sample_dir / 'metadata.json', 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

