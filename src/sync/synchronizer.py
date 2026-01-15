import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from src.morphology.preprocessing import MorphologyPreprocessor


class VideoTextSynchronizer:
    def __init__(self):
        self.preprocessor = MorphologyPreprocessor()
    
    def synchronize(self, video_path: str, text: str, 
                   manual_alignments: Optional[List[Dict]] = None) -> Dict:
        sentences = self.preprocessor.split_sentences(text)
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        cap.release()
        
        if manual_alignments:
            alignment = self._apply_manual_alignments(sentences, manual_alignments, duration)
        else:
            alignment = self._auto_align(sentences, duration)
        
        return {
            'sentences': sentences,
            'alignment': alignment,
            'video_duration': duration,
            'fps': fps
        }
    
    def _auto_align(self, sentences: List[str], duration: float) -> List[Dict]:
        num_sentences = len(sentences)
        if num_sentences == 0:
            return []
        
        segment_duration = duration / num_sentences
        
        alignment = []
        for i, sentence in enumerate(sentences):
            start_time = i * segment_duration
            end_time = (i + 1) * segment_duration if i < num_sentences - 1 else duration
            
            alignment.append({
                'sentence_index': i,
                'sentence': sentence,
                'start_time': start_time,
                'end_time': end_time,
                'start_frame': int(start_time * 30),
                'end_frame': int(end_time * 30)
            })
        
        return alignment
    
    def _apply_manual_alignments(self, sentences: List[str], 
                                 manual_alignments: List[Dict], 
                                 duration: float) -> List[Dict]:
        alignment = []
        
        for i, sentence in enumerate(sentences):
            manual = None
            for ma in manual_alignments:
                if ma.get('sentence_index') == i:
                    manual = ma
                    break
            
            if manual:
                alignment.append({
                    'sentence_index': i,
                    'sentence': sentence,
                    'start_time': manual.get('start_time', i * duration / len(sentences)),
                    'end_time': manual.get('end_time', (i + 1) * duration / len(sentences)),
                    'start_frame': int(manual.get('start_time', 0) * 30),
                    'end_frame': int(manual.get('end_time', duration) * 30)
                })
            else:
                start_time = i * duration / len(sentences)
                end_time = (i + 1) * duration / len(sentences) if i < len(sentences) - 1 else duration
                alignment.append({
                    'sentence_index': i,
                    'sentence': sentence,
                    'start_time': start_time,
                    'end_time': end_time,
                    'start_frame': int(start_time * 30),
                    'end_frame': int(end_time * 30)
                })
        
        return alignment
    
    def align_by_pauses(self, video_path: str, text: str, 
                        pause_threshold: float = 0.5) -> Dict:
        from src.video.pose import PoseEstimator
        from src.video.motion import MotionAnalyzer
        
        pose_estimator = PoseEstimator()
        motion_analyzer = MotionAnalyzer()
        
        frames_data = pose_estimator.process_video(video_path)
        motion_features = motion_analyzer.analyze_motion(frames_data)
        
        sentences = self.preprocessor.split_sentences(text)
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        cap.release()
        
        hand_speeds = []
        timestamps = []
        
        for i in range(1, len(frames_data)):
            frame_data = frames_data[i]
            prev_frame = frames_data[i-1]
            
            if frame_data['hand_landmarks'] and prev_frame['hand_landmarks']:
                for hand in frame_data['hand_landmarks']:
                    for prev_hand in prev_frame['hand_landmarks']:
                        wrist = hand['wrist']
                        prev_wrist = prev_hand['wrist']
                        
                        dt = frame_data.get('timestamp', 0) - prev_frame.get('timestamp', 0)
                        if dt <= 0:
                            dt = 0.033
                        
                        dx = wrist['x'] - prev_wrist['x']
                        dy = wrist['y'] - prev_wrist['y']
                        speed = np.sqrt(dx**2 + dy**2) / dt
                        hand_speeds.append(speed)
                        timestamps.append(frame_data.get('timestamp', 0))
        
        if len(hand_speeds) == 0:
            return self.synchronize(video_path, text)
        
        pause_threshold_speed = np.percentile(hand_speeds, 10)
        pause_times = []
        
        for i, speed in enumerate(hand_speeds):
            if speed < pause_threshold_speed:
                pause_times.append(timestamps[i] if i < len(timestamps) else i * 0.033)
        
        pause_times = sorted(set(pause_times))
        
        num_sentences = len(sentences)
        if len(pause_times) >= num_sentences - 1:
            selected_pauses = np.linspace(0, len(pause_times) - 1, num_sentences - 1, dtype=int)
            pause_boundaries = [pause_times[i] for i in selected_pauses]
        else:
            pause_boundaries = pause_times
        
        pause_boundaries = [0] + pause_boundaries + [duration]
        pause_boundaries = sorted(set(pause_boundaries))
        
        alignment = []
        for i, sentence in enumerate(sentences):
            start_time = pause_boundaries[i] if i < len(pause_boundaries) else i * duration / num_sentences
            end_time = pause_boundaries[i + 1] if i + 1 < len(pause_boundaries) else duration
            
            alignment.append({
                'sentence_index': i,
                'sentence': sentence,
                'start_time': start_time,
                'end_time': end_time,
                'start_frame': int(start_time * fps),
                'end_frame': int(end_time * fps)
            })
        
        pose_estimator.release()
        
        return {
            'sentences': sentences,
            'alignment': alignment,
            'video_duration': duration,
            'fps': fps
        }
    
    def get_frame_for_sentence(self, video_path: str, sentence_index: int, 
                               alignment: List[Dict]) -> Optional[np.ndarray]:
        if sentence_index >= len(alignment):
            return None
        
        align_info = alignment[sentence_index]
        frame_number = (align_info['start_frame'] + align_info['end_frame']) // 2
        
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ret, frame = cap.read()
        cap.release()
        
        return frame if ret else None
    
    def get_segment_for_sentence(self, video_path: str, sentence_index: int,
                                 alignment: List[Dict]) -> List[np.ndarray]:
        if sentence_index >= len(alignment):
            return []
        
        align_info = alignment[sentence_index]
        start_frame = align_info['start_frame']
        end_frame = align_info['end_frame']
        
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        for frame_num in range(start_frame, end_frame + 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
        
        cap.release()
        return frames

