import cv2
import mediapipe as mp
import numpy as np
import os
from typing import List, Dict, Optional
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class PoseEstimator:
    def __init__(self):

        script_dir = os.path.dirname(os.path.abspath(__file__))

        pose_model_path = os.path.join(script_dir, 'pose_landmarker_heavy.task')
        hand_model_path = os.path.join(script_dir, 'hand_landmarker.task')

        if not os.path.exists(pose_model_path):
            raise FileNotFoundError(f"Файл модели не найден: {pose_model_path}")
        if not os.path.exists(hand_model_path):
            raise FileNotFoundError(f"Файл модели не найден: {hand_model_path}")

        base_options_pose = python.BaseOptions(model_asset_path=pose_model_path)
        options_pose = vision.PoseLandmarkerOptions(
            base_options=base_options_pose,
            output_segmentation_masks=False,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.pose_landmarker = vision.PoseLandmarker.create_from_options(options_pose)

        base_options_hand = python.BaseOptions(model_asset_path=hand_model_path)
        options_hand = vision.HandLandmarkerOptions(
            base_options=base_options_hand,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(options_hand)

    
    def process_frame(self, frame: np.ndarray) -> Dict:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
        pose_results = self.pose_landmarker.detect(mp_image)
        hands_results = self.hand_landmarker.detect(mp_image)
        
        pose_landmarks_data = None
        if pose_results.pose_landmarks:
            pose_landmarks_data = self._extract_pose_landmarks(pose_results.pose_landmarks[0], frame.shape)
        
        hand_landmarks = []
        if hands_results.hand_landmarks:
            for hand_landmark_list in hands_results.hand_landmarks:
                hand_data = self._extract_hand_landmarks(hand_landmark_list, frame.shape)
                hand_landmarks.append(hand_data)
        
        return {
            'pose_landmarks': pose_landmarks_data,
            'hand_landmarks': hand_landmarks,
            'timestamp': None
        }
    
    def _extract_pose_landmarks(self, landmarks_list, frame_shape: tuple) -> Dict:
        h, w = frame_shape[:2]
        
        key_points = {}
        important_indices = {
            'nose': 0,
            'left_shoulder': 11,
            'right_shoulder': 12,
            'left_elbow': 13,
            'right_elbow': 14,
            'left_wrist': 15,
            'right_wrist': 16,
            'left_hip': 23,
            'right_hip': 24,
            'head_top': 0
        }
        
        for name, idx in important_indices.items():
            if idx < len(landmarks_list):
                lm = landmarks_list[idx]
                key_points[name] = {
                    'x': lm.x * w,
                    'y': lm.y * h,
                    'z': lm.z,
                    'visibility': lm.visibility if hasattr(lm, 'visibility') else 1.0
                }
        
        return key_points
    
    def _extract_hand_landmarks(self, landmarks_list, frame_shape: tuple) -> Dict:
        h, w = frame_shape[:2]
        
        hand_points = []
        for lm in landmarks_list:
            hand_points.append({
                'x': lm.x * w,
                'y': lm.y * h,
                'z': lm.z
            })
        
        wrist = hand_points[0]
        index_tip = hand_points[8]
        middle_tip = hand_points[12]
        ring_tip = hand_points[16]
        pinky_tip = hand_points[20]
        
        return {
            'landmarks': hand_points,
            'wrist': wrist,
            'fingers': {
                'index': index_tip,
                'middle': middle_tip,
                'ring': ring_tip,
                'pinky': pinky_tip
            }
        }
    
    def process_video(self, video_path: str, max_frames: Optional[int] = None) -> List[Dict]:
        cap = cv2.VideoCapture(video_path)
        frames_data = []
        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if max_frames and frame_count >= max_frames:
                break
            
            frame_data = self.process_frame(frame)
            frame_data['frame_number'] = frame_count
            frame_data['timestamp'] = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            frames_data.append(frame_data)
            
            frame_count += 1
            if frame_count % 30 == 0:
                pct = int(frame_count / total_frames * 100) if total_frames > 0 else 0
                print(f"      Frames: {frame_count}/{total_frames} ({pct}%)", end="\r")
        
        print(f"      Frames: {frame_count}/{total_frames} (100%)   ")
        cap.release()
        return frames_data
    
    def process_video_segment(self, video_path: str, start_sec: float, end_sec: Optional[float] = None) -> List[Dict]:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        start_frame = int(start_sec * fps)
        end_frame = int(end_sec * fps) if end_sec else total_frames
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        frames_data = []
        frame_count = start_frame
        segment_frames = end_frame - start_frame
        processed = 0
        
        while cap.isOpened() and frame_count < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_data = self.process_frame(frame)
            frame_data['frame_number'] = frame_count
            frame_data['timestamp'] = frame_count / fps
            frames_data.append(frame_data)
            
            frame_count += 1
            processed += 1
            if processed % 30 == 0:
                pct = int(processed / segment_frames * 100) if segment_frames > 0 else 0
                print(f"      Segment frames: {processed}/{segment_frames} ({pct}%)", end="\r")
        
        print(f"      Segment frames: {processed}/{segment_frames} (100%)   ")
        cap.release()
        return frames_data
    
    def release(self):
        self.pose_landmarker = None
        self.hand_landmarker = None

