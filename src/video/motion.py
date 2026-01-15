import numpy as np
from typing import List, Dict
from scipy import signal
from scipy.stats import entropy


class MotionAnalyzer:
    def __init__(self):
        pass
    
    def analyze_motion(self, frames_data: List[Dict]) -> Dict:
        if len(frames_data) < 2:
            return self._get_empty_features()
        
        hand_motions = self._extract_hand_motion(frames_data)
        head_motions = self._extract_head_motion(frames_data)
        body_motions = self._extract_body_motion(frames_data)
        pauses = self._detect_pauses(frames_data)
        
        features = {}
        features.update(hand_motions)
        features.update(head_motions)
        features.update(body_motions)
        features.update(pauses)
        features.update(self._extract_overall_dynamics(frames_data))
        
        return features
    
    def _get_empty_features(self) -> Dict:
        return {
            'hand_speed_mean': 0.0,
            'hand_speed_std': 0.0,
            'hand_tremor': 0.0,
            'hand_pause_count': 0.0,
            'head_movement_amplitude': 0.0,
            'head_movement_frequency': 0.0,
            'body_sway': 0.0,
            'pause_duration_mean': 0.0,
            'pause_frequency': 0.0,
            'overall_dynamics': 0.0,
            'posture_change_frequency': 0.0
        }
    
    def _extract_hand_motion(self, frames_data: List[Dict]) -> Dict:
        hand_positions = []
        timestamps = []
        
        for frame_data in frames_data:
            if frame_data['hand_landmarks']:
                for hand in frame_data['hand_landmarks']:
                    wrist = hand['wrist']
                    hand_positions.append([wrist['x'], wrist['y']])
                    timestamps.append(frame_data.get('timestamp', 0))
        
        if len(hand_positions) < 2:
            return {
                'hand_speed_mean': 0.0,
                'hand_speed_std': 0.0,
                'hand_tremor': 0.0,
                'hand_pause_count': 0.0
            }
        
        hand_positions = np.array(hand_positions)
        timestamps = np.array(timestamps)
        
        speeds = []
        for i in range(1, len(hand_positions)):
            dt = timestamps[i] - timestamps[i-1] if timestamps[i] > timestamps[i-1] else 0.033
            if dt > 0:
                dx = hand_positions[i][0] - hand_positions[i-1][0]
                dy = hand_positions[i][1] - hand_positions[i-1][1]
                speed = np.sqrt(dx**2 + dy**2) / dt
                speeds.append(speed)
        
        if len(speeds) == 0:
            return {
                'hand_speed_mean': 0.0,
                'hand_speed_std': 0.0,
                'hand_tremor': 0.0,
                'hand_pause_count': 0.0
            }
        
        speeds = np.array(speeds)
        
        tremor = self._calculate_tremor(hand_positions, timestamps)
        
        pause_threshold = np.percentile(speeds, 10)
        pause_count = np.sum(speeds < pause_threshold)
        
        return {
            'hand_speed_mean': np.mean(speeds),
            'hand_speed_std': np.std(speeds) if len(speeds) > 1 else 0.0,
            'hand_tremor': tremor,
            'hand_pause_count': pause_count
        }
    
    def _calculate_tremor(self, positions: np.ndarray, timestamps: np.ndarray) -> float:
        if len(positions) < 10:
            return 0.0
        
        x_coords = positions[:, 0]
        y_coords = positions[:, 1]
        
        if len(x_coords) == 0 or len(y_coords) == 0:
            return 0.0
        
        if len(timestamps) > 1:
            timestamp_diffs = np.diff(timestamps)
            if len(timestamp_diffs) > 0:
                dt = np.mean(timestamp_diffs)
                if dt > 0:
                    fs = 1.0 / dt
                else:
                    fs = 30.0
            else:
                fs = 30.0
        else:
            fs = 30.0
        
        x_mean = np.mean(x_coords) if len(x_coords) > 0 else 0.0
        y_mean = np.mean(y_coords) if len(y_coords) > 0 else 0.0
        x_fft = np.fft.fft(x_coords - x_mean)
        y_fft = np.fft.fft(y_coords - y_mean)
        
        freqs = np.fft.fftfreq(len(x_coords), 1/fs)
        
        high_freq_mask = (freqs > 4) & (freqs < 12)
        tremor_power = np.sum(np.abs(x_fft[high_freq_mask])) + np.sum(np.abs(y_fft[high_freq_mask]))
        
        total_power = np.sum(np.abs(x_fft)) + np.sum(np.abs(y_fft))
        
        tremor_ratio = tremor_power / total_power if total_power > 0 else 0.0
        
        return tremor_ratio
    
    def _extract_head_motion(self, frames_data: List[Dict]) -> Dict:
        head_positions = []
        timestamps = []
        
        for frame_data in frames_data:
            if frame_data['pose_landmarks']:
                nose = frame_data['pose_landmarks'].get('nose')
                if nose and nose['visibility'] > 0.5:
                    head_positions.append([nose['x'], nose['y']])
                    timestamps.append(frame_data.get('timestamp', 0))
        
        if len(head_positions) < 2:
            return {
                'head_movement_amplitude': 0.0,
                'head_movement_frequency': 0.0
            }
        
        head_positions = np.array(head_positions)
        timestamps = np.array(timestamps)
        
        movements = []
        for i in range(1, len(head_positions)):
            dx = head_positions[i][0] - head_positions[i-1][0]
            dy = head_positions[i][1] - head_positions[i-1][1]
            movement = np.sqrt(dx**2 + dy**2)
            movements.append(movement)
        
        if len(movements) == 0:
            return {
                'head_movement_amplitude': 0.0,
                'head_movement_frequency': 0.0
            }
        
        amplitude = np.mean(movements) if len(movements) > 0 else 0.0
        
        if len(timestamps) > 1:
            timestamp_diffs = np.diff(timestamps)
            if len(timestamp_diffs) > 0:
                dt = np.mean(timestamp_diffs)
                if dt > 0:
                    frequency = 1.0 / dt
                else:
                    frequency = 0.0
            else:
                frequency = 0.0
        else:
            frequency = 0.0
        
        return {
            'head_movement_amplitude': amplitude,
            'head_movement_frequency': frequency
        }
    
    def _extract_body_motion(self, frames_data: List[Dict]) -> Dict:
        shoulder_positions = []
        
        for frame_data in frames_data:
            if frame_data['pose_landmarks']:
                left_shoulder = frame_data['pose_landmarks'].get('left_shoulder')
                right_shoulder = frame_data['pose_landmarks'].get('right_shoulder')
                
                if left_shoulder and right_shoulder:
                    if left_shoulder['visibility'] > 0.5 and right_shoulder['visibility'] > 0.5:
                        center_x = (left_shoulder['x'] + right_shoulder['x']) / 2
                        center_y = (left_shoulder['y'] + right_shoulder['y']) / 2
                        shoulder_positions.append([center_x, center_y])
        
        if len(shoulder_positions) < 2:
            return {'body_sway': 0.0}
        
        shoulder_positions = np.array(shoulder_positions)
        center = np.mean(shoulder_positions, axis=0)
        distances = np.linalg.norm(shoulder_positions - center, axis=1)
        sway = np.std(distances)
        
        return {'body_sway': sway}
    
    def _detect_pauses(self, frames_data: List[Dict]) -> Dict:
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
            return {
                'pause_duration_mean': 0.0,
                'pause_frequency': 0.0
            }
        
        hand_speeds = np.array(hand_speeds)
        pause_threshold = np.percentile(hand_speeds, 10)
        
        pause_durations = []
        in_pause = False
        pause_start = None
        
        for i, speed in enumerate(hand_speeds):
            if speed < pause_threshold and not in_pause:
                in_pause = True
                pause_start = timestamps[i] if i < len(timestamps) else i * 0.033
            elif speed >= pause_threshold and in_pause:
                in_pause = False
                if pause_start is not None:
                    pause_end = timestamps[i] if i < len(timestamps) else i * 0.033
                    pause_durations.append(pause_end - pause_start)
        
        pause_frequency = len(pause_durations) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 and timestamps[-1] > timestamps[0] else 0.0
        
        return {
            'pause_duration_mean': np.mean(pause_durations) if pause_durations else 0.0,
            'pause_frequency': pause_frequency
        }
    
    def _extract_overall_dynamics(self, frames_data: List[Dict]) -> Dict:
        if len(frames_data) < 2:
            return {
                'overall_dynamics': 0.0,
                'posture_change_frequency': 0.0
            }
        
        movement_counts = []
        timestamps = []
        
        for i in range(1, len(frames_data)):
            frame_data = frames_data[i]
            prev_frame = frames_data[i-1]
            
            movement = 0
            
            if frame_data['pose_landmarks'] and prev_frame['pose_landmarks']:
                for key in ['nose', 'left_shoulder', 'right_shoulder']:
                    curr = frame_data['pose_landmarks'].get(key)
                    prev = prev_frame['pose_landmarks'].get(key)
                    
                    if curr and prev:
                        if curr['visibility'] > 0.5 and prev['visibility'] > 0.5:
                            dx = curr['x'] - prev['x']
                            dy = curr['y'] - prev['y']
                            movement += np.sqrt(dx**2 + dy**2)
            
            movement_counts.append(movement)
            timestamps.append(frame_data.get('timestamp', 0))
        
        if len(movement_counts) == 0:
            return {
                'overall_dynamics': 0.0,
                'posture_change_frequency': 0.0
            }
        
        overall_dynamics = np.mean(movement_counts)
        
        if len(timestamps) > 1:
            total_time = timestamps[-1] - timestamps[0] if timestamps[-1] > timestamps[0] else len(timestamps) * 0.033
            posture_changes = sum(1 for m in movement_counts if m > np.percentile(movement_counts, 75))
            posture_frequency = posture_changes / total_time if total_time > 0 else 0.0
        else:
            posture_frequency = 0.0
        
        return {
            'overall_dynamics': overall_dynamics,
            'posture_change_frequency': posture_frequency
        }

