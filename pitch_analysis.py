import numpy as np
import cv2
import supervision as sv
from collections import deque
from typing import List, Optional, Tuple, Dict, Union
import pandas as pd
from ultralytics import YOLO
from scipy.spatial import Voronoi
import umap
from sklearn.cluster import KMeans
from transformers import AutoProcessor, SiglipVisionModel
import torch

class SoccerPitchConfiguration:
    """Soccer pitch configuration with standard dimensions"""
    def __init__(self):
        # Standard soccer pitch dimensions (in meters)
        self.length = 105  # Field length
        self.width = 68    # Field width
        
        # Define key points (in standard order)
        # These points correspond to key positions on the pitch
        self.vertices = [
            [0, 0],                          # Top-left corner
            [0, self.width/3],               # Left side 1/3
            [0, 2*self.width/3],            # Left side 2/3
            [0, self.width],                # Bottom-left corner
            [self.length/3, 0],             # Top 1/3
            [self.length/3, self.width/3],  # 1/3, 1/3
            [self.length/3, 2*self.width/3], # 1/3, 2/3
            [self.length/3, self.width],    # Bottom 1/3
            [2*self.length/3, 0],           # Top 2/3
            [2*self.length/3, self.width/3], # 2/3, 1/3
            [2*self.length/3, 2*self.width/3], # 2/3, 2/3
            [2*self.length/3, self.width],  # Bottom 2/3
            [self.length, 0],               # Top-right corner
            [self.length, self.width/3],    # Right side 1/3
            [self.length, 2*self.width/3],  # Right side 2/3
            [self.length, self.width],      # Bottom-right corner
            [self.length/2, 0],             # Top center
            [self.length/2, self.width/2],  # Center
            [self.length/2, self.width],    # Bottom center
            [16.5, self.width/2 - 20.15],  # Left penalty area top
            [16.5, self.width/2 + 20.15],  # Left penalty area bottom
            [self.length - 16.5, self.width/2 - 20.15], # Right penalty area top
            [self.length - 16.5, self.width/2 + 20.15], # Right penalty area bottom
            [11, self.width/2],             # Left penalty spot
            [self.length - 11, self.width/2], # Right penalty spot
        ]
        
        # Define edge connections (for drawing pitch lines)
        self.edges = [
            # Pitch boundaries
            [0, 3], [3, 15], [15, 12], [12, 0],  # Outer rectangle
            # Center line
            [16, 17], [17, 18],
            # Goal areas (simplified)
            [0, 1], [1, 2], [2, 3],  # Left goal line
            [12, 13], [13, 14], [14, 15],  # Right goal line
        ]


class ViewTransformer:
    """View transformer for pitch perspective transformation"""
    def __init__(self, source: np.ndarray, target: np.ndarray):
        """
        Args:
            source: Points in source image coordinates
            target: Corresponding points in target coordinates
        """
        self.source = source
        self.target = target
        self.m, _ = cv2.findHomography(source, target, cv2.RANSAC, 5.0)
        
    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """Transform point coordinates"""
        if len(points) == 0:
            return np.array([])
            
        points = np.array(points, dtype=np.float32)
        if points.ndim == 1:
            points = points.reshape(1, -1)
            
        # Add homogeneous coordinates
        ones = np.ones((points.shape[0], 1))
        points_homogeneous = np.hstack([points, ones])
        
        # Apply transformation
        transformed = self.m @ points_homogeneous.T
        
        # Normalize
        transformed = transformed[:2] / transformed[2]
        
        return transformed.T


class TeamClassifier:
    """Team classifier using SigLIP embeddings"""
    def __init__(self, device="cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.siglip_model_path = 'google/siglip-base-patch16-224'
        self.embeddings_model = SiglipVisionModel.from_pretrained(
            self.siglip_model_path).to(self.device)
        self.embeddings_processor = AutoProcessor.from_pretrained(
            self.siglip_model_path)
        self.reducer = umap.UMAP(n_components=3, random_state=42)
        self.clustering_model = KMeans(n_clusters=2, random_state=42)
        
    def cv2_to_pillow(self, image):
        """Convert OpenCV image to PIL format"""
        from PIL import Image
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    def fit(self, crops: List[np.ndarray]):
        """Fit the team classifier with player crops"""
        # Convert crops to PIL format
        pil_crops = [self.cv2_to_pillow(crop) for crop in crops]
        
        # Extract embeddings
        embeddings = []
        batch_size = 32
        
        with torch.no_grad():
            for i in range(0, len(pil_crops), batch_size):
                batch = pil_crops[i:i+batch_size]
                inputs = self.embeddings_processor(
                    images=batch, return_tensors="pt").to(self.device)
                outputs = self.embeddings_model(**inputs)
                batch_embeddings = torch.mean(
                    outputs.last_hidden_state, dim=1).cpu().numpy()
                embeddings.append(batch_embeddings)
        
        embeddings = np.concatenate(embeddings)
        
        # Reduce dimensions and cluster
        projections = self.reducer.fit_transform(embeddings)
        self.clustering_model.fit(projections)
        
    def predict(self, crops: List[np.ndarray]) -> np.ndarray:
        """Predict team assignments for player crops"""
        if not crops:
            return np.array([])
            
        # Convert crops to PIL format
        pil_crops = [self.cv2_to_pillow(crop) for crop in crops]
        
        # Extract embeddings
        with torch.no_grad():
            inputs = self.embeddings_processor(
                images=pil_crops, return_tensors="pt").to(self.device)
            outputs = self.embeddings_model(**inputs)
            embeddings = torch.mean(
                outputs.last_hidden_state, dim=1).cpu().numpy()
        
        # Reduce dimensions and predict
        projections = self.reducer.transform(embeddings)
        predictions = self.clustering_model.predict(projections)
        
        return predictions


class PitchAnalyzer:
    """Pitch analyzer - handles pitch detection and tactical analysis"""
    
    def __init__(self, pitch_model_path: str = None, use_inference_api: bool = False, 
                 roboflow_api_key: str = None, field_detection_model_id: str = None):
        """
        Initialize PitchAnalyzer with either YOLO model or Roboflow API
        
        Args:
            pitch_model_path: Path to local YOLO model (for backward compatibility)
            use_inference_api: Whether to use Roboflow inference API
            roboflow_api_key: Roboflow API key
            field_detection_model_id: Roboflow model ID
        """
        self.config = SoccerPitchConfiguration()
        self.transformer = None
        self.transform_history = deque(maxlen=5)
        
        if use_inference_api and roboflow_api_key and field_detection_model_id:
            # Use Roboflow inference API
            from inference import get_model
            self.pitch_model = get_model(
                model_id=field_detection_model_id, 
                api_key=roboflow_api_key
            )
            self.use_inference = True
        elif pitch_model_path:
            # Use local YOLO model
            self.pitch_model = YOLO(pitch_model_path)
            self.use_inference = False
        else:
            # No pitch detection model provided
            self.pitch_model = None
            self.use_inference = False

    def detect_pitch_keypoints(self, frame: np.ndarray, confidence: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect pitch keypoints using either YOLO or Roboflow API
        
        Args:
            frame: Video frame
            confidence: Keypoint detection confidence threshold

        Returns:
            Tuple of (frame_points, pitch_points)
        """
        if self.pitch_model is None:
            return np.array([]), np.array([])
            
        if self.use_inference:
            # Use Roboflow inference API
            result = self.pitch_model.infer(frame, confidence=0.3)[0]
            key_points = sv.KeyPoints.from_inference(result)
            
            if key_points.xy.shape[0] == 0:
                return np.array([]), np.array([])
            
            # Filter by confidence
            filter_mask = key_points.confidence[0] > confidence
            frame_points = key_points.xy[0][filter_mask]
            
            # Get corresponding pitch points
            num_detected = np.sum(filter_mask)
            if num_detected == 0:
                return np.array([]), np.array([])
                
            pitch_points = np.array(self.config.vertices[:num_detected])
            
        else:
            # Use local YOLO model (original implementation)
            results = self.pitch_model(frame, verbose=False)
            
            if len(results) == 0 or results[0].keypoints is None:
                return np.array([]), np.array([])
                
            result = results[0]
            frame_points = []
            pitch_points = []

            if result.keypoints.shape[1] > 0:
                keypoints_xy = result.keypoints.xy[0].cpu().numpy()
                keypoints_conf = result.keypoints.conf[0].cpu().numpy()

                for i in range(min(len(keypoints_conf), len(self.config.vertices))):
                    if keypoints_conf[i] >= confidence:
                        frame_point = keypoints_xy[i]
                        pitch_point = self.config.vertices[i]
                        frame_points.append(frame_point)
                        pitch_points.append(pitch_point)

            if not frame_points:
                return np.array([]), np.array([])

        return np.array(frame_points), np.array(pitch_points)

    def resolve_goalkeepers_team_id(self, players: sv.Detections, 
                                   goalkeepers: sv.Detections) -> np.ndarray:
        """Assign goalkeepers to teams based on proximity to team centroids"""
        goalkeepers_xy = goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        players_xy = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        
        team_0_centroid = players_xy[players.class_id == 0].mean(axis=0)
        team_1_centroid = players_xy[players.class_id == 1].mean(axis=0)
        
        goalkeepers_team_id = []
        for goalkeeper_xy in goalkeepers_xy:
            dist_0 = np.linalg.norm(goalkeeper_xy - team_0_centroid)
            dist_1 = np.linalg.norm(goalkeeper_xy - team_1_centroid)
            goalkeepers_team_id.append(0 if dist_0 < dist_1 else 1)
        
        return np.array(goalkeepers_team_id)
    
    def update_transformer(self, frame: np.ndarray) -> bool:
        """Update perspective transformer"""
        frame_points, pitch_points = self.detect_pitch_keypoints(frame)
        
        if len(frame_points) >= 4:
            self.transformer = ViewTransformer(
                source=frame_points,
                target=pitch_points
            )
            
            # Smooth transformation matrix
            self.transform_history.append(self.transformer.m)
            if len(self.transform_history) > 1:
                self.transformer.m = np.mean(
                    np.array(list(self.transform_history)), axis=0)
            
            return True
        return False
    
    def draw_pitch(self, scale: float = 0.1, padding: int = 50, 
                   background_color: sv.Color = None, 
                   line_color: sv.Color = None) -> np.ndarray:
        """Draw standard pitch top-down view"""
        if background_color is None:
            background_color = sv.Color.from_rgb(48, 48, 48)
        if line_color is None:
            line_color = sv.Color.WHITE
            
        scaled_length = int(self.config.length * scale)
        scaled_width = int(self.config.width * scale)
        
        # Create canvas
        pitch = np.ones((scaled_width + 2*padding, scaled_length + 2*padding, 3), 
                       dtype=np.uint8)
        pitch[:] = background_color.as_bgr()
        
        # Draw field lines
        # Outer boundaries
        cv2.rectangle(pitch, 
                     (padding, padding),
                     (scaled_length + padding, scaled_width + padding),
                     line_color.as_bgr(), 2)
        
        # Center line
        center_x = int(self.config.length * scale / 2 + padding)
        cv2.line(pitch, 
                (center_x, padding),
                (center_x, scaled_width + padding),
                line_color.as_bgr(), 2)
        
        # Center circle
        center_y = int(self.config.width * scale / 2 + padding)
        cv2.circle(pitch, (center_x, center_y), 
                  int(9.15 * scale), line_color.as_bgr(), 2)
        
        # Penalty areas
        penalty_width = int(40.3 * scale)
        penalty_height = int(16.5 * scale)
        
        # Left penalty area
        cv2.rectangle(pitch,
                     (padding, center_y - penalty_width//2),
                     (padding + penalty_height, center_y + penalty_width//2),
                     line_color.as_bgr(), 2)
        
        # Right penalty area
        cv2.rectangle(pitch,
                     (scaled_length + padding - penalty_height, center_y - penalty_width//2),
                     (scaled_length + padding, center_y + penalty_width//2),
                     line_color.as_bgr(), 2)
        
        return pitch
    
    def draw_players_on_pitch(self, pitch: np.ndarray, players_xy: np.ndarray, 
                             teams: np.ndarray, scale: float = 0.1, 
                             padding: int = 50) -> np.ndarray:
        """Draw players on top-down view"""
        pitch = pitch.copy()
        
        team_colors = {
            0: sv.Color.from_hex('#00BFFF'),  # Team 1 - Blue
            1: sv.Color.from_hex('#FF1493'),  # Team 2 - Pink
            2: sv.Color.from_hex('#FFD700')   # Referees - Gold
        }
        
        for i, (x, y) in enumerate(players_xy):
            if not np.isnan(x) and not np.isnan(y):
                px = int(x * scale + padding)
                py = int(y * scale + padding)
                
                # Ensure coordinates are within bounds
                if 0 <= px < pitch.shape[1] and 0 <= py < pitch.shape[0]:
                    team = teams[i] if i < len(teams) else 0
                    color = team_colors.get(team, sv.Color.WHITE)
                    
                    # Draw player circle
                    cv2.circle(pitch, (px, py), 8, color.as_bgr(), -1)
                    cv2.circle(pitch, (px, py), 8, sv.Color.BLACK.as_bgr(), 2)
        
        return pitch
    
    def draw_ball_on_pitch(self, pitch: np.ndarray, ball_xy: np.ndarray, 
                          scale: float = 0.1, padding: int = 50) -> np.ndarray:
        """Draw ball on top-down view"""
        pitch = pitch.copy()
        
        if len(ball_xy) > 0 and not np.isnan(ball_xy[0]):
            px = int(ball_xy[0] * scale + padding)
            py = int(ball_xy[1] * scale + padding)
            
            # Ensure coordinates are within bounds
            if 0 <= px < pitch.shape[1] and 0 <= py < pitch.shape[0]:
                # Draw ball (white)
                cv2.circle(pitch, (px, py), 5, sv.Color.WHITE.as_bgr(), -1)
                cv2.circle(pitch, (px, py), 5, sv.Color.BLACK.as_bgr(), 1)
        
        return pitch
    
    def draw_voronoi_diagram(self, pitch: np.ndarray, team1_xy: np.ndarray, 
                           team2_xy: np.ndarray, scale: float = 0.1, 
                           padding: int = 50, opacity: float = 0.5,
                           team1_color: sv.Color = None,
                           team2_color: sv.Color = None) -> np.ndarray:
        """Draw Voronoi diagram showing player control areas with smooth transitions"""
        if team1_color is None:
            team1_color = sv.Color.from_hex('#00BFFF')
        if team2_color is None:
            team2_color = sv.Color.from_hex('#FF1493')
            
        pitch_copy = pitch.copy()
        h, w = pitch.shape[:2]
        
        # Create Voronoi layer
        voronoi = np.zeros_like(pitch, dtype=np.uint8)
        
        team1_color_bgr = np.array(team1_color.as_bgr(), dtype=np.uint8)
        team2_color_bgr = np.array(team2_color.as_bgr(), dtype=np.uint8)
        
        # Create coordinate grid
        y_coords, x_coords = np.indices((h, w))
        
        # Calculate distances to each player
        min_dist_team1 = np.full((h, w), np.inf)
        min_dist_team2 = np.full((h, w), np.inf)
        
        for x, y in team1_xy:
            if not np.isnan(x) and not np.isnan(y):
                px = int(x * scale + padding)
                py = int(y * scale + padding)
                dist = np.sqrt((x_coords - px)**2 + (y_coords - py)**2)
                min_dist_team1 = np.minimum(min_dist_team1, dist)
        
        for x, y in team2_xy:
            if not np.isnan(x) and not np.isnan(y):
                px = int(x * scale + padding)
                py = int(y * scale + padding)
                dist = np.sqrt((x_coords - px)**2 + (y_coords - py)**2)
                min_dist_team2 = np.minimum(min_dist_team2, dist)
        
        # Create smooth transition
        steepness = 15
        distance_ratio = min_dist_team2 / np.clip(
            min_dist_team1 + min_dist_team2, a_min=1e-5, a_max=None)
        blend_factor = np.tanh((distance_ratio - 0.5) * steepness) * 0.5 + 0.5
        
        # Apply colors
        for c in range(3):
            voronoi[:, :, c] = (blend_factor * team1_color_bgr[c] + 
                               (1 - blend_factor) * team2_color_bgr[c]).astype(np.uint8)
        
        # Blend to original
        result = cv2.addWeighted(voronoi, opacity, pitch_copy, 1 - opacity, 0)
        
        return result
    
    def draw_ball_path(self, pitch: np.ndarray, path: List[np.ndarray], 
                      scale: float = 0.1, padding: int = 50,
                      color: sv.Color = None) -> np.ndarray:
        """Draw ball movement trajectory"""
        pitch = pitch.copy()
        
        if color is None:
            color = sv.Color.WHITE
        
        # Filter valid points
        valid_points = []
        for point in path:
            if isinstance(point, np.ndarray) and len(point) >= 2 and not np.isnan(point[0]):
                px = int(point[0] * scale + padding)
                py = int(point[1] * scale + padding)
                if 0 <= px < pitch.shape[1] and 0 <= py < pitch.shape[0]:
                    valid_points.append((px, py))
        
        # Draw trajectory
        if len(valid_points) > 1:
            for i in range(1, len(valid_points)):
                alpha = i / len(valid_points)  # Gradient effect
                thickness = int(1 + alpha * 2)
                line_color = tuple(int(c * alpha) for c in color.as_bgr())
                cv2.line(pitch, valid_points[i-1], valid_points[i], 
                        line_color, thickness)
        
        # Draw trajectory points
        for i, point in enumerate(valid_points):
            radius = 2
            cv2.circle(pitch, point, radius, color.as_bgr(), -1)
        
        return pitch
    
    def smooth_ball_path(self, path: List[np.ndarray], window_size: int = 5) -> List[np.ndarray]:
        """Smooth ball trajectory"""
        if len(path) < window_size:
            return path
        
        # Convert to DataFrame for easier processing
        path_data = []
        for point in path:
            if isinstance(point, np.ndarray) and len(point) >= 2:
                path_data.append([point[0], point[1]])
            else:
                path_data.append([np.nan, np.nan])
        
        df = pd.DataFrame(path_data, columns=['x', 'y'])
        
        # Use rolling window smoothing
        df['x'] = df['x'].rolling(window=window_size, center=True, min_periods=1).mean()
        df['y'] = df['y'].rolling(window=window_size, center=True, min_periods=1).mean()
        
        # Convert back to list format
        smoothed_path = []
        for _, row in df.iterrows():
            if not np.isnan(row['x']):
                smoothed_path.append(np.array([row['x'], row['y']]))
            else:
                smoothed_path.append(np.array([]))
        
        return smoothed_path
    
    def replace_outliers_based_on_distance(self, positions: List[np.ndarray], 
                                          distance_threshold: float = 500) -> List[np.ndarray]:
        """Replace position outliers based on distance threshold"""
        last_valid_position = None
        cleaned_positions = []
        
        for position in positions:
            if len(position) == 0:
                cleaned_positions.append(position)
            else:
                if last_valid_position is None:
                    cleaned_positions.append(position)
                    last_valid_position = position
                else:
                    distance = np.linalg.norm(position - last_valid_position)
                    if distance > distance_threshold:
                        cleaned_positions.append(np.array([], dtype=np.float64))
                    else:
                        cleaned_positions.append(position)
                        last_valid_position = position
        
        return cleaned_positions


def get_center_of_bbox(bbox):
    """Get bounding box center point"""
    return (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))