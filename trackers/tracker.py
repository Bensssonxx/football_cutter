import os
import pickle
import pandas as pd
from ultralytics import YOLO
import supervision as sv
import numpy as np
import cv2
import sys
from collections import deque
import torch

# Make sure to import utility functions
# Assuming utils.py is in the same directory or parent directory
try:
    from utils import get_bbox_width, get_center_of_box
except ImportError:
    # If utils.py is in parent directory
    sys.path.append('../')
    try:
        from utils import get_bbox_width, get_center_of_box
    except ImportError:
        # Fallback: define the functions here if they don't exist
        def get_bbox_width(bbox):
            return bbox[2] - bbox[0]
        
        def get_center_of_box(bbox):
            return (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))

class KalmanFilter:
    """一个简单的二维卡尔曼滤波器"""
    def __init__(self, dt=1, u_x=0, u_y=0, std_acc=1., std_meas=0.1):
        self.dt = dt  # 时间间隔
        self.u = np.array([[u_x], [u_y]])  # 控制变量（加速度），这里简化为0
        
        # 状态转移矩阵 A
        self.A = np.array([[1, dt, 0, 0],
                           [0, 1, 0, 0],
                           [0, 0, 1, dt],
                           [0, 0, 0, 1]])
        
        # 控制矩阵 B
        self.B = np.array([[(dt**2)/2, 0],
                           [dt, 0],
                           [0, (dt**2)/2],
                           [0, dt]])
        
        # 测量矩阵 H
        self.H = np.array([[1, 0, 0, 0],
                           [0, 0, 1, 0]])
        
        # 过程噪声协方差 Q
        self.Q = np.array([[(dt**4)/4, (dt**3)/2, 0, 0],
                           [(dt**3)/2, dt**2, 0, 0],
                           [0, 0, (dt**4)/4, (dt**3)/2],
                           [0, 0, (dt**3)/2, dt**2]]) * std_acc**2
                           
        # 测量噪声协方差 R
        self.R = np.array([[std_meas**2, 0],
                           [0, std_meas**2]])
        
        # 状态协方差矩阵 P
        self.P = np.eye(self.A.shape[1])
        
        # 初始状态向量 [x, vx, y, vy]
        self.x = np.zeros((self.A.shape[1], 1))

    def predict(self):
        # 预测步骤
        self.x = np.dot(self.A, self.x) + np.dot(self.B, self.u)
        self.P = np.dot(np.dot(self.A, self.P), self.A.T) + self.Q
        return self.x

    def update(self, z):
        # 更新步骤
        if z is None: # 如果没有检测到
            return self.x

        z = np.array(z).reshape(2, 1)
        y = z - np.dot(self.H, self.x)
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        
        self.x = self.x + np.dot(K, y)
        I = np.eye(self.H.shape[1])
        self.P = np.dot(np.dot(I - np.dot(K, self.H), self.P), 
                        (I - np.dot(K, self.H)).T) + np.dot(np.dot(K, self.R), K.T)
        return self.x


class BallTracker:
    """
    基于博客文章思想的球类追踪器
    用于处理球的误检和异常情况
    """
    def __init__(self, buffer_size: int = 10, max_distance_threshold: float = 100):
        self.buffer = deque(maxlen=buffer_size)
        self.max_distance_threshold = max_distance_threshold
        
    def update(self, detections_list: list) -> dict:
        """
        更新球的位置，基于历史位置过滤异常检测
        
        Args:
            detections_list: 当前帧检测到的球的边界框列表
            
        Returns:
            dict: 过滤后的最佳球检测结果
        """
        if not detections_list:
            return {}
        
        # 将边界框转换为中心点坐标
        centers = []
        for bbox in detections_list:
            center_x, center_y = get_center_of_box(bbox)
            centers.append([center_x, center_y])
        
        centers = np.array(centers)
        
        # 如果缓冲区为空，选择第一个检测结果
        if len(self.buffer) == 0:
            self.buffer.append(centers[0])
            return {1: {'bbox': detections_list[0]}}
        
        # 计算历史位置的质心（centroid）
        centroid = np.mean(list(self.buffer), axis=0)
        
        # 计算每个检测结果到质心的距离
        distances = np.linalg.norm(centers - centroid, axis=1)
        
        # 选择距离质心最近且在合理范围内的检测结果
        valid_indices = distances < self.max_distance_threshold
        if np.any(valid_indices):
            valid_distances = distances[valid_indices]
            valid_centers = centers[valid_indices]
            best_index = np.where(valid_indices)[0][np.argmin(valid_distances)]
        else:
            # 如果所有检测都超出阈值，选择最近的那个
            best_index = np.argmin(distances)
        
        # 更新缓冲区
        self.buffer.append(centers[best_index])
        
        return {1: {'bbox': detections_list[best_index]}}


class Tracker:
    """
    主追踪器类，负责球员、裁判和球的检测与追踪
    集成了BallTracker来实现稳定的球类追踪
    """
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
        self.ball_tracker = BallTracker(buffer_size=15, max_distance_threshold=150)
        
        # 初始化supervision注释器
        self.ball_annotator = sv.TriangleAnnotator(
            color=sv.Color.from_hex('#00FF00'),  # 绿色，对应原来的(0, 255, 0)
            height=20,
            base=20
        )
        
        if torch.cuda.is_available():
            self.model.to('cuda')
            # 启用GPU优化
            torch.backends.cudnn.benchmark = True

    def interpolate_ball_positions(self, ball_positions):
        """
        改进的球位置插值方法
        """
        # 提取所有球的边界框
        ball_positions_list = [x.get(1, {}).get('bbox', []) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions_list, columns=['x1','y1','x2','y2'])

        # 只对有效的边界框进行插值
        # 先标记哪些帧有有效的球检测
        valid_frames = ~df_ball_positions.isnull().any(axis=1)
        
        if valid_frames.sum() < 2:
            # 如果有效帧太少，返回原始结果
            return ball_positions
        
        # 使用线性插值填补缺失值
        df_ball_positions = df_ball_positions.interpolate(method='linear')
        df_ball_positions = df_ball_positions.bfill()
        df_ball_positions = df_ball_positions.ffill()
        
        # 转换回原始格式
        ball_positions = [{1: {'bbox': x}} if not np.isnan(x).any() else {} 
                         for x in df_ball_positions.to_numpy().tolist()]
        
        return ball_positions

    def detect_frames(self, frames):
        """
        批量检测视频帧
        """
        # GPU环境下可以增大batch_size
        batch_size = 64 if torch.cuda.is_available() else 8  # CPU环境大幅降低
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(
                frames[i:i+batch_size], 
                conf=0.1,
                device='cuda' if torch.cuda.is_available() else 'cpu',
                verbose=False  # 减少输出
            )
            detections += detections_batch
        return detections

    def get_object_trackers(self, frames, read_from_stub=False, stub_path=None):
        """
        主要的对象追踪方法，处理球员、裁判和球的检测追踪
        """
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                tracks = pickle.load(f)
            return tracks
        
        detections = self.detect_frames(frames)

        tracks = {
             "players": [],
             "referees": [],
             "balls": []
        }

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v:k for k,v in cls_names.items()}
            
            # convert to supervision format
            detection_supervision = sv.Detections.from_ultralytics(detection)

            # convert goalkeepers to players
            for object_ind, class_id in enumerate(detection_supervision.class_id):
                if cls_names[class_id] == 'goalkeeper':
                    detection_supervision.class_id[object_ind] = cls_names_inv['player']

            # track objects
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)
            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["balls"].append({})

            # 处理球员和裁判的追踪
            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]

                if cls_id == cls_names_inv['player']:
                    tracks["players"][frame_num][track_id] = {'bbox': bbox}

                if cls_id == cls_names_inv['referee']:
                    tracks["referees"][frame_num][track_id] = {'bbox': bbox}

            # 改进的球类检测处理
            ball_detections = []
            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]

                if cls_id == cls_names_inv['ball']:
                    ball_detections.append(bbox)
            
            # 使用球类追踪器过滤和选择最佳球检测
            if ball_detections:
                best_ball = self.ball_tracker.update(ball_detections)
                tracks["balls"][frame_num].update(best_ball)

        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(tracks, f)

        return tracks

    def post_process_ball_tracking(self, tracks):
        """
        后处理球类追踪结果，进一步提高稳定性
        """
        ball_positions = tracks['balls']
        
        # 1. 首先使用改进的插值
        # ball_positions = self.interpolate_ball_positions(ball_positions)
        
        # 2. 应用平滑滤波
        ball_positions = self.smooth_ball_trajectory(ball_positions)
        
        # 3. 移除异常检测
        ball_positions = self.remove_ball_outliers(ball_positions)
        
        tracks['balls'] = ball_positions
        return tracks
    
    def smooth_ball_trajectory(self, ball_positions, window_size=5): # window_size 不再需要，但保留接口一致性
        """
        使用卡尔曼滤波器对球的轨迹进行平滑处理
        """
        kf = KalmanFilter(dt=1, std_acc=3, std_meas=0.2) # 这些参数可能需要根据视频帧率和球速进行微调
        
        smoothed_positions = []
        initialized = False

        for i, pos in enumerate(ball_positions):
            if pos.get(1, {}).get('bbox'):
                bbox = pos[1]['bbox']
                center = get_center_of_box(bbox)
                
                if not initialized:
                    # 使用第一个有效点初始化卡尔曼滤波器
                    kf.x[0] = center[0]
                    kf.x[2] = center[1]
                    initialized = True
                    smoothed_positions.append(pos) # 第一帧保持原样
                else:
                    # 有测量值时进行更新
                    kf.predict()
                    state = kf.update(center)
                    
                    # 从状态向量中获取平滑后的中心点
                    smooth_center = (state[0, 0], state[2, 0])
                    
                    # 保持原始边界框的宽度和高度，只更新中心位置
                    width = bbox[2] - bbox[0]
                    height = bbox[3] - bbox[1]
                    
                    new_bbox = [
                        smooth_center[0] - width/2,
                        smooth_center[1] - height/2,
                        smooth_center[0] + width/2,
                        smooth_center[1] + height/2
                    ]
                    
                    smoothed_positions.append({1: {'bbox': new_bbox}})
            else:
                # 如果没有检测到球（该帧为空）
                if initialized:
                    # 使用预测值来填充
                    state = kf.predict()
                    kf.update(None) # 调用 update(None) 来保持预测循环
                    smooth_center = (state[0, 0], state[2, 0])
                    
                    # 尝试使用前一帧的bbox尺寸，如果不可用则不填充
                    if smoothed_positions and smoothed_positions[-1].get(1, {}).get('bbox'):
                        prev_bbox = smoothed_positions[-1][1]['bbox']
                        width = prev_bbox[2] - prev_bbox[0]
                        height = prev_bbox[3] - prev_bbox[1]
                        
                        new_bbox = [
                            smooth_center[0] - width/2,
                            smooth_center[1] - height/2,
                            smooth_center[0] + width/2,
                            smooth_center[1] + height/2
                        ]
                        smoothed_positions.append({1: {'bbox': new_bbox}})
                    else:
                        smoothed_positions.append({})
                else:
                    smoothed_positions.append({})
        
        return smoothed_positions
    
    def remove_ball_outliers(self, ball_positions, threshold_multiplier=2.0):
        """
        移除球轨迹中的异常值
        """
        # 计算相邻帧之间的距离
        distances = []
        valid_positions = []
        
        for i in range(len(ball_positions)):
            if ball_positions[i].get(1, {}).get('bbox'):
                valid_positions.append((i, get_center_of_box(ball_positions[i][1]['bbox'])))
        
        if len(valid_positions) < 3:
            return ball_positions
        
        # 计算相邻有效位置之间的距离
        for i in range(1, len(valid_positions)):
            prev_center = valid_positions[i-1][1]
            curr_center = valid_positions[i][1]
            distance = np.linalg.norm(np.array(curr_center) - np.array(prev_center))
            distances.append(distance)
        
        # 计算距离的统计信息
        mean_distance = np.mean(distances)
        std_distance = np.std(distances)
        threshold = mean_distance + threshold_multiplier * std_distance
        
        # 移除异常的球位置
        for i in range(1, len(valid_positions)):
            if i-1 < len(distances) and distances[i-1] > threshold:
                frame_idx = valid_positions[i][0]
                ball_positions[frame_idx] = {}  # 移除异常检测
        
        return ball_positions

    def draw_ellipse(self, frame, bbox, color, track_id=None):
        """
        绘制球员/裁判的椭圆标注
        """
        y2 = int(bbox[3])
        x_center, _ = get_center_of_box(bbox)
        width = get_bbox_width(bbox)
        
        bbox_height = int(bbox[3] - bbox[1])
        cylinder_height = int(bbox_height * 1.2)
        
        self.draw_cylinder(frame, x_center, y2, width, cylinder_height)

        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(int(width/2), int(0.35 * width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_4
        )

        rectangle_width = 30
        rectangle_height = 15
        x1_rect = x_center - rectangle_width // 2
        x2_rect = x_center + rectangle_width // 2
        y1_rect = (y2 - rectangle_height//2) + 15
        y2_rect = (y2 + rectangle_height//2) + 15

        if track_id is not None:
            cv2.rectangle(
                frame,
                (int(x1_rect), int(y1_rect)),
                (int(x2_rect), int(y2_rect)),
                color,
                cv2.FILLED
            )

            x1_text = x1_rect + 8
            if track_id > 99:
                x1_text -= 10

            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text), int(y1_rect + 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )

        return frame

    def draw_cylinder(self, frame, x_center, y_bottom, width, height):
        """
        绘制半透明的圆柱体灯柱效果
        """
        overlay = frame.copy()
        light_yellow = (0, 255, 255)
        radius = int(width * 0.35)
        y_top = y_bottom - height
        y_bottom = y_bottom
        
        cv2.rectangle(
            overlay,
            (x_center - radius, y_top),
            (x_center + radius, y_bottom),
            light_yellow,
            cv2.FILLED
        )
        
        cv2.ellipse(
            overlay,
            center=(x_center, y_top),
            axes=(radius, int(radius * 0.3)),
            angle=0.0,
            startAngle=0,
            endAngle=360,
            color=light_yellow,
            thickness=cv2.FILLED
        )
        
        cv2.ellipse(
            overlay,
            center=(x_center, y_bottom),
            axes=(radius, int(radius * 0.3)),
            angle=0.0,
            startAngle=0,
            endAngle=180,
            color=light_yellow,
            thickness=cv2.FILLED
        )
        
        cv2.line(overlay, (x_center - radius, y_top), (x_center - radius, y_bottom), (0, 200, 200), 1)
        cv2.line(overlay, (x_center + radius, y_top), (x_center + radius, y_bottom), (0, 200, 200), 1)
        
        alpha = 0.3
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    
    def balls_to_detections(self, ball_dict):
        """
        将球的字典格式转换为supervision Detections格式
        """
        if not ball_dict:
            return sv.Detections.empty()
        
        # 提取所有球的边界框
        xyxy_list = []
        for track_id, ball in ball_dict.items():
            bbox = ball['bbox']
            xyxy_list.append([bbox[0], bbox[1], bbox[2], bbox[3]])
        
        if not xyxy_list:
            return sv.Detections.empty()
            
        xyxy = np.array(xyxy_list)
        
        # 创建Detections对象
        detections = sv.Detections(
            xyxy=xyxy,
            confidence=np.ones(len(xyxy_list)),  # 设置置信度为1
            class_id=np.zeros(len(xyxy_list), dtype=int)  # 类别ID设为0
        )
        
        return detections

    def draw_team_ball_control(self, frame, frame_num, team_ball_control):
        """
        绘制团队控球率统计
        """
        overlay = frame.copy()
        cv2.rectangle(overlay, (1350, 850), (1900, 970), (255, 255, 255), -1)
        alpha = 0.4
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        team_ball_control_till_frame = team_ball_control[:frame_num+1]
        
        team_1_count = team_ball_control_till_frame[team_ball_control_till_frame == 1].shape[0]
        team_2_count = team_ball_control_till_frame[team_ball_control_till_frame == 2].shape[0]

        if team_1_count + team_2_count > 0:
            team_1 = team_1_count / (team_1_count + team_2_count)
            team_2 = team_2_count / (team_1_count + team_2_count)
        else:
            team_1 = team_2 = 0

        cv2.putText(
            frame,
            f"Team 1 Ball Control: {team_1*100:.1f}%",
            (1400, 900),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2
        )
        cv2.putText(
            frame,
            f"Team 2 Ball Control: {team_2*100:.1f}%",
            (1400, 940),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2
        )
        return frame
        
    def draw_annotations(self, video_frames, tracks, team_ball_control):
        """
        在视频帧上绘制所有标注 - 使用supervision注释器绘制球的三角形
        """
        output_video_frames = []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            referee_dict = tracks["referees"][frame_num]
            ball_dict = tracks["balls"][frame_num]

            # 绘制球员
            for track_id, player in player_dict.items():
                color = player.get('team_color', (0, 0, 255))
                frame = self.draw_ellipse(frame, player['bbox'], color, track_id)

                if player.get('has_ball', False):
                    # 仍然使用原来的方法绘制球员控球指示三角形
                    frame = self.draw_traingle(frame, player['bbox'], (0, 0, 255))
            
            # 绘制裁判
            for track_id, referee in referee_dict.items():
                frame = self.draw_ellipse(frame, referee['bbox'], (0, 255, 255), track_id)

            # 使用supervision注释器绘制球
            if ball_dict:
                ball_detections = self.balls_to_detections(ball_dict)
                frame = self.ball_annotator.annotate(scene=frame, detections=ball_detections)

            # 绘制控球率统计
            frame = self.draw_team_ball_control(frame, frame_num, team_ball_control)
            output_video_frames.append(frame)
        
        return output_video_frames

    def draw_traingle(self, frame, bbox, color):
        """
        绘制球员控球指示的三角形标注（保留原方法用于球员控球指示）
        """
        y = int(bbox[1])
        x, _ = get_center_of_box(bbox)

        traingle_points = np.array([
            [x, y],
            [x - 10, y - 20],
            [x + 10, y - 20]
        ])
        cv2.drawContours(
            frame,
            [traingle_points],
            0,
            color,
            thickness=cv2.FILLED
        )
        cv2.drawContours(
            frame,
            [traingle_points],
            0,
            color,
            2
        )

        return frame


# 可选：添加一个便利的工厂函数
def create_tracker(model_path, ball_buffer_size=15, ball_distance_threshold=150):
    """
    创建追踪器的便利函数
    
    Args:
        model_path: YOLO模型路径
        ball_buffer_size: 球类追踪器的缓冲区大小
        ball_distance_threshold: 球类追踪器的距离阈值
    
    Returns:
        Tracker: 配置好的追踪器实例
    """
    tracker = Tracker(model_path)
    tracker.ball_tracker = BallTracker(
        buffer_size=ball_buffer_size, 
        max_distance_threshold=ball_distance_threshold
    )
    return tracker