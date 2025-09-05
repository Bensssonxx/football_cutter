import cv2
import numpy as np
from trackers import Tracker
from utils import read_video, save_video


class IndividualTracker:
    def __init__(self, model_path):
        self.tracker = Tracker(model_path)
        self.selected_player_id = None
        self.selected_bbox = None
        
    def select_player_from_first_frame(self, first_frame):
        """
        显示第一帧，让用户点击选择球员
        """
        print("正在显示第一帧，请点击选择要追踪的球员...")
        
        # 获取第一帧的检测结果
        detections = self.tracker.detect_frames([first_frame])
        detection = detections[0]
        
        # 转换为supervision格式
        import supervision as sv
        detection_supervision = sv.Detections.from_ultralytics(detection)
        
        # 获取类别名称
        cls_names = detection.names
        cls_names_inv = {v:k for k,v in cls_names.items()}
        
        # 转换守门员为球员
        for object_ind, class_id in enumerate(detection_supervision.class_id):
            if cls_names[class_id] == 'goalkeeper':
                detection_supervision.class_id[object_ind] = cls_names_inv['player']
        
        # 提取所有球员的bbox
        player_bboxes = []
        for i, frame_detection in enumerate(detection_supervision):
            bbox = frame_detection[0].tolist()
            cls_id = frame_detection[3]
            
            if cls_id == cls_names_inv['player']:
                player_bboxes.append((i, bbox))
        
        if not player_bboxes:
            print("第一帧中没有检测到球员")
            return None
        
        # 在第一帧上绘制所有球员的bbox
        display_frame = first_frame.copy()
        for i, (detection_idx, bbox) in enumerate(player_bboxes):
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display_frame, f"Player {i+1}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # 设置鼠标回调
        selected_player = None
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal selected_player
            if event == cv2.EVENT_LBUTTONDOWN:
                # 检查点击是否在某个球员的bbox内
                for i, (detection_idx, bbox) in enumerate(player_bboxes):
                    x1, y1, x2, y2 = map(int, bbox)
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        selected_player = (i, detection_idx, bbox)
                        print(f"选择了球员 {i+1}")
                        return
        
        # 显示窗口并等待用户点击
        cv2.namedWindow('Select Player', cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('Select Player', mouse_callback)
        
        print("请点击选择要追踪的球员...")
        
        while selected_player is None:
            cv2.imshow('Select Player', display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("退出选择")
                cv2.destroyAllWindows()
                return None
        
        # 选中球员后，更新显示
        if selected_player:
            player_num, detection_idx, bbox = selected_player
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)  # 红色高亮
            cv2.putText(display_frame, f"Selected: Player {player_num+1}", (x1, y1-30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow('Select Player', display_frame)
            
            print(f"已选择球员 {player_num + 1}，按任意键继续...")
            cv2.waitKey(0)
        
        cv2.destroyAllWindows()
        
        if selected_player:
            player_num, detection_idx, bbox = selected_player
            self.selected_bbox = bbox
            print(f"已选择球员 {player_num + 1}，开始追踪...")
            return bbox
        else:
            print("没有选择球员")
            return None
    
    def track_selected_player(self, video_frames):
        """
        追踪选中的球员
        """
        if not video_frames or self.selected_bbox is None:
            print("没有视频帧或未选择球员")
            return None
        
        # 获取所有帧的检测结果
        print("正在检测所有帧...")
        detections = self.tracker.detect_frames(video_frames)
        
        # 追踪选中的球员
        print("正在追踪选中的球员...")
        selected_player_tracks = []
        
        import supervision as sv
        
        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v:k for k,v in cls_names.items()}
            
            # 转换为supervision格式
            detection_supervision = sv.Detections.from_ultralytics(detection)
            
            # 转换守门员为球员
            for object_ind, class_id in enumerate(detection_supervision.class_id):
                if cls_names[class_id] == 'goalkeeper':
                    detection_supervision.class_id[object_ind] = cls_names_inv['player']
            
            # 执行追踪
            detection_with_tracks = self.tracker.tracker.update_with_detections(detection_supervision)
            
            # 找到最接近选中位置的球员（第一帧）或追踪ID匹配的球员
            frame_track = {}
            
            if frame_num == 0:
                # 第一帧：找到最接近选中bbox的球员
                min_distance = float('inf')
                best_track_id = None
                best_bbox = None
                
                for frame_detection in detection_with_tracks:
                    bbox = frame_detection[0].tolist()
                    cls_id = frame_detection[3]
                    track_id = frame_detection[4]
                    
                    if cls_id == cls_names_inv['player']:
                        # 计算与选中bbox的距离
                        center1 = ((self.selected_bbox[0] + self.selected_bbox[2])/2, 
                                 (self.selected_bbox[1] + self.selected_bbox[3])/2)
                        center2 = ((bbox[0] + bbox[2])/2, (bbox[1] + bbox[3])/2)
                        distance = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
                        
                        if distance < min_distance:
                            min_distance = distance
                            best_track_id = track_id
                            best_bbox = bbox
                
                if best_track_id is not None:
                    self.selected_player_id = best_track_id
                    frame_track[best_track_id] = {'bbox': best_bbox}
            
            else:
                # 后续帧：查找相同的track_id
                if self.selected_player_id is not None:
                    for frame_detection in detection_with_tracks:
                        bbox = frame_detection[0].tolist()
                        cls_id = frame_detection[3]
                        track_id = frame_detection[4]
                        
                        if cls_id == cls_names_inv['player'] and track_id == self.selected_player_id:
                            frame_track[track_id] = {'bbox': bbox}
                            break
            
            selected_player_tracks.append(frame_track)
            
            # 打印进度
            if (frame_num + 1) % 50 == 0:
                print(f"已处理 {frame_num + 1}/{len(detections)} 帧")
        
        print("追踪完成")
        return selected_player_tracks
    
    def draw_individual_annotations(self, video_frames, player_tracks):
        """
        绘制个人追踪的注释
        """
        output_frames = []
        
        print("正在绘制注释...")
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()
            
            if frame_num < len(player_tracks):
                frame_track = player_tracks[frame_num]
                
                # 绘制选中的球员
                for track_id, player in frame_track.items():
                    bbox = player['bbox']
                    # 绘制边界框
                    x1, y1, x2, y2 = map(int, bbox)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # 绘制椭圆（使用tracker的方法）
                    frame = self.tracker.draw_ellipse(frame, bbox, (0, 255, 0), track_id)
                    
                    # 添加标签
                    cv2.putText(frame, "Selected Player", (x1, y1-25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            output_frames.append(frame)
            
            # 打印进度
            if (frame_num + 1) % 100 == 0:
                print(f"已绘制 {frame_num + 1}/{len(video_frames)} 帧")
        
        print("绘制完成")
        return output_frames


def track_individual_player(video_path, model_path="models/best.pt", output_path="output_videos/individual_tracked.avi"):
    """
    主要的个人球员追踪函数
    """
    print(f"开始个人球员追踪: {video_path}")
    
    # 读取视频
    video_frames = read_video(video_path)
    if not video_frames:
        print("无法读取视频")
        return
    
    # 初始化追踪器
    individual_tracker = IndividualTracker(model_path)
    
    # 选择球员
    selected_bbox = individual_tracker.select_player_from_first_frame(video_frames[0])
    if selected_bbox is None:
        print("未选择球员，退出")
        return
    
    # 追踪选中的球员
    player_tracks = individual_tracker.track_selected_player(video_frames)
    if player_tracks is None:
        print("追踪失败")
        return
    
    # 绘制注释
    output_frames = individual_tracker.draw_individual_annotations(video_frames, player_tracks)
    
    # 保存视频
    save_video(output_frames, output_path)
    print(f"个人追踪视频已保存到: {output_path}")


if __name__ == "__main__":
    # 测试用例
    track_individual_player("input_videos/1.mp4")