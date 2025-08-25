import cv2
import os
def read_video(video_path):
    # 检查文件是否存在
    if not os.path.exists(video_path):
        print(f"错误：文件 {video_path} 不存在")
        return []
    
    print(f"尝试读取文件: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    # 检查视频是否成功打开
    if not cap.isOpened():
        print(f"错误：无法打开视频文件 {video_path}")
        return []
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"视频信息: FPS={fps}, 帧数={frame_count}, 尺寸={width}x{height}")
    
    frames = []
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        frame_idx += 1
        
        # 每100帧打印一次进度
        if frame_idx % 100 == 0:
            print(f"已读取 {frame_idx} 帧")
    
    cap.release()
    print(f"成功读取 {len(frames)} 帧")
    return frames

def save_video(output_video_frame, output_path):
    
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, 24, (output_video_frame[0].shape[1],output_video_frame[0].shape[0]))

    for frame in output_video_frame:
        out.write(frame)
    
    out.release()
    print(f"视频已保存到 {output_path}")