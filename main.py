import numpy as np
import os
import cv2
from tqdm import tqdm

# Import your custom modules
from utils import read_video, save_video
from trackers import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from pitch_analysis import PitchAnalyzer, get_center_of_bbox

def main():
    print("🚀 启动增强版球员追踪系统...")
    print("=" * 50)
    
    # Configuration
    input_video_path = "IO/input_videos/1.mp4"
    output_video_path = "IO/output_videos/processed_video.avi"
    output_tactical_path = "IO/output_videos/tactical_view.avi"
    output_combined_path = "IO/output_videos/combined_view.avi"
    
    # Check if input video exists
    if not os.path.exists(input_video_path):
        print(f"❌ 错误: 输入视频文件不存在: {input_video_path}")
        return
    
    # Check if model files exist
    player_model_path = "models/best.pt"
    pitch_model_path = "models/best_pitch.pt"
    
    if not os.path.exists(player_model_path):
        print(f"❌ 错误: 球员检测模型不存在: {player_model_path}")
        return
        
    if not os.path.exists(pitch_model_path):
        print(f"❌ 错误: 球场检测模型不存在: {pitch_model_path}")
        return
    
    # Create output directory if it doesn't exist
    os.makedirs("IO/output_videos", exist_ok=True)
    os.makedirs("IO/stubs", exist_ok=True)
    
    # Read video
    print("📹 读取视频...")
    try:
        video_frames = read_video(input_video_path)
        print(f"   帧数: {len(video_frames)}")
        print(f"   分辨率: {video_frames[0].shape[:2]}")
    except Exception as e:
        print(f"❌ 读取视频失败: {e}")
        return
    
    # Initialize components
    print("\n🔧 初始化组件...")
    try:
        tracker = Tracker(player_model_path)
        pitch_analyzer = PitchAnalyzer(pitch_model_path=pitch_model_path)
        team_assigner = TeamAssigner()
        player_assigner = PlayerBallAssigner()
        print("   ✅ 所有组件初始化成功")
    except Exception as e:
        print(f"❌ 初始化组件失败: {e}")
        return
    
    # Track objects
    improved_stub_path = "IO/stubs/track_stub_improved.pkl"
    
    if os.path.exists(improved_stub_path):
        print("📁 加载追踪缓存...")
        try:
            tracks = tracker.get_object_trackers(video_frames,
                                               read_from_stub=True,
                                               stub_path=improved_stub_path)
        except Exception as e:
            print(f"❌ 加载缓存失败，重新追踪: {e}")
            tracks = tracker.get_object_trackers(video_frames,
                                               read_from_stub=False,
                                               stub_path=improved_stub_path)
    else:
        print("🔄 首次运行，正在追踪对象...")
        try:
            tracks = tracker.get_object_trackers(video_frames,
                                               read_from_stub=False,
                                               stub_path=improved_stub_path)
        except Exception as e:
            print(f"❌ 追踪失败: {e}")
            return
    
    # Post-process ball tracking
    print("\n🎾 优化球追踪...")
    try:
        original_ball_count = len([t for t in tracks['balls'] if t])
        tracks = tracker.post_process_ball_tracking(tracks)
        improved_ball_count = len([t for t in tracks['balls'] if t])
        print(f"   提升: +{improved_ball_count - original_ball_count} 帧")
    except Exception as e:
        print(f"❌ 球追踪优化失败: {e}")
        # Continue without ball tracking optimization

    # Team assignment
    print("\n👕 分配球队...")
    try:
        team_assigner.assign_team_color(video_frames[0], tracks['players'][0])
        
        for frame_num, player_track in enumerate(tracks['players']):
            for player_id, track in player_track.items():
                team = team_assigner.get_player_team(video_frames[frame_num], 
                                                    track['bbox'], player_id)
                tracks['players'][frame_num][player_id]['team'] = team
                tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]
        print("   ✅ 球队分配完成")
    except Exception as e:
        print(f"❌ 球队分配失败: {e}")
        # Set default teams if assignment fails
        for frame_num, player_track in enumerate(tracks['players']):
            for player_id, track in player_track.items():
                tracks['players'][frame_num][player_id]['team'] = 1
                tracks['players'][frame_num][player_id]['team_color'] = (0, 0, 255)

    # Ball possession analysis
    print("\n⚽ 分析控球...")
    try:
        team_ball_control = []
        
        for frame_num, player_track in enumerate(tracks['players']):
            if frame_num < len(tracks['balls']) and 1 in tracks['balls'][frame_num]:
                ball_bbox = tracks['balls'][frame_num][1]['bbox']
                assigned_player = player_assigner.assign_ball_to_players(player_track, ball_bbox)
            else:
                assigned_player = -1

            if assigned_player != -1:
                tracks['players'][frame_num][assigned_player]['has_ball'] = True
                team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])
            else:
                if team_ball_control:
                    team_ball_control.append(team_ball_control[-1])
                else:
                    team_ball_control.append(1)
                    
        team_ball_control = np.array(team_ball_control)
        
        # Print statistics
        team_1_control = (team_ball_control == 1).sum()
        team_2_control = (team_ball_control == 2).sum()
        total_frames = len(team_ball_control)
        
        print(f"📊 控球统计:")
        print(f"   队伍1: {team_1_control}/{total_frames} ({team_1_control/total_frames*100:.1f}%)")
        print(f"   队伍2: {team_2_control}/{total_frames} ({team_2_control/total_frames*100:.1f}%)")
        
    except Exception as e:
        print(f"❌ 控球分析失败: {e}")
        # Create default ball control array
        team_ball_control = np.ones(len(video_frames), dtype=int)
    
    # Generate tactical views and analysis
    print("\n🎯 生成战术分析...")
    tactical_frames = []
    ball_path = []
    
    try:
        # Process each frame for tactical view
        for frame_num in tqdm(range(len(video_frames)), desc="生成战术视图"):
            frame = video_frames[frame_num]
            
            # Update transformer every 10 frames for stability
            if frame_num % 10 == 0:
                success = pitch_analyzer.update_transformer(frame)
                if not success and frame_num == 0:
                    print(f"   ⚠️  帧 {frame_num}: 无法检测到足够的球场关键点")
            
            if pitch_analyzer.transformer is None:
                # Create a default tactical view if transformer fails
                tactical_view = pitch_analyzer.draw_pitch(scale=5.0, padding=50)
                cv2.putText(tactical_view, f"Frame: {frame_num} (No pitch detection)", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                tactical_frames.append(tactical_view)
                ball_path.append(np.array([]))
                continue
                
            # Create tactical view
            tactical_view = pitch_analyzer.draw_pitch(scale=5.0, padding=50)
            
            # Get player positions
            players_dict = tracks['players'][frame_num]
            if players_dict:
                players_xy = []
                teams = []
                
                for player_id, player_data in players_dict.items():
                    bbox = player_data['bbox']
                    center = get_center_of_bbox(bbox)
                    players_xy.append([center[0], center[1]])
                    teams.append(player_data.get('team', 1))
                
                # Transform to pitch coordinates
                players_xy = np.array(players_xy)
                if len(players_xy) > 0:
                    try:
                        pitch_players_xy = pitch_analyzer.transformer.transform_points(players_xy)
                        
                        # Separate teams
                        teams = np.array(teams)
                        team1_xy = pitch_players_xy[teams == 1]
                        team2_xy = pitch_players_xy[teams == 2]
                        
                        # Draw Voronoi diagram
                        if len(team1_xy) > 0 and len(team2_xy) > 0:
                            tactical_view = pitch_analyzer.draw_voronoi_diagram(
                                tactical_view, team1_xy, team2_xy, 
                                scale=5.0, padding=50, opacity=0.4
                            )
                        
                        # Draw players
                        tactical_view = pitch_analyzer.draw_players_on_pitch(
                            tactical_view, pitch_players_xy, teams,
                            scale=5.0, padding=50
                        )
                    except Exception as e:
                        print(f"   ⚠️  帧 {frame_num}: 球员坐标转换失败: {e}")
            
            # Get ball position
            if frame_num < len(tracks['balls']) and 1 in tracks['balls'][frame_num]:
                try:
                    ball_bbox = tracks['balls'][frame_num][1]['bbox']
                    ball_center = get_center_of_bbox(ball_bbox)
                    ball_xy = np.array([[ball_center[0], ball_center[1]]])
                    
                    # Transform to pitch coordinates
                    pitch_ball_xy = pitch_analyzer.transformer.transform_points(ball_xy)
                    
                    if len(pitch_ball_xy) > 0:
                        ball_path.append(pitch_ball_xy[0])
                        
                        # Draw ball
                        tactical_view = pitch_analyzer.draw_ball_on_pitch(
                            tactical_view, pitch_ball_xy[0],
                            scale=5.0, padding=50
                        )
                    else:
                        ball_path.append(np.array([]))
                except Exception as e:
                    ball_path.append(np.array([]))
            else:
                ball_path.append(np.array([]))
            
            # Draw ball path (last 30 frames)
            if len(ball_path) > 1:
                recent_path = ball_path[-30:]
                tactical_view = pitch_analyzer.draw_ball_path(
                    tactical_view, recent_path,
                    scale=5.0, padding=50
                )
            
            # Add frame info
            cv2.putText(tactical_view, f"Frame: {frame_num}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Add possession info
            if frame_num < len(team_ball_control):
                possession_team = team_ball_control[frame_num]
                possession_text = f"Possession: Team {possession_team}"
                color = (255, 100, 0) if possession_team == 1 else (255, 20, 147)
                cv2.putText(tactical_view, possession_text, (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            tactical_frames.append(tactical_view)
        
        print(f"   ✅ 生成了 {len(tactical_frames)} 帧战术视图")
        
    except Exception as e:
        print(f"❌ 战术分析失败: {e}")
        tactical_frames = []
    
    # Generate annotated video frames
    print("\n🎨 生成标注视频...")
    try:
        output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)
        print(f"   ✅ 生成了 {len(output_video_frames)} 帧标注视频")
    except Exception as e:
        print(f"❌ 标注视频生成失败: {e}")
        output_video_frames = video_frames  # Use original frames as fallback
    
    # Create combined view (side by side)
    print("\n🎬 生成组合视图...")
    combined_frames = []
    
    try:
        for i in range(min(len(output_video_frames), len(tactical_frames))):
            # Resize frames to same height
            h1, w1 = output_video_frames[i].shape[:2]
            h2, w2 = tactical_frames[i].shape[:2]
            
            # Scale tactical view to match video height
            scale_factor = h1 / h2
            new_w2 = int(w2 * scale_factor)
            tactical_resized = cv2.resize(tactical_frames[i], (new_w2, h1))
            
            # Combine side by side
            combined = np.hstack([output_video_frames[i], tactical_resized])
            combined_frames.append(combined)
        
        print(f"   ✅ 生成了 {len(combined_frames)} 帧组合视图")
    except Exception as e:
        print(f"❌ 组合视图生成失败: {e}")
        combined_frames = []
    
    # Save videos
    print("\n💾 保存输出...")
    
    try:
        # Save annotated video
        save_video(output_video_frames, output_video_path)
        print(f"   ✅ 标注视频: {output_video_path}")
    except Exception as e:
        print(f"   ❌ 保存标注视频失败: {e}")
    
    try:
        # Save tactical view
        if tactical_frames:
            save_video(tactical_frames, output_tactical_path)
            print(f"   ✅ 战术视图: {output_tactical_path}")
    except Exception as e:
        print(f"   ❌ 保存战术视图失败: {e}")
    
    try:
        # Save combined view
        if combined_frames:
            save_video(combined_frames, output_combined_path)
            print(f"   ✅ 组合视图: {output_combined_path}")
    except Exception as e:
        print(f"   ❌ 保存组合视图失败: {e}")
    
    # Generate final ball path visualization
    if ball_path:
        print("\n📈 生成球路径总览...")
        try:
            final_pitch = pitch_analyzer.draw_pitch(scale=5.0, padding=50)
            
            # Smooth the path
            smoothed_path = pitch_analyzer.smooth_ball_path(ball_path, window_size=5)
            
            # Draw complete path
            final_pitch = pitch_analyzer.draw_ball_path(
                final_pitch, smoothed_path,
                scale=5.0, padding=50
            )
            
            # Save as image
            cv2.imwrite("IO/output_videos/ball_path_overview.jpg", final_pitch)
            print(f"   ✅ 球路径总览: IO/output_videos/ball_path_overview.jpg")
        except Exception as e:
            print(f"   ❌ 球路径总览生成失败: {e}")
    
    print("\n🎉 处理完成！")
    print("=" * 50)
    
    # Print summary
    print("\n📋 处理总结:")
    print(f"   输入视频: {input_video_path}")
    print(f"   处理帧数: {len(video_frames)}")
    
    if tracks and 'players' in tracks and len(tracks['players']) > 0:
        print(f"   检测球员: {len(tracks['players'][0])} (第一帧)")
    
    if tracks and 'balls' in tracks:
        improved_ball_count = len([t for t in tracks['balls'] if t])
        print(f"   球追踪率: {improved_ball_count}/{len(tracks['balls'])} ({improved_ball_count/len(tracks['balls'])*100:.1f}%)")
    
    if 'team_1_control' in locals() and 'team_2_control' in locals():
        print(f"   控球率: 队伍1={team_1_control/total_frames*100:.1f}%, 队伍2={team_2_control/total_frames*100:.1f}%")
    
    print("\n   输出文件:")
    if os.path.exists(output_video_path):
        print(f"   - {output_video_path}")
    if os.path.exists(output_tactical_path):
        print(f"   - {output_tactical_path}")
    if os.path.exists(output_combined_path):
        print(f"   - {output_combined_path}")
    if os.path.exists("IO/output_videos/ball_path_overview.jpg"):
        print(f"   - IO/output_videos/ball_path_overview.jpg")


if __name__ == "__main__":
    main()