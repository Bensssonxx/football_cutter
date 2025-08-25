import numpy as np
from utils import read_video, save_video
from trackers import Tracker
import cv2
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner

def main():
    # read video 
    video_frames = read_video("input_videos/1.mp4")

    # initialize tracker
    tracker = Tracker("models/best.pt")

    tracks = tracker.get_object_trackers(video_frames,
                                         read_from_stub=True,
                                         stub_path="stubs/track_stub.pkl")
    
    # interpolate ball positions
    tracks['balls'] = tracker.interpolate_ball_positions(tracks['balls'])

    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], tracks['players'][0])

    for frame_num, player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num], track['bbox'], player_id)

            tracks['players'][frame_num][player_id]['team'] = team
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]


    # Assign ball Acquisition
    player_assigner = PlayerBallAssigner()
    team_ball_control = []
    for frame_num, player_track in enumerate(tracks['players']):
        # Check if ball exists in this frame
        if frame_num < len(tracks['balls']) and 1 in tracks['balls'][frame_num]:
            ball_bbox = tracks['balls'][frame_num][1]['bbox']
            assigned_player = player_assigner.assign_ball_to_players(player_track, ball_bbox)
        else:
            assigned_player = -1  # No ball detected in this frame

        if assigned_player != -1:
            tracks['players'][frame_num][assigned_player]['has_ball'] = True
            team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])
        else:
            # Use previous team control or default to team 1 if first frame
            if team_ball_control:
                team_ball_control.append(team_ball_control[-1])
            else:
                team_ball_control.append(1)  # Default to team 1
    team_ball_control = np.array(team_ball_control)
    

    # draw output
    ## Draw objects tracks
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)
    
    # save video
    save_video(output_video_frames, "output_videos/processed_video.avi")
    print("视频处理完成。")

if __name__ == "__main__":
    main()
