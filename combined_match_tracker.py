#!/usr/bin/env python3
"""
Combined Match Scene Analysis and Tracking
Combines match scene detection with object tracking in a single pipeline.

This script:
1. Analyzes video to identify match scenes using ML classifier
2. Applies object tracking (players, ball, referee) to match scenes only  
3. Assigns team colors and tracks ball possession
4. Outputs both match scene data and fully tracked video

Usage:
    python combined_match_tracker.py <video_path> [options]

Example:
    python combined_match_tracker.py input_videos/match.mp4
    python combined_match_tracker.py video.mp4 --confidence 0.7 --tracker-model models/best.pt
"""

import os
import sys
import argparse
import time
import numpy as np
import cv2
from datetime import datetime

# Import our modules
from match_scene_analyzer import MatchSceneAnalyzer
from trackers import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from utils import save_video

class CombinedMatchTracker:
    def __init__(self, scene_model_path="models/classifier.pth", 
                 tracker_model_path="models/best.pt", 
                 output_dir="combined_output"):
        """
        Initialize combined match scene analyzer and tracker
        
        Args:
            scene_model_path: Path to scene classification model
            tracker_model_path: Path to YOLO tracking model
            output_dir: Directory for output files
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize scene analyzer
        print("Initializing Match Scene Analyzer...")
        self.scene_analyzer = MatchSceneAnalyzer(
            model_path=scene_model_path,
            output_dir=output_dir
        )
        
        # Initialize tracker
        print("Initializing Object Tracker...")
        self.tracker = Tracker(tracker_model_path)
        
        # Initialize team and ball assigners
        self.team_assigner = TeamAssigner()
        self.player_assigner = PlayerBallAssigner()
        
        print("Combined Match Tracker initialized successfully!")
    
    def extract_match_scene_frames(self, video_path, match_scenes):
        """
        Extract frames from identified match scenes
        
        Args:
            video_path: Path to source video
            match_scenes: List of match scene dictionaries with start/end times
            
        Returns:
            List of video frames from match scenes
        """
        print(f"Extracting frames from {len(match_scenes)} match scenes...")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        all_frames = []
        frame_metadata = []
        
        try:
            for i, scene in enumerate(match_scenes):
                print(f"  Extracting scene {i+1}/{len(match_scenes)}: "
                      f"{scene['start_time']:.1f}s - {scene['end_time']:.1f}s")
                
                start_frame = int(scene['start_time'] * fps)
                end_frame = int(scene['end_time'] * fps)
                
                # Seek to scene start
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                
                # Extract frames from this scene
                current_frame_num = start_frame
                while current_frame_num <= end_frame:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    all_frames.append(frame)
                    frame_metadata.append({
                        'original_frame_number': current_frame_num,
                        'timestamp': current_frame_num / fps,
                        'scene_index': i,
                        'scene_start_time': scene['start_time'],
                        'scene_end_time': scene['end_time']
                    })
                    
                    current_frame_num += 1
        
        finally:
            cap.release()
        
        print(f"Extracted {len(all_frames)} frames from match scenes")
        return all_frames, frame_metadata
    
    def apply_tracking_to_frames(self, frames, use_stub=True, stub_path=None):
        """
        Apply object tracking to extracted frames
        
        Args:
            frames: List of video frames
            use_stub: Whether to use cached tracking results
            stub_path: Path to tracking stub file
            
        Returns:
            Tracking results dictionary
        """
        print("Applying object tracking to match scene frames...")
        
        # Generate stub path if not provided
        if stub_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            stub_path = os.path.join(self.output_dir, f"track_stub_{timestamp}.pkl")
        
        # Get object tracks
        tracks = self.tracker.get_object_trackers(
            frames,
            read_from_stub=use_stub,
            stub_path=stub_path
        )
        
        # Interpolate ball positions
        print("Interpolating ball positions...")
        tracks['balls'] = self.tracker.interpolate_ball_positions(tracks['balls'])
        
        return tracks
    
    def assign_teams_and_ball_possession(self, frames, tracks):
        """
        Assign team colors and track ball possession
        
        Args:
            frames: Video frames
            tracks: Tracking results
            
        Returns:
            Updated tracks with team assignments and ball possession data
        """
        print("Assigning team colors...")
        
        # Assign team colors based on first frame with players
        for frame_idx in range(len(frames)):
            if frame_idx < len(tracks['players']) and tracks['players'][frame_idx]:
                self.team_assigner.assign_team_color(frames[frame_idx], tracks['players'][frame_idx])
                break
        
        # Apply team assignments to all players
        print("Applying team assignments...")
        for frame_num, player_track in enumerate(tracks['players']):
            for player_id, track in player_track.items():
                team = self.team_assigner.get_player_team(
                    frames[frame_num], track['bbox'], player_id
                )
                tracks['players'][frame_num][player_id]['team'] = team
                tracks['players'][frame_num][player_id]['team_color'] = self.team_assigner.team_colors[team]
        
        # Track ball possession
        print("Tracking ball possession...")
        team_ball_control = []
        
        for frame_num, player_track in enumerate(tracks['players']):
            # Check if ball exists in this frame
            if frame_num < len(tracks['balls']) and 1 in tracks['balls'][frame_num]:
                ball_bbox = tracks['balls'][frame_num][1]['bbox']
                assigned_player = self.player_assigner.assign_ball_to_players(player_track, ball_bbox)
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
        
        return tracks, np.array(team_ball_control)
    
    def process_video(self, video_path, confidence=0.8, min_duration=2.0, 
                     output_video=True, max_scenes=None):
        """
        Main processing pipeline: analyze scenes + apply tracking
        
        Args:
            video_path: Path to input video
            confidence: Confidence threshold for scene classification
            min_duration: Minimum duration for match scenes (seconds)
            output_video: Whether to generate output video
            max_scenes: Maximum number of scenes to process (None = all)
            
        Returns:
            Dictionary with all results
        """
        print("=" * 60)
        print("COMBINED MATCH SCENE ANALYSIS AND TRACKING")
        print("=" * 60)
        print(f"Input video: {video_path}")
        print(f"Scene confidence threshold: {confidence}")
        print(f"Minimum scene duration: {min_duration}s")
        
        # Step 1: Analyze video for match scenes
        print("\n📹 STEP 1: Analyzing video for match scenes...")
        
        # Set analyzer parameters
        self.scene_analyzer.confidence_threshold = confidence
        self.scene_analyzer.min_scene_duration = min_duration
        
        analysis_results = self.scene_analyzer.analyze_video(video_path)
        
        match_scenes = analysis_results['match_scenes']
        print(f"Found {len(match_scenes)} match scenes")
        
        if not match_scenes:
            print("❌ No match scenes found. Exiting.")
            return None
        
        # Limit scenes if requested
        if max_scenes and len(match_scenes) > max_scenes:
            print(f"Limiting to first {max_scenes} scenes")
            match_scenes = match_scenes[:max_scenes]
        
        # Step 2: Extract frames from match scenes
        print("\n🎬 STEP 2: Extracting frames from match scenes...")
        frames, frame_metadata = self.extract_match_scene_frames(video_path, match_scenes)
        
        if not frames:
            print("❌ No frames extracted. Exiting.")
            return None
        
        # Step 3: Apply object tracking
        print("\n🎯 STEP 3: Applying object tracking...")
        tracks = self.apply_tracking_to_frames(frames)
        
        # Step 4: Assign teams and track ball possession
        print("\n⚽ STEP 4: Assigning teams and tracking ball possession...")
        tracks, team_ball_control = self.assign_teams_and_ball_possession(frames, tracks)
        
        # Step 5: Generate output video (optional)
        output_video_path = None
        if output_video:
            print("\n🎥 STEP 5: Generating annotated video...")
            annotated_frames = self.tracker.draw_annotations(frames, tracks, team_ball_control)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_video_path = os.path.join(self.output_dir, f"tracked_match_scenes_{timestamp}.avi")
            save_video(annotated_frames, output_video_path)
            print(f"✅ Annotated video saved: {output_video_path}")
        
        # Step 6: Save comprehensive results
        print("\n💾 STEP 6: Saving results...")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        results = {
            'video_path': video_path,
            'processing_timestamp': datetime.now().isoformat(),
            'parameters': {
                'confidence_threshold': confidence,
                'min_scene_duration': min_duration,
                'scenes_processed': len(match_scenes)
            },
            'match_scenes': match_scenes,
            'scene_analysis': analysis_results,
            'tracking_data': tracks,
            'team_ball_control': team_ball_control.tolist(),
            'frame_metadata': frame_metadata,
            'output_video_path': output_video_path,
            'total_match_frames': len(frames)
        }
        
        # Save to pickle
        results_path = os.path.join(self.output_dir, f"combined_results_{timestamp}.pkl")
        import pickle
        with open(results_path, 'wb') as f:
            pickle.dump(results, f)
        
        # Save summary text
        summary_path = os.path.join(self.output_dir, f"summary_{timestamp}.txt")
        self.save_summary(results, summary_path)
        
        print(f"✅ Complete results saved: {results_path}")
        print(f"✅ Summary saved: {summary_path}")
        
        print("\n" + "=" * 60)
        print("🎉 PROCESSING COMPLETE!")
        print("=" * 60)
        print(f"Match scenes found: {len(match_scenes)}")
        print(f"Total frames processed: {len(frames)}")
        print(f"Output directory: {self.output_dir}")
        
        return results
    
    def save_summary(self, results, summary_path):
        """Save a human-readable summary of results"""
        with open(summary_path, 'w') as f:
            f.write("COMBINED MATCH ANALYSIS AND TRACKING SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Video: {results['video_path']}\n")
            f.write(f"Processed: {results['processing_timestamp']}\n")
            f.write(f"Total match scenes: {len(results['match_scenes'])}\n")
            f.write(f"Total frames processed: {results['total_match_frames']}\n\n")
            
            f.write("MATCH SCENES:\n")
            f.write("-" * 20 + "\n")
            for i, scene in enumerate(results['match_scenes'], 1):
                duration = scene['end_time'] - scene['start_time']
                f.write(f"{i:2d}. {scene['start_time']:6.1f}s - {scene['end_time']:6.1f}s "
                       f"(Duration: {duration:.1f}s, Confidence: {scene.get('confidence', 'N/A'):.3f})\n")
            
            f.write(f"\nOutput video: {results['output_video_path']}\n")

def main():
    parser = argparse.ArgumentParser(
        description='Combined football match scene analysis and tracking',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python combined_match_tracker.py input_videos/match.mp4
  python combined_match_tracker.py video.mp4 --confidence 0.7 --min-duration 3.0
  python combined_match_tracker.py video.mp4 --max-scenes 5 --no-video

This script combines match scene detection with object tracking:
1. Identifies match scenes using ML classifier
2. Extracts frames from match scenes only
3. Applies YOLO-based tracking to players, ball, and referees
4. Assigns team colors and tracks ball possession
5. Generates annotated video and comprehensive results
        """
    )
    
    parser.add_argument('video_path', help='Path to input video file')
    
    parser.add_argument('--scene-model', 
                       default='models/classifier.pth',
                       help='Path to scene classification model')
    
    parser.add_argument('--tracker-model',
                       default='models/best.pt', 
                       help='Path to YOLO tracking model')
    
    parser.add_argument('--output', '-o',
                       default='combined_output',
                       help='Output directory for results')
    
    parser.add_argument('--confidence', '-c',
                       type=float, default=0.8,
                       help='Confidence threshold for scene classification (0.0-1.0)')
    
    parser.add_argument('--min-duration',
                       type=float, default=2.0,
                       help='Minimum duration for match scenes (seconds)')
    
    parser.add_argument('--max-scenes',
                       type=int, default=None,
                       help='Maximum number of scenes to process (for testing)')
    
    parser.add_argument('--no-video',
                       action='store_true',
                       help='Skip video output generation (faster)')
    
    args = parser.parse_args()
    
    # Validate input
    if not os.path.exists(args.video_path):
        print(f"❌ Error: Video file not found: {args.video_path}")
        return 1
    
    if not os.path.exists(args.scene_model):
        print(f"❌ Error: Scene model not found: {args.scene_model}")
        return 1
    
    if not os.path.exists(args.tracker_model):
        print(f"❌ Error: Tracker model not found: {args.tracker_model}")
        return 1
    
    try:
        # Create combined processor
        processor = CombinedMatchTracker(
            scene_model_path=args.scene_model,
            tracker_model_path=args.tracker_model,
            output_dir=args.output
        )
        
        # Process video
        results = processor.process_video(
            video_path=args.video_path,
            confidence=args.confidence,
            min_duration=args.min_duration,
            output_video=not args.no_video,
            max_scenes=args.max_scenes
        )
        
        if results is None:
            return 1
        
        return 0
        
    except KeyboardInterrupt:
        print("\n❌ Processing interrupted by user")
        return 1
    except Exception as e:
        print(f"❌ Error during processing: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())