#!/usr/bin/env python3
"""
Football Match Scene Analyzer
Analyzes videos using a trained ML model to identify match scenes vs non-match scenes.
Optimized for M3 MacBook Pro with 24GB RAM.

Usage:
    python analyze_match_scenes.py <video_path> [options]

Example:
    python analyze_match_scenes.py input_videos/match.mp4
    python analyze_match_scenes.py video.mp4 --model models/classifier.pth --confidence 0.7
"""

import os
import sys
import argparse
import time
from match_scene_analyzer import MatchSceneAnalyzer

def main():
    parser = argparse.ArgumentParser(
        description='Analyze football video to identify match scenes using ML classifier',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyze_match_scenes.py input_videos/match.mp4
  python analyze_match_scenes.py video.mp4 --confidence 0.7 --min-duration 3.0
  python analyze_match_scenes.py video.mp4 --frame-skip 5 --batch-size 4

Output files:
  - match_scenes_TIMESTAMP.pkl: Complete analysis data (for further processing)
  - match_times_TIMESTAMP.txt: Simple text file with match scene times

Memory optimization for M3 MacBook:
  - Uses MPS (Metal Performance Shaders) for acceleration
  - Processes frames in small batches to prevent OOM
  - Automatic garbage collection between batches
  - Skip frames for faster processing
        """
    )
    
    parser.add_argument('video_path', 
                       help='Path to the input football video file')
    
    parser.add_argument('--model', '-m',
                       default='models/classifier.pth',
                       help='Path to the trained classifier model (default: models/classifier.pth)')
    
    parser.add_argument('--output', '-o',
                       default='match_scenes_output',
                       help='Output directory (default: match_scenes_output)')
    
    parser.add_argument('--confidence', '-c',
                       type=float,
                       default=0.6,
                       help='Confidence threshold for match classification (default: 0.6)')
    
    parser.add_argument('--min-duration',
                       type=float,
                       default=2.0,
                       help='Minimum scene duration in seconds (default: 2.0)')
    
    parser.add_argument('--frame-skip',
                       type=int,
                       default=3,
                       help='Process every Nth frame (default: 3, higher = faster but less accurate)')
    
    parser.add_argument('--batch-size',
                       type=int,
                       default=None,
                       help='Batch size for processing (default: auto-detect based on device)')
    
    parser.add_argument('--load-results',
                       help='Load and display results from existing pickle file')
    
    parser.add_argument('--export-only',
                       action='store_true',
                       help='Only export results from existing pickle file (requires --load-results)')
    
    args = parser.parse_args()
    
    # Handle loading existing results
    if args.load_results:
        if not os.path.exists(args.load_results):
            print(f"Error: Results file not found: {args.load_results}")
            return 1
        
        # Create analyzer just for export functions
        analyzer = MatchSceneAnalyzer(output_dir=args.output)
        data = analyzer.load_results(args.load_results)
        
        if args.export_only:
            # Export text file
            analyzer.export_match_times_txt(data['analysis_result'])
            print("Export completed!")
        else:
            # Display summary
            result = data['analysis_result']
            print("\nLoaded Analysis Summary:")
            print("=" * 50)
            print(f"Video: {result['video_path']}")
            print(f"Analysis date: {data['analysis_timestamp']}")
            print(f"Match scenes found: {len(result['match_scenes'])}")
            
            total_match_time = sum(scene['duration'] for scene in result['match_scenes'])
            video_duration = result['video_info']['duration']
            match_percentage = (total_match_time / video_duration) * 100 if video_duration > 0 else 0
            
            print(f"Total match time: {total_match_time:.1f}s ({total_match_time/60:.1f}min)")
            print(f"Match percentage: {match_percentage:.1f}% of video")
            
            # Export text file too
            analyzer.export_match_times_txt(result)
        
        return 0
    
    # Validate input
    if not os.path.exists(args.video_path):
        print(f"Error: Video file not found: {args.video_path}")
        return 1
    
    if not os.path.exists(args.model):
        print(f"Warning: Model file not found: {args.model}")
        print("Will use fallback random classification for testing.")
    
    # Create analyzer
    print("Initializing Match Scene Analyzer...")
    print(f"Video: {args.video_path}")
    print(f"Model: {args.model}")
    print(f"Output directory: {args.output}")
    print(f"Configuration:")
    print(f"  Confidence threshold: {args.confidence}")
    print(f"  Minimum scene duration: {args.min_duration}s")
    print(f"  Frame skip: {args.frame_skip}")
    if args.batch_size:
        print(f"  Batch size: {args.batch_size}")
    
    analyzer = MatchSceneAnalyzer(
        model_path=args.model,
        output_dir=args.output
    )
    
    # Set parameters
    analyzer.confidence_threshold = args.confidence
    analyzer.min_scene_duration = args.min_duration
    analyzer.frame_skip = args.frame_skip
    
    if args.batch_size:
        analyzer.batch_size = args.batch_size
    
    # Progress tracking
    start_time = time.time()
    last_progress_time = start_time
    
    def progress_callback(progress, current_frame, total_frames):
        nonlocal last_progress_time
        current_time = time.time()
        
        # Update every 2 seconds
        if current_time - last_progress_time >= 2.0:
            elapsed = current_time - start_time
            if progress > 0:
                eta = (elapsed / progress) - elapsed
                print(f"\rProgress: {progress*100:.1f}% "
                      f"({current_frame}/{total_frames}) "
                      f"Elapsed: {elapsed:.0f}s "
                      f"ETA: {eta:.0f}s", end='', flush=True)
            last_progress_time = current_time
    
    try:
        print("\nStarting video analysis...")
        
        # Analyze video
        result = analyzer.analyze_video(args.video_path, progress_callback)
        
        print()  # New line after progress
        
        # Save results
        pickle_file = analyzer.save_results(result)
        text_file = analyzer.export_match_times_txt(result)
        
        print("\n" + "="*60)
        print("ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Results saved to:")
        print(f"  Pickle file: {pickle_file}")
        print(f"  Text file: {text_file}")
        
        # Quick summary
        match_scenes = result['match_scenes']
        total_match_time = sum(scene['duration'] for scene in match_scenes)
        
        print(f"\nQuick Summary:")
        print(f"  Match scenes found: {len(match_scenes)}")
        print(f"  Total match time: {total_match_time:.1f}s ({total_match_time/60:.1f}min)")
        print(f"  Processing time: {result['analysis_stats']['processing_time']:.1f}s")
        print(f"  Processing speed: {result['analysis_stats']['processing_fps']:.1f} FPS")
        
        if match_scenes:
            print(f"\nNext steps:")
            print(f"  1. Review the match times in: {text_file}")
            print(f"  2. Use the pickle file for further processing (tracking, etc.)")
            print(f"  3. To reload results: python analyze_match_scenes.py --load-results {pickle_file}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\nAnalysis interrupted by user")
        return 1
        
    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()
        return 1

def show_usage_examples():
    """Show usage examples"""
    examples = """
USAGE EXAMPLES:

1. Basic analysis:
   python analyze_match_scenes.py input_videos/match.mp4

2. Custom confidence threshold:
   python analyze_match_scenes.py video.mp4 --confidence 0.7

3. Faster processing (skip more frames):
   python analyze_match_scenes.py video.mp4 --frame-skip 5

4. Memory-constrained processing:
   python analyze_match_scenes.py video.mp4 --batch-size 4 --frame-skip 5

5. Load and view previous results:
   python analyze_match_scenes.py --load-results match_scenes_output/match_scenes_20231215_143022.pkl

6. Export text file from existing results:
   python analyze_match_scenes.py --load-results results.pkl --export-only

MEMORY OPTIMIZATION TIPS:
- Use --frame-skip 5 or higher for large videos
- Reduce --batch-size if you get out-of-memory errors
- Close other applications to free up RAM
- For very large videos, consider splitting them first

OUTPUT EXPLANATION:
- Pickle files contain complete analysis data for further processing
- Text files contain simple time ranges for manual review
- Match scenes are identified with confidence scores
- Minimum duration filter removes very short scenes
    """
    print(examples)

if __name__ == "__main__":
    if len(sys.argv) == 1:
        show_usage_examples()
        sys.exit(1)
    
    sys.exit(main())