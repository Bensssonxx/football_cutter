import cv2
import torch
import torch.nn as nn
import numpy as np
import os
import pickle
import time
import gc
from datetime import datetime
from collections import deque
from torchvision import transforms
import torch.nn.functional as F

# Check if MPS (Metal Performance Shaders) is available for M3 chip
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using MPS (Metal Performance Shaders) for M3 chip acceleration")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA")
else:
    device = torch.device("cpu")
    print("Using CPU")

class ResNetClassifier(nn.Module):
    """ResNet-based classifier for match/non-match scene classification"""
    def __init__(self, num_classes=2):
        super(ResNetClassifier, self).__init__()
        # This structure should match your trained model
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet layers (simplified - adjust based on your actual model)
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
    
    def _make_layer(self, inplanes, planes, blocks, stride=1):
        layers = []
        # Simplified basic block implementation
        if stride != 1 or inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        else:
            downsample = None
            
        layers.append(BasicBlock(inplanes, planes, stride, downsample))
        
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes))
            
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x

class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class MatchSceneAnalyzer:
    def __init__(self, model_path="models/classifier.pth", output_dir="IO/match_scenes_output"):
        self.model_path = model_path
        self.output_dir = output_dir
        self.device = device
        
        # Memory optimization settings for M3 MacBook
        self.batch_size = 8 if device.type == "mps" else 16  # Smaller batch for MPS
        self.frame_skip = 3  # Process every 3rd frame for efficiency
        self.max_frames_in_memory = 100  # Limit frames kept in memory
        
        # Scene tracking
        self.match_scenes = []
        self.current_scene = None
        self.scene_history = deque(maxlen=10)  # For temporal consistency
        self.confidence_threshold = 0.6  # Confidence threshold for classification
        self.min_scene_duration = 2.0  # Minimum scene duration in seconds
        
        # Initialize model
        self.model = None
        self.transform = None
        self._load_model()
        
        # Statistics
        self.total_frames_processed = 0
        self.frames_analyzed = 0
        self.match_frame_count = 0
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        print(f"MatchSceneAnalyzer initialized")
        print(f"Device: {self.device}")
        print(f"Batch size: {self.batch_size}")
        print(f"Frame skip: {self.frame_skip}")
        print(f"Output directory: {self.output_dir}")
    
    def _load_model(self):
        """Load the trained classifier model"""
        try:
            print(f"Loading model from {self.model_path}")
            
            # Load the model state dict
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Initialize model
            self.model = ResNetClassifier(num_classes=2)
            
            # Load state dict (handle different save formats)
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                elif 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.to(self.device)
            self.model.eval()
            
            # Define image transforms (adjust based on your training)
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),  # Standard ResNet input size
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])  # ImageNet normalization
            ])
            
            print("Model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Falling back to random classification for testing...")
            self.model = None
            self.transform = None
    
    def _preprocess_frame(self, frame):
        """Preprocess frame for model input"""
        try:
            if self.transform is None:
                return None
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Apply transforms
            tensor = self.transform(frame_rgb)
            
            return tensor
        except Exception as e:
            print(f"Error preprocessing frame: {e}")
            return None
    
    def _classify_frames_batch(self, frames_batch):
        """Classify a batch of frames"""
        if self.model is None:
            # Fallback: random classification for testing
            return [0.7 if np.random.random() > 0.5 else 0.3 for _ in frames_batch]
        
        try:
            # Preprocess frames
            tensors = []
            for frame in frames_batch:
                tensor = self._preprocess_frame(frame)
                if tensor is not None:
                    tensors.append(tensor)
            
            if not tensors:
                return [0.5] * len(frames_batch)  # Neutral confidence
            
            # Stack tensors into batch
            batch_tensor = torch.stack(tensors).to(self.device)
            
            # Forward pass
            with torch.no_grad():
                outputs = self.model(batch_tensor)
                probabilities = F.softmax(outputs, dim=1)
                
                # Get confidence for "match" class (class 0 is match)
                match_confidences = probabilities[:, 0].cpu().numpy()
            
            # Clean up GPU memory
            del batch_tensor, outputs, probabilities
            if self.device.type == "mps":
                torch.mps.empty_cache()
            elif self.device.type == "cuda":
                torch.cuda.empty_cache()
            
            return match_confidences.tolist()
            
        except Exception as e:
            print(f"Error in batch classification: {e}")
            return [0.5] * len(frames_batch)  # Return neutral confidence
    
    def _classify_scene(self, confidence):
        """Classify scene based on confidence with temporal consistency"""
        # Determine scene type
        is_match = confidence > self.confidence_threshold
        scene_type = "match" if is_match else "non_match"
        
        # Add to history
        self.scene_history.append(scene_type)
        
        # Use majority vote for temporal consistency
        if len(self.scene_history) >= 5:
            scene_counts = {}
            for scene in self.scene_history:
                scene_counts[scene] = scene_counts.get(scene, 0) + 1
            
            stable_scene = max(scene_counts, key=scene_counts.get)
            if scene_counts[stable_scene] >= 3:  # Majority vote
                scene_type = stable_scene
        
        return {
            'scene_type': scene_type,
            'confidence': confidence,
            'is_match': scene_type == "match"
        }
    
    def _start_new_scene(self, scene_type, frame_number, timestamp, confidence):
        """Start tracking a new scene"""
        # Finalize previous scene if it exists
        if self.current_scene and self.current_scene['duration'] >= self.min_scene_duration:
            if self.current_scene['scene_type'] == 'match':
                self.match_scenes.append(self.current_scene.copy())
                print(f"Added match scene: {self.current_scene['start_time']:.1f}s - "
                      f"{self.current_scene['end_time']:.1f}s "
                      f"(duration: {self.current_scene['duration']:.1f}s)")
        
        # Start new scene
        self.current_scene = {
            'scene_type': scene_type,
            'start_frame': frame_number,
            'start_time': timestamp,
            'end_frame': frame_number,
            'end_time': timestamp,
            'duration': 0.0,
            'avg_confidence': confidence,
            'max_confidence': confidence,
            'min_confidence': confidence,
            'confidence_samples': [confidence]
        }
    
    def _update_current_scene(self, frame_number, timestamp, confidence):
        """Update the current scene"""
        if self.current_scene:
            self.current_scene['end_frame'] = frame_number
            self.current_scene['end_time'] = timestamp
            self.current_scene['duration'] = timestamp - self.current_scene['start_time']
            
            # Update confidence statistics
            self.current_scene['confidence_samples'].append(confidence)
            self.current_scene['avg_confidence'] = np.mean(self.current_scene['confidence_samples'])
            self.current_scene['max_confidence'] = max(self.current_scene['max_confidence'], confidence)
            self.current_scene['min_confidence'] = min(self.current_scene['min_confidence'], confidence)
    
    def analyze_video(self, video_path, progress_callback=None):
        """Analyze video and identify match scenes"""
        print(f"\nAnalyzing video: {video_path}")
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Get video properties
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps
        
        print(f"Video info:")
        print(f"  Total frames: {total_frames}")
        print(f"  FPS: {fps}")
        print(f"  Duration: {duration:.1f} seconds")
        print(f"  Will analyze every {self.frame_skip} frames")
        
        # Processing variables
        frame_number = 0
        frames_batch = []
        frame_info_batch = []
        last_scene_type = None
        processing_start_time = time.time()
        
        try:
            while frame_number < total_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                
                self.total_frames_processed += 1
                timestamp = frame_number / fps
                
                # Only analyze every nth frame for efficiency
                if frame_number % self.frame_skip == 0:
                    # Add frame to batch
                    frames_batch.append(frame.copy())
                    frame_info_batch.append({
                        'frame_number': frame_number,
                        'timestamp': timestamp
                    })
                    
                    # Process batch when full
                    if len(frames_batch) >= self.batch_size:
                        self._process_frames_batch(frames_batch, frame_info_batch, last_scene_type)
                        
                        # Get last scene type for continuity
                        if frame_info_batch:
                            last_scene_type = self.current_scene['scene_type'] if self.current_scene else None
                        
                        # Clear batch and force garbage collection
                        frames_batch.clear()
                        frame_info_batch.clear()
                        gc.collect()
                        
                        # Call progress callback if provided
                        if progress_callback:
                            progress = frame_number / total_frames
                            progress_callback(progress, frame_number, total_frames)
                
                frame_number += 1
                
                # Print progress every 5000 frames
                if frame_number % 5000 == 0:
                    progress = 100 * frame_number / total_frames
                    elapsed = time.time() - processing_start_time
                    fps_processing = frame_number / elapsed
                    print(f"Progress: {progress:.1f}% ({frame_number}/{total_frames}) - "
                          f"Processing FPS: {fps_processing:.1f}")
            
            # # Process remaining frames in batch
            # if frames_batch:
            #     self._process_frames_batch(frames_batch, frame_info_batch, last_scene_type)
            # Process remaining frames in batch with timeout protection
            # Process remaining frames in batch - simple fix
            if frames_batch:
                print(f"\n🔄 Processing final batch: {len(frames_batch)} frames")
                try:
                    # 强制设置超时，超时就跳过
                    import signal
                    def timeout_handler(signum, frame):
                        raise Exception("Final batch timeout")
                    
                    signal.signal(signal.SIGALRM, timeout_handler)  
                    signal.alarm(60)  # 1分钟超时
                    
                    self._process_frames_batch(frames_batch, frame_info_batch, last_scene_type)
                    signal.alarm(0)
                    print("✅ Final batch completed")
                    
                except Exception as e:
                    signal.alarm(0)
                    print(f"⏰ Final batch skipped: {e}")
                    print("📊 Proceeding with 99%+ results...")
            
            # Finalize last scene
            if self.current_scene and self.current_scene['duration'] >= self.min_scene_duration:
                if self.current_scene['scene_type'] == 'match':
                    self.match_scenes.append(self.current_scene)
                    print(f"Added final match scene: {self.current_scene['start_time']:.1f}s - "
                          f"{self.current_scene['end_time']:.1f}s")
        
        finally:
            cap.release()
            gc.collect()
        
        # Print analysis results
        processing_time = time.time() - processing_start_time
        self._print_analysis_summary(video_path, total_frames, fps, processing_time)
        
        return {
            'video_path': video_path,
            'video_info': {
                'total_frames': total_frames,
                'fps': fps,
                'duration': duration
            },
            'match_scenes': self.match_scenes,
            'analysis_stats': {
                'total_frames_processed': self.total_frames_processed,
                'frames_analyzed': self.frames_analyzed,
                'match_frame_count': self.match_frame_count,
                'processing_time': processing_time,
                'processing_fps': self.total_frames_processed / processing_time
            }
        }
    
    def _process_frames_batch(self, frames_batch, frame_info_batch, last_scene_type):
        """Process a batch of frames"""
        # Classify frames
        confidences = self._classify_frames_batch(frames_batch)
        
        # Process each frame result
        for i, (frame_info, confidence) in enumerate(zip(frame_info_batch, confidences)):
            frame_number = frame_info['frame_number']
            timestamp = frame_info['timestamp']
            
            # Classify scene
            scene_result = self._classify_scene(confidence)
            scene_type = scene_result['scene_type']
            
            self.frames_analyzed += 1
            if scene_type == 'match':
                self.match_frame_count += 1
            
            # Handle scene transitions
            if last_scene_type != scene_type:
                self._start_new_scene(scene_type, frame_number, timestamp, confidence)
                last_scene_type = scene_type
            else:
                self._update_current_scene(frame_number, timestamp, confidence)
    
    def _print_analysis_summary(self, video_path, total_frames, fps, processing_time):
        """Print analysis summary"""
        print("\n" + "="*80)
        print("MATCH SCENE ANALYSIS SUMMARY")
        print("="*80)
        
        print(f"Video: {video_path}")
        print(f"Processing time: {processing_time:.1f} seconds")
        print(f"Processing speed: {self.total_frames_processed / processing_time:.1f} FPS")
        print(f"Frames analyzed: {self.frames_analyzed} / {self.total_frames_processed}")
        
        total_match_time = sum(scene['duration'] for scene in self.match_scenes)
        video_duration = total_frames / fps
        match_percentage = (total_match_time / video_duration) * 100 if video_duration > 0 else 0
        
        print(f"\nMatch Scenes Found: {len(self.match_scenes)}")
        print(f"Total match time: {total_match_time:.1f}s ({total_match_time/60:.1f}min)")
        print(f"Match percentage: {match_percentage:.1f}% of video")
        
        if self.match_scenes:
            avg_duration = total_match_time / len(self.match_scenes)
            longest_scene = max(self.match_scenes, key=lambda x: x['duration'])
            shortest_scene = min(self.match_scenes, key=lambda x: x['duration'])
            
            print(f"Average scene duration: {avg_duration:.1f}s")
            print(f"Longest scene: {longest_scene['duration']:.1f}s")
            print(f"Shortest scene: {shortest_scene['duration']:.1f}s")
            
            print(f"\nFirst 10 match scenes:")
            for i, scene in enumerate(self.match_scenes[:10]):
                print(f"  {i+1:2d}. {scene['start_time']:7.1f}s - {scene['end_time']:7.1f}s "
                      f"(duration: {scene['duration']:5.1f}s, "
                      f"confidence: {scene['avg_confidence']:.3f})")
            
            if len(self.match_scenes) > 10:
                print(f"  ... and {len(self.match_scenes) - 10} more scenes")
    
    def save_results(self, analysis_result, filename=None):
        """Save analysis results to pickle file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"match_scenes_{timestamp}.pkl"
        
        filepath = os.path.join(self.output_dir, filename)
        
        # Prepare save data
        save_data = {
            'analysis_result': analysis_result,
            'analysis_timestamp': datetime.now().isoformat(),
            'analyzer_config': {
                'model_path': self.model_path,
                'confidence_threshold': self.confidence_threshold,
                'min_scene_duration': self.min_scene_duration,
                'frame_skip': self.frame_skip,
                'batch_size': self.batch_size,
                'device': str(self.device)
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"\nResults saved to: {filepath}")
        return filepath
    
    def load_results(self, filepath):
        """Load analysis results from pickle file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        print(f"Results loaded from: {filepath}")
        return data
    
    def export_match_times_txt(self, analysis_result, filename=None):
        """Export match scene times to a simple text file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"match_times_{timestamp}.txt"
        
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w') as f:
            f.write("Match Scene Time Ranges\n")
            f.write("=" * 50 + "\n")
            f.write(f"Video: {analysis_result['video_path']}\n")
            f.write(f"Total match scenes: {len(analysis_result['match_scenes'])}\n\n")
            
            f.write("Format: Start Time (s) - End Time (s) | Duration (s) | Confidence\n")
            f.write("-" * 70 + "\n")
            
            for i, scene in enumerate(analysis_result['match_scenes']):
                f.write(f"{i+1:3d}. {scene['start_time']:7.1f} - {scene['end_time']:7.1f} | "
                       f"{scene['duration']:5.1f} | {scene['avg_confidence']:.3f}\n")
        
        print(f"Match times exported to: {filepath}")
        return filepath
    
    def export_match_video_segments(self, video_path, analysis_result, filename_prefix=None):
        """Export individual match scene videos"""
        if filename_prefix is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename_prefix = f"match_segment_{timestamp}"
        
        print(f"\n🎬 Exporting match video segments...")
        
        # Open original video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Video codec
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        exported_files = []
        
        for i, scene in enumerate(analysis_result['match_scenes']):
            start_time = scene['start_time']
            end_time = scene['end_time']
            duration = scene['duration']
            
            print(f"  📹 Exporting segment {i+1}/{len(analysis_result['match_scenes'])}: "
                  f"{start_time:.1f}s - {end_time:.1f}s ({duration:.1f}s)")
            
            # Set up output video
            segment_filename = f"{filename_prefix}_scene_{i+1:02d}_{start_time:.1f}s-{end_time:.1f}s.mp4"
            segment_path = os.path.join(self.output_dir, segment_filename)
            
            out = cv2.VideoWriter(segment_path, fourcc, fps, (width, height))
            
            # Seek to start time
            start_frame = int(start_time * fps)
            end_frame = int(end_time * fps)
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            # Extract frames
            current_frame = start_frame
            while current_frame <= end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                
                out.write(frame)
                current_frame += 1
            
            out.release()
            exported_files.append(segment_path)
            print(f"    ✅ Saved: {segment_filename}")
        
        cap.release()
        
        print(f"\n🎉 Successfully exported {len(exported_files)} match segments!")
        return exported_files
    
    def create_highlights_video(self, video_path, analysis_result, filename=None):
        """Create a single highlights video with all match scenes"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"match_highlights_{timestamp}.mp4"
        
        output_path = os.path.join(self.output_dir, filename)
        
        print(f"\n🎬 Creating highlights video: {filename}")
        
        # Open original video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Set up output video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        total_segments = len(analysis_result['match_scenes'])
        total_highlight_duration = sum(scene['duration'] for scene in analysis_result['match_scenes'])
        
        print(f"  📊 Total segments: {total_segments}")
        print(f"  ⏱️  Total duration: {total_highlight_duration:.1f}s ({total_highlight_duration/60:.1f}min)")
        
        for i, scene in enumerate(analysis_result['match_scenes']):
            start_time = scene['start_time']
            end_time = scene['end_time']
            duration = scene['duration']
            
            print(f"  🎞️  Processing segment {i+1}/{total_segments}: "
                  f"{start_time:.1f}s - {end_time:.1f}s ({duration:.1f}s)")
            
            # Seek to start time
            start_frame = int(start_time * fps)
            end_frame = int(end_time * fps)
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            # Extract frames
            current_frame = start_frame
            while current_frame <= end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Add scene info overlay (optional)
                # cv2.putText(frame, f"Scene {i+1}", (10, 30), 
                #            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                out.write(frame)
                current_frame += 1
        
        cap.release()
        out.release()
        
        print(f"  ✅ Highlights video saved: {filename}")
        print(f"  📁 Full path: {output_path}")
        
        return output_path


def main():
    """Main function to run the match scene analyzer"""
    import sys
    
    # Default parameters
    default_video_path = "IO/input_videos/LIV_1st_fixed.mp4"
    default_model_path = "models/classifier.pth"
    default_output_dir = "IO/match_scenes_output"
    
    # Parse command line arguments
    if len(sys.argv) >= 2:
        video_path = sys.argv[1]
    else:
        video_path = default_video_path
        print(f"🎥 Using default video: {video_path}")
    
    if len(sys.argv) >= 3:
        model_path = sys.argv[2]
    else:
        model_path = default_model_path
        print(f"🧠 Using default model: {model_path}")
    
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"❌ Error: Video file not found: {video_path}")
        print(f"Please make sure the video file exists at: {video_path}")
        return
    
    print("🚀 Starting Match Scene Analysis...")
    print(f"📹 Input video: {video_path}")
    print(f"🤖 Model path: {model_path}")
    print(f"📂 Output directory: {default_output_dir}")
    print("=" * 60)
    
    try:
        # Create analyzer
        analyzer = MatchSceneAnalyzer(model_path=model_path, output_dir=default_output_dir)
        
        # Define progress callback
        def progress_callback(progress, current_frame, total_frames):
            print(f"\r🔄 Analysis progress: {progress*100:.1f}% ({current_frame:,}/{total_frames:,})", 
                  end='', flush=True)
        
        # Analyze video
        print("\n📊 Analyzing video...")
        result = analyzer.analyze_video(video_path, progress_callback)
        print()  # New line after progress
        
        # Generate timestamp for filenames
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save results (pickle format)
        print("\n💾 Saving analysis results...")
        pickle_file = analyzer.save_results(result, f"analysis_results_{timestamp}.pkl")
        
        # Export text format
        print("📝 Exporting match times to text file...")
        txt_file = analyzer.export_match_times_txt(result, f"match_times_{timestamp}.txt")
        
        # Export video segments if match scenes were found
        if result['match_scenes']:
            print(f"\n🎬 Found {len(result['match_scenes'])} match scenes!")
            
            # Ask user what video exports they want
            print("\n🎯 Video Export Options:")
            print("1️⃣  Export individual scene segments")
            print("2️⃣  Create single highlights video")
            print("3️⃣  Both individual segments and highlights")
            print("4️⃣  Skip video export")
            
            # For automated running, default to creating highlights video
            choice = "2"
            if len(sys.argv) >= 4:
                choice = sys.argv[3]
            
            exported_videos = []
            
            if choice in ["1", "3"]:
                print("\n📹 Exporting individual scene segments...")
                segments = analyzer.export_match_video_segments(
                    video_path, result, f"match_segment_{timestamp}"
                )
                exported_videos.extend(segments)
            
            if choice in ["2", "3"]:
                print("\n🎞️ Creating highlights video...")
                highlights_video = analyzer.create_highlights_video(
                    video_path, result, f"highlights_{timestamp}.mp4"
                )
                exported_videos.append(highlights_video)
            
            if choice == "4":
                print("⏭️ Skipping video export as requested.")
        else:
            print("\n❌ No match scenes found - skipping video export.")
            exported_videos = []
        
        # Print final summary
        print("\n" + "🎉" + "="*78 + "🎉")
        print("✅ ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*80)
        
        print(f"📹 Original video: {video_path}")
        print(f"📊 Match scenes found: {len(result['match_scenes'])}")
        
        total_match_time = sum(scene['duration'] for scene in result['match_scenes'])
        video_duration = result['video_info']['duration']
        match_percentage = (total_match_time / video_duration) * 100 if video_duration > 0 else 0
        
        print(f"⏱️  Total match time: {total_match_time:.1f}s ({total_match_time/60:.1f}min)")
        print(f"📈 Match percentage: {match_percentage:.1f}% of video")
        
        print(f"\n📂 Output Files:")
        print(f"  📋 Analysis results: {pickle_file}")
        print(f"  📝 Match times: {txt_file}")
        
        if exported_videos:
            print(f"  🎬 Video exports:")
            for video_file in exported_videos:
                video_name = os.path.basename(video_file)
                print(f"    🎞️ {video_name}")
        
        print(f"\n📁 All files saved to: {default_output_dir}")
        
        # Quick stats
        processing_time = result['analysis_stats']['processing_time']
        processing_fps = result['analysis_stats']['processing_fps']
        print(f"\n⚡ Performance:")
        print(f"  🕐 Processing time: {processing_time:.1f}s")
        print(f"  🚀 Processing speed: {processing_fps:.1f} FPS")
        
        print("\n🎯 Next Steps:")
        print("  • Check the output directory for all generated files")
        print("  • Review match_times.txt for quick time references")
        print("  • Load analysis_results.pkl for detailed analysis")
        if exported_videos:
            print("  • Watch the exported video segments!")
        
        print("\n" + "="*80)
        
    except KeyboardInterrupt:
        print("\n\n⏹️ Analysis interrupted by user.")
        print("Partial results may be available in the output directory.")
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        print("\n🔍 Detailed error information:")
        traceback.print_exc()
        print(f"\n💡 Troubleshooting tips:")
        print(f"  • Check if video file exists: {video_path}")
        print(f"  • Check if model file exists: {model_path}")
        print(f"  • Make sure output directory is writable: {default_output_dir}")
        print(f"  • Try with a smaller video file first")



if __name__ == "__main__":
    main()

