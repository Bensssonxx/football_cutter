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
    def __init__(self, model_path="models/classifier.pth", output_dir="match_scenes_output"):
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
            
            # Process remaining frames in batch
            if frames_batch:
                self._process_frames_batch(frames_batch, frame_info_batch, last_scene_type)
            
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

def main():
    """Example usage"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python match_scene_analyzer.py <video_path> [model_path]")
        print("Example: python match_scene_analyzer.py input_videos/match.mp4")
        return
    
    video_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else "models/classifier.pth"
    
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return
    
    # Create analyzer
    analyzer = MatchSceneAnalyzer(model_path=model_path)
    
    # Define progress callback
    def progress_callback(progress, current_frame, total_frames):
        print(f"\rProgress: {progress*100:.1f}% ({current_frame}/{total_frames})", end='', flush=True)
    
    try:
        # Analyze video
        result = analyzer.analyze_video(video_path, progress_callback)
        
        # Save results
        analyzer.save_results(result)
        analyzer.export_match_times_txt(result)
        
        print("\nAnalysis completed successfully!")
        
    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()