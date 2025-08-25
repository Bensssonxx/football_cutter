# Football Cutter - Complete CLI Documentation

This document provides comprehensive usage instructions for all command-line scripts in the Football Cutter project.

## 📋 Table of Contents

1. [Combined Match Tracker](#1-combined-match-tracker) - **Main script** (recommended)
2. [Analyze Match Scenes](#2-analyze-match-scenes) - Match scene detection only
3. [Match Scene Analyzer](#3-match-scene-analyzer) - Direct scene analyzer
4. [Test Classifier on Images](#4-test-classifier-on-images) - Model testing
5. [Basic Scripts](#5-basic-scripts) - Simple execution scripts

---

## 1. Combined Match Tracker

**File**: `combined_match_tracker.py`  
**Purpose**: **Main script** - Combines match scene detection + object tracking in one pipeline  
**Recommended**: ✅ Use this for complete analysis

### Synopsis
```bash
python combined_match_tracker.py <video_path> [OPTIONS]
```

### Required Arguments
- `video_path` - Path to input video file

### Optional Arguments

| Argument | Short | Type | Default | Description |
|----------|-------|------|---------|-------------|
| `--scene-model` | - | str | `models/classifier.pth` | Path to scene classification model |
| `--tracker-model` | - | str | `models/best.pt` | Path to YOLO tracking model |
| `--output` | `-o` | str | `combined_output` | Output directory for results |
| `--confidence` | `-c` | float | `0.8` | Scene classification confidence threshold (0.0-1.0) |
| `--min-duration` | - | float | `2.0` | Minimum scene duration in seconds |
| `--max-scenes` | - | int | `None` | Limit number of scenes to process (for testing) |
| `--no-video` | - | flag | - | Skip video output generation (faster processing) |

### Usage Examples

#### Basic Usage
```bash
# Process entire video with default settings
python combined_match_tracker.py input_videos/match.mp4
```

#### Custom Configuration
```bash
# Lower confidence threshold, longer minimum scenes
python combined_match_tracker.py video.mp4 --confidence 0.7 --min-duration 3.0
```

#### Testing Mode
```bash
# Process only first 3 scenes, no video output (fast testing)
python combined_match_tracker.py video.mp4 --max-scenes 3 --no-video
```

#### Custom Models and Output
```bash
# Use custom models and output directory
python combined_match_tracker.py video.mp4 \
    --scene-model my_models/scene_classifier.pth \
    --tracker-model my_models/custom_yolo.pt \
    --output results/game_analysis
```

### Output Files
- `combined_results_TIMESTAMP.pkl` - Complete analysis data (for further processing)
- `summary_TIMESTAMP.txt` - Human-readable summary
- `tracked_match_scenes_TIMESTAMP.avi` - Annotated video (unless `--no-video`)
- `track_stub_TIMESTAMP.pkl` - Tracking cache for reuse

### Parameter Tuning Guide

**For High Quality Results:**
```bash
--confidence 0.9 --min-duration 5.0
```

**For Comprehensive Analysis:**
```bash
--confidence 0.6 --min-duration 1.0
```

**For Fast Testing:**
```bash
--max-scenes 5 --no-video --confidence 0.7
```

---

## 2. Analyze Match Scenes

**File**: `analyze_match_scenes.py`  
**Purpose**: Match scene detection only (no tracking)  
**Use when**: You only need scene classification, not object tracking

### Synopsis
```bash
python analyze_match_scenes.py <video_path> [OPTIONS]
```

### Required Arguments
- `video_path` - Path to input video file

### Optional Arguments

| Argument | Short | Type | Default | Description |
|----------|-------|------|---------|-------------|
| `--model` | `-m` | str | `models/classifier.pth` | Path to classifier model |
| `--output` | `-o` | str | `match_scenes_output` | Output directory |
| `--confidence` | `-c` | float | `0.6` | Classification confidence threshold |
| `--min-duration` | - | float | `2.0` | Minimum scene duration in seconds |
| `--frame-skip` | - | int | `3` | Process every Nth frame (higher = faster) |
| `--batch-size` | - | int | `auto` | Batch size for processing |
| `--load-results` | - | str | - | Load existing results from pickle file |
| `--export-only` | - | flag | - | Only export text from existing results |

### Usage Examples

#### Basic Scene Detection
```bash
# Detect match scenes with default settings
python analyze_match_scenes.py input_videos/match.mp4
```

#### High Performance Mode
```bash
# Skip more frames for faster processing
python analyze_match_scenes.py video.mp4 --frame-skip 10 --batch-size 8
```

#### High Accuracy Mode
```bash
# Process every frame with high confidence threshold
python analyze_match_scenes.py video.mp4 --frame-skip 1 --confidence 0.8
```

#### Load and Review Results
```bash
# Load previous analysis results
python analyze_match_scenes.py --load-results match_scenes_output/analysis_20231215_143022.pkl

# Export only text summary from existing results
python analyze_match_scenes.py --load-results results.pkl --export-only
```

### Output Files
- `analysis_TIMESTAMP.pkl` - Complete analysis data
- `match_times_TIMESTAMP.txt` - Simple text list of match times

---

## 3. Match Scene Analyzer

**File**: `match_scene_analyzer.py`  
**Purpose**: Direct access to scene analyzer class (for developers)  
**Use when**: You need programmatic access or testing

### Synopsis
```bash
python match_scene_analyzer.py <video_path> [model_path]
```

### Arguments
1. `video_path` - Path to input video (required)
2. `model_path` - Path to classifier model (optional, default: `models/classifier.pth`)

### Usage Examples

```bash
# Use default model
python match_scene_analyzer.py input_videos/match.mp4

# Use custom model
python match_scene_analyzer.py video.mp4 models/my_classifier.pth
```

### Output
- Prints analysis results to console
- Saves results to `match_scene_output/` directory

---

## 4. Test Classifier on Images

**File**: `test_classifier_on_images.py`  
**Purpose**: Test the classifier model on image datasets  
**Use when**: Validating model performance or debugging classifier

### Synopsis
```bash
python test_classifier_on_images.py [test_folder] [model_path]
```

### Arguments
1. `test_folder` - Path to test images folder (optional, default: `test_match`)
2. `model_path` - Path to model file (optional, default: `models/classifier.pth`)

### Expected Folder Structure
```
test_match/
├── match/          # Images that should be classified as MATCH
│   ├── image1.jpg
│   └── image2.jpg
└── non_match/      # Images that should be classified as NON-MATCH
    ├── image3.jpg
    └── image4.jpg
```

### Usage Examples

```bash
# Test with default paths
python test_classifier_on_images.py

# Test with custom dataset
python test_classifier_on_images.py my_test_images models/my_classifier.pth

# Test specific folders
python test_classifier_on_images.py validation_data models/best_classifier.pth
```

### Output
- Displays classification accuracy and detailed results
- Shows per-class performance metrics
- Lists misclassified images for analysis

---

## 5. Basic Scripts

These scripts have simple execution without CLI arguments:

### main.py
**Purpose**: Basic object tracking pipeline  
**Usage**: 
```bash
python main.py
```
**Input**: Hardcoded to `input_videos/1.mp4`  
**Output**: `output_videos/processed_video.avi`

### main1.py  
**Purpose**: Real-time YOLO detection with display  
**Usage**:
```bash
python main1.py
```
**Input**: Hardcoded to `input_videos/match.mp4`  
**Output**: Live video window (press 'q' to quit)

### mainmian.py
**Purpose**: Process match scenes from pickle file  
**Usage**:
```bash
python mainmian.py [pickle_file_path]
```
**Default**: Uses `match_scenes_output/match_scenes_20250820_193954.pkl`

---

## 🚀 Quick Start Guide

### 1. For Complete Analysis (Recommended)
```bash
python combined_match_tracker.py input_videos/match.mp4
```

### 2. For Scene Detection Only
```bash
python analyze_match_scenes.py input_videos/match.mp4 --confidence 0.7
```

### 3. For Model Testing
```bash
python test_classifier_on_images.py test_match models/classifier.pth
```

---

## 🔧 Common Parameter Combinations

### High Quality Analysis
```bash
python combined_match_tracker.py video.mp4 \
    --confidence 0.9 \
    --min-duration 5.0 \
    --output high_quality_results
```

### Fast Preview
```bash
python combined_match_tracker.py video.mp4 \
    --confidence 0.6 \
    --max-scenes 3 \
    --no-video
```

### Memory Efficient (Large Videos)
```bash
python analyze_match_scenes.py video.mp4 \
    --frame-skip 5 \
    --batch-size 4 \
    --confidence 0.7
```

### Research/Analysis Mode
```bash
python combined_match_tracker.py video.mp4 \
    --confidence 0.5 \
    --min-duration 1.0 \
    --output detailed_analysis
```

---

## 📁 File Locations

### Required Models
- `models/classifier.pth` - Scene classification model
- `models/best.pt` - YOLO object detection model

### Input Videos
- `input_videos/` - Default location for video files

### Output Directories
- `combined_output/` - Combined tracker results
- `match_scenes_output/` - Scene analysis results  
- `output_videos/` - Generated video files
- `stubs/` - Tracking cache files

---

## 🐛 Troubleshooting

### Common Issues

1. **Model not found**
   ```bash
   Error: Scene model not found: models/classifier.pth
   ```
   **Solution**: Ensure model files exist in the `models/` directory

2. **Video not found**  
   ```bash
   Error: Video file not found: video.mp4
   ```
   **Solution**: Check video file path and ensure file exists

3. **Out of memory**
   ```bash
   RuntimeError: CUDA out of memory
   ```
   **Solution**: Use smaller batch sizes or higher frame skip:
   ```bash
   --frame-skip 10 --batch-size 2
   ```

4. **Permission errors**
   **Solution**: Ensure write permissions in output directories

### Getting Help

For any script, use the `-h` or `--help` flag:
```bash
python combined_match_tracker.py --help
python analyze_match_scenes.py --help
```

---

## 🎯 Summary

- **Main workflow**: Use `combined_match_tracker.py` for complete analysis
- **Scene detection only**: Use `analyze_match_scenes.py`  
- **Model testing**: Use `test_classifier_on_images.py`
- **Legacy workflows**: Use `main.py`, `main1.py`, `mainmian.py`

**Recommended starting command:**
```bash
python combined_match_tracker.py input_videos/match.mp4 --confidence 0.7 --min-duration 3.0
```

This provides a good balance of accuracy and performance for most use cases.