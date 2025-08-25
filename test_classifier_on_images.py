#!/usr/bin/env python3
"""
Test the classifier model on actual images from test_match folder.
This script loads images from match and non_match folders and tests the classifier predictions.
"""

import torch
import torch.nn.functional as F
import cv2
import numpy as np
import os
import glob
from torchvision import transforms
from match_scene_analyzer import ResNetClassifier
from PIL import Image

# Check device availability
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using MPS (Metal Performance Shaders)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print("Using CUDA")
else:
    device = torch.device("cpu")
    print("Using CPU")

class ImageClassifierTester:
    def __init__(self, model_path="models/classifier.pth", test_folder_path="test_match"):
        self.model_path = model_path
        self.test_folder_path = test_folder_path
        self.device = device
        self.model = None
        self.transform = None
        
        # Load model and setup transforms
        self._load_model()
        
    def _load_model(self):
        """Load the trained classifier model"""
        try:
            print(f"Loading model from: {self.model_path}")
            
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
            
            # Define image transforms (same as training)
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            
            print("✅ Model loaded successfully!")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model = None
    
    def _preprocess_image(self, image_path):
        """Load and preprocess an image"""
        try:
            # Load image using PIL (better format support)
            image = Image.open(image_path).convert('RGB')
            
            # Apply transforms
            tensor = self.transform(image)
            
            return tensor.unsqueeze(0)  # Add batch dimension
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def classify_image(self, image_path):
        """Classify a single image"""
        if self.model is None:
            return None, 0.0
        
        # Preprocess image
        input_tensor = self._preprocess_image(image_path)
        if input_tensor is None:
            return None, 0.0
        
        input_tensor = input_tensor.to(self.device)
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            
            # Get confidence for match class (class 0) - FIXED!
            match_confidence = probabilities[0, 0].item()
            predicted_class = "MATCH" if match_confidence > 0.5 else "NON_MATCH"
        
        return predicted_class, match_confidence
    
    def test_folder(self, folder_name, expected_class):
        """Test all images in a specific folder"""
        folder_path = os.path.join(self.test_folder_path, folder_name)
        
        if not os.path.exists(folder_path):
            print(f"❌ Folder not found: {folder_path}")
            return []
        
        # Get all image files
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(folder_path, ext)))
            image_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))
        
        if not image_files:
            print(f"❌ No images found in {folder_path}")
            return []
        
        print(f"\n{'='*80}")
        print(f"TESTING {folder_name.upper()} FOLDER (Expected: {expected_class})")
        print(f"{'='*80}")
        print(f"Found {len(image_files)} images")
        print(f"Folder: {folder_path}")
        print("-" * 80)
        
        results = []
        correct_predictions = 0
        
        for i, image_path in enumerate(sorted(image_files)):
            filename = os.path.basename(image_path)
            
            # Classify image
            predicted_class, confidence = self.classify_image(image_path)
            
            if predicted_class is None:
                print(f"{i+1:3d}. {filename:40s} | ❌ FAILED TO PROCESS")
                continue
            
            # Check if prediction is correct
            is_correct = predicted_class == expected_class
            if is_correct:
                correct_predictions += 1
            
            # Status indicator
            status = "✅" if is_correct else "❌"
            
            # Format confidence with color coding
            conf_str = f"{confidence:.4f}"
            
            print(f"{i+1:3d}. {filename:40s} | {predicted_class:9s} | {conf_str} | {status}")
            
            results.append({
                'filename': filename,
                'path': image_path,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'expected_class': expected_class,
                'correct': is_correct
            })
        
        # Summary for this folder
        accuracy = (correct_predictions / len(results)) * 100 if results else 0
        print("-" * 80)
        print(f"FOLDER SUMMARY: {correct_predictions}/{len(results)} correct ({accuracy:.1f}% accuracy)")
        
        return results
    
    def run_full_test(self):
        """Test both match and non_match folders"""
        if self.model is None:
            print("❌ Cannot run test - model not loaded")
            return
        
        print("🧪 TESTING CLASSIFIER ON ACTUAL IMAGES")
        print("="*80)
        print(f"Test folder: {self.test_folder_path}")
        print(f"Model: {self.model_path}")
        print(f"Device: {self.device}")
        
        all_results = []
        
        # Test match folder
        match_results = self.test_folder("match", "MATCH")
        all_results.extend(match_results)
        
        # Test non_match folder  
        non_match_results = self.test_folder("non_match", "NON_MATCH")
        all_results.extend(non_match_results)
        
        # Overall summary
        if all_results:
            total_correct = sum(1 for r in all_results if r['correct'])
            total_images = len(all_results)
            overall_accuracy = (total_correct / total_images) * 100
            
            print(f"\n{'='*80}")
            print("🏁 OVERALL RESULTS")
            print(f"{'='*80}")
            print(f"Total images tested: {total_images}")
            print(f"Correct predictions: {total_correct}")
            print(f"Overall accuracy: {overall_accuracy:.1f}%")
            
            # Detailed breakdown
            match_images = [r for r in all_results if r['expected_class'] == 'MATCH']
            non_match_images = [r for r in all_results if r['expected_class'] == 'NON_MATCH']
            
            if match_images:
                match_accuracy = (sum(1 for r in match_images if r['correct']) / len(match_images)) * 100
                print(f"Match folder accuracy: {match_accuracy:.1f}% ({sum(1 for r in match_images if r['correct'])}/{len(match_images)})")
            
            if non_match_images:
                non_match_accuracy = (sum(1 for r in non_match_images if r['correct']) / len(non_match_images)) * 100
                print(f"Non-match folder accuracy: {non_match_accuracy:.1f}% ({sum(1 for r in non_match_images if r['correct'])}/{len(non_match_images)})")
            
            # Confidence analysis
            all_confidences = [r['confidence'] for r in all_results]
            correct_confidences = [r['confidence'] for r in all_results if r['correct']]
            incorrect_confidences = [r['confidence'] for r in all_results if not r['correct']]
            
            print(f"\nConfidence Analysis:")
            print(f"  Average confidence (all): {np.mean(all_confidences):.4f}")
            if correct_confidences:
                print(f"  Average confidence (correct): {np.mean(correct_confidences):.4f}")
            if incorrect_confidences:
                print(f"  Average confidence (incorrect): {np.mean(incorrect_confidences):.4f}")
            
            # Performance evaluation
            if overall_accuracy >= 90:
                print(f"\n🎉 EXCELLENT! Your model is performing very well!")
            elif overall_accuracy >= 80:
                print(f"\n✅ GOOD! Your model is working well with room for improvement.")
            elif overall_accuracy >= 70:
                print(f"\n⚠️  OKAY! Your model is working but may need more training.")
            else:
                print(f"\n❌ POOR! Your model may have issues or need retraining.")
            
            return all_results
        
        else:
            print("❌ No images were successfully processed")
            return []

def main():
    import sys
    
    # Default paths
    model_path = "models/classifier.pth"
    test_folder_path = "test_match"
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        test_folder_path = sys.argv[1]
    if len(sys.argv) > 2:
        model_path = sys.argv[2]
    
    print("Image Classifier Tester")
    print("=" * 50)
    print(f"Test folder: {test_folder_path}")
    print(f"Model: {model_path}")
    print(f"Expected structure:")
    print(f"  {test_folder_path}/")
    print(f"  ├── match/       (images that should be classified as MATCH)")
    print(f"  └── non_match/   (images that should be classified as NON_MATCH)")
    print()
    
    # Check if test folder exists
    if not os.path.exists(test_folder_path):
        print(f"❌ Test folder not found: {test_folder_path}")
        print("Please create the folder structure or provide the correct path.")
        return 1
    
    # Run the test
    tester = ImageClassifierTester(model_path, test_folder_path)
    results = tester.run_full_test()
    
    return 0 if results else 1

if __name__ == "__main__":
    exit(main())