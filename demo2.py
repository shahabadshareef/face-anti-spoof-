"""Real-time face anti-spoofing demo with eye gaze tracking (webcam or image)."""

import cv2
import numpy as np
import sys
import time
import argparse
from pathlib import Path
from collections import deque
import os
import urllib.request

# MediaPipe imports for version 0.10.32
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from src.inference import (
    load_model,
    infer,
    process_with_logits,
    crop,
    get_cpu_info,
    get_gpu_info,
    get_execution_provider_name,
)
from src.detection import load_detector, detect

MODELS_DIR = Path(__file__).parent / "models"
DETECTOR_MODEL = MODELS_DIR / "detector_quantized.onnx"
LIVENESS_MODEL = MODELS_DIR / "best_model_quantized.onnx"

# Eye landmark indices for MediaPipe
LEFT_EYE_INDICES = [33, 133, 157, 158, 159, 160, 161, 173]  # Left eye contour
RIGHT_EYE_INDICES = [362, 263, 387, 386, 385, 384, 398, 466]  # Right eye contour
LEFT_IRIS_INDEX = 468  # Left iris center
RIGHT_IRIS_INDEX = 473  # Right iris center


def draw_info_overlay(display_frame, fps_history, cpu_info, gpu_info, provider_name):
    avg_fps = sum(fps_history) / len(fps_history) if fps_history else 0

    info_y = 25
    line_height = 20
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    color_white = (255, 255, 255)
    color_cyan = (255, 255, 0)

    cv2.putText(
        display_frame,
        f"FPS: {avg_fps:.1f}",
        (5, info_y),
        font,
        font_scale,
        color_cyan,
        thickness,
    )
    info_y += line_height

    cpu_lines = []
    max_chars_per_line = 55
    words = cpu_info.split()
    current_line = ""
    for word in words:
        if len(current_line + " " + word) <= max_chars_per_line:
            current_line += " " + word if current_line else word
        else:
            if current_line:
                cpu_lines.append(current_line)
            current_line = word
    if current_line:
        cpu_lines.append(current_line)

    for i, cpu_line in enumerate(cpu_lines[:2]):
        cv2.putText(
            display_frame,
            f"CPU: {cpu_line}" if i == 0 else cpu_line,
            (5, info_y),
            font,
            font_scale,
            color_white,
            thickness,
        )
        info_y += line_height

    if gpu_info:
        gpu_lines = []
        words = gpu_info.split()
        current_line = ""
        for word in words:
            if len(current_line + " " + word) <= max_chars_per_line:
                current_line += " " + word if current_line else word
            else:
                if current_line:
                    gpu_lines.append(current_line)
                current_line = word
        if current_line:
            gpu_lines.append(current_line)

        for i, gpu_line in enumerate(gpu_lines[:2]):
            cv2.putText(
                display_frame,
                f"GPU: {gpu_line}" if i == 0 else gpu_line,
                (5, info_y),
                font,
                font_scale,
                color_white,
                thickness,
            )
            info_y += line_height
    else:
        cv2.putText(
            display_frame,
            "GPU: No GPU detected",
            (5, info_y),
            font,
            font_scale,
            color_white,
            thickness,
        )
        info_y += line_height

    cv2.putText(
        display_frame,
        f"Provider: {provider_name}",
        (5, info_y),
        font,
        font_scale,
        color_white,
        thickness,
    )
    info_y += line_height
    cv2.putText(
        display_frame,
        "Press 'i' to toggle | 'g' to toggle gaze",
        (5, info_y),
        font,
        0.4,
        (200, 200, 200),
        1,
    )


def extract_landmarks(face_landmarks_list, frame_width, frame_height):
    """Extract and organize face landmarks from MediaPipe results"""
    if not face_landmarks_list:
        return None
    
    # Get the first face
    face_landmarks = face_landmarks_list[0]
    
    # Convert to dictionary for easier access
    landmarks = {}
    for idx, landmark in enumerate(face_landmarks):
        landmarks[idx] = {
            'x': landmark.x * frame_width,
            'y': landmark.y * frame_height,
            'z': landmark.z
        }
    
    return landmarks


def calculate_gaze_direction(landmarks, frame_width, frame_height):
    """Calculate gaze direction based on iris position relative to eye contours"""
    if not landmarks:
        return None
    
    # Get eye centers (average of eye contour points)
    left_eye_points = [landmarks[i] for i in LEFT_EYE_INDICES if i in landmarks]
    right_eye_points = [landmarks[i] for i in RIGHT_EYE_INDICES if i in landmarks]
    
    if not left_eye_points or not right_eye_points:
        return None
    
    left_eye_center = np.mean([(p['x'], p['y']) for p in left_eye_points], axis=0)
    right_eye_center = np.mean([(p['x'], p['y']) for p in right_eye_points], axis=0)
    
    # Get iris positions if available
    if LEFT_IRIS_INDEX in landmarks and RIGHT_IRIS_INDEX in landmarks:
        left_iris = (landmarks[LEFT_IRIS_INDEX]['x'], landmarks[LEFT_IRIS_INDEX]['y'])
        right_iris = (landmarks[RIGHT_IRIS_INDEX]['x'], landmarks[RIGHT_IRIS_INDEX]['y'])
        
        # Calculate iris offset from eye center
        left_offset = np.array(left_iris) - left_eye_center
        right_offset = np.array(right_iris) - right_eye_center
        
        # Average offset for both eyes
        avg_offset = (left_offset + right_offset) / 2
        
        # Normalize to get direction (-1 to 1)
        eye_width = 35  # Approximate eye width in pixels
        gaze_x = np.clip(avg_offset[0] / eye_width, -1, 1)
        gaze_y = np.clip(avg_offset[1] / eye_width, -1, 1)
        
        # Determine gaze direction text
        if abs(gaze_x) < 0.2 and abs(gaze_y) < 0.2:
            direction = "Center"
        elif abs(gaze_x) > abs(gaze_y):
            direction = "Right" if gaze_x > 0 else "Left"
        else:
            direction = "Down" if gaze_y > 0 else "Up"
        
        return {
            'gaze_x': gaze_x,
            'gaze_y': gaze_y,
            'direction': direction,
            'left_iris': left_iris,
            'right_iris': right_iris,
            'left_eye_center': left_eye_center,
            'right_eye_center': right_eye_center
        }
    
    return None


def process_camera(args, face_detector, liveness_session, input_name, logit_threshold):
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: Could not open camera {args.camera}")
        print("Available cameras:")
        for i in range(10):
            test_cap = cv2.VideoCapture(i)
            if test_cap.isOpened():
                print(f"  Camera {i}: Available")
                test_cap.release()
        exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    window_name = "Liveness Detection with Gaze Tracking"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 600)

    show_info = True
    show_gaze = True
    fps_history = []
    
    # Prediction history for temporal smoothing
    prediction_history = deque(maxlen=args.smoothing_frames)
    
    # ========== MEDIAPIPE INITIALIZATION ==========
    # Create models directory if it doesn't exist
    MODELS_DIR.mkdir(exist_ok=True)
    
    # Model URL and path for Face Landmarker
    model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    model_path = MODELS_DIR / "face_landmarker.task"
    
    # Download the model if it doesn't exist
    use_simple_detection = False
    face_landmarker = None
    face_detection = None
    
    if not model_path.exists():
        print("=" * 50)
        print("Downloading Face Landmarker model (first time only)...")
        print("This is a ~10MB file from Google's servers")
        print("=" * 50)
        try:
            urllib.request.urlretrieve(str(model_url), str(model_path))
            print("✅ Download complete!")
        except Exception as e:
            print(f"❌ Error downloading model: {e}")
            print("\nPlease download manually from:")
            print(model_url)
            print(f"\nand save to: {model_path}")
            print("\nUsing simpler face detection as fallback.")
            use_simple_detection = True
    else:
        print(f"✅ Found existing model at: {model_path}")
    
    if not use_simple_detection and model_path.exists():
        try:
            # Initialize Face Landmarker with the model
            base_options = python.BaseOptions(model_asset_path=str(model_path))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                min_face_detection_confidence=0.5
            )
            
            # Create face landmarker
            face_landmarker = vision.FaceLandmarker.create_from_options(options)
            print("✅ Face Landmarker initialized successfully!")
        except Exception as e:
            print(f"❌ Error initializing Face Landmarker: {e}")
            print("Using simpler face detection as fallback.")
            use_simple_detection = True
    
    if use_simple_detection:
        # Use simpler face detection as fallback
        from mediapipe.python.solutions import face_detection as mp_face_detection
        face_detection = mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5
        )
        print("ℹ️ Using simpler face detection (limited gaze tracking)")
    # ========== END OF MEDIAPIPE INITIALIZATION ==========
    
    cpu_info = get_cpu_info()
    gpu_info = get_gpu_info()
    provider_name = get_execution_provider_name(liveness_session)

    print("\n📋 Controls:")
    print("  'q' - Quit")
    print("  'i' - Toggle info display")
    print("  'g' - Toggle gaze tracking")
    print(f"  📊 Temporal smoothing: Using last {args.smoothing_frames} frames\n")

    while True:
        frame_start = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_height, frame_width = frame.shape[:2]
        
        # ========== GAZE TRACKING ==========
        if show_gaze:
            if not use_simple_detection and face_landmarker is not None:
                # Using Face Landmarker
                # Convert to MediaPipe Image
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                
                # Detect face landmarks
                detection_result = face_landmarker.detect(mp_image)
                
                if detection_result.face_landmarks:
                    # Extract landmarks
                    landmarks = extract_landmarks(
                        detection_result.face_landmarks, 
                        frame_width, 
                        frame_height
                    )
                    
                    if landmarks:
                        # Calculate gaze direction
                        gaze_data = calculate_gaze_direction(landmarks, frame_width, frame_height)
                        
                        if gaze_data:
                            # Draw eye contours (green)
                            for idx in LEFT_EYE_INDICES + RIGHT_EYE_INDICES:
                                if idx in landmarks:
                                    x = int(landmarks[idx]['x'])
                                    y = int(landmarks[idx]['y'])
                                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                            
                            # Draw iris positions (red)
                            left_iris = (int(gaze_data['left_iris'][0]), int(gaze_data['left_iris'][1]))
                            right_iris = (int(gaze_data['right_iris'][0]), int(gaze_data['right_iris'][1]))
                            cv2.circle(frame, left_iris, 4, (0, 0, 255), -1)
                            cv2.circle(frame, right_iris, 4, (0, 0, 255), -1)
                            
                            # Draw gaze direction arrow from nose tip (landmark 1)
                            if 1 in landmarks:
                                nose_x = int(landmarks[1]['x'])
                                nose_y = int(landmarks[1]['y'])
                                
                                arrow_length = 50
                                gaze_end_x = nose_x + int(gaze_data['gaze_x'] * arrow_length)
                                gaze_end_y = nose_y + int(gaze_data['gaze_y'] * arrow_length)
                                
                                cv2.arrowedLine(frame, (nose_x, nose_y), (gaze_end_x, gaze_end_y), 
                                               (255, 255, 0), 2, tipLength=0.3)
                                
                                # Display gaze direction text
                                cv2.putText(frame, f"Gaze: {gaze_data['direction']}", 
                                           (10, frame_height - 30), cv2.FONT_HERSHEY_SIMPLEX, 
                                           0.6, (255, 255, 0), 2)
            elif face_detection is not None:
                # Using simpler face detection
                results = face_detection.process(frame_rgb)
                if results.detections:
                    for detection in results.detections:
                        # Get bounding box
                        bboxC = detection.location_data.relative_bounding_box
                        ih, iw, _ = frame.shape
                        x = int(bboxC.xmin * iw)
                        y = int(bboxC.ymin * ih)
                        w = int(bboxC.width * iw)
                        h = int(bboxC.height * ih)
                        
                        # Draw face bounding box (magenta)
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)
                        
                        # Draw keypoints (eyes, nose, etc.) in yellow
                        for keypoint in detection.location_data.relative_keypoints:
                            kp_x = int(keypoint.x * iw)
                            kp_y = int(keypoint.y * ih)
                            cv2.circle(frame, (kp_x, kp_y), 3, (0, 255, 255), -1)
                        
                        cv2.putText(frame, "Face Detected (Simple Mode)", 
                                   (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.5, (255, 0, 255), 1)
        # ========== END GAZE TRACKING ==========

        # ========== LIVENESS DETECTION ==========
        faces = detect(frame_rgb, face_detector, margin=args.margin)

        if faces:
            face_crops = []
            valid_faces = []
            for face in faces:
                bbox = face["bbox"]
                x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
                try:
                    face_crop = crop(
                        frame_rgb, (x, y, x + w, y + h), args.bbox_expansion_factor
                    )
                    face_crops.append(face_crop)
                    valid_faces.append((face, (int(x), int(y), int(w), int(h))))
                except Exception as e:
                    if args.verbose:
                        print(
                            f"Warning: Failed to crop face at ({x},{y},{w},{h}): {e}",
                            file=sys.stderr,
                        )
                    continue

            if face_crops:
                predictions = infer(
                    face_crops, liveness_session, input_name, args.model_img_size
                )

                for (face, (x, y, w, h)), pred in zip(valid_faces, predictions):
                    try:
                        result = process_with_logits(pred, logit_threshold)
                        
                        # Apply temporal smoothing
                        prediction_history.append(result["is_real"])
                        
                        # Calculate smoothed prediction
                        if len(prediction_history) == prediction_history.maxlen:
                            real_count = sum(prediction_history)
                            smoothed_real = real_count > (prediction_history.maxlen // 2)
                            confidence = real_count / prediction_history.maxlen
                            
                            color = (0, 255, 0) if smoothed_real else (0, 0, 255)
                            status = "REAL" if smoothed_real else "SPOOF"
                            
                            confidence_stars = int(confidence * 10)
                            confidence_bar = "|" * confidence_stars
                        else:
                            color = (0, 255, 0) if result["is_real"] else (0, 0, 255)
                            status = result["status"].upper()
                            confidence_bar = "warming up..."
                        
                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                        
                        # First line: Status and logit difference
                        label = f"{status}: {result['logit_diff']:.2f}"
                        cv2.putText(
                            frame,
                            label,
                            (x, y - 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            color,
                            2,
                        )
                        
                        # Second line: Confidence bar
                        cv2.putText(
                            frame,
                            f"Conf: {confidence_bar}",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            color,
                            1,
                        )
                        
                    except Exception as e:
                        if args.verbose:
                            print(f"Error processing prediction: {e}", file=sys.stderr)
                        continue
        # ========== END LIVENESS DETECTION ==========

        frame_time = time.time() - frame_start
        current_fps = 1.0 / frame_time if frame_time > 0 else 0
        fps_history.append(current_fps)

        if len(fps_history) > 30:
            fps_history.pop(0)

        display_width = 800
        display_height = 600
        display_frame = cv2.resize(
            frame, (display_width, display_height), interpolation=cv2.INTER_AREA
        )

        if show_info:
            draw_info_overlay(
                display_frame, fps_history, cpu_info, gpu_info, provider_name
            )

        cv2.imshow(window_name, display_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("i"):
            show_info = not show_info
        elif key == ord("g"):
            show_gaze = not show_gaze
            print(f"Gaze tracking: {'ON' if show_gaze else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    
    # Clean up MediaPipe resources
    if face_landmarker is not None:
        face_landmarker.close()
    if face_detection is not None:
        face_detection.close()


def process_image(args, face_detector, liveness_session, input_name, logit_threshold):
    image = cv2.imread(args.image)
    if image is None:
        print(f"Error: Could not load image from '{args.image}'", file=sys.stderr)
        exit(1)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    faces = detect(image_rgb, face_detector, margin=args.margin)

    if not faces:
        print("No faces detected in the image.")
        exit(0)

    face_crops = []
    valid_faces = []
    for face in faces:
        bbox = face["bbox"]
        x, y, w, h = bbox["x"], bbox["y"], bbox["width"], bbox["height"]
        try:
            face_crop = crop(
                image_rgb, (x, y, x + w, y + h), args.bbox_expansion_factor
            )
            face_crops.append(face_crop)
            valid_faces.append((int(x), int(y), int(w), int(h)))
        except Exception as e:
            if args.verbose:
                print(
                    f"Warning: Failed to crop face at ({x},{y},{w},{h}): {e}",
                    file=sys.stderr,
                )
            continue

    if not face_crops:
        print("Failed to crop any faces.")
        exit(0)

    predictions = infer(face_crops, liveness_session, input_name, args.model_img_size)

    for (x, y, w, h), pred in zip(valid_faces, predictions):
        try:
            result = process_with_logits(pred, logit_threshold)
        except Exception:
            continue

        color = (0, 255, 0) if result["is_real"] else (0, 0, 255)
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

        label = f"{result['status'].upper()}: {result['logit_diff']:.2f}"
        cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Show the result
    cv2.imshow("Liveness Detection Result", image)
    print("Press any key to close the image window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Anti-Spoofing with Gaze Tracking")
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to image file (if not provided, uses camera)",
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Camera index to use (default: 0)"
    )
    parser.add_argument("--model_img_size", type=int, default=128)
    parser.add_argument("--bbox_expansion_factor", type=float, default=1.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--margin", type=int, default=5)
    parser.add_argument("--detector_model", type=str, default=str(DETECTOR_MODEL))
    parser.add_argument("--liveness_model", type=str, default=str(LIVENESS_MODEL))
    parser.add_argument(
        "--verbose", action="store_true", help="Enable verbose error logging"
    )
    parser.add_argument(
        "--smoothing_frames", 
        type=int, 
        default=5, 
        help="Number of frames to use for temporal smoothing (default: 5)"
    )

    args = parser.parse_args()

    # Convert threshold to logit space
    p = max(1e-6, min(1 - 1e-6, args.threshold))
    logit_threshold = np.log(p / (1 - p))

    # Load models
    print("Loading face detector...")
    face_detector = load_detector(args.detector_model, (320, 320))
    
    print("Loading liveness model...")
    liveness_session, input_name = load_model(args.liveness_model)

    if liveness_session is None or face_detector is None:
        print("Failed to load models. Exiting.")
        exit(1)

    # Run appropriate mode
    if args.image is None:
        process_camera(
            args, face_detector, liveness_session, input_name, logit_threshold
        )
    else:
        process_image(
            args, face_detector, liveness_session, input_name, logit_threshold
        )