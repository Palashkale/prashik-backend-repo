#!/usr/bin/env python3
"""
Flask API for real-time drowsiness detection
"""

# ========== CRITICAL: Set ALL environment variables FIRST ==========
import os
import sys
import threading
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
import json
import base64
import cv2
import numpy as np
import time
from collections import deque

# Threading limits
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['NUMEXPR_MAX_THREADS'] = '1'

# macOS specific
os.environ['OBJC_DISABLE_INITIALIZE_FORK_SAFETY'] = 'YES'
os.environ['no_proxy'] = '*'

# TensorFlow specific
os.environ['TF_NUM_INTEROP_THREADS'] = '1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '1'
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

# OpenCV specific
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'
# ====================================================================

# Now import everything else
import argparse
import math
import joblib

# Disable TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

# Configure TensorFlow BEFORE any operations
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

# Try to disable GPU if it's causing issues
try:
    tf.config.set_visible_devices([], 'GPU')
except:
    pass

import mediapipe as mp

# Disable mediapipe multithreading
mp.solutions.face_mesh.FaceMesh.__init__.__defaults__ = (False, 1, True, 0.5, 0.5)

app = Flask(__name__)
CORS(app)

# Global variables for detection session
detection_session = {
    'active': False,
    'camera_index': 0,
    'model': None,
    'scaler': None,
    'threshold': 0.5,
    'current_status': 'INACTIVE',
    'current_probability': 0.0,
    'last_update': time.time(),
    'frame_buffer': deque(maxlen=16),
    'stats': {
        'total_frames': 0,
        'drowsy_frames': 0,
        'alerts_triggered': 0
    }
}

# Lock for thread-safe operations
session_lock = threading.Lock()

# ---------- helpers (EAR, MAR, head-pose) ----------
def euclid(a,b): 
    return np.linalg.norm(a-b)

def compute_EAR(lm, w, h, idxs):
    try:
        pts = [np.array([lm.landmark[i].x*w, lm.landmark[i].y*h]) for i in idxs]
        p1,p2,p3,p4,p5,p6 = pts
        return ((euclid(p2,p6)+euclid(p3,p5)) / (2.0*euclid(p1,p4)+1e-6))
    except Exception:
        return 0.0

def compute_MAR(lm, w, h, top_idx=13, bot_idx=14, left_idx=78, right_idx=308):
    try:
        top = np.array([lm.landmark[top_idx].x*w, lm.landmark[top_idx].y*h])
        bot = np.array([lm.landmark[bot_idx].x*w, lm.landmark[bot_idx].y*h])
        left = np.array([lm.landmark[left_idx].x*w, lm.landmark[left_idx].y*h])
        right= np.array([lm.landmark[right_idx].x*w, lm.landmark[right_idx].y*h])
        return (euclid(top,bot) / (euclid(left,right)+1e-6))
    except Exception:
        return 0.0

# head pose helper (same indices as your extractor)
POSE_2D_IDX = [1, 33, 263, 61, 291, 199]
POSE_3D = np.array([[0,0,0],[-30,65,-30],[30,65,-30],[-55,-40,-30],[55,-40,-30],[0,-90,-10]],dtype=np.float64)

def estimate_head_pose(lm, w, h):
    try:
        pts2d = np.array([[lm.landmark[i].x*w, lm.landmark[i].y*h] for i in POSE_2D_IDX], dtype=np.float64)
        cam = np.array([[w,0,w/2],[0,w,h/2],[0,0,1]],dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(POSE_3D, pts2d, cam, np.zeros((4,1)), flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok: 
            return (0.0,0.0,0.0)
        rmat,_ = cv2.Rodrigues(rvec)
        sy = math.sqrt(rmat[0,0]**2 + rmat[1,0]**2)
        x = math.degrees(math.atan2(rmat[2,1], rmat[2,2]))
        y = math.degrees(math.atan2(-rmat[2,0], sy))
        z = math.degrees(math.atan2(rmat[1,0], rmat[0,0]))
        return (x,y,z)
    except Exception:
        return (0.0,0.0,0.0)

def initialize_detection(model_path, scaler_path, threshold_path):
    """Initialize the detection system with model, scaler, and threshold"""
    global detection_session
    
    try:
        # Load model
        model = tf.keras.models.load_model(model_path, compile=False)
        print("[INFO] Model loaded successfully")
        
        # Load scaler
        scaler = joblib.load(scaler_path)
        print("[INFO] Scaler loaded successfully")
        
        # Load threshold
        thr_arr = np.load(threshold_path)
        threshold = float(thr_arr.item()) if hasattr(thr_arr, "item") else float(thr_arr)
        print(f"[INFO] Threshold: {threshold}")
        
        with session_lock:
            detection_session['model'] = model
            detection_session['scaler'] = scaler
            detection_session['threshold'] = threshold
            
        return True, "Detection system initialized successfully"
        
    except Exception as e:
        return False, f"Failed to initialize detection system: {str(e)}"

def process_frame(frame, face_mesh, LEFT, RIGHT, seq_len=16):
    """Process a single frame and return detection results"""
    global detection_session
    
    with session_lock:
        if not detection_session['active'] or detection_session['model'] is None:
            return None
            
        model = detection_session['model']
        scaler = detection_session['scaler']
        threshold = detection_session['threshold']
        feat_buffer = detection_session['frame_buffer']
    
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process with MediaPipe
    try:
        res = face_mesh.process(rgb)
    except Exception as e:
        print(f"[WARNING] MediaPipe processing error: {e}")
        res = None

    features = None
    if res and res.multi_face_landmarks:
        lm = res.multi_face_landmarks[0]
        ear_l = compute_EAR(lm, w, h, LEFT)
        ear_r = compute_EAR(lm, w, h, RIGHT)
        mar = compute_MAR(lm, w, h)
        pitch, yaw, roll = estimate_head_pose(lm, w, h)
        features = np.array([ear_l, ear_r, mar, pitch, yaw, roll], dtype=np.float32)
        face_detected = True
    else:
        features = np.zeros((6,), dtype=np.float32)
        face_detected = False

    feat_buffer.append(features)
    
    # Only predict when we have a full window
    probability = 0.0
    status = "AWAKE"
    alert = False
    
    if len(feat_buffer) == seq_len:
        seq = np.stack(list(feat_buffer), axis=0)  # (L,F)
        # Scale features
        F = seq.shape[1]
        seq_2d = seq.reshape(-1, F)
        seq_2d = scaler.transform(seq_2d)
        seq_scaled = seq_2d.reshape(1, seq.shape[0], F).astype(np.float32)
        
        # Predict
        try:
            probability = float(model.predict(seq_scaled, verbose=0).ravel()[0])
            status = "DROWSY" if probability >= threshold else "AWAKE"
            alert = (status == "DROWSY")
            
            # Update session data
            with session_lock:
                detection_session['current_status'] = status
                detection_session['current_probability'] = probability
                detection_session['last_update'] = time.time()
                detection_session['stats']['total_frames'] += 1
                if status == "DROWSY":
                    detection_session['stats']['drowsy_frames'] += 1
                    # Count alerts (you can add more sophisticated alert logic)
                    if probability > threshold + 0.1:  # Higher threshold for actual alerts
                        detection_session['stats']['alerts_triggered'] += 1
            
        except Exception as e:
            print(f"[WARNING] Prediction error: {e}")
            status = "ERROR"
    
    result = {
        'status': status,
        'probability': round(probability, 3),
        'face_detected': face_detected,
        'alert': alert,
        'timestamp': time.time(),
        'features': {
            'ear_left': float(features[0]) if features is not None else 0.0,
            'ear_right': float(features[1]) if features is not None else 0.0,
            'mar': float(features[2]) if features is not None else 0.0,
            'pitch': float(features[3]) if features is not None else 0.0,
            'yaw': float(features[4]) if features is not None else 0.0,
            'roll': float(features[5]) if features is not None else 0.0
        }
    }
    
    return result

def detection_worker():
    """Background worker for continuous detection"""
    global detection_session
    
    print("[INFO] Starting detection worker...")
    
    # MediaPipe face mesh init
    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        static_image_mode=False, 
        max_num_faces=1,
        refine_landmarks=True, 
        min_detection_confidence=0.5, 
        min_tracking_confidence=0.5
    )
    
    LEFT = [33,160,158,133,153,144]
    RIGHT = [362,385,387,263,373,380]
    
    cap = None
    
    try:
        while True:
            with session_lock:
                active = detection_session['active']
                camera_index = detection_session['camera_index']
            
            if active and cap is None:
                # Start camera
                try:
                    cap = cv2.VideoCapture(camera_index)
                    if not cap.isOpened():
                        print("[ERROR] Failed to open camera")
                        time.sleep(1)
                        continue
                    print(f"[INFO] Camera {camera_index} opened successfully")
                except Exception as e:
                    print(f"[ERROR] Camera error: {e}")
                    time.sleep(1)
                    continue
                    
            elif not active and cap is not None:
                # Stop camera
                cap.release()
                cap = None
                print("[INFO] Camera stopped")
                time.sleep(0.1)
                continue
                
            elif not active:
                # Wait when inactive
                time.sleep(0.1)
                continue
            
            # Read and process frame
            try:
                ret, frame = cap.read()
                if not ret:
                    print("[WARNING] Failed to read frame")
                    time.sleep(0.1)
                    continue
                
                # Process frame
                result = process_frame(frame, face_mesh, LEFT, RIGHT)
                
                if result:
                    # You can add additional processing here if needed
                    pass
                    
            except Exception as e:
                print(f"[ERROR] Frame processing error: {e}")
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        print("[INFO] Detection worker interrupted")
    finally:
        if cap is not None:
            cap.release()
        face_mesh.close()

# Start detection worker in background thread
worker_thread = threading.Thread(target=detection_worker, daemon=True)
worker_thread.start()

# ========== FLASK API ROUTES ==========

@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current detection status"""
    with session_lock:
        return jsonify({
            'active': detection_session['active'],
            'status': detection_session['current_status'],
            'probability': detection_session['current_probability'],
            'last_update': detection_session['last_update'],
            'stats': detection_session['stats']
        })

@app.route('/api/start', methods=['POST'])
def start_detection():
    """Start drowsiness detection"""
    global detection_session
    
    data = request.get_json() or {}
    camera_index = data.get('camera_index', 0)
    
    with session_lock:
        detection_session['active'] = True
        detection_session['camera_index'] = camera_index
        detection_session['current_status'] = 'INITIALIZING'
        detection_session['stats'] = {
            'total_frames': 0,
            'drowsy_frames': 0,
            'alerts_triggered': 0
        }
        detection_session['frame_buffer'].clear()
    
    return jsonify({
        'success': True,
        'message': f'Detection started on camera {camera_index}',
        'camera_index': camera_index
    })

@app.route('/api/stop', methods=['POST'])
def stop_detection():
    """Stop drowsiness detection"""
    global detection_session
    
    with session_lock:
        detection_session['active'] = False
        detection_session['current_status'] = 'INACTIVE'
    
    return jsonify({
        'success': True,
        'message': 'Detection stopped',
        'final_stats': detection_session['stats']
    })

@app.route('/api/initialize', methods=['POST'])
def initialize_system():
    """Initialize the detection system with model files"""
    data = request.get_json() or {}
    
    model_path = data.get('model_path', 'models/drowsiness_lstm_full.keras')
    scaler_path = data.get('scaler_path', 'models/scaler.pkl') 
    threshold_path = data.get('threshold_path', 'models/model_threshold.npy')
    
    success, message = initialize_detection(model_path, scaler_path, threshold_path)
    
    return jsonify({
        'success': success,
        'message': message
    })

@app.route('/api/live', methods=['GET'])
def live_updates():
    """Server-Sent Events for live updates"""
    def generate():
        while True:
            with session_lock:
                data = {
                    'status': detection_session['current_status'],
                    'probability': detection_session['current_probability'],
                    'timestamp': detection_session['last_update'],
                    'stats': detection_session['stats']
                }
            
            yield f"data: {json.dumps(data)}\n\n"
            time.sleep(0.5)  # Update every 500ms
    
    return Response(generate(), mimetype='text/event-stream')

@app.route('/api/process_frame', methods=['POST'])
def process_single_frame():
    """Process a single frame sent from frontend"""
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Decode base64 image
        image_data = data['image'].split(',')[1]  # Remove data:image/jpeg;base64,
        img_bytes = base64.b64decode(image_data)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        if frame is None:
            return jsonify({'error': 'Failed to decode image'}), 400
        
        # Process frame
        mp_face = mp.solutions.face_mesh
        face_mesh = mp_face.FaceMesh(
            static_image_mode=True,  # Use static mode for single images
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        
        LEFT = [33,160,158,133,153,144]
        RIGHT = [362,385,387,263,373,380]
        
        result = process_frame(frame, face_mesh, LEFT, RIGHT)
        
        face_mesh.close()
        
        if result:
            return jsonify(result)
        else:
            return jsonify({'error': 'Processing failed'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/reset', methods=['POST'])
def reset_stats():
    """Reset detection statistics"""
    with session_lock:
        detection_session['stats'] = {
            'total_frames': 0,
            'drowsy_frames': 0,
            'alerts_triggered': 0
        }
        detection_session['frame_buffer'].clear()
    
    return jsonify({'success': True, 'message': 'Statistics reset'})

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    with session_lock:
        model_loaded = detection_session['model'] is not None
        scaler_loaded = detection_session['scaler'] is not None
    
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'scaler_loaded': scaler_loaded,
        'detection_active': detection_session['active'],
        'timestamp': time.time()
    })

if __name__ == '__main__':
    # Default initialization (modify paths as needed)
    model_path = "models/drowsiness_lstm_full.keras"
    scaler_path = "models/scaler.pkl"
    threshold_path = "models/model_threshold.npy"
    
    if all(os.path.exists(p) for p in [model_path, scaler_path, threshold_path]):
        success, message = initialize_detection(model_path, scaler_path, threshold_path)
        print(message)
    else:
        print("[INFO] Model files not found in default locations. Use /api/initialize endpoint to load them.")
    
    print("[INFO] Starting Flask server on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)