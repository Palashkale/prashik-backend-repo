# realtime_infer.py
# Real-time distraction inference (complete) with Flask API
# Usage example:
# python realtime_infer.py --model ./final_lstm_revert.h5 --scaler ./scaler_stats.npz --threshold 0.45 --cam 0 --save-clips
# OR for API mode:
# python realtime_infer.py --api --port 5000

import os
os.environ['OPENCV_VIDEOIO_PRIORITY_MSMF'] = '0'

import argparse
import time
import math
from collections import deque, Counter
from pathlib import Path
import csv
import datetime
import threading
import json
from flask import Flask, request, jsonify, Response
from flask_cors import CORS

import cv2
import numpy as np
import tensorflow as tf

# mediapipe
try:
    import mediapipe as mp
except Exception as e:
    raise ImportError("mediapipe required: pip install mediapipe") from e

# -------------------- SETTINGS --------------------
SEQ_LEN = 16
FEATURE_DIM = 6
TARGET_FPS = 12        # approximate sampling FPS
DEFAULT_THRESHOLD = 0.45
DEFAULT_STRIDE = 4
DEFAULT_VOTE_WINDOW = 5

# safe defaults for runtime smoothing/alerting (tunable via code or CLI later)
DEFAULT_ALERT_THRESHOLD = 0.50   # live alert threshold (higher than evaluation)
DEFAULT_EMA_ALPHA = 0.20         # smoothing factor for EMA
DEFAULT_ALERT_MARGIN = 0.05      # require EMA >= alert_threshold + margin
DEFAULT_MIN_FACE_RATIO = 0.6     # require at least this fraction of frames to have a face
DEFAULT_REQUIRED_VOTES = 3       # number of positive votes required in vote window
DEFAULT_ALERT_COOLDOWN = 3.0     # seconds between alerts
PREBUFFER_SECONDS = 3.0          # seconds to keep in pre-buffer for clip saving
POSTBUFFER_SECONDS = 2.0         # seconds to record after alert to include context

# -------------------- Flask API Global Variables --------------------
app = Flask(__name__)
CORS(app)

# Global state for API
api_state = {
    'detection_active': False,
    'current_status': 'INACTIVE',
    'current_probability': 0.0,
    'current_alert': False,
    'last_update': time.time(),
    'stats': {
        'total_frames_processed': 0,
        'distraction_events': 0,
        'alerts_triggered': 0,
        'face_detection_rate': 0.0
    },
    'recent_alerts': deque(maxlen=10),
    'features': {
        'ear_left': 0.0,
        'ear_right': 0.0,
        'mar': 0.0,
        'pitch': 0.0,
        'yaw': 0.0,
        'roll': 0.0
    }
}

# Threading lock
state_lock = threading.Lock()

# -------------------- mediapipe indices / helpers --------------------
LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
MOUTH_INNER_TOP = 13
MOUTH_INNER_BOTTOM = 14
MOUTH_LEFT = 78
MOUTH_RIGHT = 308
POSE_2D_IDX = [1, 33, 263, 61, 291, 199]
POSE_3D = np.array([[0,0,0],[-30,65,-30],[30,65,-30],[-55,-40,-30],[55,-40,-30],[0,-90,-10]],dtype=np.float64)

def euclid(a,b): return np.linalg.norm(a-b)

def compute_EAR(lm, w,h, idxs):
    try:
        pts = [np.array([lm.landmark[i].x*w, lm.landmark[i].y*h]) for i in idxs]
        p1,p2,p3,p4,p5,p6 = pts
        return ((euclid(p2,p6)+euclid(p3,p5)) / (2.0*euclid(p1,p4)+1e-6))
    except Exception:
        return 0.0

def compute_MAR(lm, w,h):
    try:
        top = np.array([lm.landmark[MOUTH_INNER_TOP].x*w, lm.landmark[MOUTH_INNER_TOP].y*h])
        bot = np.array([lm.landmark[MOUTH_INNER_BOTTOM].x*w, lm.landmark[MOUTH_INNER_BOTTOM].y*h])
        left = np.array([lm.landmark[MOUTH_LEFT].x*w, lm.landmark[MOUTH_LEFT].y*h])
        right= np.array([lm.landmark[MOUTH_RIGHT].x*w, lm.landmark[MOUTH_RIGHT].y*h])
        return (euclid(top,bot) / (euclid(left,right)+1e-6))
    except Exception:
        return 0.0

def estimate_head_pose(lm, w,h):
    try:
        pts2d = np.array([[lm.landmark[i].x*w, lm.landmark[i].y*h] for i in POSE_2D_IDX], dtype=np.float64)
        cam = np.array([[w,0,w/2],[0,w,h/2],[0,0,1]],dtype=np.float64)
        ok, rvec, _ = cv2.solvePnP(POSE_3D, pts2d, cam, np.zeros((4,1)), flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok: return (0,0,0)
        rmat,_ = cv2.Rodrigues(rvec)
        sy = math.sqrt(rmat[0,0]**2 + rmat[1,0]**2)
        x = math.degrees(math.atan2(rmat[2,1], rmat[2,2]))
        y = math.degrees(math.atan2(-rmat[2,0], sy))
        z = math.degrees(math.atan2(rmat[1,0], rmat[0,0]))
        return (x,y,z)
    except Exception:
        return (0,0,0)

def extract_feat_from_frame(frame, face_mesh):
    """Return 6-dim feature vector for a frame (EAR_L, EAR_R, MAR, pitch, yaw, roll)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)
    h,w = frame.shape[:2]
    if res.multi_face_landmarks:
        lm = res.multi_face_landmarks[0]
        ear_l = compute_EAR(lm, w, h, LEFT_EYE_IDX)
        ear_r = compute_EAR(lm, w, h, RIGHT_EYE_IDX)
        mar = compute_MAR(lm, w, h)
        pitch, yaw, roll = estimate_head_pose(lm, w, h)
        
        # Update API state with features
        with state_lock:
            api_state['features'] = {
                'ear_left': float(ear_l),
                'ear_right': float(ear_r),
                'mar': float(mar),
                'pitch': float(pitch),
                'yaw': float(yaw),
                'roll': float(roll)
            }
    else:
        ear_l = ear_r = mar = pitch = yaw = roll = 0.0
        
        with state_lock:
            api_state['features'] = {
                'ear_left': 0.0,
                'ear_right': 0.0,
                'mar': 0.0,
                'pitch': 0.0,
                'yaw': 0.0,
                'roll': 0.0
            }
            
    return np.array([ear_l, ear_r, mar, pitch, yaw, roll], dtype=np.float32)

def auto_pick_model(model_dir):
    candidates = [
        "final_lstm_revert.h5",
        "final_lstm_attention.h5",
        "final_lstm_model.h5",
        "best_lstm_revert.h5",
        "best_lstm_attention.h5",
        "best_lstm_model.h5",
        "final_lstm.h5"
    ]
    for c in candidates:
        p = os.path.join(model_dir, c)
        if os.path.exists(p):
            return p
    lst = [os.path.join(model_dir,f) for f in os.listdir(model_dir) if f.endswith(".h5")]
    return lst[0] if lst else None

# -------------------- clip helper --------------------
def init_video_writer(out_path, frame_size, fps=20.0):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, frame_size)
    return writer

# -------------------- Flask API Routes --------------------
@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current detection status"""
    with state_lock:
        return jsonify({
            'detection_active': api_state['detection_active'],
            'status': api_state['current_status'],
            'probability': api_state['current_probability'],
            'alert': api_state['current_alert'],
            'last_update': api_state['last_update'],
            'stats': api_state['stats'],
            'features': api_state['features'],
            'recent_alerts': list(api_state['recent_alerts'])
        })

@app.route('/api/start', methods=['POST'])
def start_detection():
    """Start distraction detection"""
    with state_lock:
        api_state['detection_active'] = True
        api_state['current_status'] = 'ACTIVE'
        api_state['stats'] = {
            'total_frames_processed': 0,
            'distraction_events': 0,
            'alerts_triggered': 0,
            'face_detection_rate': 0.0
        }
        api_state['recent_alerts'].clear()
    
    return jsonify({
        'success': True,
        'message': 'Distraction detection started',
        'status': 'ACTIVE'
    })

@app.route('/api/stop', methods=['POST'])
def stop_detection():
    """Stop distraction detection"""
    with state_lock:
        api_state['detection_active'] = False
        api_state['current_status'] = 'INACTIVE'
        api_state['current_alert'] = False
    
    return jsonify({
        'success': True,
        'message': 'Distraction detection stopped',
        'status': 'INACTIVE',
        'final_stats': api_state['stats']
    })

@app.route('/api/live', methods=['GET'])
def live_updates():
    """Server-Sent Events for live updates"""
    def generate():
        while True:
            with state_lock:
                data = {
                    'status': api_state['current_status'],
                    'probability': api_state['current_probability'],
                    'alert': api_state['current_alert'],
                    'timestamp': api_state['last_update'],
                    'features': api_state['features']
                }
            
            yield f"data: {json.dumps(data)}\n\n"
            time.sleep(0.5)  # Update every 500ms
    
    return Response(generate(), mimetype='text/event-stream')

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get detection statistics"""
    with state_lock:
        return jsonify(api_state['stats'])

@app.route('/api/reset', methods=['POST'])
def reset_stats():
    """Reset detection statistics"""
    with state_lock:
        api_state['stats'] = {
            'total_frames_processed': 0,
            'distraction_events': 0,
            'alerts_triggered': 0,
            'face_detection_rate': 0.0
        }
        api_state['recent_alerts'].clear()
    
    return jsonify({'success': True, 'message': 'Statistics reset'})

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': time.time(),
        'detection_active': api_state['detection_active']
    })

@app.route('/api/config', methods=['POST'])
def update_config():
    """Update detection configuration"""
    data = request.get_json()
    # You can extend this to modify detection parameters
    return jsonify({
        'success': True,
        'message': 'Configuration updated (placeholder)'
    })

# -------------------- main realtime loop --------------------
def run_webcam(model_path, scaler_path, cam_index=0, threshold=DEFAULT_THRESHOLD,
               stride=DEFAULT_STRIDE, vote_window=DEFAULT_VOTE_WINDOW,
               alert_threshold=None, ema_alpha=None, alert_margin=None,
               min_face_ratio=None, required_votes=None, alert_cooldown=None,
               save_clips=False, clips_dir="clips", api_mode=False):
    
    # load model
    print("Loading model:", model_path)
    model = tf.keras.models.load_model(model_path, compile=False)

    # load scaler (mean/std) if available
    if scaler_path and os.path.exists(scaler_path):
        st = np.load(scaler_path)
        mean = st['mean']    # expected shape (1,1,feat)
        std  = st['std']
        print("Loaded scaler:", scaler_path)
    else:
        mean = np.zeros((1,1,FEATURE_DIM), dtype=np.float32)
        std  = np.ones((1,1,FEATURE_DIM), dtype=np.float32)
        print("Scaler not found; using identity scaling. Save scaler_stats.npz for proper normalization.")

    # runtime params (fallback to defaults if not provided)
    ALERT_THRESHOLD = alert_threshold if alert_threshold is not None else max(threshold, DEFAULT_ALERT_THRESHOLD)
    EMA_ALPHA_RUNTIME = ema_alpha if ema_alpha is not None else DEFAULT_EMA_ALPHA
    ALERT_MARGIN = alert_margin if alert_margin is not None else DEFAULT_ALERT_MARGIN
    MIN_FACE_RATIO = min_face_ratio if min_face_ratio is not None else DEFAULT_MIN_FACE_RATIO
    VOTE_WINDOW_RUNTIME = vote_window
    REQUIRED_VOTES = required_votes if required_votes is not None else DEFAULT_REQUIRED_VOTES
    ALERT_COOLDOWN_RUNTIME = alert_cooldown if alert_cooldown is not None else DEFAULT_ALERT_COOLDOWN

    # prepare clip folder if saving clips
    clips_dir = Path(clips_dir)
    if save_clips:
        clips_dir.mkdir(parents=True, exist_ok=True)

    # mediapipe init
    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(static_image_mode=False, max_num_faces=1,
                                 refine_landmarks=True,
                                 min_detection_confidence=0.5,
                                 min_tracking_confidence=0.5)

    # camera open
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {cam_index}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_step = max(1, int(round(src_fps / TARGET_FPS)))
    print(f"Camera FPS: {src_fps:.1f}, sampling every {sample_step} frames -> ~{TARGET_FPS} FPS")

    # buffers & state
    feat_buffer = []                            # recent per-sampled-frame features (seq)
    seq_preds = deque(maxlen=VOTE_WINDOW_RUNTIME)  # stores latest sequence-level binary preds
    seq_probs_ema = None                        # EMA of smoothed probability
    last_pred_time = 0.0
    frame_idx = 0
    sampled_count = 0
    last_prediction_text = ""

    # prebuffer for clip saving (store original frames at camera FPS)
    prebuffer_maxlen = int(max(1, PREBUFFER_SECONDS * src_fps))
    prebuffer = deque(maxlen=prebuffer_maxlen)  # stores raw frames (BGR)
    # post-record settings
    post_recording = False
    post_frames_to_record = 0
    post_writer = None
    post_frame_size = None
    post_fps = src_fps

    # alert logging CSV
    alerts_csv = "alerts.csv"
    if not os.path.exists(alerts_csv):
        with open(alerts_csv, 'w', newline='') as cf:
            w = csv.writer(cf)
            w.writerow(["timestamp","prob","ema","votes","face_ratio","clip_path"])

    # Set detection as active if in API mode
    if api_mode:
        with state_lock:
            api_state['detection_active'] = True
            api_state['current_status'] = 'ACTIVE'

    try:
        while True:
            # Check if detection should be active (API mode)
            if api_mode:
                with state_lock:
                    if not api_state['detection_active']:
                        time.sleep(0.1)
                        continue

            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            
            # Update stats
            with state_lock:
                api_state['stats']['total_frames_processed'] += 1
            
            # keep raw frame in prebuffer
            prebuffer.append(frame.copy())

            # sample by stepping to achieve approx TARGET_FPS
            if frame_idx % sample_step != 0:
                # if we're in post-recording mode, write frame to post_writer
                if post_recording and post_writer is not None:
                    post_writer.write(frame)
                    post_frames_to_record -= 1
                    if post_frames_to_record <= 0:
                        post_recording = False
                        post_writer.release()
                        post_writer = None
                
                if not api_mode:  # Only show window if not in API mode
                    cv2.imshow("Distraction - Press q to quit", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                continue

            # sampled frame -> extract features
            sampled_count += 1
            feat = extract_feat_from_frame(frame, face_mesh)
            feat_buffer.append(feat)
            if len(feat_buffer) > SEQ_LEN:
                feat_buffer = feat_buffer[-SEQ_LEN:]

            # Predict only when we have full sequence and on stride
            if len(feat_buffer) == SEQ_LEN and sampled_count % stride == 0:
                seq = np.stack(feat_buffer, axis=0)  # shape (SEQ_LEN, FEATURE_DIM)

                # face presence ratio (timestep has face if any feature non-zero)
                row_nonzero = np.any(seq != 0.0, axis=1)
                face_ratio = float(np.sum(row_nonzero) / SEQ_LEN)

                # Update face detection rate in API state
                with state_lock:
                    total_frames = api_state['stats']['total_frames_processed']
                    if total_frames > 0:
                        current_rate = api_state['stats']['face_detection_rate']
                        new_rate = (current_rate * (total_frames - 1) + (1.0 if face_ratio > 0 else 0.0)) / total_frames
                        api_state['stats']['face_detection_rate'] = new_rate

                if face_ratio < MIN_FACE_RATIO:
                    last_prediction_text = "No face detected (skip)"
                    # Update API state
                    with state_lock:
                        api_state['current_status'] = 'NO_FACE'
                        api_state['current_probability'] = 0.0
                        api_state['current_alert'] = False
                        api_state['last_update'] = time.time()
                else:
                    # normalize using mean/std (squeeze first dim)
                    mean_arr = np.squeeze(mean, axis=0)   # shape (1,feat) -> (feat,) or (1,feat)
                    std_arr  = np.squeeze(std, axis=0)
                    # ensure shapes: mean_arr (feat,), std_arr (feat,)
                    seq_norm = (seq - mean_arr) / (std_arr + 1e-8)
                    seq_norm = np.asarray(seq_norm, dtype=np.float32).reshape(1, SEQ_LEN, FEATURE_DIM)

                    # model predict
                    prob = float(model.predict(seq_norm, verbose=0).ravel()[0])

                    # EMA smoothing
                    if seq_probs_ema is None:
                        seq_probs_ema = prob
                    else:
                        seq_probs_ema = EMA_ALPHA_RUNTIME * prob + (1.0 - EMA_ALPHA_RUNTIME) * seq_probs_ema

                    # sequence-level prediction based on ALERT_THRESHOLD
                    seq_pred_bin = 1 if seq_probs_ema >= ALERT_THRESHOLD else 0
                    seq_preds.append(seq_pred_bin)

                    # majority voting
                    vote_count = sum(seq_preds)
                    maj_vote = 1 if vote_count >= REQUIRED_VOTES else 0

                    # decide alert with margin & cooldown
                    now = time.time()
                    do_alert = (maj_vote == 1) and (seq_probs_ema >= (ALERT_THRESHOLD + ALERT_MARGIN)) and (now - last_pred_time > ALERT_COOLDOWN_RUNTIME)

                    # Update API state
                    with state_lock:
                        api_state['current_status'] = 'DISTRACTED' if maj_vote == 1 else 'NORMAL'
                        api_state['current_probability'] = float(seq_probs_ema)
                        api_state['current_alert'] = do_alert
                        api_state['last_update'] = time.time()
                        
                        if maj_vote == 1:
                            api_state['stats']['distraction_events'] += 1

                    # overlay info text
                    label = "DISTRACTED" if maj_vote == 1 else "Normal"
                    color = (0,0,255) if maj_vote == 1 else (0,255,0)
                    prob_text = f"P:{prob:.2f} EMA:{seq_probs_ema:.2f} FR:{face_ratio:.2f} Votes:{vote_count}/{VOTE_WINDOW_RUNTIME}"
                    last_prediction_text = f"{label} ({prob_text})"

                    if do_alert:
                        # Update API alerts
                        with state_lock:
                            api_state['stats']['alerts_triggered'] += 1
                            alert_data = {
                                'timestamp': datetime.datetime.now().isoformat(),
                                'probability': float(seq_probs_ema),
                                'face_ratio': float(face_ratio),
                                'votes': int(vote_count)
                            }
                            api_state['recent_alerts'].append(alert_data)

                        # Save clip if requested: prebuffer + post-record
                        clip_path = ""
                        if save_clips:
                            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                            clip_name = f"alert_{ts}.mp4"
                            clip_path = str(Path(clips_dir) / clip_name)
                            # initialize writer using prebuffer frame size
                            if len(prebuffer) > 0:
                                h0,w0 = prebuffer[-1].shape[:2]
                                writer = init_video_writer(clip_path, (w0, h0), fps=post_fps)
                                # write all frames from prebuffer (older->newer)
                                for fbuf in prebuffer:
                                    writer.write(fbuf)
                                # set post recording to write next frames then close
                                post_recording = True
                                post_frames_to_record = int(max(1, POSTBUFFER_SECONDS * post_fps))
                                post_writer = writer
                                post_frame_size = (w0, h0)
                            else:
                                clip_path = ""

                        # log alert
                        with open(alerts_csv, 'a', newline='') as cf:
                            w = csv.writer(cf)
                            w.writerow([datetime.datetime.now().isoformat(), f"{prob:.4f}", f"{seq_probs_ema:.4f}", int(vote_count), f"{face_ratio:.3f}", clip_path])

                        print(f"[ALERT] {time.strftime('%H:%M:%S')} Detected DISTRACTION -> prob={prob:.3f} ema={seq_probs_ema:.3f} votes={vote_count}/{VOTE_WINDOW_RUNTIME} face_ratio={face_ratio:.2f} clip={clip_path}")
                        last_pred_time = now

            # write post frames to post_writer if recording (if not written in sampling skip)
            if post_recording and post_writer is not None:
                # note: we already write sampled frames when skipping earlier; ensure we also write every frame to get continuous clip
                post_writer.write(frame)
                post_frames_to_record -= 1
                if post_frames_to_record <= 0:
                    post_recording = False
                    post_writer.release()
                    post_writer = None

            # overlay prediction text (only if not in API mode)
            if last_prediction_text and not api_mode:
                cv2.putText(frame, last_prediction_text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            if not api_mode:  # Only show window if not in API mode
                cv2.imshow("Distraction - Press q to quit", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    finally:
        cap.release()
        if not api_mode:
            cv2.destroyAllWindows()
        face_mesh.close()
        if post_writer is not None:
            post_writer.release()
        
        # Update API state
        with state_lock:
            api_state['detection_active'] = False
            api_state['current_status'] = 'INACTIVE'
            
        print("Exiting.")

def run_flask_api(port=5000):
    """Run the Flask API server"""
    print(f"Starting Flask API server on port {port}")
    print("Available endpoints:")
    print("  GET  /api/status     - Get current detection status")
    print("  POST /api/start      - Start detection")
    print("  POST /api/stop       - Stop detection") 
    print("  GET  /api/live       - Live SSE updates")
    print("  GET  /api/stats      - Get statistics")
    print("  POST /api/reset      - Reset statistics")
    print("  GET  /api/health     - Health check")
    
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)

# -------------------- CLI --------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None, help="Path to .h5 model (auto-picked if omitted).")
    parser.add_argument("--scaler", type=str, default=None, help="Path to scaler_stats.npz")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Eval threshold (not used directly for live alerting)")
    parser.add_argument("--alert_threshold", type=float, default=None, help="Live alert threshold (overrides automatic choice)")
    parser.add_argument("--ema_alpha", type=float, default=None, help="EMA smoothing factor (0..1)")
    parser.add_argument("--alert_margin", type=float, default=None, help="EMA margin above alert threshold")
    parser.add_argument("--min_face_ratio", type=float, default=None, help="Min fraction of frames in sequence with a detected face")
    parser.add_argument("--required_votes", type=int, default=None, help="Number of positive votes required in window")
    parser.add_argument("--cam", type=int, default=0, help="Camera index")
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE, help="Prediction stride (sampled frames)")
    parser.add_argument("--vote_window", type=int, default=DEFAULT_VOTE_WINDOW, help="Vote window size")
    parser.add_argument("--save-clips", action="store_true", help="Save a short clip when an alert occurs")
    parser.add_argument("--clips-dir", type=str, default="clips", help="Folder to store alert clips")
    
    # API mode arguments
    parser.add_argument("--api", action="store_true", help="Run in API mode with Flask server")
    parser.add_argument("--port", type=int, default=5000, help="Port for Flask API (default: 5000)")
    
    args = parser.parse_args()

    # auto-pick model if not provided
    model_path = args.model
    if model_path is None:
        model_path = auto_pick_model(os.getcwd())
        if model_path is None:
            raise FileNotFoundError("No model (.h5) found. Provide --model PATH")
        print("Auto-picked model:", model_path)

    scaler_path = args.scaler if args.scaler else os.path.join(os.getcwd(), "scaler_stats.npz")
    
    if args.api:
        # Run in API mode - start detection in background thread
        def run_detection():
            run_webcam(
                model_path=model_path,
                scaler_path=scaler_path,
                cam_index=args.cam,
                threshold=args.threshold,
                stride=args.stride,
                vote_window=args.vote_window,
                alert_threshold=args.alert_threshold,
                ema_alpha=args.ema_alpha,
                alert_margin=args.alert_margin,
                min_face_ratio=args.min_face_ratio,
                required_votes=args.required_votes,
                alert_cooldown=DEFAULT_ALERT_COOLDOWN,
                save_clips=args.save_clips,
                clips_dir=args.clips_dir,
                api_mode=True
            )
        
        # Start detection in background thread
        detection_thread = threading.Thread(target=run_detection, daemon=True)
        detection_thread.start()
        
        # Start Flask API
        run_flask_api(port=args.port)
    else:
        # Run in normal mode
        run_webcam(
            model_path=model_path,
            scaler_path=scaler_path,
            cam_index=args.cam,
            threshold=args.threshold,
            stride=args.stride,
            vote_window=args.vote_window,
            alert_threshold=args.alert_threshold,
            ema_alpha=args.ema_alpha,
            alert_margin=args.alert_margin,
            min_face_ratio=args.min_face_ratio,
            required_votes=args.required_votes,
            alert_cooldown=DEFAULT_ALERT_COOLDOWN,
            save_clips=args.save_clips,
            clips_dir=args.clips_dir,
            api_mode=False
        )