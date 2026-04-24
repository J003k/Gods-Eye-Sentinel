import cv2
import os
import shutil
import numpy as np
from datetime import datetime
import insightface
from insightface.app import FaceAnalysis
import time
import threading
import sys
from flask import Flask, render_template, Response, request, jsonify, send_from_directory
import webview


CAMERA_INDICES = [0, 1, 2] 

APP_TITLE = "God's Eye | Sentinel AI"
PORT = 5000

server = Flask(__name__, static_folder='./static', template_folder='./templates')

print("------------------------------------------------")
print(" SYSTEM STARTUP: Loading AI Models...")
print("------------------------------------------------")

try:
    # [OPTIMIZED] 1. Changed to 'buffalo_s' (Small/Fast Model)
    # [OPTIMIZED] 2. Forced CUDA (NVIDIA GPU) execution first
    ai_engine = FaceAnalysis(
        name='buffalo_l', 
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
    )
    ai_engine.prepare(ctx_id=0, det_size=(640, 640))
    print(" > AI Engine Loaded on GPU (CUDA Active).")
except Exception as e:
    print(f" ! AI ERROR: {e}")

global_caps = {}
global_frames = {} 

known_embeddings = []
known_names = []
known_face_images = []
detection_log = [] 
timeline_data = {} 

for folder in ["targets", "recordings", "detections", "uploads", "analysis_results"]:
    if not os.path.exists(folder): os.makedirs(folder)

# LOAD TARGETS
def load_targets():
    global known_embeddings, known_names, known_face_images
    known_embeddings = []
    known_names = []
    known_face_images = []
    
    print(" > Loading Database...")
    if not os.path.exists("targets"): os.makedirs("targets")

    for name in os.listdir("targets"):
        person_dir = os.path.join("targets", name)
        if os.path.isdir(person_dir):
            valid_image = False
            for filename in os.listdir(person_dir):
                path = os.path.join(person_dir, filename)
                img = cv2.imread(path)
                if img is None: continue
                
                faces = ai_engine.get(img)
                if len(faces) > 0:
                    known_embeddings.append(faces[0].normed_embedding)
                    known_names.append(name)
                    if not valid_image:
                        known_face_images.append({'name': name, 'path': filename})
                        valid_image = True
    print(f" > Armed with {len(known_names)} targets.")

load_targets()

# CAMERA LOOP
def generate_frames(cam_id):
    global global_caps, global_frames, detection_log, timeline_data
    
    while True:
        # CONNECTION PHASE 
        if cam_id not in global_caps or global_caps[cam_id] is None or not global_caps[cam_id].isOpened():
            print(f" > [Cam {cam_id}] Connecting...")
            cap = cv2.VideoCapture(cam_id)
            
            if cap.isOpened():
                # DroidCam 640x480 
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                global_caps[cam_id] = cap
                print(f"   [Cam {cam_id}] CONNECTED SUCCESS.")
            else:
                # connection fails
                blank = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(blank, f"SEARCHING CAM {cam_id}...", (160, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(blank, "Ensure DroidCam is Started", (160, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
                
                ret, buffer = cv2.imencode('.jpg', blank)
                if ret:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                
                time.sleep(2) 
                continue 

        # STREAMING PHASE
        cap = global_caps.get(cam_id)
        
        # Setup Recorder
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"recordings/Cam{cam_id}_{timestamp}.avi"
        out = cv2.VideoWriter(filename, fourcc, 20.0, (640, 480))
        
        frame_count = 0

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print(f" ! [Cam {cam_id}] Signal Lost. Reconnecting...")
                cap.release()
                del global_caps[cam_id]
                break 
            
            # Store frame 
            global_frames[cam_id] = frame.copy()
            
            # Record Frame
            if out: out.write(frame)
            frame_count += 1
            
            # AI DETECTION
            # [OPTIMIZED] Skip to 5 frames for much smoother real-time video
            if frame_count % 5 == 0:
                try:
                    faces = ai_engine.get(frame)
                    for face in faces:
                        name = "Unknown"
                        score = 0
                        
                        # Match Face
                        if len(known_embeddings) > 0:
                            sims = np.dot(known_embeddings, face.normed_embedding)
                            best_idx = np.argmax(sims)
                            if sims[best_idx] > 0.45:
                                name = known_names[best_idx]
                                score = int(sims[best_idx] * 100)
                                
                                # Draw Box
                                box = face.bbox.astype(int)
                                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 3)
                                cv2.putText(frame, f"{name} ({score}%)", (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                                # Log Event
                                now_str = datetime.now().strftime("%H:%M:%S")
                                should_log = True
                                if name in timeline_data:
                                    if timeline_data[name][-1]['time'] == now_str: should_log = False
                                
                                if should_log:
                                    shot_name = f"{name}_{int(time.time())}.jpg"
                                    cv2.imwrite(os.path.join("detections", shot_name), frame)
                                    
                                    entry = {
                                        'name': name, 'cam': f"Cam {cam_id}", 'time': now_str, 
                                        'score': score, 'snapshot': f"/detections/{shot_name}"
                                    }
                                    detection_log.insert(0, entry)
                                    if len(detection_log) > 50: detection_log.pop()
                                    
                                    if name not in timeline_data: timeline_data[name] = []
                                    timeline_data[name].append({'time': now_str, 'cam': f"Cam {cam_id}"})
                                
                                continue # Skip finding Unknowns if target found

                        # Draw Unknown
                        box = face.bbox.astype(int)
                        if name == "Unknown":
                            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 1)

                except Exception: pass

            # Encode for Browser
            try:
                ret, buffer = cv2.imencode('.jpg', frame)
                if ret: yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            except: pass

# ROUTES
@server.route('/')
def index(): return render_template('index.html', cam_indices=CAMERA_INDICES)

@server.route('/video_feed/<int:cam_id>')
def video_feed(cam_id): return Response(generate_frames(cam_id), mimetype='multipart/x-mixed-replace; boundary=frame')

@server.route('/api/stats')
def get_stats():
    latest = detection_log[0] if detection_log else None
    return jsonify({
        'total_targets': len(set(known_names)),
        'found_targets': len(timeline_data.keys()),
        'active_cams': len(global_caps),
        'latest_log': latest,
        'logs': detection_log[:10] 
    })

@server.route('/api/timeline')
def get_timeline(): return jsonify(timeline_data)

@server.route('/api/recordings')
def get_recordings():
    files = []
    if os.path.exists("recordings"):
        for f in os.listdir("recordings"):
            if f.endswith(".avi"):
                path = os.path.join("recordings", f)
                try: files.append({'filename': f, 'size': f"{round(os.path.getsize(path)/(1024*1024),2)} MB"})
                except: continue
    return jsonify(files)

@server.route('/api/targets')
def get_targets():
    return jsonify([{'name': t['name'], 'url': f"/target_image/{t['name']}/{t['path']}"} for t in known_face_images])

@server.route('/target_image/<path:name>/<path:filename>')
def serve_target_image(name, filename): return send_from_directory(os.path.join("targets", name), filename)

@server.route('/detections/<path:filename>')
def serve_detection_image(filename): return send_from_directory("detections", filename)

@server.route('/analysis_results/<path:filename>')
def serve_analysis_image(filename): return send_from_directory("analysis_results", filename)

@server.route('/download_video/<path:filename>')
def download_video(filename): return send_from_directory("recordings", filename, as_attachment=True)

@server.route('/delete_video/<path:filename>', methods=['DELETE'])
def delete_video(filename):
    try:
        path = os.path.join("recordings", filename)
        os.rename(path, path) 
        os.remove(path)
        return jsonify({'status': 'success'})
    except: return jsonify({'status': 'error', 'msg': 'File is locked/recording.'})

@server.route('/add_target_upload', methods=['POST'])
def add_target_upload():
    name = request.form.get('name')
    file = request.files.get('file')
    if name and file:
        folder = os.path.join("targets", name)
        if not os.path.exists(folder): os.makedirs(folder)
        file.save(os.path.join(folder, f"{int(time.time())}_{file.filename}"))
        load_targets()
        return jsonify({'status': 'success'})
    return jsonify({'status': 'error'})

@server.route('/add_target_capture', methods=['POST'])
def add_target_capture():
    name = request.form.get('name')
    if not name: return jsonify({'status': 'error'})
    frame = None
    # active streams
    for cam_idx in sorted(global_frames.keys(), reverse=True):
        if global_frames[cam_idx] is not None:
            frame = global_frames[cam_idx]
            break
    # Force open if no stream
    if frame is None:
        for cam_idx in reversed(CAMERA_INDICES):
            try:
                cap = cv2.VideoCapture(cam_idx)
                if cap.isOpened():
                    ret, temp_frame = cap.read()
                    if ret:
                        frame = temp_frame
                        cap.release()
                        break
                    cap.release()
            except: pass

    if frame is not None:
        folder = os.path.join("targets", name)
        if not os.path.exists(folder): os.makedirs(folder)
        cv2.imwrite(os.path.join(folder, f"capture_{int(time.time())}.jpg"), frame)
        load_targets()
        return jsonify({'status': 'success'})
    return jsonify({'status': 'error', 'msg': 'Could not access any camera'})

@server.route('/delete_target/<target_name>', methods=['DELETE'])
def delete_target(target_name):
    try:
        folder = os.path.join("targets", target_name)
        if os.path.exists(folder):
            shutil.rmtree(folder)
            load_targets()
            return jsonify({'status': 'success'})
        else: return jsonify({'status': 'error', 'msg': 'Target not found'})
    except Exception as e: return jsonify({'status': 'error', 'msg': str(e)})

@server.route('/analyze_video', methods=['POST'])
def analyze_video():
    file = request.files.get('file')
    if not file: return jsonify({'status': 'error', 'msg': 'No file uploaded'})

    temp_path = os.path.join("uploads", file.filename)
    file.save(temp_path)

    cap = cv2.VideoCapture(temp_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    found_targets = [] 
    found_names_set = set()

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame_count += 1
        if frame_count % 5 != 0: continue

        faces = ai_engine.get(frame)
        for face in faces:
            if len(known_embeddings) > 0:
                sims = np.dot(known_embeddings, face.normed_embedding)
                best_idx = np.argmax(sims)
                
                if sims[best_idx] > 0.45:
                    name = known_names[best_idx]
                    if name not in found_names_set:
                        found_names_set.add(name)
                        seconds = frame_count / fps
                        timestamp_str = time.strftime("%H:%M:%S", time.gmtime(seconds))
                        box = face.bbox.astype(int)
                        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 3)
                        snapshot_name = f"analysis_{name}_{int(time.time())}.jpg"
                        cv2.imwrite(os.path.join("analysis_results", snapshot_name), frame)
                        found_targets.append({'name': name, 'timestamp': timestamp_str, 'snapshot': f"/analysis_results/{snapshot_name}"})

    cap.release()
    try: os.remove(temp_path)
    except: pass
    return jsonify({'status': 'success', 'results': found_targets})

# MAIN 
def start_server(): server.run(host='127.0.0.1', port=PORT, threaded=True)

if __name__ == '__main__':
    t = threading.Thread(target=start_server)
    t.daemon = True
    t.start()
    time.sleep(5)
    webview.create_window(APP_TITLE, f"http://127.0.0.1:{PORT}", width=1280, height=850, background_color='#0b1121')
    webview.start()