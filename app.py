import streamlit as st
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
import numpy as np
import cv2
from gtts import gTTS
from deep_translator import GoogleTranslator
import base64
import os
import pandas as pd
import sqlite3
from datetime import datetime
import json

# --- Page Config & Premium UI ---
st.set_page_config(page_title="NEURAL VISION OS - Enterprise Pro", page_icon="🧿", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
* {
    font-family: 'Inter', 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
}
.stApp { background: linear-gradient(135deg, #1e1e2f 0%, #2a2a40 50%, #1a1a2e 100%); }
.glass-card { background: rgba(255, 255, 255, 0.05); backdrop-filter: blur(20px); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 20px; padding: 2rem; box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3); margin-bottom: 1.5rem; }
h1 { color: #fff !important; text-align: center; font-size: 2.5rem !important; font-weight: 800 !important; }
h2, h3 { color: #e2e8f0 !important; font-weight: 600 !important; }
.stat-box { background: rgba(255, 255, 255, 0.05); border-radius: 12px; padding: 1rem; text-align: center; color: white; border: 1px solid rgba(255,255,255,0.1); }
.stat-number { font-size: 2rem; font-weight: 700; margin: 0.5rem 0; color: #4facfe; }
.stat-label { font-size: 0.85rem; opacity: 0.8; text-transform: uppercase; letter-spacing: 1px; }
.ai-voice-box { background: rgba(16, 185, 129, 0.1); border-left: 4px solid #10b981; padding: 15px; border-radius: 10px; margin-top: 15px; }
</style>
""", unsafe_allow_html=True)

# --- DATABASE SETUP ---
def init_db():
    conn = sqlite3.connect('neural_vision_pro.db', check_same_thread=False)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS scan_history
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  scan_date TEXT, 
                  ai_caption TEXT, 
                  objects_found INTEGER,
                  detection_data TEXT)''')
    conn.commit()
    return conn, c

conn, c = init_db()

def save_to_db(caption, object_count, detection_data):
    current_time = datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")
    c.execute("INSERT INTO scan_history (scan_date, ai_caption, objects_found, detection_data) VALUES (?, ?, ?, ?)", 
              (current_time, caption, object_count, json.dumps(detection_data)))
    conn.commit()

# --- SIMPLE OBJECT TRACKER ---
class ObjectTracker:
    def __init__(self, max_distance=50, max_frames_lost=30):
        self.next_id = 1
        self.tracked_objects = {} 
        self.max_distance = max_distance
        self.max_frames_lost = max_frames_lost
        
    def update(self, detections):
        current_centers = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            current_centers.append({'class': det['class'], 'center': (cx, cy), 'bbox': det['bbox'], 'conf': det['conf']})
        
        for obj_id in self.tracked_objects:
            self.tracked_objects[obj_id]['frames_lost'] += 1
        
        matched_ids = set()
        result = []
        
        for curr in current_centers:
            best_id = None
            best_dist = float('inf')
            
            for obj_id, obj_data in self.tracked_objects.items():
                if obj_data['class'] != curr['class']:
                    continue
                if obj_id in matched_ids:
                    continue
                    
                dist = np.sqrt((curr['center'][0] - obj_data['center'][0])**2 + 
                               (curr['center'][1] - obj_data['center'][1])**2)
                
                if dist < self.max_distance and dist < best_dist:
                    best_dist = dist
                    best_id = obj_id
            
            if best_id is not None:
                self.tracked_objects[best_id]['center'] = curr['center']
                self.tracked_objects[best_id]['frames_lost'] = 0
                matched_ids.add(best_id)
                result.append({'id': best_id, 'class': curr['class'], 'bbox': curr['bbox'], 'conf': curr['conf']})
            else:
                new_id = self.next_id
                self.next_id += 1
                self.tracked_objects[new_id] = {
                    'class': curr['class'],
                    'center': curr['center'],
                    'frames_lost': 0
                }
                result.append({'id': new_id, 'class': curr['class'], 'bbox': curr['bbox'], 'conf': curr['conf']})
        
        to_remove = [obj_id for obj_id, obj_data in self.tracked_objects.items() 
                     if obj_data['frames_lost'] > self.max_frames_lost]
        for obj_id in to_remove:
            del self.tracked_objects[obj_id]
        
        return result

# --- Model Loading Core ---
@st.cache_resource(show_spinner=False)
def load_stable_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Yahan Standard YOLOv8 model laga diya hy jo automatically sab detect karta hy
    yolo_model = YOLO("yolov8s.pt") 
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    caption_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
    return yolo_model, caption_model, processor, device

# --- Voice Engine ---
def process_urdu_voice(english_text):
    try:
        translated_text = GoogleTranslator(source='en', target='ur').translate(english_text)
        st.markdown(f"""
        <div class="ai-voice-box">
            <strong style="color: #10b981;">🎙️ Urdu Translation:</strong><br>
            <span style="font-size: 1.2rem; color: #f8fafc;">{translated_text}</span>
        </div>
        """, unsafe_allow_html=True)
        tts = gTTS(text=translated_text, lang='ur')
        tts.save("speech.mp3")
        with open("speech.mp3", "rb") as f:
            data = f.read()
            b64 = base64.b64encode(data).decode()
            st.markdown(f'<audio autoplay="true"><source src="data:audio/mp3;base64,{b64}" type="audio/mp3"></audio>', unsafe_allow_html=True)
        os.remove("speech.mp3")
    except Exception as e:
        pass

# --- ENHANCED VISUALIZATION ---
def draw_enhanced_detection(image, tracked_objects):
    img_array = np.array(image)
    
    color_map = {
        'person': (255, 100, 100),
        'cell phone': (100, 255, 100),
        'laptop': (255, 200, 100),
        'default': (100, 200, 255)
    }
    
    for obj in tracked_objects:
        x1, y1, x2, y2 = [int(v) for v in obj['bbox']]
        obj_class = obj['class']
        obj_id = obj.get('id', 0)
        conf = obj['conf']
        
        color = color_map.get(obj_class, color_map['default'])
        
        cv2.rectangle(img_array, (x1, y1), (x2, y2), color, 3)
        
        label = f"ID:{obj_id} {obj_class} {conf:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img_array, (x1, y1 - text_height - 10), (x1 + text_width + 10, y1), color, -1)
        cv2.putText(img_array, label, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(img_array, (center_x, center_y), 5, color, -1)
    
    return img_array

yolo_model, caption_model, processor, device = load_stable_models()

# --- SESSION STATE INITIALIZATION ---
if 'tracker' not in st.session_state:
    st.session_state.tracker = ObjectTracker()

# --- Main App ---
def main():
    st.markdown("""
    <div class="glass-card" style="text-align: center;">
        <h1>✨ NEURAL VISION OS - ENTERPRISE PRO</h1>
        <p style="color: #94a3b8; font-size: 1.1rem; margin: 0; letter-spacing: 2px;">
            Advanced AI Tracking & Detection System
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    with st.sidebar:
        st.success("**Lead Developer:**\n\nMuhammad Ahmad Mukhtar\n\nBSCS-4J")
        st.markdown("---")
        st.info("🚀 **System Engine:**\n\nBLIP + YOLOv8 Auto-Detect\nObject Tracking\nSQLite Logs")
        
        # Ab list ki zaroorat nahi, sensitivity fix kar di hy
        sensitivity = 0.40 
    
    tab1, tab2 = st.tabs(["👁️ AI Scanner", "🗄️ Database History"])
    
    with tab1:
        mode = st.radio("Select Mode:", ["📸 AI Deep Scan", "🎥 Live Tracking"], horizontal=True)
        
        if "Live Tracking" in mode:
            st.markdown('<div class="glass-card"><h3>📡 Real-Time AI Tracking</h3>', unsafe_allow_html=True)
            
            col_left, col_center, col_right = st.columns([1, 3, 1])
            
            with col_center:
                run_camera = st.checkbox("🔴 Start Live Feed")
                stats_placeholder = st.empty()
                FRAME_WINDOW = st.image([])
                
                if run_camera:
                    camera = cv2.VideoCapture(0)
                    
                    while run_camera:
                        ret, frame = camera.read()
                        if not ret:
                            st.error("Camera access denied!")
                            break
                        
                        results = yolo_model(frame, verbose=False, conf=sensitivity)
                        boxes = results[0].boxes
                        
                        detections = []
                        for box in boxes:
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            conf = float(box.conf[0])
                            cls = int(box.cls[0])
                            class_name = results[0].names[cls]
                            
                            detections.append({
                                'class': class_name,
                                'bbox': [x1, y1, x2, y2],
                                'conf': conf
                            })
                        
                        tracked = st.session_state.tracker.update(detections)
                        
                        annotated_frame = draw_enhanced_detection(frame, tracked)
                        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                        
                        FRAME_WINDOW.image(annotated_frame, use_container_width=True)
                        
                        unique_objects = len(set([obj['class'] for obj in tracked]))
                        stats_placeholder.markdown(f"""
                        <div style="display: flex; gap: 10px; justify-content: center;">
                            <div class="stat-box" style="flex: 1;">
                                <div class="stat-label">Tracked</div>
                                <div class="stat-number">{len(tracked)}</div>
                            </div>
                            <div class="stat-box" style="flex: 1;">
                                <div class="stat-label">Types</div>
                                <div class="stat-number">{unique_objects}</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    camera.release()
            
            st.markdown('</div>', unsafe_allow_html=True)
            
        else:
            input_source = st.radio("Image Source:", ["📁 Upload", "📷 Camera"], horizontal=True)
            
            image_data = None
            if "Upload" in input_source:
                image_data = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
            else:
                image_data = st.camera_input("Capture Image")
            
            if image_data:
                image = Image.open(image_data).convert("RGB")
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown('<div class="glass-card"><h3>📡 Visual Feed</h3>', unsafe_allow_html=True)
                    st.image(image, use_container_width=True)
                    
                    with st.spinner("🤖 AI Processing..."):
                        inputs = processor(image, return_tensors="pt").to(device)
                        out = caption_model.generate(**inputs, max_new_tokens=50, repetition_penalty=1.5)
                        caption = processor.decode(out[0], skip_special_tokens=True).title()
                        
                        st.markdown(f"""
                        <div style="background: rgba(79, 172, 254, 0.1); border-left: 4px solid #4facfe; padding: 15px; border-radius: 10px; margin-top: 15px;">
                            <strong style="color: #4facfe;">🧠 Scene Analysis:</strong><br>
                            <span style="font-size: 1.3rem; color: #f8fafc; font-style: italic;">"{caption}"</span>
                        </div>
                        """, unsafe_allow_html=True)
                        process_urdu_voice(caption)
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                with col2:
                    st.markdown('<div class="glass-card"><h3>🎯 Detection Matrix</h3>', unsafe_allow_html=True)
                    
                    cv_img = np.array(image)[:, :, ::-1].copy()
                    results = yolo_model(cv_img, conf=sensitivity)
                    boxes = results[0].boxes
                    
                    detections = []
                    detection_data = []
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        class_name = results[0].names[cls]
                        
                        detections.append({
                            'class': class_name,
                            'bbox': [float(x1), float(y1), float(x2), float(y2)],
                            'conf': conf
                        })
                        detection_data.append({'object': class_name, 'confidence': round(conf, 3)})
                    
                    st.session_state.tracker = ObjectTracker() 
                    tracked = st.session_state.tracker.update(detections)
                    
                    annotated_img = draw_enhanced_detection(cv_img, tracked)
                    annotated_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                    
                    st.image(annotated_img, use_container_width=True)
                    
                    save_to_db(caption, len(boxes), detection_data)
                    
                    st.markdown(f"""
                    <div class="stat-box" style="margin-top: 15px;">
                        <div class="stat-label">Objects Detected</div>
                        <div class="stat-number">{len(boxes)}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if detections:
                        df = pd.DataFrame(detection_data)
                        df_grouped = df.groupby('object').agg({
                            'confidence': ['count', 'mean']
                        }).reset_index()
                        df_grouped.columns = ['Object', 'Count', 'Avg Confidence']
                        df_grouped['Avg Confidence'] = df_grouped['Avg Confidence'].round(3)
                        st.dataframe(df_grouped, use_container_width=True, hide_index=True)
                    
                    st.markdown('</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="glass-card"><h3>🗄️ Scan History Database</h3>', unsafe_allow_html=True)
        
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🗑️ Clear All Data", type="primary", use_container_width=True):
                c.execute("DELETE FROM scan_history")
                conn.commit()
                st.success("Database cleared!")
                st.rerun()
        
        with col_btn2:
            if st.button("📥 Export to CSV", use_container_width=True):
                history_export = pd.read_sql_query("SELECT * FROM scan_history", conn)
                csv = history_export.to_csv(index=False)
                st.download_button("Download CSV", csv, "neural_vision_history.csv", "text/csv")
        
        history_display = pd.read_sql_query("""
            SELECT id as 'ID', scan_date as 'Timestamp', 
                   ai_caption as 'AI Description', 
                   objects_found as 'Objects'
            FROM scan_history 
            ORDER BY id DESC
        """, conn)
        
        if not history_display.empty:
            st.dataframe(history_display, use_container_width=True, hide_index=True)
        else:
            st.info("Database empty. Start scanning!")
        
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()