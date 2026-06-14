# 🧿 NEURAL VISION OS — Enterprise Pro

> Advanced AI-Powered Object Detection, Tracking & Scene Understanding System

---

## 👨‍💻 Lead Developer

**Muhammad Ahmad Mukhtar**  
BSCS-4J

---

## 📌 Project Overview

Neural Vision OS is a real-time AI vision application built with **Streamlit**. It combines **YOLOv8** for object detection, **BLIP** for image captioning, and a custom **object tracking algorithm** to deliver an enterprise-grade visual intelligence system. The app also supports **Urdu voice output** using Google Text-to-Speech.

---

## ✨ Features

- 🎯 **Real-Time Object Detection** — YOLOv8s detects 80+ object classes automatically
- 🧠 **AI Scene Captioning** — BLIP model generates natural language descriptions of images
- 📡 **Live Camera Tracking** — Tracks objects across video frames with unique IDs
- 🗣️ **Urdu Voice Output** — Translates captions to Urdu and speaks them aloud via gTTS
- 🗄️ **SQLite History Logs** — Every scan is saved with timestamp, caption, and detection data
- 📥 **CSV Export** — Download full scan history as a CSV file
- 🖼️ **Upload or Capture** — Supports image upload and live webcam capture
- 📊 **Detection Stats Table** — Shows object counts and average confidence scores

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| UI Framework | Streamlit |
| Object Detection | YOLOv8s (Ultralytics) |
| Image Captioning | BLIP (Salesforce / HuggingFace) |
| Object Tracking | Custom centroid-based tracker |
| Translation | Deep Translator (Google) |
| Text-to-Speech | gTTS (Google TTS) |
| Database | SQLite3 |
| Image Processing | OpenCV, PIL |
| Deep Learning | PyTorch |

---

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/neural-vision-os.git
cd neural-vision-os
```

### 2. Create Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the App

```bash
streamlit run app.py
```

---

## 📋 Requirements

Create a `requirements.txt` file with the following:

```
streamlit
ultralytics
transformers
Pillow
torch
torchvision
numpy
opencv-python
gtts
deep-translator
pandas
```

---

## 🗂️ Project Structure

```
neural-vision-os/
│
├── app.py                    # Main Streamlit application
├── neural_vision_pro.db      # SQLite database (auto-created)
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🚀 How to Use

### 📸 AI Deep Scan Mode
1. Select **"AI Deep Scan"** from the mode selector
2. Choose **Upload** to upload an image, or **Camera** to capture one
3. The app will:
   - Generate an AI caption (English + Urdu)
   - Speak the Urdu caption aloud
   - Detect and label all objects in the image
   - Save the scan to the database

### 🎥 Live Tracking Mode
1. Select **"Live Tracking"** from the mode selector
2. Click **"Start Live Feed"** checkbox
3. The webcam will activate and track all detected objects in real-time with unique IDs

### 🗄️ Database History Tab
- View all past scans with timestamps and AI descriptions
- Clear all data with one click
- Export history to CSV for further analysis

---

## ⚙️ Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| Detection Sensitivity | 0.40 | Minimum confidence threshold for detection |
| YOLO Model | yolov8s.pt | Small YOLOv8 model (auto-downloads) |
| Max Tracking Distance | 50px | Max pixel distance to match tracked objects |
| Max Frames Lost | 30 | Frames before a tracked object is removed |

---

## 🧠 How It Works

```
Input Image / Camera Frame
        ↓
  YOLOv8 Detection
  (bounding boxes + class labels)
        ↓
  Object Tracker
  (assigns unique IDs per object)
        ↓
  BLIP Caption Generation
  (natural language scene description)
        ↓
  Urdu Translation + TTS
  (Google Translate + gTTS)
        ↓
  SQLite Database Log
  (saves all scan results)
        ↓
  Streamlit UI Display
```


## 📄 License

This project is developed for academic purposes as part of BSCS coursework.

---

## 🙏 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Salesforce BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base)
- [Streamlit](https://streamlit.io)
- [HuggingFace Transformers](https://huggingface.co/transformers)