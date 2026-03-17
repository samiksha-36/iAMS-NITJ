import cv2
import os
import numpy as np
import pickle
from insightface.app import FaceAnalysis

# ── Config ──────────────────────────────────────────
DATASET_DIR   = "dataset/"
OUTPUT_DIR    = "cropped_faces/"
EMBEDDINGS_FILE = "embeddings.pkl"
CONFIDENCE    = 0.85
FRAME_SKIP    = 10   # process every 10th frame
# ────────────────────────────────────────────────────

# Initialize InsightFace with ArcFace
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=-1, det_size=(640, 640))  # ctx_id=-1 = CPU

os.makedirs(OUTPUT_DIR, exist_ok=True)

all_face_data = []  # will store {path, embedding}

# Loop through ALL videos in dataset folder
video_files = [f for f in os.listdir(DATASET_DIR) if f.endswith('.mp4')]
print(f"Found {len(video_files)} videos")

for video_file in video_files:
    video_path = os.path.join(DATASET_DIR, video_file)
    print(f"\nProcessing: {video_file}")
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % FRAME_SKIP != 0:
            continue

        try:
            faces = app.get(frame)
        except Exception as e:
            continue

        for face in faces:
            if face.det_score < CONFIDENCE:
                continue

            x1, y1, x2, y2 = map(int, face.bbox)
            # Add padding
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1-10), max(0, y1-10)
            x2, y2 = min(w, x2+10), min(h, y2+10)

            cropped = frame[y1:y2, x1:x2]
            if cropped.size == 0:
                continue

            total_saved = len(all_face_data)
            img_name = f"face_{total_saved}.jpg"
            img_path = os.path.join(OUTPUT_DIR, img_name)
            cv2.imwrite(img_path, cropped)

            all_face_data.append({
                'path': img_path,
                'embedding': face.embedding,
                'source_video': video_file
            })
            saved_count += 1

    cap.release()
    print(f"  → Saved {saved_count} faces from this video")

# Save embeddings for next step
with open(EMBEDDINGS_FILE, 'wb') as f:
    pickle.dump(all_face_data, f)

print(f"\n✅ Done! Total faces extracted: {len(all_face_data)}")
print(f"Saved to: {OUTPUT_DIR}")
print(f"Embeddings saved to: {EMBEDDINGS_FILE}")