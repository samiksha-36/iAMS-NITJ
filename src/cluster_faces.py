import os
import pickle
import shutil
import numpy as np
from sklearn.cluster import DBSCAN

# ── Config ──────────────────────────────
EMBEDDINGS_FILE = "embeddings.pkl"
OUTPUT_DIR      = "clustered_faces/"
EPS             = 0.5   # tune this if needed
# ────────────────────────────────────────

# Load saved embeddings
with open(EMBEDDINGS_FILE, 'rb') as f:
    face_data = pickle.load(f)

print(f"Loaded {len(face_data)} faces")

# Get embeddings and normalize
embeddings = np.array([fd['embedding'] for fd in face_data])
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings_normalized = embeddings / norms

# Cluster using DBSCAN
clustering = DBSCAN(eps=EPS, min_samples=2, metric='cosine')
labels = clustering.fit_predict(embeddings_normalized)

# Save faces into person_0, person_1... folders
os.makedirs(OUTPUT_DIR, exist_ok=True)

for idx, (fd, label) in enumerate(zip(face_data, labels)):
    if label == -1:
        folder = os.path.join(OUTPUT_DIR, "unknown")
    else:
        folder = os.path.join(OUTPUT_DIR, f"person_{label}")
    
    os.makedirs(folder, exist_ok=True)
    shutil.copy(fd['path'], os.path.join(folder, f"img_{idx}.jpg"))

unique = len(set(labels)) - (1 if -1 in labels else 0)
print(f"✅ Found {unique} unique persons")
print(f"Clustered faces saved to: {OUTPUT_DIR}")