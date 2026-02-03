import os
import json
import time
import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.models import Model
import warnings
warnings.filterwarnings("ignore")


class ObjectTaggerLogic:
    def __init__(
        self,
        images_dir="images",
        db_path="database.json",
        match_threshold=0.78,      # higher = stricter (more precise)
        duplicate_threshold=0.95,  # duplicate check
        no_object_edge_threshold=55.0,  # lower = more sensitive to edges
        no_object_var_threshold=18.0,   # lower = more sensitive to texture
    ):
        self.images_dir = images_dir
        self.db_path = db_path
        self.match_threshold = match_threshold
        self.duplicate_threshold = duplicate_threshold
        self.no_object_edge_threshold = no_object_edge_threshold
        self.no_object_var_threshold = no_object_var_threshold

        # Ensure folders/files exist
        if not os.path.exists(self.images_dir):
            os.makedirs(self.images_dir)

        if not os.path.exists(self.db_path):
            with open(self.db_path, "w") as f:
                json.dump([], f)

        # Load model once
        base_model = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
        self.model = Model(inputs=base_model.input, outputs=base_model.output)

    # ---------------- DB ----------------
    def load_database(self):
        try:
            with open(self.db_path, "r") as f:
                return json.load(f)
        except Exception:
            return []

    def save_database(self, db):
        try:
            with open(self.db_path, "w") as f:
                json.dump(db, f, indent=4)
            return True
        except Exception:
            return False

    def db_count(self):
        return len(self.load_database())

    # ---------------- Utils ----------------
    def get_unique_filename(self):
        ts = int(time.time() * 1000)
        return f"captured_{ts}.jpg"

    def _l2_normalize(self, v):
        v = np.asarray(v, dtype=np.float32)
        n = np.linalg.norm(v) + 1e-9
        return v / n

    # ---------------- "No object" detector ----------------
    def is_object_present(self, frame):
        """
        Simple but effective heuristic:
        - if edges are too low AND texture variance is too low -> likely empty scene / nothing close
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Edge strength
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        edge_score = float(lap.var())

        # Texture/contrast
        texture_score = float(gray.std())

        # If both are low, treat as "no object"
        if edge_score < self.no_object_edge_threshold and texture_score < self.no_object_var_threshold:
            return False

        return True

    # ---------------- Embeddings ----------------
    def _embed_rgb_224(self, rgb_img_224):
        x = np.expand_dims(rgb_img_224, axis=0)
        x = preprocess_input(x)
        emb = self.model.predict(x, verbose=0)[0]
        return self._l2_normalize(emb)

    def embedding_from_frame(self, frame):
        """
        More precise than single embedding:
        - full frame embedding
        - center crop embedding
        - average them
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Full frame
        full = cv2.resize(rgb, (224, 224))
        emb_full = self._embed_rgb_224(full)

        # Center crop (focus on object)
        h, w = rgb.shape[:2]
        crop_size = int(min(h, w) * 0.65)
        cx, cy = w // 2, h // 2
        x1 = max(cx - crop_size // 2, 0)
        y1 = max(cy - crop_size // 2, 0)
        x2 = min(cx + crop_size // 2, w)
        y2 = min(cy + crop_size // 2, h)
        crop = rgb[y1:y2, x1:x2]
        crop = cv2.resize(crop, (224, 224))
        emb_crop = self._embed_rgb_224(crop)

        emb = (emb_full + emb_crop) / 2.0
        return self._l2_normalize(emb)

    def embedding_from_image_path(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            return None
        return self.embedding_from_frame(img)

    # ---------------- Matching ----------------
    def best_match(self, frame_emb, db):
        """
        Returns ONLY best match: (score, entry) or (None, None)
        """
        if frame_emb is None or not db:
            return None, None

        best_score = -1.0
        best_entry = None

        for entry in db:
            db_emb = self._l2_normalize(np.array(entry["embedding"], dtype=np.float32))
            sim = float(cosine_similarity([frame_emb], [db_emb])[0][0])
            if sim > best_score:
                best_score = sim
                best_entry = entry

        return best_score, best_entry

    # ---------------- Save item ----------------
    def is_duplicate_embedding(self, emb, db):
        if emb is None or not db:
            return False
        for entry in db:
            db_emb = self._l2_normalize(np.array(entry["embedding"], dtype=np.float32))
            sim = float(cosine_similarity([emb], [db_emb])[0][0])
            if sim >= self.duplicate_threshold:
                return True
        return False

    def save_new_item(self, frame, tag, description):
        filename = self.get_unique_filename()
        filepath = os.path.join(self.images_dir, filename)

        cv2.imwrite(filepath, frame)

        emb = self.embedding_from_image_path(filepath)
        if emb is None:
            if os.path.exists(filepath):
                os.remove(filepath)
            return False, "Error: Could not extract embedding", None, None

        db = self.load_database()

        if self.is_duplicate_embedding(emb, db):
            if os.path.exists(filepath):
                os.remove(filepath)
            return False, "Duplicate rejected (very similar already exists)", None, None

        db.append({
            "image": filename,
            "tag": tag,
            "description": description,
            "embedding": emb.tolist()
        })

        if not self.save_database(db):
            return False, "Error saving database.json", None, None

        preview_img = cv2.imread(filepath)
        return True, f"✅ Saved: {tag}", preview_img, filename
