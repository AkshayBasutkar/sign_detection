import os
import json
import time
import threading
import queue
from collections import deque

import cv2
import numpy as np
import customtkinter as ctk
from PIL import Image, ImageTk

# Hugging Face imports
import torch
from transformers import pipeline, AutoModelForImageClassification, AutoImageProcessor

# gTTS + audio
from gtts import gTTS
import tempfile
import pygame

# ------------------------
# Config
# ------------------------
HF_MODEL_ID = "Abuzaid01/asl-sign-language-classifier"  # change if you prefer another HF model
IMG_SIZE = (128, 128)  # not used by HF pipeline but kept for any resizing we want
SMOOTH_WINDOW = 5
CONF_THRESHOLD = 0.6
COOLDOWN_SEC = 1.0

# ------------------------
# HF Predictor wrapper
# ------------------------
class HFClassifierPredictor:
    def __init__(self, model_id=HF_MODEL_ID, window=SMOOTH_WINDOW, top_k=29):
        self.model_id = model_id
        self.window = window
        self.top_k = top_k
        self.history = deque(maxlen=window)
        # device selection: GPU if available
        device = 0 if torch.cuda.is_available() else -1
        print(f"Loading HF pipeline {model_id} on device={device}")

        try:
            # Load model explicitly
            model = AutoModelForImageClassification.from_pretrained(model_id)
            
            # Attempt to load processor, fallback to standard ResNet50 if config is missing
            try:
                processor = AutoImageProcessor.from_pretrained(model_id)
            except ValueError:
                print(f"Warning: Image processor config missing for {model_id}. Fallback to 'microsoft/resnet-50'.")
                processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
            
            self.pipe = pipeline("image-classification", model=model, image_processor=processor, device=device)
            
        except Exception as e:
            print(f"Error loading model components: {e}")
            # Last ditch attempt with default pipeline behavior
            self.pipe = pipeline("image-classification", model=model_id, device=device)

        # obtain labels from model.config.id2label if available
        cfg = getattr(self.pipe, 'model', None) and getattr(self.pipe.model, 'config', None)
        if cfg and hasattr(cfg, 'id2label'):
            # labels are something like {0:'A',1:'B',...}
            id2 = cfg.id2label
            # create ordered label list
            try:
                self.labels = [id2[i] for i in sorted(id2.keys(), key=int)]
            except Exception:
                # fallback to labels from a sampler call
                self.labels = None
        else:
            self.labels = None
        print("HF pipeline loaded. Labels known:", bool(self.labels))

    def _frame_to_pil(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        return pil

    def predict(self, frame_bgr):
        pil = self._frame_to_pil(frame_bgr)
        res = self.pipe(pil, top_k=self.top_k)
        # res is list of dicts: [{label: 'A', score:0.9}, ...]
        cur_scores = {r['label']: float(r['score']) for r in res}
        self.history.append(cur_scores)

        # aggregate
        agg = {}
        counts = {}
        for d in self.history:
            for k, v in d.items():
                agg[k] = agg.get(k, 0.0) + v
                counts[k] = counts.get(k, 0) + 1
        labels = sorted(agg.keys())
        probs = np.array([agg[l]/max(1, counts[l]) for l in labels], dtype=float)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        # return idx, conf, probs, labels (labels order corresponds to probs array)
        return idx, conf, probs, labels

# ------------------------
# TTS Player thread
# ------------------------
class TTSPlayer(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.q = queue.Queue()
        self._stop = threading.Event()
        pygame.mixer.init()

    def run(self):
        while not self._stop.is_set():
            try:
                text = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                tts = gTTS(text=text, lang='en')
                fd, path = tempfile.mkstemp(suffix='.mp3')
                os.close(fd)
                tts.save(path)
                pygame.mixer.music.load(path)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.1)
                try:
                    os.remove(path)
                except Exception:
                    pass
            except Exception as e:
                print('TTS error:', e)

    def say(self, text):
        self.q.put(text)

    def stop(self):
        self._stop.set()

# ------------------------
# Preprocess (preview) helper
# ------------------------
def preprocess_preview(frame_bgr, size=(640,480)):
    disp = cv2.resize(frame_bgr, size)
    rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
    return rgb

# ------------------------
# Main GUI App
# ------------------------
class SignLangApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title('Sign Language - Live (HF)')
        self.geometry('900x600')

        # Load HF predictor
        try:
            self.hf_pred = HFClassifierPredictor()
        except Exception as e:
            print('Failed to load HF model:', e)
            raise

        # class mapping will be set from HF labels once first prediction runs
        self.class_mapping = None

        self.tts_player = TTSPlayer()
        self.tts_player.start()

        # Camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError('Could not open camera')

        # GUI elements
        self.frame_image = ctk.CTkLabel(self, text='')
        self.frame_image.pack(side='left', padx=10, pady=10)

        right = ctk.CTkFrame(self)
        right.pack(side='right', fill='both', expand=True, padx=10, pady=10)

        self.label_text = ctk.CTkLabel(right, text='Prediction: -', font=('Arial', 20))
        self.label_text.pack(pady=10)
        self.conf_text = ctk.CTkLabel(right, text='Confidence: -')
        self.conf_text.pack(pady=10)

        self.start_btn = ctk.CTkButton(right, text='Start', command=self.start)
        self.start_btn.pack(pady=5)
        self.stop_btn = ctk.CTkButton(right, text='Stop', command=self.stop)
        self.stop_btn.pack(pady=5)

        # State
        self.running = False
        self.last_announce = 0.0
        self.current_label = None

    def start(self):
        if self.running:
            return
        self.running = True
        self._update_loop()

    def stop(self):
        self.running = False

    def _update_loop(self):
        if not self.running:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.after(30, self._update_loop)
            return

        # display preview
        preview_rgb = preprocess_preview(frame)
        im_pil = Image.fromarray(preview_rgb)
        imgtk = ImageTk.PhotoImage(image=im_pil)
        self.frame_image.configure(image=imgtk)
        self.frame_image.image = imgtk

        # Predict using HF pipeline
        try:
            idx, conf, probs, labels = self.hf_pred.predict(frame)
            # ensure GUI mapping equals labels order
            if self.class_mapping is None or self.class_mapping != labels:
                self.class_mapping = labels
                print('CLASS_MAPPING set from HF model. len=', len(self.class_mapping))

            label = self.class_mapping[idx]

            # DEBUG: print top3
            top3_idx = probs.argsort()[-3:][::-1]
            top3 = [(self.class_mapping[i], float(probs[i])) for i in top3_idx]
            print('DEBUG PRED:', time.strftime('%H:%M:%S'), '->', label, f'(conf={conf:.4f})', ' top3:', top3)

            self.label_text.configure(text=f'Prediction: {label}')
            self.conf_text.configure(text=f'Confidence: {conf:.3f}')

            if conf >= CONF_THRESHOLD and (time.time() - self.last_announce) > COOLDOWN_SEC:
                if label != self.current_label:
                    print('DEBUG: queueing TTS for:', label)
                    self.tts_player.say(label)
                    self.current_label = label
                    self.last_announce = time.time()
        except Exception as e:
            print('Prediction error:', e)

        self.after(30, self._update_loop)

    def on_close(self):
        self.running = False
        time.sleep(0.1)
        try:
            self.cap.release()
        except Exception:
            pass
        try:
            self.tts_player.stop()
        except Exception:
            pass
        self.destroy()

if __name__ == '__main__':
    app = SignLangApp()
    app.protocol('WM_DELETE_WINDOW', app.on_close)
    app.mainloop()
