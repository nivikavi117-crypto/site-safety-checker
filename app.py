"""Online version: browser camera, video upload, browser voice."""
import json
import tempfile
import uuid

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from alert_system import COLUMNS, MESSAGES, AlertSystem, make_reports
from detector import SafetyDetector

st.set_page_config(page_title="Site Safety Camera Checker", page_icon="🦺", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_detector():
    return SafetyDetector()


def speak(text):
    components.html(f"""<button onclick="say()">🔊 Play voice</button><script>
    function say() {{ speechSynthesis.cancel();
      speechSynthesis.speak(new SpeechSynthesisUtterance({json.dumps(text)})); }}
    say();</script>""", height=40)


def report_result(stats, violations):
    if violations:
        text = " ".join(MESSAGES[k] for k in violations)
        st.error("UNSAFE: " + text)
        speak("Unsafe. " + text)
    elif stats["persons"] and stats["safe"] == stats["persons"]:
        st.success("SAFE: helmet and vest detected")
        speak("Safe.")
    elif stats["persons"]:
        st.warning("Person found, but helmet and vest are not verified")
    else:
        st.info("No person found")


state = st.session_state
state.setdefault("log", [])
state.setdefault("session_id", uuid.uuid4().hex[:8])

st.title("Site Safety Camera Checker")
detector = load_detector()
if not detector.is_custom:
    st.warning("PPE model missing: add models/ppe_yolov8.pt")

with st.sidebar:
    conf = st.slider("Detection confidence", 0.10, 0.90, 0.30, 0.05)
    zone = (60, 30, 95, 95) if st.toggle("Virtual red zone") else None

photo_tab, video_tab = st.tabs(["Camera check", "Video upload"])

with photo_tab:
    photo = st.camera_input("Take a photo")
    if photo:
        frame = cv2.imdecode(np.frombuffer(photo.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        annotated, stats, violations = detector.process(frame, conf, zone)
        st.image(annotated, channels="BGR")
        report_result(stats, violations)

with video_tab:
    upload = st.file_uploader("Upload video", type=["mp4", "avi", "mov"])
    every = st.select_slider("Speed", ["Low", "Normal", "Fast"], value="Normal")
    step = {"Low": 2, "Normal": 5, "Fast": 10}[every]
    if upload and st.button("Check video", type="primary"):
        with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
            tmp.write(upload.getbuffer())
            tmp.flush()
            cap = cv2.VideoCapture(tmp.name)
            total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
            screen, bar = st.empty(), st.progress(0.0)
            alerts, found, count = AlertSystem(), set(), 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                count += 1
                if count % step:
                    continue
                annotated, _, violations = detector.process(frame, conf, zone)
                found.update(violations)
                state.log.extend(alerts.log(annotated, violations, 5))
                screen.image(annotated, channels="BGR")
                bar.progress(min(count / total, 1.0))
            cap.release()
        bar.progress(1.0)
        if found:
            report_result({}, sorted(found))
        else:
            st.info("No violations found in the frames checked")

    if state.log:
        st.dataframe(pd.DataFrame(state.log, columns=COLUMNS), hide_index=True)
        csv_path, pdf_path = make_reports(state.log, state.session_id)
        st.download_button("Download CSV", csv_path.read_bytes(), csv_path.name,
                           on_click="ignore")
        st.download_button("Download PDF", pdf_path.read_bytes(), pdf_path.name,
                           on_click="ignore")
