"""Voice alerts, cooldowns, snapshots and CSV/PDF reports."""
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
from fpdf import FPDF

BASE = Path(__file__).resolve().parent
MODELS, VIOLATIONS, REPORTS = BASE / "models", BASE / "violations", BASE / "reports"
for folder in (MODELS, VIOLATIONS, REPORTS):
    folder.mkdir(exist_ok=True)

COLUMNS = ["Timestamp", "Violation Type", "Confidence Score", "Snapshot Path"]
MESSAGES = {
    "NO HELMET": "Missing helmet. Please wear your helmet.",
    "NO VEST": "Missing safety jacket. Please wear your safety jacket.",
    "NO GOGGLES": "Missing goggles. Please wear your goggles.",
    "NO GLOVES": "Missing gloves. Please wear your gloves.",
    "NO MASK": "Missing mask. Please wear your mask.",
    "DANGER ZONE BREACH": "You are in the danger zone. Please move out.",
}
# A separate process per message avoids pyttsx3 hanging when its engine is reused in threads.
TTS = "import sys, pyttsx3; e = pyttsx3.init(); e.say(sys.argv[1]); e.runAndWait()"


class AlertSystem:
    def __init__(self):
        self.last_spoken, self.last_saved = {}, {}
        self.speaker = None
        self.status, self.status_time = None, 0
        self.spoken = set()
        self.voice_error = ""

    def _say(self, text):
        try:
            subprocess.run([sys.executable, "-c", TTS, text], check=True,
                           timeout=20, capture_output=True)
            self.voice_error = ""
        except (subprocess.SubprocessError, OSError) as exc:
            self.voice_error = f"Voice alert failed: {exc}"

    def speak(self, kinds, cooldown):
        if self.speaker and self.speaker.is_alive():
            return  # still talking; these types stay due for the next frame
        now = time.monotonic()
        due = [k for k in kinds if now - self.last_spoken.get(k, -1e9) >= cooldown]
        if due:
            self.last_spoken.update({k: now for k in due})
            text = " ".join(MESSAGES[k] for k in due)
            self.speaker = threading.Thread(target=self._say, args=(text,), daemon=True)
            self.speaker.start()

    def announce(self, status, violations, gap):
        """Say safe once per change; repeat unsafe after the gap while it lasts."""
        if status not in ("SAFE", "UNSAFE"):
            self.status = None
            return
        if self.speaker and self.speaker.is_alive():
            return
        now = time.monotonic()
        if (status == self.status and not set(violations) - self.spoken
                and (status == "SAFE" or now - self.status_time < gap)):
            return
        self.status, self.status_time = status, now
        self.spoken = set(violations)
        text = "Safe." if status == "SAFE" else "Unsafe. " + " ".join(
            MESSAGES[k] for k in violations)
        self.speaker = threading.Thread(target=self._say, args=(text,), daemon=True)
        self.speaker.start()

    def log(self, frame, violations, cooldown):
        """violations is {type: confidence}. Returns the new log rows."""
        now = time.monotonic()
        due = [k for k in violations if now - self.last_saved.get(k, -1e9) >= cooldown]
        if not due:
            return []
        stamp = datetime.now()
        path = VIOLATIONS / f"violation_{stamp:%Y%m%d_%H%M%S}.jpg"
        if path.exists():
            path = VIOLATIONS / f"violation_{stamp:%Y%m%d_%H%M%S_%f}.jpg"
        if not cv2.imwrite(str(path), frame):
            return []
        self.last_saved.update({k: now for k in due})
        return [dict(zip(COLUMNS, [f"{stamp:%Y-%m-%d %H:%M:%S}", k,
                                   round(violations[k], 2), str(path)])) for k in due]


def make_reports(rows, session_id):
    """Write this session's CSV and PDF into reports/ and return both paths."""
    df = pd.DataFrame(rows, columns=COLUMNS)
    csv_path = REPORTS / f"compliance_{session_id}.csv"
    pdf_path = csv_path.with_suffix(".pdf")
    df.to_csv(csv_path, index=False)

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Site Safety Compliance Report")
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Generated: {datetime.now():%Y-%m-%d %H:%M}   Total events: {len(df)}")
    pdf.ln()
    for kind, count in df["Violation Type"].value_counts().items():
        pdf.cell(0, 6, f"{kind}: {count}")
        pdf.ln()
    pdf.ln(4)

    widths = (38, 45, 22, 85)
    def row(values, style=""):
        pdf.set_font("Helvetica", style, 8)
        for width, value in zip(widths, values):
            pdf.cell(width, 7, str(value), border=1)
        pdf.ln()

    row(["Timestamp", "Violation", "Confidence", "Snapshot"], "B")
    for r in df.itertuples(index=False):
        row([r[0], r[1], f"{r[2]:.2f}", Path(r[3]).name])
    pdf.output(str(pdf_path))
    return csv_path, pdf_path
