"""YOLOv8 inference, PPE-to-person matching, danger zone and drawing."""
import re

import cv2
from ultralytics import YOLO

from alert_system import MODELS

ALIASES = {
    "person": {"person", "worker"},
    "helmet": {"helmet", "hardhat", "safetyhelmet"},
    "no_helmet": {"nohelmet", "nohardhat", "head"},
    "vest": {"vest", "safetyvest", "reflectivevest"},
    "no_vest": {"novest", "nosafetyvest"},
    "no_goggles": {"nogoggles", "nogoggle"},
    "no_gloves": {"nogloves", "noglove"},
    "no_mask": {"nomask"},
}
GREEN, RED, AMBER = (0, 170, 0), (0, 0, 230), (0, 180, 255)


def canonical(name):
    key = re.sub(r"[^a-z]", "", name.lower())
    return next((c for c, names in ALIASES.items() if key in names), None)


def draw_box(img, box, colour, label):
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(y1 - h - 8, 0)
    cv2.rectangle(img, (x1, top), (x1 + w + 6, top + h + 8), colour, -1)
    cv2.putText(img, label, (x1 + 3, top + h + 3), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA)


class SafetyDetector:
    def __init__(self):
        custom = MODELS / "ppe_yolov8.pt"
        self.is_custom = custom.exists()
        self.model = YOLO(str(custom if self.is_custom else MODELS / "yolov8n.pt"))
        self.classes = {i: canonical(n) for i, n in self.model.names.items()}
        self.available = set(self.classes.values())
        if "person" not in self.available:
            raise ValueError("The model needs a 'Person' class.")

    def process(self, frame, conf, zone=None, imgsz=640):
        """zone is (x1%, y1%, x2%, y2%) or None."""
        result = self.model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        found = {name: [] for name in ALIASES}
        for box in result.boxes:
            name = self.classes[int(box.cls)]
            if name:
                found[name].append((tuple(map(int, box.xyxy[0].tolist())), float(box.conf)))

        out = frame.copy()
        violations, used = {}, set()
        stats = {"persons": len(found["person"]), "safe": 0}

        def flag(kind, score):
            violations[kind] = max(score, violations.get(kind, 0))

        if zone:
            h, w = frame.shape[:2]
            zx1, zx2 = int(zone[0] * w / 100), int(zone[2] * w / 100)
            zy1, zy2 = int(zone[1] * h / 100), int(zone[3] * h / 100)
            layer = out.copy()
            cv2.rectangle(layer, (zx1, zy1), (zx2, zy2), RED, -1)
            out = cv2.addWeighted(layer, 0.25, out, 0.75, 0)
            cv2.rectangle(out, (zx1, zy1), (zx2, zy2), RED, 2)
            cv2.putText(out, "RESTRICTED ZONE", (zx1 + 6, zy1 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)

        for (x1, y1, x2, y2), person_conf in found["person"]:
            def worn(item):
                # Helmets must sit near the head; vests anywhere on the body.
                top = y1 - 0.1 * (y2 - y1)
                bottom = y1 + 0.55 * (y2 - y1) if "helmet" in item else y2
                hits = []
                for box, score in found[item]:
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    if x1 <= cx <= x2 and top <= cy <= bottom:
                        used.add((item, box))
                        hits.append(score)
                return max(hits, default=0)

            problems, unknown = [], False
            for item, kind in (("helmet", "NO HELMET"), ("vest", "NO VEST")):
                yes, no = worn(item), worn("no_" + item)
                if no > yes:
                    problems.append(kind)
                    flag(kind, no)
                elif not yes:
                    # Absence counts only if the model has no explicit "no-" class.
                    if item in self.available and "no_" + item not in self.available:
                        problems.append(kind)
                        flag(kind, person_conf)
                    else:
                        unknown = True
            # Extra items are flagged only when the model sees an explicit "no" class.
            for item in ("goggles", "gloves", "mask"):
                score = worn("no_" + item)
                if score:
                    problems.append("NO " + item.upper())
                    flag("NO " + item.upper(), score)
            if zone and x1 < zx2 and x2 > zx1 and y1 < zy2 and y2 > zy1:
                problems.insert(0, "DANGER ZONE BREACH")
                flag("DANGER ZONE BREACH", person_conf)

            if problems:
                draw_box(out, (x1, y1, x2, y2), RED, " | ".join(problems))
            elif unknown:
                draw_box(out, (x1, y1, x2, y2), AMBER, "PPE NOT VERIFIED")
            else:
                stats["safe"] += 1
                draw_box(out, (x1, y1, x2, y2), GREEN, f"SAFE {person_conf:.2f}")

        # Violations whose person was not detected (e.g. partly hidden workers).
        for item, kind in (("no_helmet", "NO HELMET"), ("no_vest", "NO VEST"),
                           ("no_goggles", "NO GOGGLES"), ("no_gloves", "NO GLOVES"),
                           ("no_mask", "NO MASK")):
            for box, score in found[item]:
                if (item, box) not in used:
                    flag(kind, score)
                    draw_box(out, box, RED, kind)
        return out, stats, violations
