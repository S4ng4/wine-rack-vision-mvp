"""
Wine Rack Vision MVP — OpenCV + YOLO + ROI Slot State Machine + FastAPI Live Dashboard
======================================================================================

Requisiti (installa una sola volta):
    pip install fastapi uvicorn ultralytics opencv-python numpy pydantic

Modalità di avvio rapido:
    1) Test immediato SENZA telecamera (simulazione sintetica di prelievi):
       python wine_rack_mvp.py --simulate

    2) Test con webcam locale:
       python wine_rack_mvp.py --source 0

    3) Produzione con IP Camera PoE (RTSP):
       python wine_rack_mvp.py --source "rtsp://user:pass@192.168.1.50:554/stream1"

    4) Test su video preregistrato:
       python wine_rack_mvp.py --source test_rack.mp4

Dopo l'avvio apri il browser su:
    http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Logging & Paths
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("wine_rack_mvp")

BASE_DIR = Path(__file__).resolve().parent
RACK_MAP_PATH = BASE_DIR / "rack_map.json"
DB_PATH = BASE_DIR / "wine_rack_events.db"
SNAPSHOT_DIR = BASE_DIR / "snapshots"
SNAPSHOT_DIR.mkdir(exist_ok=True)

# COCO class IDs (YOLOv8)
COCO_PERSON_ID = 0
COCO_BOTTLE_ID = 39


# ---------------------------------------------------------------------------
# Default Rack Map (coordinate normalizzate 0.0 -> 1.0)
# ---------------------------------------------------------------------------
DEFAULT_RACK_MAP: Dict[str, Any] = {
    "rack_id": "R1",
    "rack_zone_polygon": [[0.05, 0.08], [0.95, 0.08], [0.95, 0.92], [0.05, 0.92]],
    "slots": [
        {
            "slot_id": "R1-A1",
            "sku_id": "WINE-BRU-2019",
            "wine_name": "Brunello di Montalcino 2019",
            "initial_state": "OCCUPIED",
            "polygon": [[0.10, 0.14], [0.34, 0.14], [0.34, 0.46], [0.10, 0.46]],
        },
        {
            "slot_id": "R1-A2",
            "sku_id": "WINE-BAR-2020",
            "wine_name": "Barolo DOCG 2020",
            "initial_state": "OCCUPIED",
            "polygon": [[0.38, 0.14], [0.62, 0.14], [0.62, 0.46], [0.38, 0.46]],
        },
        {
            "slot_id": "R1-A3",
            "sku_id": "WINE-AMA-2018",
            "wine_name": "Amarone della Valpolicella 2018",
            "initial_state": "OCCUPIED",
            "polygon": [[0.66, 0.14], [0.90, 0.14], [0.90, 0.46], [0.66, 0.46]],
        },
        {
            "slot_id": "R1-B1",
            "sku_id": "WINE-MON-2021",
            "wine_name": "Montepulciano d'Abruzzo 2021",
            "initial_state": "OCCUPIED",
            "polygon": [[0.10, 0.54], [0.34, 0.54], [0.34, 0.86], [0.10, 0.86]],
        },
        {
            "slot_id": "R1-B2",
            "sku_id": "WINE-CHI-2021",
            "wine_name": "Chianti Classico Riserva 2021",
            "initial_state": "OCCUPIED",
            "polygon": [[0.38, 0.54], [0.62, 0.54], [0.62, 0.86], [0.38, 0.86]],
        },
        {
            "slot_id": "R1-B3",
            "sku_id": "WINE-FRA-NV",
            "wine_name": "Franciacorta Satèn",
            "initial_state": "OCCUPIED",
            "polygon": [[0.66, 0.54], [0.90, 0.54], [0.90, 0.86], [0.66, 0.86]],
        },
    ],
}


def load_or_create_rack_map(path: Path) -> Dict[str, Any]:
    if not path.exists():
        path.write_text(json.dumps(DEFAULT_RACK_MAP, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Creata mappa rack di esempio in %s", path)
        return DEFAULT_RACK_MAP
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# SQLite Event Store
# ---------------------------------------------------------------------------
class EventStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    rack_id TEXT NOT NULL,
                    slot_id TEXT NOT NULL,
                    sku_id TEXT NOT NULL,
                    wine_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    snapshot_url TEXT,
                    notes TEXT
                )
                """
            )
            conn.commit()

    def insert_event(self, event: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO events (
                    event_id, event_type, timestamp, rack_id, slot_id,
                    sku_id, wine_name, confidence, snapshot_url, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["event_id"],
                    event["event_type"],
                    event["timestamp"],
                    event["rack_id"],
                    event["slot_id"],
                    event["sku_id"],
                    event["wine_name"],
                    event["confidence"],
                    event.get("snapshot_url"),
                    event.get("notes", ""),
                ),
            )
            conn.commit()

    def list_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# WebSocket Connection Manager
# ---------------------------------------------------------------------------
class ConnectionManager:
    def __init__(self) -> None:
        self.active: Set[WebSocket] = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        dead: List[WebSocket] = []
        message = json.dumps(payload, ensure_ascii=False)
        for ws in list(self.active):
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    def broadcast_threadsafe(self, payload: Dict[str, Any]) -> None:
        if self.loop and self.loop.is_running():
            asyncio.run_coroutine_threadsafe(self.broadcast(payload), self.loop)


# ---------------------------------------------------------------------------
# Slot State Machine
# ---------------------------------------------------------------------------
@dataclass
class SlotRuntime:
    slot_id: str
    sku_id: str
    wine_name: str
    polygon_norm: List[List[float]]
    state: str = "OCCUPIED"
    candidate_state: Optional[str] = None
    candidate_since: float = 0.0
    last_confidence: float = 1.0
    last_updated: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_pixel_polygon(self, width: int, height: int) -> np.ndarray:
        pts = [[int(x * width), int(y * height)] for x, y in self.polygon_norm]
        return np.array(pts, dtype=np.int32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "sku_id": self.sku_id,
            "wine_name": self.wine_name,
            "state": self.state,
            "confidence": round(self.last_confidence, 2),
            "last_updated": self.last_updated,
        }


def box_overlaps_polygon(
    box: Tuple[float, float, float, float], polygon: np.ndarray
) -> bool:
    """Verifica se il centro o uno dei punti chiave del bounding box cade nel poligono ROI."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    test_points = [
        (cx, cy),
        (x1 + (x2 - x1) * 0.25, cy),
        (x1 + (x2 - x1) * 0.75, cy),
    ]
    for px, py in test_points:
        if cv2.pointPolygonTest(polygon, (float(px), float(py)), False) >= 0:
            return True
    return False


# ---------------------------------------------------------------------------
# Synthetic Simulator (per test immediato senza camera)
# ---------------------------------------------------------------------------
class SyntheticRackCamera:
    """Genera frame realistici di un rack 2x3 con simulazione periodica di una mano che preleva una bottiglia."""

    def __init__(self, slots: List[SlotRuntime], width: int = 960, height: int = 540) -> None:
        self.width = width
        self.height = height
        self.slot_occupied: Dict[str, bool] = {s.slot_id: True for s in slots}
        self.slot_order = [s.slot_id for s in slots]
        self.start_time = time.time()
        self.cycle_sec = 9.0

    def read(self) -> Tuple[bool, np.ndarray, bool, Dict[str, Tuple[bool, float]]]:
        elapsed = time.time() - self.start_time
        cycle_idx = int(elapsed // self.cycle_sec)
        phase = elapsed % self.cycle_sec
        target_slot = self.slot_order[cycle_idx % len(self.slot_order)]

        # Fase 0-3s: stato stabile
        # Fase 3-5s: mano entra nello slot target e preleva/rimette bottiglia
        # Fase 5-9s: mano uscita, nuovo stato stabile (triggera debounce 2s)
        hand_present = 3.0 <= phase < 5.0
        if 4.2 <= phase < 4.5:
            # Inverti stato una sola volta a metà interazione
            expected = (cycle_idx // len(self.slot_order)) % 2 == 1
            self.slot_occupied[target_slot] = expected

        frame = np.full((self.height, self.width, 3), (26, 28, 34), dtype=np.uint8)
        # Disegna mensole legno scuro
        cv2.rectangle(frame, (45, 40), (self.width - 45, self.height - 40), (48, 38, 32), 4)
        cv2.line(frame, (45, self.height // 2), (self.width - 45, self.height // 2), (65, 50, 42), 6)

        detections: Dict[str, Tuple[bool, float]] = {}
        for slot in app_state.slots.values():
            poly = slot.to_pixel_polygon(self.width, self.height)
            x, y, w, h = cv2.boundingRect(poly)
            occ = self.slot_occupied[slot.slot_id]
            detections[slot.slot_id] = (occ, 0.96 if occ else 0.94)
            if occ:
                # Disegna sagoma bottiglia stilizzata
                bx1, bx2 = x + int(w * 0.32), x + int(w * 0.68)
                by1, by2 = y + int(h * 0.28), y + int(h * 0.90)
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (35, 90, 45), -1)
                cv2.rectangle(frame, (x + int(w * 0.43), y + int(h * 0.10)), (x + int(w * 0.57), by1), (30, 75, 40), -1)
                cv2.rectangle(frame, (bx1 + 4, by1 + int((by2 - by1) * 0.25)), (bx2 - 4, by1 + int((by2 - by1) * 0.65)), (225, 220, 205), -1)

        if hand_present:
            t_poly = app_state.slots[target_slot].to_pixel_polygon(self.width, self.height)
            tx, ty, tw, th = cv2.boundingRect(t_poly)
            cv2.circle(frame, (tx + tw // 2, ty + th // 2), 42, (70, 145, 235), -1)
            cv2.putText(
                frame,
                "HAND / WAITER",
                (tx + 8, ty + th // 2 + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

        return True, frame, hand_present, detections


# ---------------------------------------------------------------------------
# Vision Worker (YOLO + State Machine)
# ---------------------------------------------------------------------------
class VisionWorker:
    def __init__(
        self,
        source: str | int,
        simulate: bool,
        model_path: str,
        target_fps: float,
        debounce_sec: float,
        conf_threshold: float,
    ) -> None:
        self.source = source
        self.simulate = simulate
        self.model_path = model_path
        self.target_fps = max(1.0, target_fps)
        self.debounce_sec = debounce_sec
        self.conf_threshold = conf_threshold

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self.interaction_active: bool = False
        self.last_interaction_end: float = 0.0
        self.model = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._frame_lock:
            return self._latest_jpeg

    def _load_yolo(self) -> Any:
        from ultralytics import YOLO

        logger.info("Caricamento modello YOLO: %s", self.model_path)
        return YOLO(self.model_path)

    def _run(self) -> None:
        cap = None
        sim_cam = None

        if self.simulate:
            sim_cam = SyntheticRackCamera(list(app_state.slots.values()))
            logger.info("Avviata modalità SIMULAZIONE (nessuna camera fisica richiesta)")
        else:
            self.model = self._load_yolo()
            cap = cv2.VideoCapture(self.source)
            if not cap.isOpened():
                logger.error("Impossibile aprire la sorgente video: %s", self.source)
                return
            logger.info("Stream video aperto correttamente: %s", self.source)

        frame_interval = 1.0 / self.target_fps

        try:
            while not self._stop_event.is_set():
                t0 = time.time()

                if self.simulate and sim_cam is not None:
                    ok, frame, hand_in_zone, slot_obs = sim_cam.read()
                    raw_boxes: List[Tuple[Tuple[int, int, int, int], str]] = []
                else:
                    assert cap is not None
                    ok, frame = cap.read()
                    if not ok:
                        # Se è un file video, riavvia in loop; se è RTSP, attendi riconnessione
                        if isinstance(self.source, str) and Path(self.source).exists():
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        logger.warning("Frame perso dallo stream. Nuovo tentativo tra 1s...")
                        time.sleep(1.0)
                        continue
                    hand_in_zone, slot_obs, raw_boxes = self._analyze_frame_yolo(frame)

                self._update_state_machine(frame, hand_in_zone, slot_obs)
                annotated = self._draw_overlay(frame, hand_in_zone, raw_boxes)

                ok_enc, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_enc:
                    with self._frame_lock:
                        self._latest_jpeg = buf.tobytes()

                sleep_time = frame_interval - (time.time() - t0)
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            if cap is not None:
                cap.release()

    def _analyze_frame_yolo(
        self, frame: np.ndarray
    ) -> Tuple[bool, Dict[str, Tuple[bool, float]], List[Tuple[Tuple[int, int, int, int], str]]]:
        h, w = frame.shape[:2]
        rack_poly = np.array(
            [[int(x * w), int(y * h)] for x, y in app_state.rack_zone_polygon],
            dtype=np.int32,
        )

        results = self.model.predict(
            frame,
            classes=[COCO_PERSON_ID, COCO_BOTTLE_ID],
            conf=self.conf_threshold,
            verbose=False,
        )

        person_boxes: List[Tuple[float, float, float, float]] = []
        bottle_boxes: List[Tuple[Tuple[float, float, float, float], float]] = []
        raw_boxes: List[Tuple[Tuple[int, int, int, int], str]] = []

        for r in results:
            if r.boxes is None:
                continue
            for b in r.boxes:
                cls_id = int(b.cls[0].item())
                conf = float(b.conf[0].item())
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                if cls_id == COCO_PERSON_ID:
                    person_boxes.append((x1, y1, x2, y2))
                    raw_boxes.append(((int(x1), int(y1), int(x2), int(y2)), f"person {conf:.2f}"))
                elif cls_id == COCO_BOTTLE_ID:
                    bottle_boxes.append(((x1, y1, x2, y2), conf))
                    raw_boxes.append(((int(x1), int(y1), int(x2), int(y2)), f"bottle {conf:.2f}"))

        hand_in_zone = any(box_overlaps_polygon(pb, rack_poly) for pb in person_boxes)

        slot_obs: Dict[str, Tuple[bool, float]] = {}
        for slot in app_state.slots.values():
            poly = slot.to_pixel_polygon(w, h)
            best_conf = 0.0
            for bbox, conf in bottle_boxes:
                if box_overlaps_polygon(bbox, poly):
                    best_conf = max(best_conf, conf)
            occupied = best_conf > 0.0
            slot_obs[slot.slot_id] = (occupied, best_conf if occupied else 0.90)

        return hand_in_zone, slot_obs, raw_boxes

    def _update_state_machine(
        self,
        frame: np.ndarray,
        hand_in_zone: bool,
        slot_obs: Dict[str, Tuple[bool, float]],
    ) -> None:
        now = time.time()

        # Gate interazione: mentre una mano/persona è davanti al rack congeliamo le transizioni
        if hand_in_zone:
            if not self.interaction_active:
                self.interaction_active = True
                logger.info("Interazione rilevata davanti al rack: valutazione slot sospesa")
                app_state.ws_manager.broadcast_threadsafe(
                    {"type": "interaction", "active": True}
                )
            for slot in app_state.slots.values():
                slot.candidate_state = None
            return

        if self.interaction_active:
            self.interaction_active = False
            self.last_interaction_end = now
            logger.info("Zona rack libera: avvio verifica slot")
            app_state.ws_manager.broadcast_threadsafe(
                {"type": "interaction", "active": False}
            )

        for slot_id, (occupied, conf) in slot_obs.items():
            slot = app_state.slots[slot_id]
            observed_state = "OCCUPIED" if occupied else "EMPTY"

            if observed_state == slot.state:
                slot.candidate_state = None
                slot.last_confidence = conf
                continue

            if slot.candidate_state != observed_state:
                slot.candidate_state = observed_state
                slot.candidate_since = now
                continue

            # Transizione confermata dopo debounce_sec di stabilità
            if (now - slot.candidate_since) >= self.debounce_sec:
                prev_state = slot.state
                slot.state = observed_state
                slot.candidate_state = None
                slot.last_confidence = conf
                slot.last_updated = datetime.now(timezone.utc).isoformat()

                event_type = (
                    "BOTTLE_PICKUP"
                    if prev_state == "OCCUPIED" and observed_state == "EMPTY"
                    else "BOTTLE_RESTOCK_OR_RETURN"
                )
                self._emit_event(frame, slot, event_type, conf)

    def _emit_event(
        self, frame: np.ndarray, slot: SlotRuntime, event_type: str, confidence: float
    ) -> None:
        ts_compact = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        event_id = f"evt_{ts_compact}_{slot.slot_id}"
        snapshot_name = f"{event_id}.jpg"
        snapshot_path = SNAPSHOT_DIR / snapshot_name

        # Salva snapshot con evidenziazione dello slot coinvolto
        snap = frame.copy()
        h, w = snap.shape[:2]
        poly = slot.to_pixel_polygon(w, h)
        color = (0, 80, 255) if event_type == "BOTTLE_PICKUP" else (0, 200, 120)
        cv2.polylines(snap, [poly], True, color, 3)
        cv2.imwrite(str(snapshot_path), snap)

        event = {
            "event_id": event_id,
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "rack_id": app_state.rack_id,
            "slot_id": slot.slot_id,
            "sku_id": slot.sku_id,
            "wine_name": slot.wine_name,
            "confidence": round(confidence, 3),
            "snapshot_url": f"/snapshots/{snapshot_name}",
            "notes": "",
        }

        # Hook opzionale per verifica asincrona con Gemini in caso di bassa confidenza
        if confidence < 0.70 and os.getenv("GEMINI_API_KEY"):
            event["notes"] = "Bassa confidenza: candidato a verifica Gemini Vision"

        app_state.store.insert_event(event)
        logger.info(
            "EVENTO REGISTRATO | %s | slot=%s | vino=%s | conf=%.2f",
            event_type,
            slot.slot_id,
            slot.wine_name,
            confidence,
        )
        app_state.ws_manager.broadcast_threadsafe(
            {
                "type": "event",
                "event": event,
                "slot": slot.to_dict(),
            }
        )

    def _draw_overlay(
        self,
        frame: np.ndarray,
        hand_in_zone: bool,
        raw_boxes: List[Tuple[Tuple[int, int, int, int], str]],
    ) -> np.ndarray:
        vis = frame.copy()
        h, w = vis.shape[:2]

        # Disegna bounding box YOLO
        for (x1, y1, x2, y2), label in raw_boxes:
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 190, 0), 1)
            cv2.putText(vis, label, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 190, 0), 1)

        # Disegna ogni slot ROI
        for slot in app_state.slots.values():
            poly = slot.to_pixel_polygon(w, h)
            if hand_in_zone:
                color = (0, 195, 255)  # Ambra: interazione in corso
            elif slot.state == "OCCUPIED":
                color = (80, 210, 110)  # Verde: occupato
            else:
                color = (120, 120, 130)  # Grigio: vuoto

            cv2.polylines(vis, [poly], True, color, 2)
            x, y, _, _ = cv2.boundingRect(poly)
            cv2.putText(
                vis,
                f"{slot.slot_id} [{slot.state}]",
                (x + 6, y + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
            )

        status_text = "INTERAZIONE IN CORSO" if hand_in_zone else "MONITORAGGIO ATTIVO"
        status_color = (0, 195, 255) if hand_in_zone else (80, 210, 110)
        cv2.putText(vis, status_text, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        return vis


# ---------------------------------------------------------------------------
# Stato globale applicazione
# ---------------------------------------------------------------------------
class AppState:
    def __init__(self) -> None:
        self.rack_id: str = "R1"
        self.rack_zone_polygon: List[List[float]] = []
        self.slots: Dict[str, SlotRuntime] = {}
        self.store = EventStore(DB_PATH)
        self.ws_manager = ConnectionManager()
        self.worker: Optional[VisionWorker] = None

    def load_map(self, rack_map: Dict[str, Any]) -> None:
        self.rack_id = rack_map["rack_id"]
        self.rack_zone_polygon = rack_map["rack_zone_polygon"]
        self.slots = {}
        for s in rack_map["slots"]:
            self.slots[s["slot_id"]] = SlotRuntime(
                slot_id=s["slot_id"],
                sku_id=s["sku_id"],
                wine_name=s["wine_name"],
                polygon_norm=s["polygon"],
                state=s.get("initial_state", "OCCUPIED"),
            )


app_state = AppState()


# ---------------------------------------------------------------------------
# FastAPI Lifespan & Endpoints
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI):
    app_state.ws_manager.loop = asyncio.get_running_loop()
    if app_state.worker:
        app_state.worker.start()
    yield
    if app_state.worker:
        app_state.worker.stop()


app = FastAPI(title="Wine Rack Vision MVP", lifespan=lifespan)
app.mount("/snapshots", StaticFiles(directory=str(SNAPSHOT_DIR)), name="snapshots")


class SlotOverrideRequest(BaseModel):
    state: str  # "OCCUPIED" | "EMPTY"
    sku_id: Optional[str] = None
    wine_name: Optional[str] = None


@app.get("/api/rack/state")
def get_rack_state() -> Dict[str, Any]:
    return {
        "rack_id": app_state.rack_id,
        "interaction_active": app_state.worker.interaction_active if app_state.worker else False,
        "slots": [s.to_dict() for s in app_state.slots.values()],
    }


@app.get("/api/events")
def get_events(limit: int = 30) -> Dict[str, Any]:
    return {"events": app_state.store.list_events(limit=limit)}


@app.post("/api/slots/{slot_id}/override")
def override_slot(slot_id: str, payload: SlotOverrideRequest) -> Dict[str, Any]:
    if slot_id not in app_state.slots:
        raise HTTPException(status_code=404, detail="Slot non trovato")
    if payload.state not in {"OCCUPIED", "EMPTY"}:
        raise HTTPException(status_code=400, detail="Stato valido: OCCUPIED oppure EMPTY")

    slot = app_state.slots[slot_id]
    slot.state = payload.state
    if payload.sku_id:
        slot.sku_id = payload.sku_id
    if payload.wine_name:
        slot.wine_name = payload.wine_name
    slot.last_updated = datetime.now(timezone.utc).isoformat()

    event = {
        "event_id": f"evt_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{slot_id}_manual",
        "event_type": "MANUAL_OVERRIDE",
        "timestamp": slot.last_updated,
        "rack_id": app_state.rack_id,
        "slot_id": slot.slot_id,
        "sku_id": slot.sku_id,
        "wine_name": slot.wine_name,
        "confidence": 1.0,
        "snapshot_url": None,
        "notes": f"Impostato manualmente a {payload.state}",
    }
    app_state.store.insert_event(event)
    app_state.ws_manager.broadcast_threadsafe({"type": "event", "event": event, "slot": slot.to_dict()})
    return {"status": "ok", "slot": slot.to_dict()}


@app.get("/video_feed")
def video_feed() -> StreamingResponse:
    def gen():
        while True:
            if app_state.worker:
                jpeg = app_state.worker.get_latest_jpeg()
                if jpeg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
            time.sleep(0.12)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws/live")
async def websocket_endpoint(ws: WebSocket) -> None:
    await app_state.ws_manager.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        app_state.ws_manager.disconnect(ws)


# ---------------------------------------------------------------------------
# Dashboard Web Live (embedded single-file UI)
# ---------------------------------------------------------------------------
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Wine Rack Vision MVP</title>
  <style>
    :root { --bg: #0f1115; --card: #171a21; --border: #2a2f3a; --text: #eef1f6; --muted: #9aa3b2; --ok: #2ecc71; --warn: #f39c12; --empty: #6c7585; --accent: #4c8dff; }
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 20px; }
    header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; }
    h1 { font-size: 1.25rem; margin: 0; }
    .badge { padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; background: rgba(46,204,113,.15); color: var(--ok); border: 1px solid rgba(46,204,113,.4); }
    .badge.warn { background: rgba(243,156,18,.15); color: var(--warn); border-color: rgba(243,156,18,.4); }
    .layout { display: grid; grid-template-columns: 1.25fr 1fr; gap: 18px; }
    @media (max-width: 960px) { .layout { grid-template-columns: 1fr; } }
    .panel { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
    .panel h2 { font-size: 0.95rem; margin: 0 0 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
    .video { width: 100%; border-radius: 8px; background: #000; display: block; }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 14px; }
    .slot { padding: 12px; border-radius: 10px; border: 1px solid var(--border); background: #1e222b; }
    .slot.OCCUPIED { border-left: 4px solid var(--ok); }
    .slot.EMPTY { border-left: 4px solid var(--empty); opacity: 0.72; }
    .slot-id { font-weight: 700; font-size: 0.9rem; display: flex; justify-content: space-between; }
    .wine { font-size: 0.8rem; color: var(--muted); margin: 4px 0 8px; min-height: 2.1em; }
    .btn { background: transparent; color: var(--accent); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 0.72rem; cursor: pointer; }
    .btn:hover { border-color: var(--accent); }
    .events { max-height: 540px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }
    .evt { padding: 10px 12px; border-radius: 8px; background: #1e222b; border: 1px solid var(--border); font-size: 0.84rem; }
    .evt-top { display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 4px; }
    .evt-type.BOTTLE_PICKUP { color: #ff7675; }
    .evt-type.BOTTLE_RESTOCK_OR_RETURN { color: var(--ok); }
    .evt-type.MANUAL_OVERRIDE { color: var(--accent); }
    .evt-meta { color: var(--muted); font-size: 0.76rem; display: flex; justify-content: space-between; align-items: center; }
    a { color: var(--accent); text-decoration: none; }
  </style>
</head>
<body>
  <header>
    <h1>Wine Rack Vision MVP</h1>
    <span id="statusBadge" class="badge">Monitoraggio attivo</span>
  </header>
  <div class="layout">
    <div class="panel">
      <h2>Live Camera &amp; Mappa Slot</h2>
      <img class="video" src="/video_feed" alt="Live Rack Stream" />
      <div id="slotGrid" class="grid"></div>
    </div>
    <div class="panel">
      <h2>Log Eventi Real-Time</h2>
      <div id="eventList" class="events"></div>
    </div>
  </div>
  <script>
    const slotGrid = document.getElementById('slotGrid');
    const eventList = document.getElementById('eventList');
    const statusBadge = document.getElementById('statusBadge');
    let slotsById = {};

    function renderSlots() {
      slotGrid.innerHTML = Object.values(slotsById).map(s => `
        <div class="slot ${s.state}">
          <div class="slot-id"><span>${s.slot_id}</span><span>${s.state === 'OCCUPIED' ? 'PIENO' : 'VUOTO'}</span></div>
          <div class="wine">${s.wine_name}</div>
          <button class="btn" onclick="toggleSlot('${s.slot_id}', '${s.state === 'OCCUPIED' ? 'EMPTY' : 'OCCUPIED'}')">
            Segna ${s.state === 'OCCUPIED' ? 'Vuoto' : 'Pieno'}
          </button>
        </div>
      `).join('');
    }

    function renderEventCard(e) {
      const time = new Date(e.timestamp).toLocaleTimeString('it-IT');
      const snap = e.snapshot_url ? `<a href="${e.snapshot_url}" target="_blank">Snapshot</a>` : '';
      return `
        <div class="evt">
          <div class="evt-top">
            <span class="evt-type ${e.event_type}">${e.event_type}</span>
            <span>${time}</span>
          </div>
          <div><strong>${e.slot_id}</strong> — ${e.wine_name} (${e.sku_id})</div>
          <div class="evt-meta"><span>Confidenza: ${(e.confidence * 100).toFixed(0)}%</span>${snap}</div>
        </div>
      `;
    }

    async function toggleSlot(slotId, nextState) {
      await fetch(`/api/slots/${slotId}/override`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ state: nextState })
      });
    }

    async function init() {
      const [stateRes, evtRes] = await Promise.all([fetch('/api/rack/state'), fetch('/api/events')]);
      const stateData = await stateRes.json();
      stateData.slots.forEach(s => { slotsById[s.slot_id] = s; });
      renderSlots();
      const evtData = await evtRes.json();
      eventList.innerHTML = evtData.events.map(renderEventCard).join('');

      const wsProto = location.protocol === 'https:' ? 'wss' : 'ws';
      const ws = new WebSocket(`${wsProto}://${location.host}/ws/live`);
      ws.onmessage = (msg) => {
        const data = JSON.parse(msg.data);
        if (data.type === 'interaction') {
          statusBadge.textContent = data.active ? 'Mano rilevata: pausa controllo' : 'Monitoraggio attivo';
          statusBadge.className = data.active ? 'badge warn' : 'badge';
        } else if (data.type === 'event') {
          slotsById[data.slot.slot_id] = data.slot;
          renderSlots();
          eventList.insertAdjacentHTML('afterbegin', renderEventCard(data.event));
        }
      };
    }
    init();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return DASHBOARD_HTML


# ---------------------------------------------------------------------------
# Entrypoint CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wine Rack Vision MVP (OpenCV + YOLO + FastAPI)")
    parser.add_argument("--source", default="0", help="Indice webcam (0), file video o URL RTSP")
    parser.add_argument("--simulate", action="store_true", help="Avvia simulazione sintetica senza camera")
    parser.add_argument("--model", default="yolov8n.pt", help="Modello YOLO (default: yolov8n.pt)")
    parser.add_argument("--fps", type=float, default=6.0, help="FPS elaborazione vision (default: 6)")
    parser.add_argument("--debounce", type=float, default=2.0, help="Secondi stabilità stato (default: 2.0)")
    parser.add_argument("--conf", type=float, default=0.35, help="Soglia confidenza YOLO (default: 0.35)")
    parser.add_argument("--host", default="0.0.0.0", help="Host FastAPI (0.0.0.0 = raggiungibile dai telefoni sulla stessa Wi-Fi)")
    parser.add_argument("--port", type=int, default=8000, help="Porta FastAPI")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rack_map = load_or_create_rack_map(RACK_MAP_PATH)
    app_state.load_map(rack_map)

    video_source: str | int = int(args.source) if args.source.isdigit() else args.source
    app_state.worker = VisionWorker(
        source=video_source,
        simulate=args.simulate,
        model_path=args.model,
        target_fps=args.fps,
        debounce_sec=args.debounce,
        conf_threshold=args.conf,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()