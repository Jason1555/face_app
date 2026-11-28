"""Модуль распознавания: изображение -> список лиц с решениями.
Для видео — простой трекер с голосованием по последним кадрам (стабилизирует подписи)."""
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np

from .engine import DetectedFace, FaceEngine
from .matching import Gallery, MatchResult, UNKNOWN


@dataclass
class FaceResult:
    face: DetectedFace
    match: MatchResult
    aligned: Optional[np.ndarray] = None
    track_id: Optional[int] = None


def recognize_image(engine: FaceEngine, gallery: Gallery, img: np.ndarray,
                    threshold: float, max_side: int = 1280) -> List[FaceResult]:
    results = []
    for face in engine.detect(img, max_side=max_side):
        aligned, emb = engine.embed_face(img, face)
        results.append(FaceResult(face, gallery.match(emb, threshold), aligned))
    return results


# ------------------------------------------------------------------ видео
def iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    box: tuple
    last_seen: int
    last_recognized: int = -10**9
    history: Deque[MatchResult] = field(default_factory=lambda: deque(maxlen=7))
    reported: bool = False

    def decision(self) -> Optional[MatchResult]:
        """Решение голосованием: самое частое имя за последние кадры, сходство — среднее."""
        if not self.history:
            return None
        votes = Counter(m.person_id for m in self.history)
        pid, cnt = votes.most_common(1)[0]
        same = [m for m in self.history if m.person_id == pid]
        last = same[-1]
        sim = float(np.mean([m.similarity for m in same]))
        if pid is None:
            return MatchResult(None, UNKNOWN, sim, last.best_name, last.status, last.candidates)
        # требуем большинства голосов, иначе считаем неуверенным
        if cnt < max(2, len(self.history) // 2 + 1) and len(self.history) >= 3:
            return MatchResult(None, UNKNOWN, sim, last.best_name, "ambiguous", last.candidates)
        return MatchResult(pid, last.name, sim, last.best_name, "recognized", last.candidates)


class FaceTracker:
    """Сопоставляет лица между кадрами по пересечению рамок (IoU)."""

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 15):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: List[Track] = []
        self._next_id = 1

    def update(self, faces: List[DetectedFace], frame_idx: int) -> List[Track]:
        assigned: List[Optional[Track]] = [None] * len(faces)
        free = set(range(len(self.tracks)))
        pairs: List[Tuple[float, int, int]] = []
        for fi, f in enumerate(faces):
            for ti, t in enumerate(self.tracks):
                v = iou(f.box, t.box)
                if v >= self.iou_threshold:
                    pairs.append((v, fi, ti))
        for v, fi, ti in sorted(pairs, reverse=True):
            if assigned[fi] is None and ti in free:
                assigned[fi] = self.tracks[ti]
                free.discard(ti)
        for fi, f in enumerate(faces):
            t = assigned[fi]
            if t is None:
                t = Track(self._next_id, f.box, frame_idx)
                self._next_id += 1
                self.tracks.append(t)
                assigned[fi] = t
            t.box, t.last_seen = f.box, frame_idx
        self.tracks = [t for t in self.tracks if frame_idx - t.last_seen <= self.max_missed]
        return assigned  # type: ignore

    def reset(self):
        self.tracks.clear()
