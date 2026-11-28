"""Сравнение эмбеддинга с базой и принятие решения (идентификация 1:N)."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

UNKNOWN = "Неизвестный"


@dataclass
class MatchResult:
    person_id: Optional[int]      # None — не распознан
    name: str
    similarity: float             # косинусное сходство с лучшим кандидатом
    best_name: str = ""           # лучший кандидат (даже если ниже порога)
    status: str = "unknown"       # recognized / unknown / ambiguous / empty_db
    candidates: List[Tuple[str, float]] = field(default_factory=list)  # топ-3

    @property
    def recognized(self) -> bool:
        return self.status == "recognized"

    def status_text(self) -> str:
        return {"recognized": "Распознан", "unknown": "Неизвестный",
                "ambiguous": "Неоднозначно", "empty_db": "База пуста"}[self.status]


class Gallery:
    """Неизменяемый снимок базы в памяти: матрица N x 128 + принадлежность строк профилям.
    Передаётся в поток видео целиком, поэтому не требует блокировок."""

    def __init__(self, person_ids: List[int], names: Dict[int, str], matrix: np.ndarray):
        self.person_ids = np.asarray(person_ids, dtype=np.int64)
        self.names = names
        self.matrix = np.asarray(matrix, dtype=np.float32)
        self.unique_ids = np.unique(self.person_ids)

    @classmethod
    def empty(cls) -> "Gallery":
        return cls([], {}, np.zeros((0, 128), dtype=np.float32))

    def __len__(self):
        return int(self.unique_ids.shape[0])

    def scores(self, emb: np.ndarray, exclude_person: Optional[int] = None) -> List[Tuple[int, float]]:
        """Сходство с каждым профилем = максимум по его эталонным снимкам. Сортировка по убыванию."""
        if self.matrix.shape[0] == 0:
            return []
        sims = self.matrix @ emb.astype(np.float32)
        res = []
        for pid in self.unique_ids:
            if exclude_person is not None and pid == exclude_person:
                continue
            res.append((int(pid), float(sims[self.person_ids == pid].max())))
        res.sort(key=lambda t: t[1], reverse=True)
        return res

    def match(self, emb: np.ndarray, threshold: float, margin: float = 0.03,
              exclude_person: Optional[int] = None) -> MatchResult:
        scores = self.scores(emb, exclude_person)
        if not scores:
            return MatchResult(None, UNKNOWN, 0.0, status="empty_db")
        cands = [(self.names[p], s) for p, s in scores[:3]]
        best_id, best = scores[0]
        best_name = self.names[best_id]
        if best < threshold:
            return MatchResult(None, UNKNOWN, best, best_name, "unknown", cands)
        # два разных человека почти одинаково похожи и оба выше порога — не рискуем
        if len(scores) > 1 and scores[1][1] >= threshold and best - scores[1][1] < margin:
            return MatchResult(None, UNKNOWN, best, best_name, "ambiguous", cands)
        return MatchResult(best_id, best_name, best, best_name, "recognized", cands)
