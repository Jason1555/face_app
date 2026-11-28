"""Вкладка «Журнал»: история распознаваний из видеопотока."""
import csv

from PyQt5.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox,
                             QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)


class JournalTab(QWidget):
    def __init__(self, db, parent=None):
        super().__init__(parent)
        self.db = db
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Время", "Профиль", "Сходство", "Источник"])
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        b_ref = QPushButton("Обновить")
        b_csv = QPushButton("Экспорт в CSV…")
        b_clr = QPushButton("Очистить журнал")
        b_ref.clicked.connect(self.reload)
        b_csv.clicked.connect(self.export_csv)
        b_clr.clicked.connect(self.clear)
        row = QHBoxLayout()
        row.addWidget(b_ref)
        row.addWidget(b_csv)
        row.addStretch(1)
        row.addWidget(b_clr)
        lay = QVBoxLayout(self)
        lay.addLayout(row)
        lay.addWidget(self.table)
        self.reload()

    def reload(self):
        ev = self.db.list_events()
        self.table.setRowCount(len(ev))
        for i, e in enumerate(ev):
            for j, v in enumerate((e["ts"], e["name"], f"{e['similarity']:.3f}", e["source"])):
                self.table.setItem(i, j, QTableWidgetItem(str(v)))

    def export_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить журнал", "journal.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["Время", "Профиль", "Сходство", "Источник"])
            for e in self.db.list_events(100000):
                w.writerow([e["ts"], e["name"], f"{e['similarity']:.3f}", e["source"]])

    def clear(self):
        if QMessageBox.question(self, "Журнал", "Очистить журнал распознаваний?") == QMessageBox.Yes:
            self.db.clear_events()
            self.reload()
