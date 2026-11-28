"""Вкладка «База лиц»: просмотр, создание, редактирование и удаление профилей."""
import os

from PyQt5.QtCore import QSize, Qt, pyqtSignal
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QDialog, QDialogButtonBox, QFileDialog,
                             QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListView,
                             QListWidget, QListWidgetItem, QMessageBox, QProgressDialog, QPushButton,
                             QSplitter, QVBoxLayout, QWidget)

from core import config
from core.database import DatabaseError
from core.engine import encode_jpeg
from core.validation import analyze_file, validate_name

from .enroll_dialog import EnrollDialog
from .qt_utils import jpeg_to_pixmap, placeholder_icon


class DatabaseTab(QWidget):
    changed = pyqtSignal()

    def __init__(self, engine, db, get_gallery, get_camera_index, parent=None):
        super().__init__(parent)
        self.engine, self.db = engine, db
        self.get_gallery, self.get_camera_index = get_gallery, get_camera_index

        # ---------------- левая панель: список профилей
        self.search = QLineEdit()
        self.search.setPlaceholderText("🔍 Поиск по имени…")
        self.search.textChanged.connect(self.reload)
        self.persons = QListWidget()
        self.persons.setIconSize(QSize(48, 48))
        self.persons.setSelectionMode(QAbstractItemView.SingleSelection)
        self.persons.currentItemChanged.connect(lambda *_: self._show_person())
        self.persons.itemDoubleClicked.connect(lambda *_: self.edit_person())

        b_new = QPushButton("➕ Новый профиль")
        b_add = QPushButton("🖼 Добавить снимки")
        b_edit = QPushButton("✏ Изменить")
        b_del = QPushButton("🗑 Удалить")
        b_imp = QPushButton("📂 Импорт папки…")
        b_imp.setToolTip("Структура: <папка>/<Имя человека>/*.jpg — по подпапке на человека")
        b_new.clicked.connect(lambda: self.new_person())
        b_add.clicked.connect(self.add_samples)
        b_edit.clicked.connect(self.edit_person)
        b_del.clicked.connect(self.delete_person)
        b_imp.clicked.connect(self.import_folder)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.search)
        ll.addWidget(self.persons, 1)
        g1 = QHBoxLayout()
        g1.addWidget(b_new)
        g1.addWidget(b_add)
        g2 = QHBoxLayout()
        g2.addWidget(b_edit)
        g2.addWidget(b_del)
        ll.addLayout(g1)
        ll.addLayout(g2)
        ll.addWidget(b_imp)

        # ---------------- правая панель: карточка профиля
        self.lbl_name = QLabel("—")
        self.lbl_name.setStyleSheet("font-size:18px;font-weight:bold;")
        self.lbl_info = QLabel("")
        self.lbl_info.setWordWrap(True)
        self.lbl_meta = QLabel("")
        self.lbl_meta.setStyleSheet("color:gray;")
        self.samples = QListWidget()
        self.samples.setViewMode(QListView.IconMode)
        self.samples.setIconSize(QSize(112, 112))
        self.samples.setResizeMode(QListView.Adjust)
        self.samples.setMovement(QListView.Static)
        self.samples.setSpacing(6)
        self.samples.setSelectionMode(QAbstractItemView.ExtendedSelection)
        b_del_s = QPushButton("Удалить выбранные снимки")
        b_del_s.clicked.connect(self.delete_samples)

        box = QGroupBox("Профиль")
        bl = QVBoxLayout(box)
        bl.addWidget(self.lbl_name)
        bl.addWidget(self.lbl_info)
        bl.addWidget(self.lbl_meta)
        bl.addWidget(QLabel("Эталонные снимки (эмбеддинги хранятся в базе):"))
        bl.addWidget(self.samples, 1)
        r = QHBoxLayout()
        r.addStretch(1)
        r.addWidget(b_del_s)
        bl.addLayout(r)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(box)
        split.setSizes([330, 700])
        lay = QVBoxLayout(self)
        lay.addWidget(split)
        self.reload()

    # ------------------------------------------------------------------ list
    def current_id(self):
        it = self.persons.currentItem()
        return it.data(Qt.UserRole) if it else None

    def reload(self, *_args, select_id=None):
        keep = select_id if select_id is not None else self.current_id()
        self.persons.blockSignals(True)
        self.persons.clear()
        for p in self.db.list_persons(self.search.text()):
            it = QListWidgetItem(f"{p['name']}\n{p['n_samples']} сним.")
            pm = jpeg_to_pixmap(p["thumb"])
            it.setIcon(QIcon(pm) if not pm.isNull() else placeholder_icon())
            it.setData(Qt.UserRole, p["id"])
            self.persons.addItem(it)
            if p["id"] == keep:
                self.persons.setCurrentItem(it)
        self.persons.blockSignals(False)
        if self.persons.currentItem() is None and self.persons.count():
            self.persons.setCurrentRow(0)
        self._show_person()

    def _show_person(self):
        pid = self.current_id()
        self.samples.clear()
        if pid is None:
            self.lbl_name.setText("—")
            self.lbl_info.setText("База пуста. Нажмите «Новый профиль», чтобы добавить человека."
                                  if self.persons.count() == 0 else "")
            self.lbl_meta.setText("")
            return
        p = self.db.get_person(pid)
        samples = self.db.get_samples(pid)
        self.lbl_name.setText(p["name"])
        self.lbl_info.setText(p["info"] or "<i>без примечания</i>")
        self.lbl_meta.setText(f"ID {pid} · создан {p['created_at']} · снимков: {len(samples)}")
        for s in samples:
            it = QListWidgetItem(QIcon(jpeg_to_pixmap(s["thumbnail"])), s["source"] or f"#{s['id']}")
            it.setData(Qt.UserRole, s["id"])
            it.setToolTip(f"Файл: {s['source']}\nДобавлен: {s['created_at']}\n"
                          f"Уверенность детектора: {s['det_score']:.2f}\nРезкость: {s['blur']:.0f}")
            self.samples.addItem(it)

    # ------------------------------------------------------------------ actions
    def new_person(self, initial_images=None):
        dlg = EnrollDialog(self.engine, self.db, self.get_gallery, None, self.get_camera_index(),
                           initial_images, self)
        if dlg.exec_() == QDialog.Accepted:
            self.reload(select_id=dlg.saved_person_id)
            self.changed.emit()

    def add_samples(self):
        pid = self.current_id()
        if pid is None:
            QMessageBox.information(self, "Профиль не выбран", "Выберите профиль в списке слева.")
            return
        dlg = EnrollDialog(self.engine, self.db, self.get_gallery, pid, self.get_camera_index(), None, self)
        if dlg.exec_() == QDialog.Accepted:
            self.reload(select_id=pid)
            self.changed.emit()

    def edit_person(self):
        pid = self.current_id()
        if pid is None:
            return
        p = self.db.get_person(pid)
        dlg = QDialog(self)
        dlg.setWindowTitle("Изменить профиль")
        ed_name, ed_info = QLineEdit(p["name"]), QLineEdit(p["info"])
        form = QFormLayout(dlg)
        form.addRow("Имя:", ed_name)
        form.addRow("Примечание:", ed_info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        dlg.resize(420, 120)
        while dlg.exec_() == QDialog.Accepted:
            v = validate_name(ed_name.text())
            if not v.ok:
                QMessageBox.warning(self, "Некорректное имя", "\n".join(v.errors))
                continue
            try:
                self.db.update_person(pid, ed_name.text(), ed_info.text())
            except DatabaseError as e:
                QMessageBox.warning(self, "Ошибка", str(e))
                continue
            self.reload(select_id=pid)
            self.changed.emit()
            break

    def delete_person(self):
        pid = self.current_id()
        if pid is None:
            return
        name = self.db.get_person(pid)["name"]
        if QMessageBox.question(self, "Удаление профиля",
                                f"Удалить профиль «{name}» вместе со всеми снимками?") == QMessageBox.Yes:
            self.db.delete_person(pid)
            self.reload()
            self.changed.emit()

    def delete_samples(self):
        items = self.samples.selectedItems()
        if not items:
            return
        if QMessageBox.question(self, "Удаление снимков",
                                f"Удалить выбранные снимки ({len(items)})?") != QMessageBox.Yes:
            return
        for it in items:
            self.db.delete_sample(it.data(Qt.UserRole))
        self.reload()
        self.changed.emit()

    def import_folder(self):
        root = QFileDialog.getExistingDirectory(self, "Папка с подпапками по людям")
        if not root:
            return
        jobs = []
        for d in sorted(os.listdir(root)):
            sub = os.path.join(root, d)
            if os.path.isdir(sub):
                files = [os.path.join(sub, f) for f in sorted(os.listdir(sub))
                         if f.lower().endswith(config.ALLOWED_EXTENSIONS)]
                if files:
                    jobs.append((d, files))
        total = sum(len(f) for _, f in jobs)
        if not total:
            QMessageBox.information(self, "Импорт", "Не найдено подпапок с изображениями.")
            return
        prog = QProgressDialog("Обработка изображений…", "Отмена", 0, total, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        done, added, created, problems = 0, 0, 0, []
        for name, files in jobs:
            if prog.wasCanceled():
                break
            v = validate_name(name)
            if not v.ok:
                problems.append(f"{name}: {'; '.join(v.errors)}")
                done += len(files)
                continue
            pid = self.db.find_person(name)
            for f in files:
                if prog.wasCanceled():
                    break
                prog.setLabelText(f"{name}: {os.path.basename(f)}")
                c = analyze_file(self.engine, f)
                if c.check.ok:
                    if pid is None:
                        pid = self.db.add_person(name)
                        created += 1
                    self.db.add_sample(pid, c.embedding, encode_jpeg(c.thumbnail), f,
                                       c.quality.det_score, c.quality.blur)
                    added += 1
                else:
                    problems.append(f"{name}/{os.path.basename(f)}: {c.check.text()}")
                done += 1
                prog.setValue(done)
                QApplication.processEvents()
        prog.setValue(total)
        box = QMessageBox(QMessageBox.Information, "Импорт завершён",
                          f"Создано профилей: {created}\nДобавлено снимков: {added}\n"
                          f"Отклонено: {len(problems)}", QMessageBox.Ok, self)
        if problems:
            box.setDetailedText("\n".join(problems))
        box.exec_()
        self.reload()
        self.changed.emit()
