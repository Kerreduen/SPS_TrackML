# Particle tracking and model building for TrackML Particle Tracking Challenge
from sys import argv, exit
from os import getcwd, listdir, path, makedirs
from pandas import read_csv
from datetime import datetime as dtime
import zipfile
import io
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QTextEdit, QListWidget, QMessageBox,
                             QDialog, QDialogButtonBox, QListWidgetItem)
from PyQt6.QtCore import QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QAction


# ==============================================================================

class WorkerThread(QThread):
    """Запуск вычислений в отдельном потоке"""
    # Сигналы для общения с главным потоком
    message_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(bool)

    def __init__(self, process_type, **kwargs):
        super().__init__()
        # Указание типа потока: 1 - нейросеть; 2 - тест; 3 - параметрическое
        self.event_data = None
        self.trained_data = None
        self.test_data = None
        self.mpnn_quality = None
        self.train_data_paths = None
        self.event_id = None
        self.process_type = process_type
        self._stop_requested = False

        # Установка атрибутов
        for key, value in kwargs.items():
            setattr(self, key, value)

    def run(self):
        """Основной метод потока"""
        success = False
        try:
            def log_callback(message):
                if not self._stop_requested:
                    self.message_signal.emit(message)

            match self.process_type:
                case 1:
                    # Запуск нейронного обучения
                    import NeuralNetwork as NN

                    mpnn = NN.MPNN(
                        train_data=self.train_data_paths,
                        quality=self.mpnn_quality,
                        log_callback=log_callback)
                    mpnn.start()
                case 2:
                    # Запуск вычисления треков комбинированными методами
                    import TestMPNN as TM

                    test_mpnn = TM.TestMPNN(
                        test_data=self.test_data,
                        trained_data=self.trained_data,
                        log_callback=log_callback)
                    test_mpnn.start()
                case 3:
                    # Запуск вычисления треков параметрическими методами
                    import ParametricMethod as PM

                    param_model = PM.Parametric(
                        event_data=self.event_data,
                        event_id=self.event_id,
                        log_callback=log_callback)
                    param_model.start()

            success = True
        except Exception as e:
            self.message_signal.emit(f"Ошибка в работе: {str(e)}")
        finally:
            self.finished_signal.emit(success)

    def stop(self):
        """Безопасная остановка потока"""
        self._stop_requested = True
        self.quit()
        if not self.wait(10000):  # Ждем 10 секунд
            self.message_signal.emit("Предупреждение: поток не завершился вовремя!")
            self.wait()

# ==============================================================================

class ArchiveDialog(QDialog):
    """Диалоговое окно выбора архива"""

    def __init__(self, archives, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Выбор архива")
        self.resize(400, 300)

        layout = QVBoxLayout(self)
        self.list_widget = QListWidget()

        # Сортируем архивы по имени
        archives.sort()
        self.list_widget.addItems(archives)

        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                      QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)

        # Задание списка из названий архивов
        layout.addWidget(self.list_widget)
        layout.addWidget(button_box)

        self.list_widget.itemDoubleClicked.connect(self.accept)

    def selected_archive(self):
        """Возвращение информации об выбранном архиве"""
        selected = self.list_widget.selectedItems()
        return selected[0].text() if selected else None

# ==============================================================================

class ArchiveMultiSelectDialog(QDialog):
    """Диалоговое окно для множественного выбора архивов"""

    def __init__(self, archives, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Выбор архивов для обучения")
        self.resize(500, 400)
        layout = QVBoxLayout(self)

        # Задание списка с множественным выбором
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QListWidget.SelectionMode.MultiSelection)

        # Сортируем архивы и добавляем
        archives.sort()
        for archive in archives:
            self.list_widget.addItem(archive)

        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                      QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)

        layout.addWidget(self.list_widget)
        layout.addWidget(button_box)

    def selected_archives(self):
        """Возвращает список выбранных архивов"""
        selected_items = self.list_widget.selectedItems()
        return [item.text() for item in selected_items]

# ==============================================================================

class MPNNQualityDialog(QDialog):
    """Диалоговое окно выбора уровня нейросети"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Выбор уровня нейросети")
        self.resize(300, 150)
        layout = QVBoxLayout(self)

        # Указание 'уровней' обучения нейронной сети
        self.quality_levels = ["Облегчённая MPNN", "Сбалансированная MPNN", "Полноценная MPNN"]
        self.selected_index = 0

        # Реализация окна с кнопками соответствующие уровням
        for i, level in enumerate(self.quality_levels):
            btn = QPushButton(level)
            btn.clicked.connect(lambda checked, idx=i: self.select_quality(idx))
            layout.addWidget(btn)

    def select_quality(self, index):
        self.selected_index = index
        self.accept()

    def get_selection(self):
        return self.selected_index, self.quality_levels[self.selected_index]

# ==============================================================================

class ModelSelectDialog(QDialog):
    """Диалоговое окно выбора обученной модели"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Выбор обученной модели")
        self.resize(400, 300)
        layout = QVBoxLayout(self)

        # Сканирование папки saved_models
        saved_models_dir = path.join(getcwd(), "saved_models")
        if not path.exists(saved_models_dir):
            QMessageBox.warning(self, "Ошибка", "Папка saved_models не найдена")
            self.reject()
            return

        # Получаем список файлов
        try:
            all_files = listdir(saved_models_dir)
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка доступа к папке saved_models: {str(e)}")
            self.reject()
            return

        # Проверка наличия файлов моделей
        if not all_files:
            QMessageBox.warning(self, "Ошибка", "Не найдено файлов моделей")
            self.reject()
            return

        # Разделяем файлы по типам
        models, weights, histories = [], [], []

        for file_name in all_files:
            if "checkpoint" in file_name:
                continue  # Игнорируем checkpoint файлы
            elif file_name.startswith("mpnn_best_") and file_name.endswith(".pth"):
                models.append(file_name)
            elif file_name.startswith("mpnn_weights_best_") and file_name.endswith(".pth"):
                weights.append(file_name)
            elif file_name.startswith("training_history_") and file_name.endswith(".pkl"):
                histories.append(file_name)

        # Группируем файлы по суффиксу
        groups, n = {}, 0
        for model in models:
            suffix = model[10:-4]
            if suffix not in groups:
                groups[suffix] = [None, None, None]  # [model, weights, history]
                groups[suffix][0] = path.join(saved_models_dir, model)
            # Ищем соответствующие веса и историю
            for w in weights:
                if w[17:-4] == suffix:
                    groups[suffix][1] = path.join(saved_models_dir, w)
                    break
            for h in histories:
                if h[18:-4] == suffix:
                    groups[suffix][2] = path.join(saved_models_dir, h)
                    break

        # Удаляем неполные группы (где отсутствует хотя бы один файл)
        self.complete_groups = {}
        for suffix, files in groups.items():
            if None not in files:  # Проверяем что все три файла есть
                self.complete_groups[suffix] = files

        if not self.complete_groups:
            QMessageBox.warning(self, "Ошибка", "Не найдено полных групп моделей")
            self.reject()
            return

        # Создаем список для отображения
        self.list_widget = QListWidget()

        # Добавляем группы в список (сортируем по имени)
        for suffix in sorted(self.complete_groups.keys()):
            # Добавляем информацию о файлах как всплывающую подсказку
            item = QListWidgetItem(suffix)
            files = self.complete_groups[suffix]
            tooltip = f"Модель: {path.basename(files[0])}\n"
            tooltip += f"Веса: {path.basename(files[1])}\n"
            tooltip += f"История: {path.basename(files[2])}"
            item.setToolTip(tooltip)
            self.list_widget.addItem(item)

        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                      QDialogButtonBox.StandardButton.Cancel)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)

        layout.addWidget(self.list_widget)
        layout.addWidget(button_box)

        # Обработка двойного клика
        self.list_widget.itemDoubleClicked.connect(self.accept)

    def selected_group(self):
        """Возвращает выбранную группу моделей и её файлы"""
        selected_items = self.list_widget.selectedItems()
        if selected_items:
            suffix = selected_items[0].text()
            return suffix, self.complete_groups[suffix]
        return None, None

# ==============================================================================

class TMLInterface(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TrackML PT&MB Interface")
        # self.setWindowIcon(QtGui.QIcon('logo.png'))
        self.resize(1330, 800)

        # Инициализация словарей
        self.archive_path = {}  # Словарь абсолютных путей к архивам
        self.events_path = {}
        self.event = {
            "truth": None,
            "particles": None,
            "hits": None,
            "cells": None}

        # Текущее состояние
        self.current_archive_name = None
        self.current_archive_path = None
        self.current_event_id = None
        self.mpnn_worker = None
        self.test_worker = None
        self.param_worker = None

        # Кэш загруженных событий
        self.event_cache = {}

        # Основные элементы интерфейса
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        self.event_list = QListWidget()

        # Кнопки
        self.btn_change_archive = QPushButton("Сменить архив")
        self.btn_model = QPushButton("Модель события")
        self.btn_mpnn = QPushButton("Запуск нейросеть")
        self.btn_test = QPushButton("Запуск теста")
        self.btn_param = QPushButton("Параметрический")
        self.btn_exit = QPushButton("Выход")

        # Настройка макетов
        left_layout = QVBoxLayout()
        left_layout.addWidget(self.console)

        center_layout = QVBoxLayout()
        center_layout.addWidget(self.event_list)

        right_layout = QVBoxLayout()
        right_layout.addWidget(self.btn_change_archive)
        right_layout.addWidget(self.btn_model)
        right_layout.addWidget(self.btn_mpnn)
        right_layout.addWidget(self.btn_test)
        right_layout.addWidget(self.btn_param)
        right_layout.addWidget(self.btn_exit)
        right_layout.addStretch()

        main_layout = QHBoxLayout(self)
        main_layout.addLayout(left_layout, 4)
        main_layout.addLayout(center_layout, 2)
        main_layout.addLayout(right_layout, 1)

        # Обработчики событий
        self.btn_change_archive.clicked.connect(self.select_archive)
        self.btn_model.clicked.connect(self.run_model)
        self.btn_mpnn.clicked.connect(self.MPNN_init)
        self.btn_test.clicked.connect(self.test_init)
        self.btn_param.clicked.connect(self.param_init)
        self.btn_exit.clicked.connect(self.close)
        self.event_list.itemClicked.connect(self.load_event_data)

        # Инициализация папки данных
        self.data_dir = path.join(getcwd(), "data")
        if not path.exists(self.data_dir):
            makedirs(self.data_dir)
            self.log_message(f"Создана папка данных: {self.data_dir}")

        # Первое сообщение в консоль
        self.log_message(f"{dtime.now().strftime('%Y-%m-%d %H:%M:%S')} - Запуск приложения")

        # Загрузка архивов
        self.select_archive()

    def log_message(self, message):
        """Логирование с автопрокруткой"""
        self.console.append(message)
        scrollbar = self.console.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def select_archive(self):
        """Выбор и загрузка архива"""
        # Получение списка архивов
        try:
            archives = [f for f in listdir(self.data_dir) if f.endswith('.zip')]
            if not archives:
                QMessageBox.warning(self, "Ошибка", "Архивы не найдены в папке data")
                self.log_message("Ошибка: архивы не найдены в папке data")
                return
        except FileNotFoundError:
            QMessageBox.critical(self, "Ошибка", f"Папка не найдена: {self.data_dir}")
            self.log_message(f"Критическая ошибка: папка {self.data_dir} не найдена")
            return

        # Показать диалог выбора
        dialog = ArchiveDialog(archives, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selected_archive = dialog.selected_archive()
            if selected_archive:
                # Сохраняем абсолютный путь
                self.current_archive_name = selected_archive
                self.current_archive_path = path.join(self.data_dir, selected_archive)

                # Сохраняем в словарь архивов
                self.archive_path[selected_archive] = self.current_archive_path

                self.log_message(f"{dtime.now().strftime('%Y-%m-%d %H:%M:%S')} - Выбран архив: {selected_archive}")
                self.log_message(f"Полный путь: {self.current_archive_path}")
                self.scan_archive()

    def scan_archive(self):
        """Сканирование архива для обнаружения событий"""
        if not self.current_archive_path:
            self.log_message("Ошибка: путь к архиву не указан")
            return

        self.events_path.clear()
        self.event_list.clear()
        self.current_event_id = None
        self.event_cache.clear()

        # Сброс данных события
        for key in self.event:
            self.event[key] = None

        try:
            with zipfile.ZipFile(self.current_archive_path, 'r') as archive:
                # Определяем имя основной папки в архиве (без .zip)
                archive_folder = path.basename(self.current_archive_path)[:-4]
                # Собираем все CSV файлы в архиве
                csv_files = [f for f in archive.namelist()
                             if f.startswith(f"{archive_folder}/") and f.endswith('.csv')]

                # Группируем файлы по событиям
                events_map = {}
                for file in csv_files:
                    filename = path.basename(file)
                    parts = filename.split('-')
                    if len(parts) == 2 and parts[0].startswith('event'):
                        event_id = parts[0]
                        file_type = parts[1].split('.')[0]
                        if event_id not in events_map:
                            events_map[event_id] = {}
                        events_map[event_id][file_type] = file

                # Сохраняем только полные события с 4 файлами
                for event_id, files in events_map.items():
                    if len(files) == 4:  # Проверяем наличие всех 4 файлов
                        self.events_path[event_id] = files

                # Сортируем события по номеру (извлекаем число из 'eventXXXXXXXXXXXX')
                sorted_events = sorted(self.events_path.keys(),
                                       key=lambda x: int(x[5:]) if x[5:].isdigit() else 0)

                for event_id in sorted_events:
                    self.event_list.addItem(event_id)

                self.log_message(f"Обнаружено событий: {len(self.events_path)}")
        except zipfile.BadZipFile:
            QMessageBox.critical(self, "Ошибка архива", "Некорректный формат ZIP файла")
            self.log_message("Ошибка: некорректный формат ZIP файла")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка архива", f"Ошибка при чтении архива: {str(e)}")
            self.log_message(f"Ошибка при чтении архива: {str(e)}")

    def load_event_data(self, item):
        """Загрузка данных выбранного события из архива"""
        event_id = item.text()

        # Проверяем кэш
        if event_id in self.event_cache:
            self.event = self.event_cache[event_id]
            self.current_event_id = event_id
            self.display_event_stats(event_id)
            self.log_message(f"Данные события {event_id} загружены из кэша")
            return

        if event_id not in self.events_path:
            self.log_message(f"Ошибка: событие {event_id} не найдено в архиве")
            return

        # Сброс предыдущих данных
        for key in self.event:
            self.event[key] = None

        self.current_event_id = event_id

        try:
            with zipfile.ZipFile(self.current_archive_path, 'r') as archive:
                files = self.events_path[event_id]

                for data_type, file_path in files.items():
                    # Проверка корректности типа данных
                    if data_type not in ["hits", "truth", "particles", "cells"]:
                        self.log_message(f"Предупреждение: неизвестный тип данных '{data_type}' в архиве")
                        continue

                    # Чтение файла прямо из архива в память
                    with archive.open(file_path) as file:
                        file_content = io.BytesIO(file.read())
                        file_content.seek(0)
                        self.event[data_type] = read_csv(file_content)

            # Вывод информации
            self.display_event_stats(event_id)
            self.log_message(f"Данные события {event_id} успешно загружены")
        except Exception as e:
            self.log_message(f"Ошибка загрузки события {event_id}: {str(e)}")
            for key in self.event:
                self.event[key] = None
            self.current_event_id = None

    def display_event_stats(self, event_id):
        """Отображение статистики события"""
        self.console.append(f"\nСобытие: {event_id}")
        self.console.append("Статистика:")

        stats = []
        for data_type in ["hits", "truth", "particles", "cells"]:
            if self.event[data_type] is not None:
                row_count = len(self.event[data_type])
                col_count = len(self.event[data_type].columns)
                stats.append(f"{data_type.capitalize()}: {row_count} строк × {col_count} столбцов")
                stats.append(" Типы данных: " + ' | '.join(list(self.event[data_type].columns)))

        if self.event["hits"] is not None:
            hits_count = len(self.event["hits"])
            stats.append(f"Количество точек (hits): {hits_count}")

        if self.event["particles"] is not None:
            particles_count = len(self.event["particles"])
            stats.append(f"Количество частиц (particles): {particles_count}")

        for stat in stats:
            self.console.append(f"  {stat}")

    def check_event_data(self):
        """Проверка загружены ли данные события"""
        if not self.event_list.selectedItems():
            QMessageBox.warning(self, "Ошибка", "Сначала выберите событие из списка")
            self.log_message("Ошибка: событие не выбрано")
            return False

        if self.event["hits"] is None:
            QMessageBox.warning(self, "Ошибка", "Данные события не загружены")
            self.log_message("Ошибка: данные события не загружены")
            return False

        return True

    def run_model(self):
        """Запуск построение модели системы"""
        import modelBuilding as MB

        # Проверка выбора события и загрузки данных
        if not self.check_event_data():
            return

        event_id = self.event_list.currentItem().text()

        # Защита от повторного запуска
        if hasattr(self, '_model_running') and self._model_running:
            QMessageBox.warning(self, "Предупреждение", "Моделирование уже выполняется")
            return

        try:
            self._model_running = True
            self.log_message(f"\n{'-' * 50}")
            self.log_message(f"Запуск модели системы для {event_id}...")

            # Отключаем кнопки на время выполнения
            self.disable_buttons()

            modeling_event = MB.Simulation(self.event["hits"], event_id)
            report = modeling_event.run()

            self.console.append(f"\nРезультат моделирования ({event_id}):\n{report}")
            self.log_message(f"{'-' * 50}")

        except Exception as e:
            self.log_message(f"Ошибка моделирования: {str(e)}")
            QMessageBox.critical(self, "Ошибка моделирования", f"Произошла ошибка: {str(e)}")
        finally:
            self.enable_buttons()
            self._model_running = False

    def MPNN_init(self):
        """Инициализация обучения нейросети"""
        # Проверяем, не запущен ли уже поток
        if self.mpnn_worker and self.mpnn_worker.isRunning():
            QMessageBox.warning(self, "Предупреждение", "Обучение уже выполняется")
            return

        # Получаем список архивов
        try:
            archives = [f for f in listdir(self.data_dir) if f.endswith('.zip')]
            if not archives:
                QMessageBox.warning(self, "Ошибка", "Архивы не найдены в папке data")
                self.console.append("Ошибка: архивы не найдены в папке data")
                return
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка при получении списка архивов: {str(e)}")
            self.console.append(f"Ошибка при получении списка архивов: {str(e)}")
            return

        # Шаг 1: Выбор архивов (множественный выбор)
        archive_dialog = ArchiveMultiSelectDialog(archives, self)
        if archive_dialog.exec() != QDialog.DialogCode.Accepted:
            return  # Пользователь отменил выбор

        train_data = archive_dialog.selected_archives()
        if not train_data:
            QMessageBox.warning(self, "Предупреждение", "Не выбран ни один архив для обучения")
            return

        # Шаг 2: Выбор уровня нейросети
        quality_dialog = MPNNQualityDialog(self)
        if quality_dialog.exec() != QDialog.DialogCode.Accepted:
            return  # Пользователь отменил выбор

        mpnn_quality, text_quality = quality_dialog.get_selection()

        # Вывод информации в консоль
        self.log_message(f"\n{'=' * 50}")
        self.log_message("ИНИЦИАЛИЗАЦИЯ НЕЙРОСЕТИ MPNN")
        self.log_message(f"Список обучаемых данных: {train_data}")
        self.log_message(f"Уровень обучения: '{text_quality}'")
        self.log_message(f"{'=' * 50}")

        # Создаем полные пути к архивам
        train_data_paths = [path.join(self.data_dir, archive) for archive in train_data]

        # Создаем и настраиваем поток
        self.mpnn_worker = WorkerThread(1, train_data_paths=train_data_paths,
                                        mpnn_quality=mpnn_quality)

        # Подключаем сигналы к слотам
        self.mpnn_worker.message_signal.connect(self.handle_message)
        self.mpnn_worker.finished_signal.connect(self.handle_mpnn_finished)

        self.disable_buttons()

        self.log_message("Запуск обучения нейросети в отдельном потоке...")
        self.mpnn_worker.start()

    def test_init(self):
        """Инициализация тестирования обученной модели"""
        if not self.check_event_data():
            return

        # Проверяем, не запущено ли уже тестирование
        if self.test_worker and self.test_worker.isRunning():
            QMessageBox.warning(self, "Предупреждение", "Тестирование уже выполняется")
            return

        # Проверяем, загружены ли все данные
        missing_data = [data_type for data_type in ["hits", "particles", "truth", "cells"]
                        if self.event[data_type] is None]

        if missing_data:
            QMessageBox.warning(self, "Ошибка",
                                f"Отсутствуют данные события: {', '.join(missing_data)}")
            self.log_message(f"Ошибка: отсутствуют данные: {', '.join(missing_data)}")
            return

        # Шаг 1: Получаем пути к файлам события
        event_id = self.event_list.currentItem().text()
        test_data = []

        # Используем уже загруженные данные из кэша
        for data_type in ["hits", "particles", "truth", "cells"]:
            if self.event[data_type] is not None:
                test_data.append(self.event[data_type])
            else:
                # Если данных нет в кэше, загружаем из архива
                try:
                    with zipfile.ZipFile(self.current_archive_path, 'r') as archive:
                        if event_id in self.events_path and data_type in self.events_path[event_id]:
                            with archive.open(self.events_path[event_id][data_type]) as file:
                                file_content = io.BytesIO(file.read())
                                file_content.seek(0)
                                test_data.append(read_csv(file_content))
                        else:
                            raise ValueError(f"Файл {data_type} не найден")
                except Exception as e:
                    QMessageBox.critical(self, "Ошибка", f"Ошибка получения данных: {str(e)}")
                    return

        # Шаг 2: Выбор обученной модели через диалог
        model_dialog = ModelSelectDialog(self)
        if model_dialog.exec() != QDialog.DialogCode.Accepted:
            return

        selected_suffix, trained_data = model_dialog.selected_group()

        if not selected_suffix or not trained_data:
            QMessageBox.warning(self, "Ошибка", "Не выбрана группа моделей")
            return

        # Вывод информации в консоль
        self.log_message(f"\n{'=' * 50}")
        self.log_message("ИНИЦИАЛИЗАЦИЯ ТЕСТИРОВАНИЯ MPNN")
        self.log_message(f"Тестовое событие: {event_id}")
        self.log_message(f"Выбранная группа моделей: {selected_suffix}")
        self.log_message("Файлы модели:")
        for i, file_path in enumerate(trained_data):
            file_name = path.basename(file_path)
            if i == 0:
                self.log_message(f"\t - Основная модель: {file_name}")
            elif i == 1:
                self.log_message(f"\t - Веса модели: {file_name}")
            elif i == 2:
                self.log_message(f"\t - История обучения: {file_name}")
        self.log_message(f"{'=' * 50}")

        # Создаем и запускаем поток тестирования
        # Передаем данные в нужном формате
        self.test_worker = WorkerThread(2, test_data=test_data,
                                        trained_data=trained_data)
        self.test_worker.message_signal.connect(self.handle_message)
        self.test_worker.finished_signal.connect(self.handle_test_finished)

        self.disable_buttons()

        self.log_message("Запуск тестирования обученной модели...")
        self.test_worker.start()

    def param_init(self):
        """Инициализация параметрического метода"""
        # Проверяем, выбрано ли событие
        if not self.check_event_data():
            return

        # Проверяем, не запущено ли уже выполнение
        if self.param_worker and self.param_worker.isRunning():
            QMessageBox.warning(self, "Предупреждение", "Параметрический метод уже выполняется")
            return

        # Проверяем, загружены ли все данные
        missing_data = [data_type for data_type in ["hits", "particles", "truth", "cells"]
                        if self.event[data_type] is None]

        if missing_data:
            QMessageBox.warning(self, "Ошибка",
                                f"Отсутствуют данные события: {', '.join(missing_data)}")
            self.log_message(f"Ошибка: отсутствуют данные: {', '.join(missing_data)}")
            return

        # Получаем данные события
        event_name = self.event_list.currentItem().text()

        # Извлекаем последние 4 цифры из имени события
        try:
            # Извлекаем числовую часть после 'event' и берем последние 4 цифры
            event_num = event_name[5:]  # Убираем 'event' в начале
            if event_num.isdigit():
                event_id = event_num[-4:]  # Берем последние 4 цифры
            else:
                # Если есть нецифровые символы, берем последние 4 символа и проверяем
                event_id = event_name[-4:]
                if not event_id.isdigit():
                    raise ValueError(f"Не удалось извлечь числовой идентификатор из {event_name}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Ошибка извлечения номера события: {str(e)}")
            return

        # Собираем данные в правильном порядке: hits, particles, truth, cells
        event_data = [
            self.event["hits"],
            self.event["particles"],
            self.event["truth"],
            self.event["cells"]]

        # Вывод информации в консоль
        self.log_message(f"\n{'=' * 50}")
        self.log_message("ИНИЦИАЛИЗАЦИЯ ПАРАМЕТРИЧЕСКОГО МЕТОДА")
        self.log_message(f"Событие: {event_name}")
        self.log_message(f"Номер события (ID): {event_id}")
        self.log_message(f"{'=' * 50}")

        # Создаем и настраиваем поток
        self.param_worker = WorkerThread(3, event_data=event_data,
                                         event_id=event_id)
        self.param_worker.message_signal.connect(self.handle_message)
        self.param_worker.finished_signal.connect(self.handle_param_finished)

        self.disable_buttons()

        self.log_message(f"Запуск параметрического метода для события {event_name}...")
        self.param_worker.start()

    def handle_mpnn_finished(self):
        """Обработчик завершения потока MPNN"""
        # Отключаем сигналы и безопасно удаляем элемент
        if self.mpnn_worker:
            try:
                self.mpnn_worker.message_signal.disconnect()
                self.mpnn_worker.finished_signal.disconnect()
            except:
                pass
            self.mpnn_worker.deleteLater()
            self.mpnn_worker = None

        QTimer.singleShot(100, self.enable_buttons)

    def handle_test_finished(self):
        """Обработчик завершения потока тестирования"""
        # Отключаем сигналы и безопасно удаляем элемент
        if self.test_worker:
            try:
                self.test_worker.message_signal.disconnect()
                self.test_worker.finished_signal.disconnect()
            except:
                pass
            self.test_worker.deleteLater()
            self.test_worker = None

        QTimer.singleShot(100, self.enable_buttons)

    def handle_param_finished(self):
        """Обработчик завершения потока параметрического метода"""
        # Отключаем сигналы и безопасно удаляем элемент
        if self.param_worker:
            try:
                self.param_worker.message_signal.disconnect()
                self.param_worker.finished_signal.disconnect()
            except:
                pass
            self.param_worker.deleteLater()
            self.param_worker = None

        QTimer.singleShot(100, self.enable_buttons)

    def handle_message(self, message):
        """Обработчик сообщений от потока параметрического метода"""
        self.log_message(f"{message}")

    def disable_buttons(self):
        """Выключение кнопок перед началом потока"""
        self.btn_mpnn.setEnabled(False)
        self.btn_change_archive.setEnabled(False)
        self.btn_model.setEnabled(False)
        self.btn_test.setEnabled(False)
        self.btn_param.setEnabled(False)

    def enable_buttons(self):
        """Включение кнопок после завершения потока"""
        self.btn_mpnn.setEnabled(True)
        self.btn_change_archive.setEnabled(True)
        self.btn_model.setEnabled(True)
        self.btn_test.setEnabled(True)
        self.btn_param.setEnabled(True)

    def closeEvent(self, event):
        """Обработка закрытия окна с остановкой всех потоков"""
        threads_running = []

        # Проверяем, выполняются ли какие-либо потоки
        if self.mpnn_worker and self.mpnn_worker.isRunning():
            threads_running.append("обучение нейросети")

        if self.test_worker and self.test_worker.isRunning():
            threads_running.append("тестирование нейросети")

        if self.param_worker and self.param_worker.isRunning():
            threads_running.append("параметрический метод")

        if threads_running:
            reply = QMessageBox.question(
                self, 'Операции выполняются',
                f"Следующие операции еще выполняются: {', '.join(threads_running)}.  "
                "Вы уверены, что хотите прервать операции и выйти?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)

            if reply == QMessageBox.StandardButton.Yes:
                # Останавливаем все потоки
                if self.mpnn_worker:
                    self.mpnn_worker.stop()

                if self.test_worker:
                    self.test_worker.stop()

                if self.param_worker:
                    self.param_worker.stop()

                self.log_message("Все операции прерваны пользователем")
                # Даем время на корректное завершение
                QTimer.singleShot(1000, lambda: self.final_close(event))
                return
            else:
                event.ignore()
                return

        # Если потоки не выполняются, просто закрываем
        self.final_close(event)

    def final_close(self, event):
        """Финальное закрытие приложения"""
        self.log_message(f"{dtime.now().strftime('%Y-%m-%d %H:%M:%S')} - Завершение работы")
        event.accept()


if __name__ == "__main__":
    app = QApplication(argv)
    window = TMLInterface()
    window.show()
    exit(app.exec())
