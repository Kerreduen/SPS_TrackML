import os
import zipfile
import random
import numpy as np
import pickle
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as torchF
import torch.optim as optim
from torch_geometric.data import DataLoader
from torch_geometric.nn import GATv2Conv, LayerNorm

from scipy.spatial import cKDTree
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, auc

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Используется устройство: {device}")
print(f"PyTorch версия: {torch.__version__}")

#==============================================================================

class Logger:
    """Класс для централизованного управления логированием."""

    _start_time = None

    def __init__(self, callback=None, verbose=True):
        self.callback = callback
        self.verbose = verbose

        if Logger._start_time is None:
            Logger._start_time = datetime.now()

    def log(self, message):
        timestamp = datetime.now().strftime('%H:%M:%S')
        formatted_message = f"[{timestamp}] {message}"

        if self.verbose:
            print(formatted_message)

        if self.callback:
            try:
                self.callback(formatted_message)
            except Exception as e:
                print(f"Ошибка callback логгера: {e}")

    def log_elapsed_time(self, event_counter):
        if event_counter % 10 == 0 and event_counter > 0:
            elapsed = self.get_elapsed_time()
            self.log(f"\"Time since the beginning {elapsed}\"")

    def get_elapsed_time(self):
        if Logger._start_time is None:
            return "0:00:00:000"

        now = datetime.now()
        delta = now - Logger._start_time

        total_seconds = int(delta.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        milliseconds = delta.microseconds // 1000

        return f"{hours}:{minutes:02d}:{seconds:02d}:{milliseconds:03d}"

    def error(self, message):
        self.log(f"ОШИБКА: {message}")

    def info(self, message):
        self.log(f"ИНФО: {message}")

#==============================================================================

class TrackMLData:
    """Класс для эффективного хранения данных одного события TrackML."""

    DTYPE_HIT_ID = np.int32
    DTYPE_PARTICLE_ID = np.int64
    DTYPE_COORDS = np.float32
    DTYPE_FEATURES = np.float32

    def __init__(self, event_num, cache_dir=None):
        self.event_num = event_num
        self.cache_dir = cache_dir or tempfile.gettempdir()
        self.cache_file = None

        self.hit_ids = None
        self.coords = None
        self.cell_features = None
        self.particle_ids = None
        self.node_features = None
        self.num_particles = None

        self.num_hits = 0
        self.is_cached = False

    def set_hits(self, hit_ids, coords, cell_features=None, particle_ids=None):
        self.hit_ids = np.asarray(hit_ids, dtype=self.DTYPE_HIT_ID)
        self.coords = np.asarray(coords, dtype=self.DTYPE_COORDS)
        self.num_hits = len(self.hit_ids)

        if cell_features is not None:
            self.cell_features = np.asarray(cell_features, dtype=self.DTYPE_FEATURES)

        if particle_ids is not None:
            self.particle_ids = np.asarray(particle_ids, dtype=self.DTYPE_PARTICLE_ID)

    def build_node_features(self):
        features_list = [self.coords]

        if self.cell_features is not None:
            features_list.append(self.cell_features)

        self.node_features = np.hstack(features_list).astype(self.DTYPE_FEATURES)

        for i in range(min(3, self.node_features.shape[1])):
            mean = self.node_features[:, i].mean()
            std = self.node_features[:, i].std() + 1e-8
            self.node_features[:, i] = (self.node_features[:, i] - mean) / std

        return self.node_features

    def cache_to_disk(self):
        if self.cache_file and os.path.exists(self.cache_file):
            return self.cache_file

        cache_data = {
            'event_num': self.event_num,
            'hit_ids': self.hit_ids,
            'coords': self.coords,
            'cell_features': self.cell_features,
            'particle_ids': self.particle_ids,
            'num_hits': self.num_hits
        }

        self.cache_file = os.path.join(
            self.cache_dir,
            f'trackml_event_{self.event_num}_{int(time.time() * 1000)}.npy'
        )

        np.save(self.cache_file, cache_data, allow_pickle=True)
        self.is_cached = True
        self._clear_memory()

        return self.cache_file

    def load_from_cache(self, cache_file):
        try:
            if not os.path.exists(cache_file):
                return False

            cache_data = np.load(cache_file, allow_pickle=True).item()

            self.event_num = cache_data['event_num']
            self.hit_ids = cache_data['hit_ids']
            self.coords = cache_data['coords']
            self.cell_features = cache_data.get('cell_features')
            self.particle_ids = cache_data.get('particle_ids')
            self.num_hits = cache_data['num_hits']
            self.cache_file = cache_file
            self.is_cached = True

            return True
        except Exception:
            return False

    def _clear_memory(self):
        self.hit_ids = None
        self.coords = None
        self.cell_features = None
        self.particle_ids = None

    def cleanup_cache(self):
        if self.cache_file and os.path.exists(self.cache_file):
            try:
                os.remove(self.cache_file)
                self.cache_file = None
                self.is_cached = False
            except Exception:
                pass

    def __del__(self):
        self.cleanup_cache()

#==============================================================================

class TrackMLDataLoader:
    """Класс для загрузки и обработки данных TrackML из ZIP архивов."""

    def __init__(self, zip_paths, logger, max_events=None, knn_k=20, cache_dir=None):
        self.zip_paths = zip_paths
        self.logger = logger
        self.max_events = max_events
        self.knn_k = knn_k
        self.cache_dir = cache_dir or tempfile.gettempdir()

        os.makedirs(self.cache_dir, exist_ok=True)

    def load_and_process_events(self):
        self.logger.log("Шаг 1: Группировка всех событий из архивов...")
        all_events = {}

        for zip_path in sorted(self.zip_paths):
            self.logger.log(f"  Сканирование: {os.path.basename(zip_path)}")

            try:
                with zipfile.ZipFile(zip_path, 'r') as zf:
                    events = self._group_files_by_event(zf.namelist())
                    for event_num, files in events.items():
                        if event_num not in all_events:
                            all_events[event_num] = files
            except Exception as e:
                self.logger.error(f"Ошибка архива {zip_path}: {e}")

        self.logger.log(f"Всего найдено событий: {len(all_events)}")

        if self.max_events and len(all_events) > self.max_events:
            self.logger.log(f"Шаг 2: Случайный выбор {self.max_events} событий...")
            selected_nums = random.sample(list(all_events.keys()), self.max_events)
            selected_events = {num: all_events[num] for num in selected_nums}
        else:
            self.logger.log("Шаг 2: Используются все события")
            selected_events = all_events

        self.logger.log("Шаг 3: Обработка и кэширование...")
        cached_events = []
        event_counter = 0

        for idx, (event_num_str, files) in enumerate(sorted(selected_events.items(), key=lambda x: int(x[0]))):
            try:
                event_num = int(event_num_str)
                archive_path = self._find_archive_for_event(event_num, files)

                if archive_path is None:
                    continue

                event_counter += 1
                event_data = TrackMLData(event_num, cache_dir=self.cache_dir)

                with zipfile.ZipFile(archive_path, 'r') as zf:
                    self._process_event(zf, event_num, files, event_data)

                cache_file = event_data.cache_to_disk()
                if cache_file:
                    cached_events.append(cache_file)

                    self.logger.log(
                        f"{event_counter}) Event {event_num}: {event_data.num_hits} hits | "
                        f"{event_data.num_particles} particles"
                    )

                    self.logger.log_elapsed_time(event_counter)

                del event_data

            except Exception as e:
                self.logger.error(f"Ошибка события {event_num_str}: {e}")

        self.logger.log(f"Всего кэшировано: {len(cached_events)}")
        return cached_events

    def _find_archive_for_event(self, event_num, files):
        for zip_path in sorted(self.zip_paths):
            try:
                with zipfile.ZipFile(zip_path, 'r') as zf:
                    if all(f in zf.namelist() for f in files.values()):
                        return zip_path
            except:
                continue
        return None

    def _group_files_by_event(self, file_list):
        events = {}

        for fname in file_list:
            if not fname.endswith('.csv'):
                continue

            if 'event' in fname and '-' in fname:
                base_name = os.path.basename(fname)
                event_part = base_name.split('-')[0]
                event_num = str(int(event_part.replace('event', '')))

                if event_num not in events:
                    events[event_num] = {}

                if '-hits.csv' in fname:
                    events[event_num]['hits'] = fname
                elif '-truth.csv' in fname:
                    events[event_num]['truth'] = fname
                elif '-particles.csv' in fname:
                    events[event_num]['particles'] = fname
                elif '-cells.csv' in fname:
                    events[event_num]['cells'] = fname

        return {k: v for k, v in events.items() if len(v) == 4}

    def _process_event(self, zf, event_num, files, event_data):
        hits = self._read_csv_to_numpy(zf.open(files['hits']))
        truth = self._read_csv_to_numpy(zf.open(files['truth']))
        particles = self._read_csv_to_numpy(zf.open(files['particles']))
        cells = self._read_csv_to_numpy(zf.open(files['cells']))

        hit_id_to_idx = {hit_id: idx for idx, hit_id in enumerate(hits['hit_id'])}

        coords = np.column_stack([hits['x'], hits['y'], hits['z']]).astype(TrackMLData.DTYPE_COORDS)
        cell_features = self._aggregate_cells_by_hit(cells, hits['hit_id'], hit_id_to_idx)
        particle_ids = self._merge_truth_with_hits(hits, truth, hit_id_to_idx)

        event_data.set_hits(
            hit_ids=hits['hit_id'],
            coords=coords,
            cell_features=cell_features,
            particle_ids=particle_ids
        )

        event_data.num_particles = len(particles['particle_id']) if 'particle_id' in particles else 0

    def _read_csv_to_numpy(self, file_obj):
        header = file_obj.readline().decode('utf-8').strip().split(',')
        lines = file_obj.readlines()
        data = {col: [] for col in header}

        for line in lines:
            values = line.decode('utf-8').strip().split(',')
            for i, col in enumerate(header):
                if col in ['hit_id', 'layer_id', 'module_id', 'nhits']:
                    data[col].append(np.int32(values[i]))
                elif col in ['particle_id']:
                    data[col].append(np.int64(values[i]))
                elif col in ['q']:
                    data[col].append(np.int16(values[i]))
                else:
                    data[col].append(np.float32(values[i]))

        return {col: np.array(values) for col, values in data.items()}

    def _aggregate_cells_by_hit(self, cells, hit_ids, hit_id_to_idx):
        num_hits = len(hit_ids)
        cell_features = np.zeros((num_hits, 4), dtype=TrackMLData.DTYPE_FEATURES)

        if 'hit_id' in cells and 'value' in cells:
            for hit_id in np.unique(cells['hit_id']):
                if hit_id in hit_id_to_idx:
                    idx = hit_id_to_idx[hit_id]
                    mask = cells['hit_id'] == hit_id
                    values = cells['value'][mask]

                    if len(values) > 0:
                        cell_features[idx, 0] = np.mean(values)
                        cell_features[idx, 1] = np.sum(values)
                        cell_features[idx, 2] = np.std(values)
                        cell_features[idx, 3] = len(values)

        return cell_features

    def _merge_truth_with_hits(self, hits, truth, hit_id_to_idx):
        num_hits = len(hits['hit_id'])
        particle_ids = np.zeros(num_hits, dtype=TrackMLData.DTYPE_PARTICLE_ID)

        if 'hit_id' in truth and 'particle_id' in truth:
            for i in range(len(truth['hit_id'])):
                hit_id = truth['hit_id'][i]
                if hit_id in hit_id_to_idx:
                    particle_ids[hit_id_to_idx[hit_id]] = truth['particle_id'][i]

        return particle_ids

    def load_event_from_cache(self, cache_file):
        from torch_geometric.data import Data
        import torch

        event_data = TrackMLData(0, cache_dir=self.cache_dir)

        if not event_data.load_from_cache(cache_file):
            return None

        node_features = event_data.build_node_features()

        edge_index, edge_attr, edge_labels = self._build_graph_with_kdtree(
            event_data.coords,
            event_data.particle_ids,
            event_data.num_hits
        )

        if edge_index is None:
            del event_data
            return None

        graph_data = Data(
            x=torch.FloatTensor(node_features),
            edge_index=torch.LongTensor(edge_index),
            edge_attr=torch.FloatTensor(edge_attr),
            y=torch.FloatTensor(edge_labels),
            event_id=event_data.event_num,
            num_nodes=event_data.num_hits
        )

        del event_data
        return graph_data

    def _build_graph_with_kdtree(self, coords, particle_ids, num_hits):
        if num_hits <= 1:
            return None, None, None

        tree = cKDTree(coords)
        distances, indices = tree.query(coords, k=self.knn_k + 1)

        edge_list = []
        edge_features_list = []

        for i in range(num_hits):
            for j_idx in range(1, min(self.knn_k + 1, len(indices[i]))):
                j = indices[i][j_idx]
                if i != j:
                    edge_list.append([i, j])

                    dist = distances[i][j_idx]
                    delta = coords[i] - coords[j]

                    edge_feat = [
                        np.log1p(dist),
                        np.linalg.norm(delta),
                        delta[0], delta[1], delta[2]
                    ]

                    edge_features_list.append(edge_feat)

        if not edge_list:
            return None, None, None

        edge_index = np.array(edge_list).T
        edge_attr = np.array(edge_features_list, dtype=np.float32)
        edge_labels = self._create_edge_labels(particle_ids, edge_list)

        return edge_index, edge_attr, edge_labels

    def _create_edge_labels(self, particle_ids, edge_list):
        edge_labels = []

        for i, j in edge_list:
            if i < len(particle_ids) and j < len(particle_ids):
                pid_i = particle_ids[i]
                pid_j = particle_ids[j]
                label = 1 if (pid_i == pid_j and pid_i > 0) else 0
                edge_labels.append(label)
            else:
                edge_labels.append(0)

        return np.array(edge_labels, dtype=np.float32)

#==============================================================================

class MPNNModel(nn.Module):
    """MPNN модель для классификации рёбер."""

    def __init__(self, node_dim, edge_dim, quality=1):
        super().__init__()

        configs = {
            0: {'hidden': 32, 'layers': 2, 'heads': 1, 'dropout': 0.1},
            1: {'hidden': 64, 'layers': 3, 'heads': 2, 'dropout': 0.2},
            2: {'hidden': 128, 'layers': 5, 'heads': 4, 'dropout': 0.3}
        }
        cfg = configs.get(quality, configs[1])

        self.log_config = cfg

        self.node_encoder = nn.Sequential(
            nn.Linear(node_dim, cfg['hidden']),
            nn.ReLU(),
            LayerNorm(cfg['hidden']),
            nn.Dropout(cfg['dropout'] * 0.5))

        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, cfg['hidden']),
            nn.ReLU(),
            LayerNorm(cfg['hidden']),
            nn.Dropout(cfg['dropout'] * 0.5))

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(cfg['layers']):
            conv_layer = GATv2Conv(
                in_channels=cfg['hidden'],
                out_channels=cfg['hidden'] // cfg['heads'],
                heads=cfg['heads'],
                dropout=cfg['dropout'],
                edge_dim=cfg['hidden'],
                concat=True if i < cfg['layers'] - 1 else False)

            self.convs.append(conv_layer)
            self.norms.append(LayerNorm(cfg['hidden']))

        edge_feature_dim = cfg['hidden'] * 2 + edge_dim
        self.edge_classifier = nn.Sequential(
            nn.Linear(edge_feature_dim, cfg['hidden']),
            nn.ReLU(),
            LayerNorm(cfg['hidden']),
            nn.Dropout(cfg['dropout']),
            nn.Linear(cfg['hidden'], cfg['hidden'] // 2),
            nn.ReLU(),
            LayerNorm(cfg['hidden'] // 2),
            nn.Dropout(cfg['dropout'] * 0.5),
            nn.Linear(cfg['hidden'] // 2, 1),
            nn.Sigmoid())

        self.dropout = nn.Dropout(cfg['dropout'])

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        x = self.node_encoder(x)
        edge_attr_encoded = self.edge_encoder(edge_attr)

        for conv, norm in zip(self.convs, self.norms):
            x_new = conv(x, edge_index, edge_attr=edge_attr_encoded)
            x_new = norm(x_new)
            x_new = torchF.relu(x_new)
            x_new = self.dropout(x_new)

            if x.shape == x_new.shape:
                x = x + x_new
            else:
                x = x_new

        row, col = edge_index
        edge_features = torch.cat([x[row], x[col], edge_attr], dim=-1)

        return self.edge_classifier(edge_features).squeeze()

#==============================================================================

class MPNN:
    """Основной класс управления обучением нейронной сети."""

    def __init__(self, train_data, quality, log_callback=None):
        """
        Инициализация контроллера обучения.
        :param train_data: Список путей к архивам.
        :param quality: Уровень качества (0, 1, 2).
        :param log_callback: Функция обратного вызова для логирования.
        """
        self.train_data = train_data
        self.quality = quality
        self.date_str = datetime.now().strftime('%Y-%m-%d')

        # Создаём Logger один раз и используем напрямую
        self.logger = Logger(callback=log_callback, verbose=True)
        self.logger.log(f"Устройство: {torch.device('cpu')}")

        self.cache_dir = os.path.join(tempfile.gettempdir(), 'trackml_cache')
        os.makedirs(self.cache_dir, exist_ok=True)

        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_pr_auc': [],
            'learning_rate': [], 'epoch_times': []
        }

        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.BCELoss()
        self.start_time = None

        os.makedirs('saved_models', exist_ok=True)

        self.events_config = {0: 50, 1: 200, 2: 500}
        self.epochs_config = {0: 30, 1: 40, 2: 70}

    def start(self):
        """Запуск процесса обучения."""
        self.start_time = time.time()
        self.logger.log(f"НАЧАЛО ОБУЧЕНИЯ MPNN (Quality: {self.quality})")

        try:
            self.logger.log("1. ЗАГРУЗКА ДАННЫХ")

            max_events = self.events_config.get(self.quality, 200)

            # Передаём logger напрямую без обёрток
            self.data_loader = TrackMLDataLoader(
                self.train_data,
                logger=self.logger,  # Прямая передача объекта Logger
                max_events=max_events,
                knn_k=15,
                cache_dir=self.cache_dir)

            self.logger.log(f"Загрузка {max_events} событий (случайный выбор)...")
            cached_files = self.data_loader.load_and_process_events()

            if len(cached_files) < 2:
                self.logger.log("Недостаточно данных")
                return False

            train_files, val_files = train_test_split(
                cached_files,
                test_size=0.2,
                random_state=42,
                shuffle=True)

            batch_size = 1
            self.train_cache_batches = [
                train_files[i:i + batch_size]
                for i in range(0, len(train_files), batch_size)
            ]
            self.val_cache_batches = [
                val_files[i:i + batch_size]
                for i in range(0, len(val_files), batch_size)
            ]

            self.logger.log(f"Train: {len(train_files)}, Val: {len(val_files)}")

            self.logger.log("2. ИНИЦИАЛИЗАЦИЯ МОДЕЛИ")

            sample_graph = None
            for cache_file in train_files:
                sample_graph = self.data_loader.load_event_from_cache(cache_file)
                if sample_graph is not None:
                    break

            if sample_graph is None:
                self.logger.error("Не удалось загрузить ни одного валидного события")
                return False

            if not hasattr(sample_graph, 'x') or sample_graph.x is None:
                self.logger.error("sample_graph не содержит признаков узлов (x)")
                return False

            if not hasattr(sample_graph, 'edge_attr') or sample_graph.edge_attr is None:
                self.logger.error("sample_graph не содержит признаков рёбер (edge_attr)")
                return False

            node_dim = sample_graph.x.shape[1]
            edge_dim = sample_graph.edge_attr.shape[1]

            self.logger.log(f"Признаки узлов: {node_dim}")
            self.logger.log(f"Признаки рёбер: {edge_dim}")
            self.logger.log("ВХОД: Только наблюдаемые данные (координаты, ячейки)")
            self.logger.log("TRUTH: ТОЛЬКО для меток (labels)")

            self._initialize_model(node_dim, edge_dim)

            self.logger.log("3. ОБУЧЕНИЕ")

            best_pr_auc = 0
            patience_counter = 0
            max_patience = 12 if self.quality == 2 else 8

            num_epochs = self.epochs_config.get(self.quality, 40)

            for epoch in range(num_epochs):
                epoch_start = time.time()

                train_loss, train_acc = self._train_epoch(epoch)
                val_loss, val_pr_auc = self._validate()

                current_lr = self.optimizer.param_groups[0]['lr']
                self.scheduler.step(val_pr_auc)

                epoch_time = time.time() - epoch_start

                self._log_progress(epoch, num_epochs, train_loss, train_acc,
                                   val_loss, val_pr_auc, current_lr, epoch_time)

                if val_pr_auc > best_pr_auc:
                    best_pr_auc = val_pr_auc
                    patience_counter = 0
                    self._save_checkpoint(epoch, is_best=True)
                else:
                    patience_counter += 1

                if (epoch + 1) % 5 == 0:
                    self._save_checkpoint(epoch)

                if patience_counter >= max_patience:
                    self.logger.log(f"Ранняя остановка на эпохе {epoch + 1}")
                    break

            self.logger.log("4. ЗАВЕРШЕНИЕ")
            self._save_checkpoint(num_epochs - 1)
            self._log_summary()
            self.logger.log("ОБУЧЕНИЕ ЗАВЕРШЕНО")

        except Exception as e:
            self.logger.error(f"ОШИБКА: {e}")
            import traceback
            self.logger.log(traceback.format_exc())

    def _initialize_model(self, node_dim, edge_dim):
        """Инициализация модели и оптимизатора."""
        self.logger.log(f"Инициализация MPNN (quality={self.quality})...")

        self.model = MPNNModel(node_dim, edge_dim, self.quality).to(torch.device('cpu'))

        lr_configs = {0: 0.001, 1: 0.0005, 2: 0.0001}
        weight_decay_configs = {0: 1e-5, 1: 1e-4, 2: 2e-5}

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=lr_configs.get(self.quality, 0.0005),
            weight_decay=weight_decay_configs.get(self.quality, 1e-4),
            betas=(0.9, 0.999))

        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            min_lr=1e-7)

        total_params = sum(p.numel() for p in self.model.parameters())
        self.logger.log(f"Параметров: {total_params:,}")

        return total_params

    def _log_progress(self, epoch, total_epochs, train_loss, train_acc,
                      val_loss, val_pr_auc, lr, epoch_time):
        """Логирование прогресса обучения."""
        elapsed = time.time() - self.start_time
        eta = elapsed / (epoch + 1) * (total_epochs - epoch - 1) if epoch > 0 else 0

        self.logger.log(f"Эпоха {epoch + 1}/{total_epochs} | "
                        f"Время: {epoch_time:.1f}s | "
                        f"Общее: {elapsed / 60:.1f}мин, ETA: {eta / 60:.1f}мин")
        self.logger.log(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
        self.logger.log(f"  Val: Loss={val_loss:.4f}, PR-AUC={val_pr_auc:.4f}")
        self.logger.log(f"  LR: {lr:.6f}")

        self.history['train_loss'].append(train_loss)
        self.history['train_acc'].append(train_acc)
        self.history['val_loss'].append(val_loss)
        self.history['val_pr_auc'].append(val_pr_auc)
        self.history['learning_rate'].append(lr)
        self.history['epoch_times'].append(epoch_time)

    def _log_summary(self):
        """Логирование итоговой статистики."""
        self.logger.log("ИТОГИ ОБУЧЕНИЯ")

        if self.history['val_pr_auc']:
            best_epoch = np.argmax(self.history['val_pr_auc'])
            self.logger.log(f"Лучшая эпоха: {best_epoch + 1}")
            self.logger.log(f"Лучший PR-AUC: {self.history['val_pr_auc'][best_epoch]:.4f}")

        total_time = time.time() - self.start_time
        self.logger.log(f"Общее время: {total_time / 60:.1f} минут")

    def _compute_metrics(self, predictions, labels):
        """Вычисление метрик качества."""
        predictions_np = predictions.cpu().detach().numpy()
        labels_np = labels.cpu().numpy()

        pred_binary = (predictions_np > 0.5).astype(int)
        accuracy = np.mean(pred_binary == labels_np)

        return accuracy

    def _train_epoch(self, epoch):
        """Одна эпоха обучения."""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []

        for cache_files in self.train_cache_batches:
            batch_data = []
            for cache_file in cache_files:
                graph = self.data_loader.load_event_from_cache(cache_file)
                if graph is not None:
                    batch_data.append(graph)

            if not batch_data:
                continue

            batch = DataLoader(batch_data, batch_size=len(batch_data), shuffle=False).dataset[0]
            batch = batch.to(torch.device('cpu'))

            self.optimizer.zero_grad(set_to_none=True)

            outputs = self.model(batch)
            loss = self.criterion(outputs, batch.y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            all_preds.append(outputs.detach())
            all_labels.append(batch.y.detach())

        if all_preds:
            all_preds = torch.cat(all_preds)
            all_labels = torch.cat(all_labels)
            train_acc = self._compute_metrics(all_preds, all_labels)
        else:
            train_acc = 0.0

        epoch_loss = total_loss / len(self.train_cache_batches) if len(self.train_cache_batches) > 0 else 0

        return epoch_loss, train_acc

    def _validate(self):
        """Валидация модели."""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for cache_files in self.val_cache_batches:
                batch_data = []
                for cache_file in cache_files:
                    graph = self.data_loader.load_event_from_cache(cache_file)
                    if graph is not None:
                        batch_data.append(graph)

                if not batch_data:
                    continue

                batch = DataLoader(batch_data, batch_size=len(batch_data), shuffle=False).dataset[0]
                batch = batch.to(torch.device('cpu'))
                outputs = self.model(batch)
                loss = self.criterion(outputs, batch.y)

                total_loss += loss.item()
                all_preds.extend(outputs.cpu().numpy())
                all_labels.extend(batch.y.cpu().numpy())

        if not all_preds:
            return 0, 0

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        try:
            precision, recall, _ = precision_recall_curve(all_labels, all_preds)
            pr_auc = auc(recall, precision)
        except Exception:
            pr_auc = 0

        val_loss = total_loss / len(self.val_cache_batches) if len(self.val_cache_batches) > 0 else 0

        return val_loss, pr_auc

    def _save_checkpoint(self, epoch, is_best=False):
        """Сохранение чекпоинта модели."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'history': self.history,
            'quality': self.quality,
            'config': {
                'node_dim': self.model.node_encoder[0].in_features,
                'edge_dim': self.model.edge_encoder[0].in_features},
            'date': self.date_str}

        for key in ['train_loss', 'train_acc', 'val_loss', 'val_pr_auc',
                    'learning_rate', 'epoch_times']:
            if key in checkpoint['history']:
                checkpoint['history'][key] = [float(x) for x in checkpoint['history'][key]]

        if is_best:
            filename = f'saved_models/mpnn_best_q{self.quality}_{self.date_str}.pth'
            torch.save(checkpoint, filename, _use_new_zipfile_serialization=True)
            self.logger.log(f"Сохранена лучшая модель: {filename}")
        else:
            filename = f'saved_models/mpnn_checkpoint_epoch{epoch + 1}_q{self.quality}_{self.date_str}.pth'
            torch.save(checkpoint, filename, _use_new_zipfile_serialization=True)

        return filename