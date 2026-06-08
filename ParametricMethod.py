import traceback
from datetime import datetime
import numpy as np
import gc
import os
import warnings
from collections import defaultdict
warnings.filterwarnings('ignore')

from numba import njit, prange, float32, int32, int64, boolean
from scipy.ndimage import gaussian_filter

#=======================================================================================================================

class Logger:
    """Централизованный логгер для всех этапов трекинга."""

    def __init__(self, log_callback=None, event_id=None):
        """Инициализация логгера."""
        self.log_callback = log_callback
        self.event_id = event_id

    def log(self, message):
        """Базовое логирование сообщения."""
        if self.log_callback:
            self.log_callback(message)
        else:
            timestamp = datetime.now().strftime('%H:%M:%S')
            print(f"[{timestamp}] {message}")

    def time_fixing(self, text, start_time):
        """Фиксация прошедшего времени."""
        now = datetime.now()
        total_secs = (now - start_time).total_seconds()
        hours, rem = divmod(int(total_secs), 3600)
        minutes, seconds = divmod(rem, 60)

        timestamp = now.strftime('%Y-%m-%d %H:%M:%S')
        self.log(f"[{timestamp}] - {text}")
        self.log(f"Прошло с начала: {hours}:{minutes:02d}:{seconds:02d}\n")

#=======================================================================================================================

class Data:
    """Унифицированное хранилище данных события с оптимизированными numpy-массивами."""
    def __init__(self, event_data):
        """Инициализация хранилища данных с немедленным освобождением сырых входных данных."""
        hits_raw, particles_raw, truth_raw, cells_raw = event_data
        
        # конвертация в numpy + немедленное освобождение raw данных
        self._convert_and_free(hits_raw, particles_raw, truth_raw, cells_raw)
        
        # предвычисление геометрии и зон
        self._precompute_hit_geometry()
        self._assign_zone_ids()
        self._init_valid_hits_mask()
        self._create_vectorized_access()
        self._evaluate_event_properties()
        
        # явный сбор мусора после инициализации
        gc.collect()

    def _convert_and_free(self, hits_raw, particles_raw, truth_raw, cells_raw):
        """преобразование сырых DataFrame в numpy-массивы с удалением исходных объектов."""
        truth_dict = {hid: (pid, w) for hid, pid, w in 
                     zip(truth_raw['hit_id'].values, truth_raw['particle_id'].values, truth_raw['weight'].values)}
        
        num_hits = len(hits_raw)
        self.hits = np.zeros(num_hits, dtype=[
            ('hit_id', np.int64), ('volume_id', np.int32), ('layer_id', np.int32), ('module_id', np.int32),
            ('x', np.float32), ('y', np.float32), ('z', np.float32), ('particle_id', np.int64),
            ('charge', np.float32), ('phi', np.float32), ('eta', np.float32), ('r', np.float32),
            ('dist', np.float32), ('weight', np.float32), ('zone_id', np.int8), ('length_sq', np.float64)
        ])
        
        # замена многопольной записи на поочередную для исключения broadcast-ошибок в structured arrays
        self.hits['hit_id'] = hits_raw['hit_id'].values.astype(np.int64)
        self.hits['x'] = hits_raw['x'].values.astype(np.float32)
        self.hits['y'] = hits_raw['y'].values.astype(np.float32)
        self.hits['z'] = hits_raw['z'].values.astype(np.float32)
        self.hits['volume_id'] = hits_raw['volume_id'].values.astype(np.int32)
        self.hits['layer_id'] = hits_raw['layer_id'].values.astype(np.int32)
        self.hits['module_id'] = hits_raw['module_id'].values.astype(np.int32)
        
        hit_ids = self.hits['hit_id']
        self.hits['particle_id'] = np.array([truth_dict.get(hid, (0, 0.0))[0] for hid in hit_ids], dtype=np.int64)
        self.hits['weight'] = np.array([truth_dict.get(hid, (0, 0.0))[1] for hid in hit_ids], dtype=np.float32)
        
        cell_hit_ids = cells_raw['hit_id'].values.astype(np.int64)
        cell_values = cells_raw['value'].values.astype(np.float32)
        charge_sum = np.zeros(num_hits, dtype=np.float64)
        charge_count = np.zeros(num_hits, dtype=np.int32)
        hit_id_to_idx = {hid: i for i, hid in enumerate(hit_ids)}
        for hid, val in zip(cell_hit_ids, cell_values):
            idx = hit_id_to_idx.get(hid)
            if idx is not None:
                charge_sum[idx] += val
                charge_count[idx] += 1
        self.hits['charge'] = np.where(charge_count > 0, charge_sum / charge_count, 0.0).astype(np.float32)
        
        if particles_raw.empty:
            self.particles = np.zeros(0, dtype=[
                ('particle_id', np.int64), ('pt', np.float32), ('p', np.float32),
                ('px', np.float32), ('py', np.float32), ('pz', np.float32),
                ('vx', np.float32), ('vy', np.float32), ('vz', np.float32),
                ('q', np.int8), ('nhits', np.int32), ('eta', np.float32), ('phi', np.float32)
            ])
        else:
            self.particles = np.zeros(len(particles_raw), dtype=[
                ('particle_id', np.int64), ('pt', np.float32), ('p', np.float32),
                ('px', np.float32), ('py', np.float32), ('pz', np.float32),
                ('vx', np.float32), ('vy', np.float32), ('vz', np.float32),
                ('q', np.int8), ('nhits', np.int32), ('eta', np.float32), ('phi', np.float32)
            ])
            for field in particles_raw.columns:
                if field in self.particles.dtype.names:
                    self.particles[field] = particles_raw[field].values.astype(self.particles.dtype[field])
        
        del hits_raw, particles_raw, truth_raw, cells_raw, truth_dict, hit_id_to_idx
        del charge_sum, charge_count, cell_hit_ids, cell_values, hit_ids

    def _precompute_hit_geometry(self):
        """Векторное вычисление геометрических параметров и length_sq для канонического порядка."""
        x = self.hits['x'].astype(np.float64)
        y = self.hits['y'].astype(np.float64)
        z = self.hits['z'].astype(np.float64)
        
        # геометрические параметры (float32 для экономии памяти)
        self.hits['r'] = np.sqrt(x**2 + y**2, dtype=np.float32)
        self.hits['phi'] = np.arctan2(self.hits['y'], self.hits['x'], dtype=np.float32)
        
        theta = np.arctan2(self.hits['r'], np.abs(z), dtype=np.float32)
        theta = np.clip(theta, 1e-10, np.pi - 1e-10)
        self.hits['eta'] = -np.log(np.tan(theta / 2.0), dtype=np.float32)
        self.hits['eta'] = np.where(np.isfinite(self.hits['eta']), self.hits['eta'], 0.0).astype(np.float32)
        
        self.hits['dist'] = np.sqrt(x**2 + y**2 + z**2, dtype=np.float32)
        
        # length_sq (float64) для точной сортировки и канонического порядка хитов
        self.hits['length_sq'] = x**2 + y**2 + z**2

    def _assign_zone_ids(self):
        """Векторное присвоение zone_id (0-6) на основе координаты Z."""
        # Границы 7 зон по Z (мм) - согласовано с новой архитектурой
        zone_bounds = np.array([
            [-3000, -2200], [-2200, -1700], [-1700, -700], [-700, 400],
            [400, 900], [900, 1700], [1700, 3000]
        ], dtype=np.float32)
        
        z = self.hits['z']
        # Векторное присвоение через broadcast сравнение
        for zone_id in range(7):
            mask = (z >= zone_bounds[zone_id, 0]) & (z <= zone_bounds[zone_id, 1])
            self.hits['zone_id'][mask] = zone_id

    def _init_valid_hits_mask(self):
        """Инициализация булевой маски валидных хитов (≥3 хита на частицу) без использования set."""
        self.valid_hits_mask = np.zeros(len(self.hits), dtype=np.bool_)
        
        if len(self.particles) == 0:
            self.total_valid_hits = 0
            return
        
        # Векторный подсчёт хитов на частицу
        valid_mask = self.hits['particle_id'] > 0
        if not np.any(valid_mask):
            self.total_valid_hits = 0
            return
        
        valid_pids = self.hits['particle_id'][valid_mask]
        unique_pids, counts = np.unique(valid_pids, return_counts=True)
        long_track_pids = unique_pids[counts >= 3]
        
        # Векторная установка маски для валидных частиц
        if len(long_track_pids) > 0:
            pid_mask = np.isin(self.hits['particle_id'], long_track_pids)
            self.valid_hits_mask = valid_mask & pid_mask
        
        self.total_valid_hits = np.count_nonzero(self.valid_hits_mask)

    def _create_vectorized_access(self):
        """Создание плоских numpy-массивов для быстрого доступа к координатам без индексации structured array."""
        # Прямые ссылки на поля structured array (нулевые копии)
        self.x = self.hits['x']
        self.y = self.hits['y']
        self.z = self.hits['z']
        self.r = self.hits['r']
        self.phi = self.hits['phi']
        self.eta = self.hits['eta']
        self.dist = self.hits['dist']
        self.length_sq = self.hits['length_sq']
        self.zone_id = self.hits['zone_id']
        self.hit_ids = self.hits['hit_id']
        self.particle_ids = self.hits['particle_id']
        self.weights = self.hits['weight']
        self.charges = self.hits['charge']

    def _evaluate_event_properties(self):
        """Векторизованная оценка свойств события для статистики."""
        self.event_id = 0
        self.n_particles_total = len(self.particles)
        self.n_hits_total = len(self.hits)
        self.n_valid_hits = int(self.total_valid_hits)
        
        true_hits_mask = self.hits['particle_id'] > 0
        self.n_true_hits = int(np.count_nonzero(true_hits_mask))
        self.n_noise_hits = self.n_hits_total - self.n_true_hits
        
        # Статистика по объёмам
        volume_ids, volume_counts = np.unique(self.hits['volume_id'], return_counts=True)
        self.volume_ids = volume_ids.astype(np.int32)
        self.volume_counts = volume_counts.astype(np.int32)
        self.n_volumes = len(volume_ids)
        
        # Простая эвристика для ложно-истинных треков
        self.n_false_true_tracks = 0
        if self.n_valid_hits >= 3:
            valid_z = self.z[self.valid_hits_mask]
            if len(valid_z) >= 2:
                z_sorted = np.sort(valid_z)
                z_diffs = np.diff(z_sorted)
                sign_changes = np.count_nonzero(np.diff(np.sign(z_diffs)) != 0)
                max_z_gap = np.max(np.abs(z_diffs)) if len(z_diffs) > 0 else 0.0
                if max_z_gap > 2000.0 or sign_changes > 2:
                    self.n_false_true_tracks = 1

    def get_event_statistics(self):
        """Возврат статистики события в виде словаря."""
        return {
            'event_id': self.event_id,
            'n_particles': self.n_particles_total,
            'n_valid_hits': self.n_valid_hits,
            'n_false_true_tracks': self.n_false_true_tracks,
            'n_hits_total': self.n_hits_total,
            'n_true_hits': self.n_true_hits,
            'n_noise_hits': self.n_noise_hits,
            'volume_ids': self.volume_ids,
            'volume_counts': self.volume_counts
        }

    def get_hits_by_zone(self, zone_id):
        """Векторное получение индексов хитов заданной зоны."""
        return np.flatnonzero(self.zone_id == zone_id).astype(np.int32)

    def get_valid_hits_in_zone(self, zone_id):
        """Векторное получение индексов валидных хитов заданной зоны."""
        return np.flatnonzero((self.zone_id == zone_id) & self.valid_hits_mask).astype(np.int32)

    @property
    def n_hits(self):
        """Количество хитов в событии."""
        return len(self.hits)

    @property
    def n_particles(self):
        """Количество частиц в событии."""
        return len(self.particles)

    def get_hit_index_by_id(self, hit_id):
        """Получение индекса хита по hit_id через векторный поиск."""
        idx = np.flatnonzero(self.hit_ids == hit_id)
        return int(idx[0]) if len(idx) > 0 else -1

    def get_particle_index_by_id(self, particle_id):
        """Получение индекса частицы по particle_id через векторный поиск."""
        idx = np.flatnonzero(self.particles['particle_id'] == particle_id)
        return int(idx[0]) if len(idx) > 0 else -1

    def get_hits_by_particle_id(self, particle_id):
        """Получение индексов всех хитов частицы через векторную маску."""
        return np.flatnonzero(self.particle_ids == particle_id).astype(np.int32)

    def get_hits_in_volume_layer(self, volume_id, layer_id):
        """Получение индексов хитов в заданном volume и layer через векторную маску."""
        mask = (self.hits['volume_id'] == volume_id) & (self.hits['layer_id'] == layer_id)
        return np.flatnonzero(mask).astype(np.int32)

#=======================================================================================================================

class Parametric:
    """Основной класс параметрического конвейера трекинга."""

    def __init__(self, event_data, event_id, log_callback):
        """Инициализация конвейера трекинга."""
        self.logger = Logger(log_callback=log_callback, event_id=event_id)
        self.event_id = event_id
        self.data = Data(event_data)
        self.data.event_id = event_id

        _, _, self.truth_raw, _ = event_data
        self.start_time = None

    def start(self):
        """Запуск полного конвейера трекинга с управлением памятью и сбором статистики."""
        try:
            self.start_time = datetime.now()
            self.logger.log("=" * 70)
            self.logger.log(f"Данные события\t|   значение\n"+"_" * 50)

            stats = self.data.get_event_statistics()
            self.logger.log(f"Номер события\t|   {stats['event_id']}")
            self.logger.log(f"Количество частиц\t|   {stats['n_particles']}")
            self.logger.log(f"Ложные треки\t|   {stats['n_false_true_tracks']}")
            self.logger.log(f"Количество хитов\t|   {stats['n_hits_total']}")
            self.logger.log(f"Кол. истинных хитов\t|   {stats['n_true_hits']}")
            self.logger.log(f"Кол. валидных хитов\t|   {stats['n_valid_hits']}")
            self.logger.log(f"Кол. ложных хитов (шум)\t|   {stats['n_noise_hits']}")

            for i in range(self.data.n_volumes):
                self.logger.log(f"Группа детекторов {self.data.volume_ids[i]}\t|   {self.data.volume_counts[i]}")

            self.logger.log("=" * 70)
            self.logger.time_fixing("начало конвейера... ", self.start_time)

            tracking_params = {
                'min_pt': 0.02,
                'max_curvature': 0.1,
                'magnetic_field': 3.8,
                'max_dphi_duplet': 1.5,
                'min_triangle_angle': 140.0,
                'max_triangle_angle': 175.0,
                'eta_window': 0.25,
                'phi_window': 0.15,
                'max_distance_track': 500.0,
                'min_hits_track': 3,
                'kalman_smoothing': 0.3,
                'min_hits_road': 3
            }

            stage_statistics = []

            stage1 = Stage_1(self.data, self.logger)
            candidates = stage1.execute(self.start_time)
            stage1_stats = stage1.get_statistics()
            stage_statistics.extend([stage1_stats['total_duplets'], stage1_stats['total_triplets']])
            del stage1
            gc.collect()
            if candidates is None or len(candidates) == 0:
                raise ValueError("Не найдено кандидатов после этапа 1 (Seed Finding)")
            self.log_candidates_analysis(candidates)
            self.logger.time_fixing("завершён 1 этап... ", self.start_time)

            stage2 = Stage_2(self.data, self.logger, candidates)
            global_candidates = stage2.execute()
            stage_statistics.extend([len(candidates), len(global_candidates)])
            del stage2
            gc.collect()
            if global_candidates is None or len(global_candidates) == 0:
                raise ValueError("Не найдено кандидатов после этапа 2 (Global Hough)")
            self.log_candidates_analysis(global_candidates)
            self.logger.time_fixing("завершён 2 этап... ", self.start_time)

            stage3 = Stage_3(self.data, self.logger, tracking_params)
            roads = stage3.execute(global_candidates)
            stage_statistics.append(len(roads))
            del stage3
            gc.collect()
            if roads is None or len(roads) == 0:
                raise ValueError("Не построено ни одной дорожки после этапа 3 (η-φ Roads)")
            self.logger.time_fixing("завершён 3 этап... ", self.start_time)

            stage4 = Stage_4(self.data, self.logger, tracking_params)
            tracks = stage4.execute(roads)
            stage_statistics.append(len(tracks))
            del stage4
            gc.collect()
            if tracks is None or len(tracks) == 0:
                raise ValueError("Не удалось найти ни одного трека после этапа 4 (Track Following)")
            self.logger.time_fixing("завершён 4 этап... ", self.start_time)

            stage5 = Stage_5(self.data, self.logger, tracking_params)
            resolved_tracks = stage5.execute(tracks)
            stage_statistics.append(len(resolved_tracks))
            del stage5
            gc.collect()
            if resolved_tracks is None or len(resolved_tracks) == 0:
                raise ValueError("Не осталось треков после этапа 5 (Ambiguity Resolution)")
            self.logger.time_fixing("завершён 5 этап... ", self.start_time)

            stage6 = Stage_6(self.data, self.logger, tracking_params)
            final_tracks = stage6.execute(resolved_tracks)
            stage_statistics.append(len(final_tracks))
            del stage6
            gc.collect()
            if final_tracks is None or len(final_tracks) == 0:
                raise ValueError("Не осталось треков после этапа 6 (Final Fit)")
            self.logger.time_fixing("завершён 6 этап... ", self.start_time)

            results_handler = Save(
                self.data, self.logger, self.event_id,
                self.start_time, self.truth_raw, tracking_params
            )
            results_handler.compliance_check(final_tracks)
            self.logger.time_fixing("проверка соответствия завершена... ", self.start_time)

            results_handler.save_results(final_tracks, stage_statistics)

            self.logger.log("=" * 70)
            self.logger.log("ТРЕКИНГ УСПЕШНО ЗАВЕРШЕН!")
            self.logger.log("=" * 70)
            return final_tracks

        except Exception as e:
            error_msg = f"КРИТИЧЕСКАЯ ОШИБКА: {str(e)}"
            self.logger.log(error_msg)
            self.logger.log(traceback.format_exc())

            try:
                backup_handler = Save(
                    self.data, self.logger, self.event_id,
                    self.start_time, self.truth_raw, tracking_params
                )
                backup_handler._save_backup(
                    f"results/event_{self.event_id}_{datetime.now().strftime('%Y-%m-%d_%H.%M')}_error"
                )
            except Exception as backup_err:
                self.logger.log(f"Не удалось сохранить резервные результаты: {str(backup_err)}")

            raise RuntimeError(error_msg) from e
        
    def log_candidates_analysis(self, candidates):
        """анализ уникальных хитов из кандидатов: валидность, соответствие трекам, распределение по зонам и кинематика."""
        if candidates is None or len(candidates) == 0:
            return

        all_hits = np.concatenate([candidates['hit_idx1'], candidates['hit_idx2'], candidates['hit_idx3']])
        unique_hits = np.unique(all_hits)
        in_candidates_mask = np.isin(np.arange(len(self.data.particle_ids)), unique_hits)

        valid_in_candidates = self.data.valid_hits_mask & in_candidates_mask
        noise_in_candidates = (self.data.particle_ids == 0) & in_candidates_mask
        short_in_candidates = (self.data.particle_ids > 0) & (~self.data.valid_hits_mask) & in_candidates_mask

        n_valid = np.count_nonzero(valid_in_candidates)
        n_noise = np.count_nonzero(noise_in_candidates)
        n_short = np.count_nonzero(short_in_candidates)

        self.logger.log(f"уникальных хитов в кандидатах: {len(unique_hits)}")
        self.logger.log(f"  ├─ валидные (≥3 хита/трек): {n_valid} ({n_valid/len(unique_hits)*100:.1f}%)")
        self.logger.log(f"  ├─ шум (particle_id=0): {n_noise} ({n_noise/len(unique_hits)*100:.1f}%)")
        self.logger.log(f"  └─ короткие треки (<3 хита): {n_short} ({n_short/len(unique_hits)*100:.1f}%)")

        # определение последовательности хитов в треках по length_sq для проверки кандидатов
        valid_idx = np.flatnonzero(self.data.valid_hits_mask)
        if len(valid_idx) > 2:
            pids = self.data.particle_ids[valid_idx]
            lsq = self.data.length_sq[valid_idx]
            order = np.lexsort((lsq, pids))
            sorted_idx = valid_idx[order]
            sorted_pids = pids[order]

            boundaries = np.flatnonzero(np.diff(sorted_pids) != 0) + 1
            starts = np.concatenate(([0], boundaries))
            ends = np.concatenate((boundaries, [len(sorted_pids)]))

            pos = np.empty(len(sorted_pids), dtype=np.int32)
            for s, e in zip(starts, ends):
                pos[s:e] = np.arange(e - s)

            hit_pos = np.full(len(self.data.particle_ids), -1, dtype=np.int32)
            hit_pos[sorted_idx] = pos
        else:
            hit_pos = np.full(len(self.data.particle_ids), -1, dtype=np.int32)

        # оценка кандидатов: полные/частичные/невалидные на основе совпадения pid и последовательности
        h1, h2, h3 = candidates['hit_idx1'], candidates['hit_idx2'], candidates['hit_idx3']
        p1, p2, p3 = self.data.particle_ids[h1], self.data.particle_ids[h2], self.data.particle_ids[h3]
        o1, o2, o3 = hit_pos[h1], hit_pos[h2], hit_pos[h3]

        correct_mask = (p1 == p2) & (p2 == p3) & (p1 != 0) & (o2 == o1 + 1) & (o3 == o2 + 1)
        partial_mask = ~correct_mask & (((p1 == p2) & (p1 != 0) & (o2 == o1 + 1)) | ((p2 == p3) & (p2 != 0) & (o3 == o2 + 1)))
        invalid_mask = ~correct_mask & ~partial_mask

        n_correct = np.sum(correct_mask)
        n_partial = np.sum(partial_mask)
        n_invalid = np.sum(invalid_mask)
        total = len(candidates)

        self.logger.log(f"соответствие кандидатов реальным трекам (n={total}):")
        self.logger.log(f"  ├─ полные (3 хита, последовательно): {n_correct} ({n_correct/total*100:.1f}%)")
        self.logger.log(f"  ├─ частичные (2 хита, последовательно): {n_partial} ({n_partial/total*100:.1f}%)")
        self.logger.log(f"  └─ невалидные (шум/обрыв): {n_invalid} ({n_invalid/total*100:.1f}%)")

        # распределение по зонам
        zone_counts = np.zeros(7, dtype=np.int32)
        for z in range(7):
            zone_counts[z] = np.count_nonzero(in_candidates_mask & (self.data.zone_id == z))

        self.logger.log("распределение по зонам:")
        for z in range(7):
            pct = zone_counts[z] / len(unique_hits) * 100 if len(unique_hits) > 0 else 0
            self.logger.log(f"  ├─ зона {z}: {zone_counts[z]} хитов ({pct:.1f}%)")

        valid_hit_indices = np.flatnonzero(valid_in_candidates)
        if len(valid_hit_indices) > 0:
            pt_vals = 1.14 * self.data.r[valid_hit_indices] / 1000.0
            pt_mean, pt_std = np.mean(pt_vals), np.std(pt_vals)
            eta_mean, eta_std = np.mean(self.data.eta[valid_hit_indices]), np.std(self.data.eta[valid_hit_indices])
            phi_mean, phi_std = np.mean(self.data.phi[valid_hit_indices]), np.std(self.data.phi[valid_hit_indices])
        else:
            pt_mean = pt_std = eta_mean = eta_std = phi_mean = phi_std = 0.0

        if len(valid_hit_indices) > 0:
            self.logger.log("кинематика валидных хитов в кандидатах:")
            self.logger.log(f"  ├─ pt: {pt_mean:.3f}±{pt_std:.3f} гэв/c")
            self.logger.log(f"  ├─ η: {eta_mean:.3f}±{eta_std:.3f}")
            self.logger.log(f"  └─ φ: {phi_mean:.3f}±{phi_std:.3f} рад")

        n_candidates = len(candidates)
        score_mean = np.mean(candidates['score']) if n_candidates > 0 else 0.0
        score_std = np.std(candidates['score']) if n_candidates > 0 else 0.0

        self.logger.log(f"качество кандидатов (n={n_candidates}):")
        self.logger.log(f"  ├─ score: {score_mean:.3f}±{score_std:.3f}")
        self.logger.log(f"  └─ триплетов на хит: {3*n_candidates/len(unique_hits):.2f}" if len(unique_hits) > 0 else "  └─ триплетов на хит: 0.00")
        self.logger.log("")

#=======================================================================================================================

@njit(fastmath=True, cache=True)
def _generate_zone_duplets_vectorized(zone_x, zone_y, zone_z, zone_global_idx, max_dist_sq):
    # двухпроходный векторный поиск пар хитов внутри зоны по евклидовому расстоянию
    n = len(zone_global_idx)
    counts = np.zeros(n, dtype=np.int32)
    for i in range(n - 1):
        dx = zone_x[i+1:] - zone_x[i]
        dy = zone_y[i+1:] - zone_y[i]
        dz = zone_z[i+1:] - zone_z[i]
        dist_sq = dx*dx + dy*dy + dz*dz
        counts[i] = np.sum(dist_sq <= max_dist_sq)
        
    total_pairs = np.sum(counts)
    d1 = np.empty(total_pairs, dtype=np.int32)
    d2 = np.empty(total_pairs, dtype=np.int32)
    
    pos = 0
    for i in range(n - 1):
        dx = zone_x[i+1:] - zone_x[i]
        dy = zone_y[i+1:] - zone_y[i]
        dz = zone_z[i+1:] - zone_z[i]
        dist_sq = dx*dx + dy*dy + dz*dz
        mask = dist_sq <= max_dist_sq
        valid_count = np.sum(mask)
        if valid_count == 0: continue
        
        idxs = np.flatnonzero(mask)
        d1[pos:pos+valid_count] = zone_global_idx[i]
        d2[pos:pos+valid_count] = zone_global_idx[i + 1 + idxs]
        pos += valid_count
        
    return d1, d2

@njit(parallel=True, cache=True, fastmath=True)
def _filter_duplets_kernel(h1_src, h1_cnt, h2_tgt, h1_off, x, y, z, r, phi, eta, K_PT,
                           max_z, min_r, max_r, max_dp, max_de, min_pt):
    n_pairs = len(h2_tgt)
    mask = np.zeros(n_pairs, dtype=boolean)
    for s in range(len(h1_src)):
        h1 = h1_src[s]
        x1, y1, z1, r1, ph1, et1 = x[h1], y[h1], z[h1], r[h1], phi[h1], eta[h1]
        for p in range(h1_off[s], h1_off[s+1]):
            h2 = h2_tgt[p]
            z2, r2, ph2, et2 = z[h2], r[h2], phi[h2], eta[h2]
            
            # 1. РАДИАЛЬНАЯ МОНОТОННОСТЬ: h2 строго дальше от оси, чем h1
            # Формирует направленность "от центра к периферии"
            if r2 <= r1: continue
            
            # 2. ПРОДОЛЬНОЕ ОГРАНИЧЕНИЕ: допускает изгиб в центральной зоне (z≈0)
            if np.abs(z2 - z1) > max_z: continue
            
            # 3. РАДИАЛЬНЫЙ ПРИРОСТ: не слишком близко и не слишком далеко
            dr = r2 - r1
            if dr < min_r or dr > max_r: continue
            
            # 4. УГЛОВАЯ СОГЛАСОВАННОСТЬ (dphi)
            dphi = np.abs(ph2 - ph1)
            if dphi > np.pi: dphi = 2.0 * np.pi - dphi
            if dphi > max_dp: continue
            
            # 5. ПСЕВДОРАПИДИТЕТ (deta): согласованность наклона трека
            if np.abs(et2 - et1) > max_de: continue
            
            # 6. ПРЕДВАРИТЕЛЬНАЯ ОЦЕНКА pT: отсекает шумовые "короткие" связи
            r_m = (r1 + r2) * 0.5
            den = 2.0 * max(np.abs(dr * dphi), 1e-10)
            R = (dr**2 + (r_m * dphi)**2) / den
            if K_PT * R < min_pt: continue
            
            mask[p] = True
    return mask

@njit(fastmath=True, cache=True)
def _build_csr_from_filtered_pairs(h1_arr, h2_arr, n_hits):
    # построение направленного csr-графа из отфильтрованных дуплетов
    n = h1_arr.shape[0]
    in_counts = np.zeros(n_hits, dtype=np.int32)
    out_counts = np.zeros(n_hits, dtype=np.int32)
    for i in range(n):
        in_counts[h2_arr[i]] += 1
        out_counts[h1_arr[i]] += 1
        
    in_offsets = np.empty(n_hits + 1, dtype=np.int32)
    out_offsets = np.empty(n_hits + 1, dtype=np.int32)
    in_offsets[0] = out_offsets[0] = 0
    for i in range(n_hits):
        in_offsets[i+1] = in_offsets[i] + in_counts[i]
        out_offsets[i+1] = out_offsets[i] + out_counts[i]

    in_data = np.empty(n, dtype=np.int32)
    out_data = np.empty(n, dtype=np.int32)
    in_pos = in_offsets[:-1].copy()
    out_pos = out_offsets[:-1].copy()

    for i in range(n):
        src, dst = h1_arr[i], h2_arr[i]
        out_data[out_pos[src]] = dst
        out_pos[src] += 1
        in_data[in_pos[dst]] = src
        in_pos[dst] += 1

    return in_data, in_offsets, out_data, out_offsets

@njit(fastmath=True, cache=True)
def _apply_triplet_filter_inline(x1, y1, z1, x2, y2, z2, x3, y3, z3, params, K_PT):
    # инлайн-валидация геометрии и кинематики триплета без промежуточных аллокаций
    v1x, v1y, v1z = x2 - x1, y2 - y1, z2 - z1
    v2x, v2y, v2z = x3 - x2, y3 - y2, z3 - z2
    dot = v1x * v2x + v1y * v2y + v1z * v2z
    cx = v1y * v2z - v1z * v2y
    cy = v1z * v2x - v1x * v2z
    cz = v1x * v2y - v1y * v2x
    cross_norm = np.sqrt(cx * cx + cy * cy + cz * cz)
    angle = np.arctan2(cross_norm, dot)
    if angle < params[0] or angle > params[1]:
        return False

    area_xy = 0.5 * np.abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    if area_xy < 1e-10:
        return False

    sa = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    sb = np.sqrt((x3 - x2)**2 + (y3 - y2)**2)
    sc = np.sqrt((x3 - x1)**2 + (y3 - y1)**2)
    R_trip = (sa * sb * sc) / (4.0 * area_xy)
    if R_trip > params[2]:
        return False

    D_det = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if np.abs(D_det) < 1e-6:
        return False

    Ux = ((x1*x1 + y1*y1) * (y2 - y3) + (x2*x2 + y2*y2) * (y3 - y1) + (x3*x3 + y3*y3) * (y1 - y2)) / D_det
    Uy = ((x1*x1 + y1*y1) * (x3 - x2) + (x2*x2 + y2*y2) * (x1 - x3) + (x3*x3 + y3*y3) * (x2 - x1)) / D_det
    if np.abs(R_trip - np.sqrt(Ux*Ux + Uy*Uy)) > params[3] * (1.0 + np.abs((z1 + z2 + z3) / 3.0) / 3000.0):
        return False

    r1 = np.sqrt((x1 - Ux)**2 + (y1 - Uy)**2)
    r2 = np.sqrt((x2 - Ux)**2 + (y2 - Uy)**2)
    r3 = np.sqrt((x3 - Ux)**2 + (y3 - Uy)**2)
    rm = (r1 + r2 + r3) / 3.0
    if ((r1 - rm)**2 + (r2 - rm)**2 + (r3 - rm)**2) / 3.0 > params[4]**2:
        return False

    pt_val = K_PT * R_trip
    if pt_val < params[5] or (1.0 / max(R_trip, 1e-10)) > params[6]:
        return False

    pt12 = K_PT * sa * 0.5
    pt23 = K_PT * sb * 0.5
    pt_avg = (pt12 + pt23) * 0.5
    pt_cons = np.abs(pt12 - pt23) / pt_avg if pt_avg > 0.01 else 0.0
    if params[7] < pt_cons < params[8]:
        return False

    phi1 = np.arctan2(y1, x1)
    phi3 = np.arctan2(y3, x3)
    dphi_wrap = np.arctan2(np.sin(phi3 - phi1), np.cos(phi3 - phi1))
    if np.abs(z3 - z1) / max(np.abs(dphi_wrap), 0.01) > params[9]:
        return False

    return True

@njit(parallel=True, fastmath=True, cache=True)
def _count_triplets_csr(centers, in_data, in_off, out_data, out_off, x, y, z, length_sq, params, K_PT):
    # параллельный подсчёт валидных триплетов в csr-графе
    n_c = len(centers)
    counts = np.zeros(n_c, dtype=np.int32)
    for idx in prange(n_c):
        c = centers[idx]
        in_s, in_e = in_off[c], in_off[c+1]
        out_s, out_e = out_off[c], out_off[c+1]
        if in_s == in_e or out_s == out_e: continue
        
        lsq_c = length_sq[c]
        local_cnt = 0
        for ii in range(in_s, in_e):
            h1 = in_data[ii]
            if length_sq[h1] >= lsq_c: continue
            for jj in range(out_s, out_e):
                h3 = out_data[jj]
                if length_sq[h3] <= lsq_c: continue
                if _apply_triplet_filter_inline(x[h1], y[h1], z[h1], x[c], y[c], z[c], x[h3], y[h3], z[h3], params, K_PT):
                    local_cnt += 1
        counts[idx] = local_cnt
        
    return np.sum(counts)

@njit(fastmath=True, cache=True)
def _fill_triplets_csr(centers, in_data, in_off, out_data, out_off, x, y, z, length_sq, params, K_PT, out_arr):
    # заполнение массива триплетов, прошедших csr-обход и физическую фильтрацию
    pos = 0
    for c in centers:
        in_s, in_e = in_off[c], in_off[c+1]
        out_s, out_e = out_off[c], out_off[c+1]
        if in_s == in_e or out_s == out_e: continue
        lsq_c = length_sq[c]
        for ii in range(in_s, in_e):
            h1 = in_data[ii]
            if length_sq[h1] >= lsq_c: continue
            for jj in range(out_s, out_e):
                h3 = out_data[jj]
                if length_sq[h3] <= lsq_c: continue
                if _apply_triplet_filter_inline(x[h1], y[h1], z[h1], x[c], y[c], z[c], x[h3], y[h3], z[h3], params, K_PT):
                    out_arr[pos, 0] = h1
                    out_arr[pos, 1] = c
                    out_arr[pos, 2] = h3
                    pos += 1
    return pos

@njit(fastmath=True, cache=True)
def _deduplicate_zone_slice(gh1, gh2, gh3, gscore, prev_start, prev_end, nh1, nh2, nh3, nscore, keep_g, keep_n):
    """Сравнение нового батча зоны с кандидатами предыдущей зоны через хэш-таблицу. Сохраняет кандидат с максимальным score."""
    slice_len = prev_end - prev_start
    if slice_len == 0 or len(nh1) == 0:
        return

    table_size = 1
    while table_size < slice_len * 2:
        table_size <<= 1

    hash_keys = np.zeros(table_size, dtype=np.uint64)
    hash_best_idx = np.full(table_size, -1, dtype=np.int32)
    hash_occupied = np.zeros(table_size, dtype=np.bool_)
    P1, P2, P3 = np.uint64(73856093), np.uint64(19349669), np.uint64(83492791)

    for i in range(prev_start, prev_end):
        key = (np.uint64(gh1[i]) * P1) ^ (np.uint64(gh2[i]) * P2) ^ (np.uint64(gh3[i]) * P3)
        h = key % table_size
        for probe in range(32):
            slot = (h + probe) % table_size
            if not hash_occupied[slot]:
                hash_occupied[slot] = True
                hash_keys[slot] = key
                hash_best_idx[slot] = i
                break
            elif hash_keys[slot] == key:
                if gscore[i] > gscore[hash_best_idx[slot]]:
                    hash_best_idx[slot] = i
                break

    for i in range(len(nh1)):
        key = (np.uint64(nh1[i]) * P1) ^ (np.uint64(nh2[i]) * P2) ^ (np.uint64(nh3[i]) * P3)
        h = key % table_size
        for probe in range(32):
            slot = (h + probe) % table_size
            if not hash_occupied[slot]:
                break
            elif hash_keys[slot] == key:
                old_idx = hash_best_idx[slot]
                if nscore[i] >= gscore[old_idx]:
                    keep_g[old_idx] = False
                    keep_n[i] = True
                else:
                    keep_n[i] = False
                break

# =======================================================================================================================

class Stage_1:
    # этап 1: поиск сидов (дуплеты -> триплеты -> кандидаты)
    def __init__(self, data, logger):
        # инициализация этапа поиска сидов
        self.data = data
        self.logger = logger
        
        # границы 7 зон по оси z, единицы: мм
        self.zone_bounds_min = np.array([-3000.0, -2200.0, -1700.0, -700.0, 400.0, 900.0, 1700.0], dtype=np.float32)
        self.zone_bounds_max = np.array([-1700.0, -900.0, -400.0, 700.0, 1700.0, 2200.0, 3000.0], dtype=np.float32)
        
        # константа преобразования радиуса в поперечный импульс
        self.K_PT = 0.3 * 3.8 / 1000.0
        
        # параметры фильтрации дуплетов (7 значений на зону)
        self.dup_max_dist_sq = np.array([900.0, 800.0, 600.0, 400.0, 600.0, 800.0, 900.0], dtype=np.float32) ** 2
        self.dup_max_z = np.array([800.0, 600.0, 400.0, 300.0, 400.0, 600.0, 800.0], dtype=np.float32)
        self.dup_min_r = np.array([-50.0, -40.0, -15.0, 0.0, -15.0, -40.0, -50.0], dtype=np.float32)
        self.dup_max_r = np.array([250.0, 210.0, 200.0, 200.0, 200.0, 210.0, 250.0], dtype=np.float32)
        self.dup_max_dphi = np.array([0.14, 0.25, 0.30, 0.35, 0.30, 0.22, 0.14], dtype=np.float32)
        self.dup_max_deta = np.array([0.10, 0.15, 0.20, 0.25, 0.20, 0.15, 0.10], dtype=np.float32)
        self.dup_min_pt = np.array([0.03, 0.04, 0.05, 0.06, 0.05, 0.04, 0.03], dtype=np.float32)

        # параметры фильтрации триплетов (10 значений для инлайн-проверки)
        self.trip_min_angle = np.array([0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001], dtype=np.float32)
        self.trip_max_angle = np.array([0.70, 0.65, 0.60, 0.50, 0.60, 0.65, 0.70], dtype=np.float32)
        self.trip_max_radius = np.array([50000.0, 45000.0, 40000.0, 30000.0, 40000.0, 45000.0, 50000.0], dtype=np.float32)
        self.trip_min_pt = np.array([0.15, 0.12, 0.1, 0.08, 0.1, 0.12, 0.15], dtype=np.float32)
        self.trip_max_curvature = np.array([0.020, 0.023, 0.024, 0.025, 0.024, 0.023, 0.020], dtype=np.float32)
        self.trip_max_d0 = np.array([600.0, 400.0, 200.0, 80.0, 200.0, 400.0, 600.0], dtype=np.float32)
        self.trip_max_r_std = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        self.trip_max_pitch = np.array([70000.0, 40000.0, 27000.0, 12000.0, 27000.0, 40000.0, 70000.0], dtype=np.float32)
        self.trip_pt_cons_low = np.array([0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75], dtype=np.float32)
        self.trip_pt_cons_high = np.array([1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75], dtype=np.float32)

        # статистика по каждой зоне
        self.zone_stats = np.zeros(7, dtype=[
            ('hits', np.int32), ('d_created', np.int32), ('d_passed', np.int32),
            ('t_created', np.int32), ('t_passed', np.int32)
        ])

        self.total_candidates = 0

    def execute(self, start_time):
        # основной метод выполнения этапа 1 (последовательная обработка 7 зон)
        self.logger.log("этап 1: поиск сидов...")

        self.logger.log("параметры зон и конвейер:")
        for z in range(7):
            n_hits = int(np.count_nonzero((self.data.z >= self.zone_bounds_min[z]) & (self.data.z <= self.zone_bounds_max[z])))
            expected = n_hits * (n_hits - 1) * (n_hits - 2) // (6*1000)
            self.logger.log(f"зона {z}: {n_hits} хитов | max_dist: {np.sqrt(self.dup_max_dist_sq[z]):.0f} мм | ожид. макс: {expected:,} канд.")
        self.logger.log("")
        for z in range(7):
            self.logger.log(f"Обработка зоны {z}:")
            self._process_zone(z)
            self.logger.log(f"из {self.zone_stats[z]['hits']} хитов → {self.zone_stats[z]['d_created']:,} дуплетов → {self.zone_stats[z]['d_passed']:,} прошло;")
            if self.zone_stats[z]['t_created'] > 0:
                self.logger.log(f"из {self.zone_stats[z]['d_passed']} дуплетов → {self.zone_stats[z]['t_created']:,} триплетов → {self.zone_stats[z]['t_passed']:,} прошло;")
            self.logger.time_fixing(f"завершён цикл зоны {z}", start_time)

        self.logger.log("финализация: объединение и расчёт параметров кандидатов...")
        candidates = self._finalize_candidates()
        self.logger.log(f"итого кандидатов после этапа 1: {len(candidates):,}")
        self.logger.time_fixing(f"завершение первого этапа", start_time)
        
        return candidates

    def _process_zone(self, z):
        # полный цикл обработки одной зоны: хиты -> дуплеты -> триплеты -> накопление
        z_min, z_max = self.zone_bounds_min[z], self.zone_bounds_max[z]
        zone_indices = np.flatnonzero((self.data.z >= z_min) & (self.data.z <= z_max)).astype(np.int32)
        
        self.zone_stats[z]['hits'] = len(zone_indices)
        if len(zone_indices) < 2:
            return

        # 1. генерация дуплетов
        d1, d2 = _generate_zone_duplets_vectorized(
            self.data.x[zone_indices], self.data.y[zone_indices], self.data.z[zone_indices],
            zone_indices, self.dup_max_dist_sq[z]
        )
        self.zone_stats[z]['d_created'] = d1.shape[0]
        if d1.shape[0] == 0: return
        
        # 2. упорядочивание по length_sq и фильтрация дуплетов
        swap = self.data.length_sq[d1] > self.data.length_sq[d2]
        d1[swap], d2[swap] = d2[swap], d1[swap]
        
        dup_mask = np.zeros(d1.shape[0], dtype=np.bool_)
        _filter_duplets_parallel(d1, d2, self.data.z, self.data.r, self.data.phi, self.data.eta,
                                 self.dup_max_z[z], self.dup_min_r[z], self.dup_max_r[z],
                                 self.dup_max_dphi[z], self.dup_max_deta[z], self.dup_min_pt[z],
                                 self.K_PT, dup_mask)
        self.zone_stats[z]['d_passed'] = np.sum(dup_mask)
        if self.zone_stats[z]['d_passed'] == 0: return

        f_d1, f_d2 = d1[dup_mask], d2[dup_mask]
        
        # 3. построение csr-графа из отфильтрованных дуплетов
        in_data, in_off, out_data, out_off = _build_csr_from_filtered_pairs(f_d1, f_d2, len(self.data.x))
        del d1, d2, dup_mask, f_d1, f_d2
        
        # 4. определение центров триплетов и подсчёт
        in_deg = in_off[1:] - in_off[:-1]
        out_deg = out_off[1:] - out_off[:-1]
        centers = np.flatnonzero((in_deg > 0) & (out_deg > 0)).astype(np.int32)
        
        t_created = np.sum(in_deg[centers].astype(np.int64) * out_deg[centers].astype(np.int64))
        self.zone_stats[z]['t_created'] = t_created
        if len(centers) == 0 or t_created == 0:
            del in_data, in_off, out_data, out_off, centers, in_deg, out_deg
            return
        del in_deg, out_deg

        # 5. сбор параметров зоны для инлайн-фильтра триплетов
        t_params = np.array([
            self.trip_min_angle[z], self.trip_max_angle[z],
            self.trip_max_radius[z], self.trip_max_d0[z],
            self.trip_max_r_std[z], self.trip_min_pt[z],
            self.trip_max_curvature[z], self.trip_pt_cons_low[z],
            self.trip_pt_cons_high[z], self.trip_max_pitch[z]
        ], dtype=np.float32)

        # 6. подсчёт валидных триплетов
        t_passed = _count_triplets_csr(
            centers, in_data, in_off, out_data, out_off,
            self.data.x, self.data.y, self.data.z, self.data.length_sq, t_params, self.K_PT
        )
        self.zone_stats[z]['t_passed'] = t_passed
        
        if t_passed == 0:
            del in_data, in_off, out_data, out_off, centers, t_params
            return

        # 7. заполнение массива триплетов и накопление
        t_arr = np.empty((t_passed, 3), dtype=np.int32)
        _fill_triplets_csr(
            centers, in_data, in_off, out_data, out_off,
            self.data.x, self.data.y, self.data.z, self.data.length_sq, t_params, self.K_PT, t_arr
        )
        self.candidates_accumulator.append(t_arr)
        
        del in_data, in_off, out_data, out_off, centers, t_params, t_arr
        gc.collect()

    def _finalize_candidates(self):
        """Пошаговое накопление кандидатов с инкрементальной дедупликацией по зонам."""
        if not self.candidates_accumulator:
            return np.zeros(0, dtype=[
                ('hit_idx1', 'i4'), ('hit_idx2', 'i4'), ('hit_idx3', 'i4'),
                ('zone', 'i1'), ('score', 'f4'), ('phi', 'f4'), 
                ('curvature', 'f4'), ('pt', 'f4'), ('eta', 'f4')
            ])

        g_h1 = g_h2 = g_h3 = g_zone = g_score = None
        g_phi = g_eta = g_curv = g_pt = None
        n_global = 0

        for z_arr in self.candidates_accumulator:
            if len(z_arr) == 0:
                continue
                
            h1, h2, h3 = z_arr[:, 0], z_arr[:, 1], z_arr[:, 2]
            n_batch = len(h1)
            
            zone = self.data.zone_id[h2].astype(np.int8)
            x1, y1, z1 = self.data.x[h1], self.data.y[h1], self.data.z[h1]
            x2, y2, z2 = self.data.x[h2], self.data.y[h2], self.data.z[h2]
            x3, y3, z3 = self.data.x[h3], self.data.y[h3], self.data.z[h3]
             
            v1x, v1y, v1z = x2 - x1, y2 - y1, z2 - z1
            v2x, v2y, v2z = x3 - x2, y3 - y2, z3 - z2
            dir_x, dir_y, dir_z = v1x + v2x, v1y + v2y, v1z + v2z
            norm_dir = np.sqrt(dir_x*dir_x + dir_y*dir_y + dir_z*dir_z)
            norm_dir = np.where(norm_dir == 0.0, 1.0, norm_dir)
            
            phi = np.arctan2(dir_y / norm_dir, dir_x / norm_dir).astype(np.float32)
            dir_z_clipped = np.clip(dir_z / norm_dir, -1.0, 1.0)
            eta = -np.log(np.tan(np.arccos(dir_z_clipped) / 2.0)).astype(np.float32)
            
            area = np.maximum(0.5 * np.abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)), 1e-10)
            sa = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            sb = np.sqrt((x3 - x2)**2 + (y3 - y2)**2)
            sc = np.sqrt((x3 - x1)**2 + (y3 - y1)**2)
            radius = np.maximum((sa * sb * sc) / (4.0 * area), 1e-3)
            
            curv = (1.0 / radius).astype(np.float32)
            pt = (self.K_PT * radius).astype(np.float32)
            
            norm1 = np.sqrt(v1x*v1x + v1y*v1y + v1z*v1z)
            norm2 = np.sqrt(v2x*v2x + v2y*v2y + v2z*v2z)
            cos_angle = np.clip((v1x*v2x + v1y*v2y + v1z*v2z) / (norm1 * norm2), -1.0, 1.0)
            angle_score = np.maximum(0.0, 1.0 - np.abs(180.0 - np.degrees(np.arccos(cos_angle))) / 40.0)
            
            D_det = 2.0 * (x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2))
            D_det = np.where(np.abs(D_det) < 1e-6, 1.0, D_det)
            Ux = ((x1*x1+y1*y1)*(y2-y3) + (x2*x2+y2*y2)*(y3-y1) + (x3*x3+y3*y3)*(y1-y2)) / D_det
            Uy = ((x1*x1+y1*y1)*(x3-x2) + (x2*x2+y2*y2)*(x1-x3) + (x3*x3+y3*y3)*(x2-x1)) / D_det
            d0 = np.sqrt(Ux*Ux + Uy*Uy)
            d0_score = np.clip(1.0 - d0 / (600.0 * (1.0 + np.abs((z1+z2+z3)/3.0) / 3000.0)), 0.0, 1.0)
            
            r1 = np.sqrt((x1-Ux)**2 + (y1-Uy)**2)
            r2 = np.sqrt((x2-Ux)**2 + (y2-Uy)**2)
            r3 = np.sqrt((x3-Ux)**2 + (y3-Uy)**2)
            rm = (r1+r2+r3)/3.0
            r_std = np.sqrt(((r1-rm)**2 + (r2-rm)**2 + (r3-rm)**2)/3.0)
            r_std_score = np.clip(1.0 - r_std / 0.5, 0.0, 1.0)
            
            score = (angle_score * 0.4 + d0_score * 0.3 + r_std_score * 0.3).astype(np.float32)
            
            if g_h1 is None:
                g_h1, g_h2, g_h3 = h1, h2, h3
                g_zone, g_score = zone, score
                g_phi, g_eta, g_curv, g_pt = phi, eta, curv, pt
                n_global = n_batch
                continue
                
            keep_global = np.ones(n_global, dtype=np.bool_)
            keep_batch = np.ones(n_batch, dtype=np.bool_)
            _merge_deduplicate_numba(g_h1, g_h2, g_h3, g_score, h1, h2, h3, score, keep_global, keep_batch)
            
            g_h1 = np.concatenate((g_h1[keep_global], h1[keep_batch]))
            g_h2 = np.concatenate((g_h2[keep_global], h2[keep_batch]))
            g_h3 = np.concatenate((g_h3[keep_global], h3[keep_batch]))
            g_zone = np.concatenate((g_zone[keep_global], zone[keep_batch]))
            g_score = np.concatenate((g_score[keep_global], score[keep_batch]))
            g_phi = np.concatenate((g_phi[keep_global], phi[keep_batch]))
            g_eta = np.concatenate((g_eta[keep_global], eta[keep_batch]))
            g_curv = np.concatenate((g_curv[keep_global], curv[keep_batch]))
            g_pt = np.concatenate((g_pt[keep_global], pt[keep_batch]))
            n_global = len(g_h1)
            
        candidates = np.zeros(n_global, dtype=[
            ('hit_idx1', 'i4'), ('hit_idx2', 'i4'), ('hit_idx3', 'i4'),
            ('zone', 'i1'), ('score', 'f4'), ('phi', 'f4'), 
            ('curvature', 'f4'), ('pt', 'f4'), ('eta', 'f4')
        ])
        candidates['hit_idx1'] = g_h1
        candidates['hit_idx2'] = g_h2
        candidates['hit_idx3'] = g_h3
        candidates['zone'] = g_zone
        candidates['score'] = g_score
        candidates['phi'] = g_phi
        candidates['eta'] = g_eta
        candidates['curvature'] = g_curv
        candidates['pt'] = g_pt
        
        self.candidates_accumulator.clear()
        gc.collect()
        return candidates

    def get_statistics(self):
        # возврат статистики этапа 1 в виде dict для логирования
        return {
            'total_duplets': int(np.sum(self.zone_stats['d_passed'])),
            'total_triplets': int(np.sum(self.zone_stats['t_passed'])),
            'total_candidates': self.total_candidates
        }

#=======================================================================================================================

class Stage_2:
    # этап 2: глобальное преобразование хафа с адаптивным весовым фактором и многоключевой сортировкой
    def __init__(self, data, logger, candidates):
        self.data = data
        self.logger = logger
        self.candidates = candidates
        self.n_input = len(candidates)
        self.fine_bins = np.array([144, 80, 60], dtype=np.int32)
        self.phi_range = (-np.pi, np.pi)
        self.curv_range = (0.0, 0.12)
        self.eta_range = (-4.5, 4.5)
        self.chunk_size = 40_000_000
        self.smooth_sigma = 0.8
        self.max_output_ratio = 0.025
        self.min_output = 150_000
        self.pt_soft_factor = 0.06
        self.fine_edges = [
            np.linspace(self.phi_range[0], self.phi_range[1], self.fine_bins[0] + 1, dtype=np.float32),
            np.linspace(self.curv_range[0], self.curv_range[1], self.fine_bins[1] + 1, dtype=np.float32),
            np.linspace(self.eta_range[0], self.eta_range[1], self.fine_bins[2] + 1, dtype=np.float32)
        ]
        self.hit_pos_arr = None
        if self.n_input == 0:
            raise ValueError("Stage_2: пустой входной массив кандидатов")

    def _prepare_hit_positions(self):
        # предвычисление порядковых номеров хитов в треках для диагностики последовательности
        valid_idx = np.flatnonzero(self.data.valid_hits_mask)
        pids = self.data.particle_ids[valid_idx]
        lsq = self.data.length_sq[valid_idx]
        order = np.lexsort((lsq, pids))
        sorted_idx = valid_idx[order]
        sorted_pids = pids[order]
        boundaries = np.flatnonzero(np.diff(sorted_pids) != 0) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(sorted_pids)]))
        pos = np.empty(len(sorted_pids), dtype=np.int32)
        for s, e in zip(starts, ends):
            pos[s:e] = np.arange(e - s)
        self.hit_pos_arr = np.full(len(self.data.particle_ids), -1, dtype=np.int32)
        self.hit_pos_arr[sorted_idx] = pos

    def _analyze_step(self, cand_indices, step_label, density_vals=None, score_vals=None):
        # диагностика промежуточного состояния: полные/частичные треки, кинематика, скоринг
        if len(cand_indices) == 0:
            return
        h1, h2, h3 = self.candidates['hit_idx1'][cand_indices], self.candidates['hit_idx2'][cand_indices], self.candidates['hit_idx3'][cand_indices]
        p1, p2, p3 = self.data.particle_ids[h1], self.data.particle_ids[h2], self.data.particle_ids[h3]
        o1, o2, o3 = self.hit_pos_arr[h1], self.hit_pos_arr[h2], self.hit_pos_arr[h3]
        full_m = (p1 == p2) & (p2 == p3) & (p1 != 0) & (o2 == o1 + 1) & (o3 == o2 + 1)
        part_m = ~full_m & (((p1 == p2) & (p1 != 0) & (o2 == o1 + 1)) | ((p2 == p3) & (p2 != 0) & (o3 == o2 + 1)))
        n = len(cand_indices)
        self.logger.log(f"[диагностика: {step_label}] полные={np.count_nonzero(full_m):,} ({np.count_nonzero(full_m)/n*100:.1f}%) | частичные={np.count_nonzero(part_m):,} ({np.count_nonzero(part_m)/n*100:.1f}%)")
        valid_mask = full_m | part_m
        if np.any(valid_mask):
            pt_sub = self.candidates['pt'][cand_indices[valid_mask]]
            self.logger.log(f"  pt={pt_sub.mean():.3f}±{pt_sub.std():.3f} | score={self.candidates['score'][cand_indices].mean():.3f}")
            if density_vals is not None:
                d_sub = density_vals[cand_indices]
                if d_sub.std() > 1e-6:
                    self.logger.log(f"  плотность поля: mean={d_sub.mean():.4f} | std={d_sub.std():.4f}")
            if score_vals is not None:
                s_sub = score_vals[cand_indices]
                self.logger.log(f"  итоговый скоринг: mean={s_sub.mean():.4f} | std={s_sub.std():.4f}")

    def execute(self):
        # глобальное картирование -> сглаживание -> адаптивный весовой фактор -> многоключевая сортировка -> отбор
        self.logger.log("этап 2: глобальное преобразование хафа...")
        self.logger.log(f"  входных кандидатов: {self.n_input:,}")
        start_execute = datetime.now()
        self._prepare_hit_positions()

        # накопление точного аккумулятора без весов
        fine_acc = np.zeros((self.fine_bins[0], self.fine_bins[1], self.fine_bins[2]), dtype=np.float32)
        for start in range(0, self.n_input, self.chunk_size):
            end = min(start + self.chunk_size, self.n_input)
            h, _ = np.histogramdd(np.column_stack([self.candidates['phi'][start:end], self.candidates['curvature'][start:end], self.candidates['eta'][start:end]]), bins=self.fine_edges)
            fine_acc += h.astype(np.float32)

        # сглаживание и нормализация плотности к [0, 1]
        smooth_acc = gaussian_filter(fine_acc, sigma=self.smooth_sigma, mode='constant', cval=0.0).astype(np.float32)
        d_min, d_max = smooth_acc.min(), smooth_acc.max()
        norm_density = (smooth_acc - d_min) / (d_max - d_min + 1e-10)
        del fine_acc, smooth_acc

        # маппинг кандидатов в бины и извлечение локальной плотности
        b_phi = np.clip(np.digitize(self.candidates['phi'], self.fine_edges[0]) - 1, 0, self.fine_bins[0] - 1).astype(np.int32)
        b_curv = np.clip(np.digitize(self.candidates['curvature'], self.fine_edges[1]) - 1, 0, self.fine_bins[1] - 1).astype(np.int32)
        b_eta = np.clip(np.digitize(self.candidates['eta'], self.fine_edges[2]) - 1, 0, self.fine_bins[2] - 1).astype(np.int32)
        cand_density = norm_density[b_phi, b_curv, b_eta]
        del norm_density, b_phi, b_curv, b_eta

        all_indices = np.arange(self.n_input, dtype=np.int32)
        self._analyze_step(all_indices, "до_скоринга", cand_density, None)

        # адаптивный весовой фактор: геометрическая база * импульсный вес * плотностный буст
        # буст 1.0-1.6x для разреженных областей, плавное затухание до 1.0x для плотных
        pt = self.candidates['pt']
        orig_score = self.candidates['score']
        pt_weight = pt / (pt + self.pt_soft_factor)
        density_boost = 1.0 + 0.65 * np.exp(-2.8 * cand_density)
        new_scores = (orig_score * pt_weight * density_boost).astype(np.float32)
        del pt, orig_score, pt_weight, density_boost

        self._analyze_step(all_indices, "после_скоринга", cand_density, new_scores)

        # частичная сортировка и выделение верхней доли (2.5%)
        max_keep = max(self.min_output, int(self.n_input * self.max_output_ratio))
        top_pos = np.argpartition(new_scores, -max_keep)[-max_keep:]
        top_scores = new_scores[top_pos]
        top_pts = self.candidates['pt'][top_pos]
        local_order = np.lexsort((-top_pts, -top_scores))
        sorted_indices = top_pos[local_order].astype(np.int32)
        del top_pos, top_scores, top_pts, local_order

        # диагностика после отсечения лимита (передаются полные массивы)
        self._analyze_step(sorted_indices, "после_отбора", cand_density, new_scores)

        # дедупликация по уникальным комбинациям индексов
        final_indices = self._deduplicate_by_hit_combination(sorted_indices)
        del sorted_indices

        # финальная диагностика
        self._analyze_step(final_indices, "после_дедупликации", cand_density, new_scores)

        final_candidates = self.candidates[final_indices]
        n_out = len(final_candidates)
        self.logger.log(f"  итоговый отбор: {n_out:,} из {self.n_input:,} ({n_out/self.n_input*100:.3f}%)")
        self.logger.time_fixing("этап 2 завершён", start_execute)

        del cand_density, new_scores, final_indices, all_indices
        gc.collect()
        return final_candidates

    def _deduplicate_by_hit_combination(self, candidate_indices):
        # удаление дубликатов через битовое кодирование комбинаций индексов
        n_cand = len(candidate_indices)
        if n_cand == 0:
            return np.zeros(0, dtype=np.int32)
        h1 = self.candidates['hit_idx1'][candidate_indices].astype(np.uint64)
        h2 = self.candidates['hit_idx2'][candidate_indices].astype(np.uint64)
        h3 = self.candidates['hit_idx3'][candidate_indices].astype(np.uint64)
        patterns = (h1 << 42) | (h2 << 21) | h3
        unique_mask = np.concatenate(([True], patterns[1:] != patterns[:-1]))
        unique_indices = candidate_indices[unique_mask]
        self.logger.log(f"   уникальных комбинаций после дедупликации: {len(unique_indices):,}")
        return unique_indices

#=======================================================================================================================

class Stage_3:
    """Этап 3: Построение η-φ дорожек с динамическими окнами."""

    def __init__(self, data, logger, tracking_params):
        self.data = data
        self.logger = logger
        self.tracking_params = tracking_params

        # Базовые параметры окон
        self.base_eta_window = tracking_params['eta_window']
        self.base_phi_window = tracking_params['phi_window']
        self.min_hits_road = tracking_params['min_hits_road']

        # Предвычисление структур поиска
        self._precompute_search_structures()

    def _precompute_search_structures(self):
        """Создание оптимизированных структур для поиска хитов в η-φ пространстве."""
        n_hits = len(self.data.hits)

        # Создание структурированного массива для поиска
        self.hit_search_array = np.zeros(n_hits, dtype=[
            ('phi', 'f4'), ('eta', 'f4'), ('z', 'f4'), ('r', 'f4'),
            ('hit_id', 'i4'), ('index', 'i4')
        ])

        self.hit_search_array['phi'] = self.data.hit_phi_array
        self.hit_search_array['eta'] = self.data.hit_eta_array
        self.hit_search_array['z'] = self.data.hit_z_array
        self.hit_search_array['r'] = self.data.hit_r_array
        self.hit_search_array['hit_id'] = self.data.hits['hit_id']
        self.hit_search_array['index'] = np.arange(n_hits)

        # Сортировка по z для бинарного поиска
        sort_indices = np.argsort(self.hit_search_array['z'])
        self.hit_search_array = self.hit_search_array[sort_indices]
        self.hit_z_sorted = self.hit_search_array['z'].copy()

    def execute(self, candidates):
        """Основной метод выполнения этапа 3."""
        self.logger.log("Этап 3: Построение η-φ дорожек...")

        if not candidates:
            self.logger.log("  Нет кандидатов для обработки")
            return []

        roads = []
        batch_size = 1000
        n_batches = (len(candidates) + batch_size - 1) // batch_size

        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(candidates))
            batch_candidates = candidates[start_idx:end_idx]

            batch_roads = self._process_candidate_batch(batch_candidates, start_idx)
            roads.extend(batch_roads)

            self.logger.log(
                f"    Обработано {end_idx:,}/{len(candidates):,} кандидатов, "
                f"построено {len(roads):,} дорожек"
            )

        # Удаление дубликатов
        unique_roads = self._remove_duplicate_roads(roads)
        self.logger.log(f"  Построено уникальных дорожек: {len(unique_roads):,}")

        return unique_roads

    def _calculate_dynamic_windows(self, candidate):
        """Расчёт динамических окон η и φ на основе параметров кандидата."""
        pt = candidate['pt']
        curvature = abs(candidate['curvature'])

        # Коэффициенты адаптации
        pt_factor = max(0.5, min(2.0, 1.0 / max(pt, 0.1)))
        curv_factor = 1.0 + curvature * 10.0

        # Динамические окна
        eta_window = self.base_eta_window * pt_factor * curv_factor
        phi_window = self.base_phi_window * pt_factor * curv_factor

        # Ограничения
        eta_window = min(eta_window, 1.0)
        phi_window = min(phi_window, 0.5)

        # Дополнительное увеличение для низкого pt
        if pt < 0.3:
            eta_window *= 1.5
            phi_window *= 1.5

        return eta_window, phi_window

    def _process_candidate_batch(self, batch_candidates, start_index):
        """Обработка партии кандидатов."""
        batch_roads = []

        for local_idx, candidate in enumerate(batch_candidates):
            idx = start_index + local_idx

            try:
                eta_window, phi_window = self._calculate_dynamic_windows(candidate)
                eta_center = candidate['eta']
                phi_center = candidate['phi']

                hit_indices = self._find_hits_in_window(
                    eta_center, phi_center, eta_window, phi_window
                )

                if len(hit_indices) >= self.min_hits_road:
                    road = self._create_road(
                        candidate, hit_indices, eta_center, phi_center,
                        eta_window, phi_window, idx
                    )
                    batch_roads.append(road)

            except Exception:
                continue

        return batch_roads

    def _find_hits_in_window(self, eta_center, phi_center, eta_window, phi_window):
        """Векторизованный поиск хитов в заданном окне η-φ."""
        # Границы окна
        eta_min = eta_center - eta_window
        eta_max = eta_center + eta_window
        phi_min = phi_center - phi_window
        phi_max = phi_center + phi_window

        # Ограничение поиска по z на основе eta
        z_max_search = min(3000.0, 1000.0 / max(abs(eta_center), 0.1))
        z_min_search = -z_max_search

        # Бинарный поиск по z
        start_idx = np.searchsorted(self.hit_z_sorted, z_min_search, side='left')
        end_idx = np.searchsorted(self.hit_z_sorted, z_max_search, side='right')

        if end_idx <= start_idx:
            return []

        # Подмассив для поиска
        search_slice = self.hit_search_array[start_idx:end_idx]

        # Маска по eta
        eta_mask = (search_slice['eta'] >= eta_min) & (search_slice['eta'] <= eta_max)

        # Маска по phi с учётом цикличности
        if phi_min <= phi_max:
            phi_mask = (search_slice['phi'] >= phi_min) & (search_slice['phi'] <= phi_max)
        else:
            phi_mask = (search_slice['phi'] >= phi_min) | (search_slice['phi'] <= phi_max)

        # Объединённая маска
        mask = eta_mask & phi_mask
        return search_slice['index'][mask].tolist()

    def _create_road(self, candidate, hit_indices, eta_center, phi_center,
                     eta_window, phi_window, index):
        """Создание структуры дорожки."""
        # Получение hit_id и сортировка по z
        hit_ids = self.data.hits['hit_id'][hit_indices].tolist()
        z_coords = self.data.hit_z_array[hit_indices]
        sorted_indices = np.argsort(z_coords)
        sorted_hit_ids = [hit_ids[i] for i in sorted_indices]

        # Средние параметры хитов в дорожке
        if hit_indices:
            road_phi = np.mean(self.data.hit_phi_array[hit_indices])
            road_eta = np.mean(self.data.hit_eta_array[hit_indices])
        else:
            road_phi = phi_center
            road_eta = eta_center

        return {
            'candidate': candidate,
            'hit_ids': sorted_hit_ids,
            'hit_indices': hit_indices,
            'eta_center': eta_center,
            'phi_center': phi_center,
            'eta_range': (eta_center - eta_window, eta_center + eta_window),
            'phi_range': (phi_center - phi_window, phi_center + phi_window),
            'road_phi': road_phi,
            'road_eta': road_eta,
            'n_hits': len(sorted_hit_ids),
            'index': index,
            'pt': candidate['pt'],
            'curvature': candidate['curvature']
        }

    def _remove_duplicate_roads(self, roads):
        """Удаление дублирующихся дорожек."""
        if not roads:
            return []

        # Группировка по первым 3 хитам
        road_groups = {}
        for road in roads:
            key = tuple(sorted(road['hit_ids'][:3])) if len(road['hit_ids']) >= 3 else tuple(sorted(road['hit_ids']))
            road_groups.setdefault(key, []).append(road)

        # Выбор лучшей дорожки из каждой группы
        unique_roads = [
            max(group, key=lambda r: r['n_hits'])
            for group in road_groups.values()
        ]

        # Фильтрация слабых дорожек
        filtered_roads = [
            road for road in unique_roads
            if road['n_hits'] >= max(3, self.min_hits_road - 1)
        ]

        self.logger.log(f"    Удалено {len(roads) - len(filtered_roads)} дубликатов и слабых дорожек")
        return filtered_roads

#=======================================================================================================================

class Stage_4:
    """Этап 4: Продление треков из дорожек с поддержкой множественных гипотез."""

    def __init__(self, data, logger, tracking_params):
        """
        Инициализация этапа продления треков.

        Args:
            data: Объект Data с подготовленными массивами
            logger: Объект Logger для вывода сообщений
            tracking_params: Параметры трекинга
        """
        self.data = data
        self.logger = logger
        self.tracking_params = tracking_params
        self.B_field = np.float32(tracking_params['magnetic_field'])

        # Лимиты длины трека
        self.min_hits_track = int(tracking_params['min_hits_track'])
        self.max_hits_track = 30  # Максимум 30 хитов

        # Параметры продления
        self.max_distance_track = np.float32(tracking_params['max_distance_track'])
        self.min_distance_track = np.float32(10.0)
        self.max_angle_deviation = np.float32(0.5)  # ~30 градусов в радианах
        self.cos_angle_threshold = np.float32(np.cos(self.max_angle_deviation))

        # Предвычисление структур для ускорения
        self._precompute_extension_data()

    def _precompute_extension_data(self):
        """Создание оптимизированных структур для быстрого продления треков."""
        # Плоские массивы для векторного доступа
        self.all_hit_coords = self.data.hit_coordinates.astype('f4')
        self.all_hit_ids = self.data.hits['hit_id'].astype('i4')
        self.all_hit_particle_ids = self.data.hits['particle_id'].astype('i4')
        self.all_hit_charges = self.data.hits['charge'].astype('f4')
        self.all_hit_phis = self.data.hit_phi_array.astype('f4')
        self.all_hit_etas = self.data.hit_eta_array.astype('f4')
        self.all_hit_z = self.data.hit_z_array.astype('f4')
        self.all_hit_r = self.data.hit_r_array.astype('f4')

        # cKDTree для быстрого поиска соседей
        self.global_hits_tree = cKDTree(self.all_hit_coords)

        # Радиусы от центра для быстрой фильтрации
        self.hit_radii_sq = np.sum(self.all_hit_coords ** 2, axis=1, dtype='f4')

        # Индексация для быстрого доступа
        self.hit_id_to_index = self.data.hit_id_to_index

    def execute(self, roads):
        """Основной метод выполнения этапа 4 с поддержкой множественных гипотез."""
        self.logger.log("Этап 4: Продление треков...")

        if not roads:
            self.logger.log("  Нет дорожек для обработки")
            return []

        tracks = []
        processed_roads = 0
        batch_size = 200
        n_batches = (len(roads) + batch_size - 1) // batch_size

        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(roads))
            batch_roads = roads[start_idx:end_idx]

            batch_tracks = self._process_road_batch_vectorized(batch_roads)
            tracks.extend(batch_tracks)
            processed_roads = end_idx

            self.logger.log(
                f"    Обработано {processed_roads:,}/{len(roads):,} дорожек, "
                f"найдено {len(tracks):,} треков"
            )

            # Ограничение для предотвращения чрезмерного роста
            if processed_roads >= 5000:
                self.logger.log("    Достигнут лимит обработки дорожек: 5000")
                break

        self.logger.log(f"  Найдено треков: {len(tracks):,}")

        # Очистка памяти
        del batch_roads, batch_tracks
        gc.collect()

        return tracks

    def _process_road_batch_vectorized(self, batch_roads):
        """Векторизованная обработка партии дорожек с множественными гипотезами."""
        batch_tracks = []

        for road in batch_roads:
            try:
                # Создание нескольких гипотез треков из одной дорожки
                road_tracks = self._generate_multiple_track_hypotheses(road)
                if road_tracks:
                    batch_tracks.extend(road_tracks)
            except Exception:
                continue

        return batch_tracks

    def _generate_multiple_track_hypotheses(self, road):
        """Генерация нескольких гипотез треков из одной дорожки."""
        candidate = road['candidate']
        road_hit_ids = road['hit_ids']
        road_hit_indices = road['hit_indices']

        if len(road_hit_ids) < self.min_hits_track:
            return []

        # Получение координат хитов дорожки
        road_coords = self.all_hit_coords[road_hit_indices].astype('f4')
        road_z = self.all_hit_z[road_hit_indices].astype('f4')

        # Сортировка хитов по z для определения направления
        sorted_order = np.argsort(road_z)
        sorted_hit_ids = [road_hit_ids[i] for i in sorted_order]
        sorted_coords = road_coords[sorted_order]

        # Генерация различных начальных комбинаций (не только первые 3 хита)
        track_hypotheses = []
        n_road_hits = len(sorted_hit_ids)

        # Пробуем разные начальные точки (каждые 2 хита для разнообразия)
        start_positions = range(0, min(n_road_hits - 2, 10), 2)

        for start_idx in start_positions:
            if start_idx + 2 >= n_road_hits:
                break

            # Начальные хиты для этой гипотезы
            seed_indices = list(range(start_idx, min(start_idx + 3, n_road_hits)))
            seed_hit_ids = [sorted_hit_ids[i] for i in seed_indices]
            seed_coords = sorted_coords[seed_indices]

            # Оценка параметров из seed
            seed_params = self._estimate_track_parameters_from_seed_vectorized(seed_coords)

            if seed_params is None:
                continue

            # Доступные хиты для продления (исключая seed)
            available_mask = np.ones(n_road_hits, dtype=bool)
            available_mask[seed_indices] = False
            available_hit_ids = [sorted_hit_ids[i] for i in range(n_road_hits) if available_mask[i]]

            # Продление трека в обе стороны
            extended_hit_ids = self._extend_track_bidirectional_vectorized(
                seed_hit_ids, available_hit_ids, seed_params, sorted_coords, road_z
            )

            # Проверка длины трека
            n_hits = len(extended_hit_ids)
            if n_hits < self.min_hits_track:
                continue
            if n_hits > self.max_hits_track:
                extended_hit_ids = extended_hit_ids[:self.max_hits_track]
                n_hits = self.max_hits_track

            # Физические проверки
            if not self._check_track_physical_validity_vectorized(extended_hit_ids, seed_params):
                continue

            # Точные параметры и качество
            track_params, track_hits = self._calculate_precise_track_parameters_vectorized(extended_hit_ids)

            if track_params is None:
                continue

            quality_score = self._calculate_track_quality_vectorized(extended_hit_ids, track_params, track_hits)

            track_hypotheses.append({
                'hit_ids': extended_hit_ids,
                'hits': track_hits,
                'params': track_params,
                'quality': quality_score,
                'n_hits': n_hits,
                'extended': n_hits > len(seed_hit_ids),
                'seed_hits': len(seed_hit_ids),
                'pt': track_params.get('pt', np.float32(0.0)),
                'eta': track_params.get('eta', np.float32(0.0)),
                'phi': track_params.get('phi', np.float32(0.0)),
                'curvature': track_params.get('curvature', np.float32(0.0)),
                'charge_sign': track_params.get('charge_sign', 0)
            })

        # Выбор лучших гипотез (не более 3 из одной дорожки)
        if track_hypotheses:
            track_hypotheses.sort(key=lambda x: x['quality'], reverse=True)
            return track_hypotheses[:3]

        return []

    def _estimate_track_parameters_from_seed_vectorized(self, seed_coords):
        """Векторизованная оценка параметров трека на основе seed."""
        if len(seed_coords) < 2:
            return None

        # Направление трека
        direction = seed_coords[-1] - seed_coords[0]
        direction_norm = np.linalg.norm(direction, dtype='f4')

        if direction_norm < np.float32(1e-10):
            return None

        direction = direction / direction_norm
        phi = np.arctan2(direction[1], direction[0], dtype='f4')
        theta = np.arccos(np.clip(direction[2], np.float32(-1.0), np.float32(1.0)), dtype='f4')
        eta = np.float32(-np.log(np.tan(theta / np.float32(2.0)))) if np.float32(0.0) < theta < np.pi else np.float32(
            0.0)

        # Оценка кривизны через окружность
        if len(seed_coords) >= 3:
            circle = self._fit_circle_to_points_vectorized(seed_coords[:, :2])
            curvature = np.float32(1.0 / circle['radius']) if circle['radius'] > np.float32(0.0) else np.float32(0.0)
            pt = np.float32(0.3) * self.B_field * circle['radius'] / np.float32(1000.0)

            # Знак заряда по вращению
            v1 = seed_coords[1] - seed_coords[0]
            v2 = seed_coords[2] - seed_coords[1]
            cross_z = v1[0] * v2[1] - v1[1] * v2[0]
            charge_sign = 1 if cross_z > np.float32(0.0) else -1
        else:
            curvature = np.float32(0.0)
            pt = np.float32(10.0)
            charge_sign = 0

        pt = max(pt, self.tracking_params['min_pt'])

        return {
            'mean_point': np.mean(seed_coords, axis=0, dtype='f4'),
            'direction': direction,
            'phi': phi,
            'theta': theta,
            'eta': eta,
            'curvature': curvature,
            'pt': pt,
            'charge_sign': charge_sign,
            'seed_points': seed_coords
        }

    def _fit_circle_to_points_vectorized(self, points_xy):
        """Векторизованная аппроксимация окружности для точек в XY."""
        n = len(points_xy)
        if n < 3:
            return {'center': np.array([np.float32(0.0), np.float32(0.0)], dtype='f4'), 'radius': np.float32(0.0)}

        x = points_xy[:, 0].astype('f4')
        y = points_xy[:, 1].astype('f4')

        A = np.column_stack([np.float32(2.0) * x, np.float32(2.0) * y, np.ones(n, dtype='f4')]).astype('f4')
        b = (x ** 2 + y ** 2).astype('f4')

        try:
            params, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            x0, y0 = params[0], params[1]
            radius = np.sqrt(x0 ** 2 + y0 ** 2 + params[2], dtype='f4')
            return {'center': np.array([x0, y0], dtype='f4'), 'radius': float(radius)}
        except Exception:
            center = np.mean(points_xy, axis=0, dtype='f4')
            distances = np.sqrt(np.sum((points_xy - center) ** 2, axis=1, dtype='f4'))
            radius = np.mean(distances, dtype='f4')
            return {'center': center.astype('f4'), 'radius': float(radius)}

    def _extend_track_bidirectional_vectorized(self, seed_hit_ids, available_hit_ids, seed_params, road_coords, road_z):
        """Векторизованное продление трека в обе стороны."""
        # Определение направления продления по z
        z_coords = road_z[:len(seed_hit_ids)]
        mean_z = np.mean(z_coords, dtype='f4')
        z_direction_sign = np.float32(np.sign(seed_params['direction'][2]))

        if abs(mean_z) < np.float32(100.0):
            extension_z_sign = z_direction_sign if abs(z_direction_sign) > np.float32(0.1) else np.float32(1.0)
        else:
            extension_z_sign = np.float32(np.sign(mean_z))

        # Продление вперёд
        forward_hits = self._extend_track_direction_vectorized(
            seed_hit_ids, available_hit_ids, seed_params, extension_z_sign, forward=True
        )

        # Продление назад
        backward_hits = []
        if np.any(z_coords * extension_z_sign < np.float32(0.0)):
            backward_hits = self._extend_track_direction_vectorized(
                seed_hit_ids, available_hit_ids, seed_params, -extension_z_sign, forward=False
            )

        # Объединение и сортировка по z
        all_hit_ids = backward_hits + list(seed_hit_ids) + forward_hits

        # Удаление дубликатов с сохранением порядка
        unique_hit_ids = list(dict.fromkeys(all_hit_ids))

        if unique_hit_ids:
            indices = [self.hit_id_to_index[hid] for hid in unique_hit_ids if hid in self.hit_id_to_index]
            if indices:
                z_coords_all = self.all_hit_z[indices].astype('f4')
                sorted_indices = np.argsort(z_coords_all)
                unique_hit_ids = [unique_hit_ids[i] for i in sorted_indices]

        return unique_hit_ids

    def _extend_track_direction_vectorized(self, seed_hit_ids, available_hit_ids, seed_params, z_sign, forward=True):
        """Векторизованное продление в заданном направлении."""
        if not available_hit_ids or len(seed_hit_ids) >= self.max_hits_track:
            return []

        # Выбор последнего хита в направлении продления
        if (forward and z_sign > np.float32(0.0)) or (not forward and z_sign < np.float32(0.0)):
            last_hit_id = seed_hit_ids[-1]
        else:
            last_hit_id = seed_hit_ids[0]

        last_idx = self.hit_id_to_index[last_hit_id]
        last_coords = self.all_hit_coords[last_idx].astype('f4')

        # Фильтрация доступных хитов через numpy-маски
        avail_indices = np.array(
            [self.hit_id_to_index[hid] for hid in available_hit_ids if hid in self.hit_id_to_index],
            dtype='i4'
        )

        if len(avail_indices) == 0:
            return []

        avail_coords = self.all_hit_coords[avail_indices].astype('f4')
        distances_sq = np.sum((avail_coords - last_coords) ** 2, axis=1, dtype='f4')
        distances = np.sqrt(distances_sq, dtype='f4')

        # Маски фильтрации
        valid_mask = (
                (distances <= self.max_distance_track) &
                (distances >= self.min_distance_track)
        )

        # Направление по z
        avail_z = self.all_hit_z[avail_indices].astype('f4')
        if forward:
            if z_sign > np.float32(0.0):
                valid_mask &= (avail_z > last_coords[2])
            else:
                valid_mask &= (avail_z < last_coords[2])
        else:
            if z_sign > np.float32(0.0):
                valid_mask &= (avail_z < last_coords[2])
            else:
                valid_mask &= (avail_z > last_coords[2])

        # Угловая фильтрация через скалярное произведение
        if seed_params['direction'] is not None and np.any(valid_mask):
            vecs = avail_coords[valid_mask] - last_coords
            norms = np.linalg.norm(vecs, axis=1, dtype='f4')
            valid_norm = norms > np.float32(1e-10)

            if np.any(valid_norm):
                vecs_normalized = vecs.copy()
                vecs_normalized[valid_norm] /= norms[valid_norm, np.newaxis]
                cos_angles = np.dot(vecs_normalized, seed_params['direction']).astype('f4')

                angle_mask = np.zeros_like(valid_mask)
                angle_mask_indices = np.where(valid_mask)[0]
                angle_mask[angle_mask_indices[valid_norm]] = cos_angles > self.cos_angle_threshold
                valid_mask &= angle_mask

        valid_indices = avail_indices[valid_mask]

        if len(valid_indices) == 0:
            return []

        # Выбор ближайшего хита
        valid_distances = distances[valid_mask]
        nearest_local_idx = np.argmin(valid_distances)
        nearest_idx = valid_indices[nearest_local_idx]
        nearest_hit_id = int(self.all_hit_ids[nearest_idx])

        # Рекурсия с ограничением глубины
        new_available = [hid for hid in available_hit_ids if hid != nearest_hit_id]
        further_hits = self._extend_track_direction_vectorized(
            [nearest_hit_id], new_available, seed_params, z_sign, forward
        )

        return [nearest_hit_id] + further_hits

    def _check_track_physical_validity_vectorized(self, hit_ids, seed_params):
        """Векторизованная проверка физической корректности трека."""
        indices = [self.hit_id_to_index[hid] for hid in hit_ids if hid in self.hit_id_to_index]

        if not indices:
            return False

        coords = self.all_hit_coords[indices].astype('f4')

        # Проверка связи с центром события
        distances_to_center_sq = np.sum(coords ** 2, axis=1, dtype='f4')
        min_distance = np.sqrt(np.min(distances_to_center_sq, dtype='f4'), dtype='f4')

        if min_distance > np.float32(500.0):
            mean_point = np.mean(coords, axis=0, dtype='f4')
            mean_norm = np.linalg.norm(mean_point, dtype='f4')
            if mean_norm > np.float32(0.0):
                dir_from_center = mean_point / mean_norm
                cos_angle = np.dot(dir_from_center, seed_params['direction'].astype('f4'))
                if cos_angle < np.float32(0.7):
                    return False

        # Проверка монотонности по z
        if len(coords) >= 3:
            z_coords = coords[:, 2].astype('f4')
            z_diff = np.diff(z_coords, dtype='f4')
            pos_count = np.sum(z_diff > np.float32(0.0))
            neg_count = np.sum(z_diff < np.float32(0.0))

            if pos_count > np.float32(0.0) and neg_count > np.float32(0.0):
                if abs(pos_count - neg_count) > np.float32(3.0):
                    return False

        # Проверка резких изгибов
        if len(coords) >= 4:
            vectors = coords[1:] - coords[:-1]
            norms = np.linalg.norm(vectors, axis=1, dtype='f4')
            valid = norms > np.float32(1e-10)

            if np.any(valid):
                vectors_normalized = vectors.copy()
                vectors_normalized[valid] /= norms[valid, np.newaxis]

                if len(vectors_normalized) >= 2:
                    cos_angles = np.sum(vectors_normalized[1:] * vectors_normalized[:-1], axis=1, dtype='f4')
                    cos_angles = np.clip(cos_angles, np.float32(-1.0), np.float32(1.0), dtype='f4')
                    angles = np.arccos(cos_angles, dtype='f4')

                    if np.any(angles > self.max_angle_deviation):
                        return False

        return True

    def _calculate_precise_track_parameters_vectorized(self, hit_ids):
        """Векторизованное точное вычисление параметров трека."""
        indices = [self.hit_id_to_index[hid] for hid in hit_ids if hid in self.hit_id_to_index]

        if not indices:
            return self._create_default_params(), []

        coords = self.all_hit_coords[indices].astype('f4')
        n_points = len(coords)

        try:
            # Главное направление через ковариационную матрицу
            centered = coords - np.mean(coords, axis=0, dtype='f4')
            cov_matrix = np.cov(centered.T, dtype='f4')

            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
            direction = eigenvectors[:, np.argmax(eigenvalues)].astype('f4')
            direction = direction / np.linalg.norm(direction, dtype='f4')

            phi = np.arctan2(direction[1], direction[0], dtype='f4')
            theta = np.arccos(np.clip(direction[2], np.float32(-1.0), np.float32(1.0)), dtype='f4')
            eta = np.float32(-np.log(np.tan(theta / np.float32(2.0)))) if np.float32(
                0.0) < theta < np.pi else np.float32(0.0)

            # Кривизна через окружность
            if n_points >= 3:
                circle = self._fit_circle_to_points_vectorized(coords[:, :2])
                radius_m = circle['radius'] / np.float32(1000.0)
                pt = np.float32(0.3) * self.B_field * radius_m if radius_m > np.float32(0.0) else np.float32(100.0)
                curvature = np.float32(1.0 / (radius_m * np.float32(1000.0))) if radius_m > np.float32(
                    0.0) else np.float32(0.0)

                v1 = coords[1] - coords[0]
                v2 = coords[2] - coords[1]
                cross_z = v1[0] * v2[1] - v1[1] * v2[0]
                charge_sign = 1 if cross_z > np.float32(0.0) else -1
            else:
                pt, curvature, charge_sign = np.float32(10.0), np.float32(0.0), 0

            # Хи-квадрат
            chi2 = np.float32(0.0)
            if n_points >= 3:
                z = coords[:, 2].astype('f4')
                x = coords[:, 0].astype('f4')
                y = coords[:, 1].astype('f4')
                A = np.vstack([z, np.ones(n_points, dtype='f4')]).T.astype('f4')

                try:
                    params_x, residuals_x, _, _ = np.linalg.lstsq(A, x, rcond=None)
                    params_y, residuals_y, _, _ = np.linalg.lstsq(A, y, rcond=None)
                    chi2 = (np.sum(residuals_x) + np.sum(residuals_y)) / max(1, n_points - 4)
                except Exception:
                    chi2 = np.float32(0.0)

            params = {
                'phi': float(phi), 'eta': float(eta), 'pt': max(self.tracking_params['min_pt'], float(pt)),
                'curvature': float(curvature), 'charge_sign': charge_sign, 'chi2': float(chi2),
                'theta': float(theta), 'direction': direction.tolist(),
                'mean_point': np.mean(coords, axis=0, dtype='f4').tolist(), 'n_points': n_points
            }

            # Данные хитов трека
            track_hits = [{
                'hit_id': int(self.all_hit_ids[i]),
                'x': float(coords[j, 0]), 'y': float(coords[j, 1]), 'z': float(coords[j, 2]),
                'charge': float(self.all_hit_charges[i]),
                'particle_id': int(self.all_hit_particle_ids[i]),
                'phi': float(self.all_hit_phis[i]), 'eta': float(self.all_hit_etas[i])
            } for j, i in enumerate(indices)]

            return params, track_hits

        except Exception:
            return self._create_default_params(), []

    def _create_default_params(self):
        """Создание параметров по умолчанию при ошибке."""
        return {
            'phi': np.float32(0.0), 'eta': np.float32(0.0), 'pt': self.tracking_params['min_pt'],
            'curvature': np.float32(0.0), 'charge_sign': 0, 'chi2': np.float32(0.0),
            'theta': np.float32(0.0), 'direction': [np.float32(0.0), np.float32(0.0), np.float32(1.0)],
            'mean_point': [np.float32(0.0), np.float32(0.0), np.float32(0.0)], 'n_points': 0
        }

    def _calculate_track_quality_vectorized(self, hit_ids, track_params, track_hits):
        """Векторизованная оценка качества трека."""
        n_hits = len(hit_ids)
        quality = min(np.float32(0.5), n_hits * np.float32(0.05))
        quality += min(np.float32(0.3), track_params['pt'] / np.float32(50.0))

        if track_params.get('chi2', np.float32(0.0)) > np.float32(0.0):
            quality += max(np.float32(0.0),
                           np.float32(0.2) - min(np.float32(0.2), track_params['chi2'] / np.float32(50.0)))

        # Однородность зарядов
        charges = np.array([h['charge'] for h in track_hits if h.get('charge', np.float32(0.0)) > np.float32(0.0)],
                           dtype='f4')
        if len(charges) >= 2:
            mean_charge = np.mean(charges, dtype='f4')
            if mean_charge > np.float32(0.0):
                cv = np.std(charges, dtype='f4') / mean_charge
                quality += max(np.float32(0.0), np.float32(0.1) - min(np.float32(0.1), cv / np.float32(2.0)))

        # Чистота по частицам
        particle_ids = np.array([h['particle_id'] for h in track_hits if h.get('particle_id', 0) > 0], dtype='i4')
        if len(particle_ids) > 0:
            unique_pids, counts = np.unique(particle_ids, return_counts=True)
            purity = np.max(counts) / n_hits
            quality += min(np.float32(0.3), purity * np.float32(0.3))

        return float(max(np.float32(0.0), min(np.float32(1.0), quality)))

#=======================================================================================================================

class Stage_5:
    """Этап 5: Разрешение неоднозначностей с двухфазным анализом конфликтов."""

    def __init__(self, data, logger, tracking_params):
        """
        Инициализация этапа разрешения конфликтов.

        Args:
            data: Объект Data с подготовленными массивами
            logger: Объект Logger для вывода сообщений
            tracking_params: Параметры трекинга
        """
        self.data = data
        self.logger = logger
        self.tracking_params = tracking_params

        # Параметры разрешения конфликтов
        self.min_hits_track = int(tracking_params['min_hits_track'])
        self.conflict_threshold = np.float32(0.3)  # Порог перекрытия хитов
        self.score_weight_hits = np.float32(0.4)
        self.score_weight_quality = np.float32(0.3)
        self.score_weight_pt = np.float32(0.2)
        self.score_weight_length = np.float32(0.1)

    def execute(self, tracks):
        """Основной метод выполнения этапа 5 с двухфазным анализом."""
        self.logger.log("Этап 5: Разрешение неоднозначностей...")

        if not tracks:
            self.logger.log("  Нет треков для обработки")
            return []

        # Фаза 1: Локальный анализ конфликтов на уровне хитов
        self.logger.log("  Фаза 1: Локальный анализ конфликтов...")
        hit_usage, conflict_matrix, track_scores = self._analyze_local_conflicts_vectorized(tracks)

        if conflict_matrix is None or conflict_matrix.shape[0] == 0:
            self.logger.log("  Конфликтов не обнаружено, возвращаем все треки")
            return tracks

        # Фаза 2: Глобальное разрешение конфликтов
        self.logger.log("  Фаза 2: Глобальное разрешение конфликтов...")
        resolved_indices = self._resolve_conflicts_global_vectorized(
            conflict_matrix, track_scores, hit_usage
        )

        # Формирование итогового списка треков
        final_tracks = [tracks[i] for i in resolved_indices]

        self.logger.log(
            f"  Итоговое количество треков: {len(final_tracks):,} "
            f"(из {len(tracks):,}, удалено {len(tracks) - len(final_tracks):,})"
        )

        # Очистка памяти
        del hit_usage, conflict_matrix, track_scores, resolved_indices
        gc.collect()

        return final_tracks

    def _analyze_local_conflicts_vectorized(self, tracks):
        """Векторизованный локальный анализ конфликтов на уровне хитов."""
        n_tracks = len(tracks)

        # Подготовка данных треков в numpy-массивы
        track_data = self._prepare_track_data_vectorized(tracks)

        if track_data is None or len(track_data) == 0:
            return None, None, None

        # Построение матрицы использования хитов (hit_id -> track_indices)
        hit_to_tracks = self._build_hit_usage_matrix_vectorized(track_data)

        # Выявление конфликтующих хитов (используются >1 треком)
        conflict_hits_mask = np.array([len(tracks) > 1 for tracks in hit_to_tracks.values()], dtype=bool)
        conflict_hit_ids = [hid for hid, is_conflict in zip(hit_to_tracks.keys(), conflict_hits_mask) if is_conflict]

        if not conflict_hit_ids:
            self.logger.log("    Конфликтующие хиты не найдены")
            return hit_to_tracks, None, track_data['scores']

        # Построение матрицы конфликтов между треками
        conflict_matrix = self._build_conflict_matrix_vectorized(
            track_data, hit_to_tracks, conflict_hit_ids
        )

        # Вычисление локальных оценок для каждого трека
        track_data['scores'] = self._calculate_track_scores_vectorized(track_data, conflict_matrix)

        self.logger.log(
            f"    Найдено {len(conflict_hit_ids):,} конфликтующих хитов, "
            f"матрица конфликтов: {conflict_matrix.shape[0]}x{conflict_matrix.shape[1]}"
        )

        return hit_to_tracks, conflict_matrix, track_data['scores']

    def _prepare_track_data_vectorized(self, tracks):
        """Векторизованная подготовка данных треков."""
        n_tracks = len(tracks)

        track_array = np.zeros(n_tracks, dtype=[
            ('n_hits', 'i4'),
            ('pt', 'f4'),
            ('quality', 'f4'),
            ('z_length', 'f4'),
            ('score', 'f4'),
            ('valid', 'b1'),
            ('original_index', 'i4')
        ])

        valid_mask = np.zeros(n_tracks, dtype=bool)
        hit_ids_list = []

        for idx, track in enumerate(tracks):
            hit_ids = track.get('hit_ids', [])
            n_hits = len(hit_ids)

            if n_hits < self.min_hits_track:
                continue

            params = track.get('params', {})
            quality = track.get('quality', np.float32(0.0))
            pt = params.get('pt', np.float32(0.0))

            # Вычисление длины по z
            hits = track.get('hits', [])
            if hits:
                z_coords = np.array([h.get('z', np.float32(0.0)) for h in hits], dtype='f4')
                z_length = np.float32(np.max(z_coords) - np.min(z_coords)) if len(z_coords) > 0 else np.float32(0.0)
            else:
                z_length = np.float32(0.0)

            track_array[idx]['n_hits'] = np.int32(n_hits)
            track_array[idx]['pt'] = np.float32(pt)
            track_array[idx]['quality'] = np.float32(quality)
            track_array[idx]['z_length'] = z_length
            track_array[idx]['original_index'] = np.int32(idx)
            track_array[idx]['valid'] = True
            valid_mask[idx] = True

            hit_ids_list.append(set(hit_ids))

        n_valid = np.count_nonzero(valid_mask)

        if n_valid == 0:
            return None

        track_array = track_array[valid_mask]
        hit_ids_list = [hit_ids_list[i] for i in range(n_tracks) if valid_mask[i]]

        # Вычисление базовых оценок
        track_array['score'] = self._compute_base_scores_vectorized(track_array)

        return {
            'array': track_array,
            'hit_ids': hit_ids_list,
            'scores': track_array['score'].copy()
        }

    def _compute_base_scores_vectorized(self, track_array):
        """Векторизованное вычисление базовых оценок треков."""
        n_tracks = len(track_array)
        scores = np.zeros(n_tracks, dtype='f4')

        # Нормализация параметров
        n_hits = track_array['n_hits'].astype('f4')
        pt = track_array['pt'].astype('f4')
        quality = track_array['quality'].astype('f4')
        z_length = track_array['z_length'].astype('f4')

        # Нормализация по максимуму
        n_hits_max = np.max(n_hits) if np.any(n_hits > 0) else np.float32(1.0)
        pt_max = np.max(pt) if np.any(pt > 0) else np.float32(1.0)
        z_length_max = np.max(z_length) if np.any(z_length > 0) else np.float32(1.0)

        # Взвешенная оценка
        scores += self.score_weight_hits * (n_hits / n_hits_max)
        scores += self.score_weight_pt * (pt / pt_max)
        scores += self.score_weight_quality * quality
        scores += self.score_weight_length * (z_length / z_length_max)

        # Ограничение диапазона
        scores = np.clip(scores, np.float32(0.0), np.float32(1.0))

        return scores

    def _build_hit_usage_matrix_vectorized(self, track_data):
        """Построение матрицы использования хитов треками."""
        hit_to_tracks = {}

        for track_idx, hit_ids in enumerate(track_data['hit_ids']):
            for hit_id in hit_ids:
                if hit_id not in hit_to_tracks:
                    hit_to_tracks[hit_id] = []
                hit_to_tracks[hit_id].append(track_idx)

        return hit_to_tracks

    def _build_conflict_matrix_vectorized(self, track_data, hit_to_tracks, conflict_hit_ids):
        """Векторизованное построение матрицы конфликтов между треками."""
        n_tracks = len(track_data['hit_ids'])

        # Разреженная матрица конфликтов (количество общих хитов)
        conflict_counts = np.zeros((n_tracks, n_tracks), dtype=np.int32)

        for hit_id in conflict_hit_ids:
            track_indices = hit_to_tracks.get(hit_id, [])
            if len(track_indices) < 2:
                continue

            # Увеличиваем счётчик конфликтов для всех пар треков
            for i in range(len(track_indices)):
                for j in range(i + 1, len(track_indices)):
                    ti, tj = track_indices[i], track_indices[j]
                    conflict_counts[ti, tj] += 1
                    conflict_counts[tj, ti] += 1

        # Преобразование в булеву матрицу конфликтов (порог перекрытия)
        n_hits_array = np.array([len(hids) for hids in track_data['hit_ids']], dtype='f4')

        # Нормализованное перекрытие
        overlap_matrix = conflict_counts.astype('f4') / np.maximum(
            n_hits_array[:, np.newaxis], n_hits_array[np.newaxis, :]
        )

        conflict_matrix = overlap_matrix >= self.conflict_threshold

        # Удаление диагонали
        np.fill_diagonal(conflict_matrix, False)

        return conflict_matrix

    def _calculate_track_scores_vectorized(self, track_data, conflict_matrix):
        """Вычисление итоговых оценок с учётом конфликтов."""
        base_scores = track_data['scores'].copy()
        n_tracks = len(base_scores)

        # Подсчёт количества конфликтов для каждого трека
        conflict_counts = np.sum(conflict_matrix, axis=1).astype('f4')

        # Штраф за конфликты
        conflict_penalty = np.clip(conflict_counts / np.float32(10.0), np.float32(0.0), np.float32(0.5))

        # Локальная оценка худшего конфликта
        worst_conflict_scores = np.zeros(n_tracks, dtype='f4')

        for i in range(n_tracks):
            conflict_indices = np.where(conflict_matrix[i])[0]
            if len(conflict_indices) > 0:
                competitor_scores = base_scores[conflict_indices]
                worst_conflict_scores[i] = np.max(competitor_scores)

        # Итоговая оценка: базовая - штраф + преимущество над конкурентами
        final_scores = base_scores - conflict_penalty
        advantage_mask = base_scores > worst_conflict_scores
        final_scores[advantage_mask] += np.float32(0.1)

        return np.clip(final_scores, np.float32(0.0), np.float32(1.0))

    def _resolve_conflicts_global_vectorized(self, conflict_matrix, track_scores, hit_usage):
        """Глобальное разрешение конфликтов с приоритизацией."""
        n_tracks = len(track_scores)
        resolved = np.zeros(n_tracks, dtype=bool)
        eliminated = np.zeros(n_tracks, dtype=bool)

        # Сортировка треков по количеству конфликтов (от простых к сложным)
        conflict_counts = np.sum(conflict_matrix, axis=1)
        sort_order = np.argsort(conflict_counts)

        # Группировка конфликтов по сложности
        simple_conflicts = sort_order[conflict_counts[sort_order] <= 2]
        medium_conflicts = sort_order[(conflict_counts[sort_order] > 2) & (conflict_counts[sort_order] <= 5)]
        complex_conflicts = sort_order[conflict_counts[sort_order] > 5]

        # Разрешение простых конфликтов (1-2 конфликта)
        resolved_simple = self._resolve_simple_conflicts_vectorized(
            simple_conflicts, conflict_matrix, track_scores, resolved, eliminated
        )
        resolved[resolved_simple] = True

        # Разрешение средних конфликтов (3-5 конфликтов)
        resolved_medium = self._resolve_medium_conflicts_vectorized(
            medium_conflicts, conflict_matrix, track_scores, resolved, eliminated
        )
        resolved[resolved_medium] = True

        # Разрешение сложных конфликтов (6+ конфликтов)
        resolved_complex = self._resolve_complex_conflicts_vectorized(
            complex_conflicts, conflict_matrix, track_scores, resolved, eliminated
        )
        resolved[resolved_complex] = True

        # Добавление треков без конфликтов
        no_conflict_mask = conflict_counts == 0
        resolved[no_conflict_mask] = True

        return np.where(resolved)[0].tolist()

    def _resolve_simple_conflicts_vectorized(self, track_indices, conflict_matrix, track_scores, resolved, eliminated):
        """Разрешение простых конфликтов (1-2 конфликта)."""
        if len(track_indices) == 0:
            return np.array([], dtype=np.int32)

        resolved_mask = np.zeros(len(track_indices), dtype=bool)

        for i, track_idx in enumerate(track_indices):
            if eliminated[track_idx] or resolved[track_idx]:
                continue

            # Поиск активных конкурентов
            competitors = np.where(conflict_matrix[track_idx])[0]
            active_competitors = competitors[~eliminated[competitors] & ~resolved[competitors]]

            if len(active_competitors) == 0:
                resolved_mask[i] = True
                continue

            if len(active_competitors) == 1:
                # Прямое сравнение двух треков
                competitor_idx = active_competitors[0]
                if track_scores[track_idx] >= track_scores[competitor_idx]:
                    resolved_mask[i] = True
                    eliminated[competitor_idx] = True
                else:
                    eliminated[track_idx] = True
            else:
                # Сравнение с лучшим из конкурентов
                best_competitor_score = np.max(track_scores[active_competitors])
                if track_scores[track_idx] >= best_competitor_score * np.float32(1.1):
                    resolved_mask[i] = True
                    eliminated[active_competitors] = True
                else:
                    eliminated[track_idx] = True

        return track_indices[resolved_mask]

    def _resolve_medium_conflicts_vectorized(self, track_indices, conflict_matrix, track_scores, resolved, eliminated):
        """Разрешение средних конфликтов (3-5 конфликтов)."""
        if len(track_indices) == 0:
            return np.array([], dtype=np.int32)

        resolved_mask = np.zeros(len(track_indices), dtype=bool)

        for i, track_idx in enumerate(track_indices):
            if eliminated[track_idx] or resolved[track_idx]:
                continue

            # Поиск активных конкурентов
            competitors = np.where(conflict_matrix[track_idx])[0]
            active_competitors = competitors[~eliminated[competitors] & ~resolved[competitors]]

            if len(active_competitors) == 0:
                resolved_mask[i] = True
                continue

            # Групповое разрешение: выбираем лучший трек из группы
            group_indices = np.concatenate([[track_idx], active_competitors])
            group_scores = track_scores[group_indices]
            best_local_idx = np.argmax(group_scores)
            best_track_idx = group_indices[best_local_idx]

            if best_track_idx == track_idx:
                resolved_mask[i] = True
                eliminated[active_competitors] = True
            else:
                eliminated[track_idx] = True

        return track_indices[resolved_mask]

    def _resolve_complex_conflicts_vectorized(self, track_indices, conflict_matrix, track_scores, resolved, eliminated):
        """Разрешение сложных конфликтов (6+ конфликтов)."""
        if len(track_indices) == 0:
            return np.array([], dtype=np.int32)

        resolved_mask = np.zeros(len(track_indices), dtype=bool)

        # Более строгие критерии для сложных конфликтов
        min_score_threshold = np.float32(0.7)
        min_hits_threshold = np.int32(5)

        for i, track_idx in enumerate(track_indices):
            if eliminated[track_idx] or resolved[track_idx]:
                continue

            # Проверка пороговых значений
            if track_scores[track_idx] < min_score_threshold:
                eliminated[track_idx] = True
                continue

            # Поиск активных конкурентов
            competitors = np.where(conflict_matrix[track_idx])[0]
            active_competitors = competitors[~eliminated[competitors] & ~resolved[competitors]]

            if len(active_competitors) == 0:
                resolved_mask[i] = True
                continue

            # Проверка преимущества над конкурентами
            competitor_scores = track_scores[active_competitors]
            high_quality_competitors = np.sum(competitor_scores >= min_score_threshold)

            if high_quality_competitors == 0:
                resolved_mask[i] = True
                eliminated[active_competitors] = True
            elif track_scores[track_idx] >= np.max(competitor_scores) * np.float32(1.15):
                resolved_mask[i] = True
                eliminated[active_competitors] = True
            else:
                eliminated[track_idx] = True

        return track_indices[resolved_mask]

#=======================================================================================================================

class Stage_6:
    """Этап 6: Финальная физическая проверка и сопоставление с частицами."""

    def __init__(self, data, logger, tracking_params):
        """
        Инициализация этапа финальной проверки.

        Args:
             Объект Data с подготовленными массивами
            logger: Объект Logger для вывода сообщений
            tracking_params: Параметры трекинга
        """
        self.data = data
        self.logger = logger
        self.tracking_params = tracking_params
        self.B_field = np.float32(tracking_params['magnetic_field'])

        # Физические константы
        self.charge_pt_factor = np.float32(0.3)  # 0.3 * B для pt = 0.3 * B * R
        self.max_eta = np.float32(5.0)
        self.min_pt_factor = np.float32(0.8)
        self.max_curvature_factor = np.float32(1.5)
        self.max_bend_angle = np.float32(1.047)  # 60 градусов в радианах

        # Подготовка данных частиц для векторизованного сопоставления
        self._prepare_particle_matching_data()

    def _prepare_particle_matching_data(self):
        """Векторизованная подготовка структур данных частиц."""
        if self.data.n_particles == 0:
            self.particle_matching_ready = False
            return

        n_particles = len(self.data.particles_array)

        # Плоские массивы для векторных операций
        self.particle_vectors = np.column_stack([
            self.data.particles_array['px'],
            self.data.particles_array['py'],
            self.data.particles_array['pz']
        ]).astype('f4')

        self.particle_vertices = np.column_stack([
            self.data.particles_array['vx'],
            self.data.particles_array['vy'],
            self.data.particles_array['vz']
        ]).astype('f4')

        self.particle_pt = self.data.particles_array['pt'].astype('f4')
        self.particle_eta = self.data.particles_array['eta'].astype('f4')
        self.particle_phi = self.data.particles_array['phi'].astype('f4')
        self.particle_q = self.data.particles_array['q'].astype('i1')
        self.particle_nhits = self.data.particles_array['nhits'].astype('i4')
        self.particle_ids = self.data.particles_array['particle_id'].astype('i4')

        # Нормализованные направляющие векторы частиц
        p_norm = np.sqrt(np.sum(self.particle_vectors ** 2, axis=1, dtype='f4'))
        with np.errstate(divide='ignore', invalid='ignore'):
            self.particle_direction = self.particle_vectors / p_norm[:, np.newaxis]
            self.particle_direction[~np.isfinite(self.particle_direction)] = np.float32(0.0)

        # cKDTree для быстрого поиска вершин частиц
        self.particle_vertex_tree = cKDTree(self.particle_vertices)

        self.particle_matching_ready = True

    def execute(self, tracks):
        """Основной метод выполнения этапа 6 с векторизованной обработкой."""
        self.logger.log("Этап 6: Финальная проверка и сопоставление с частицами...")

        if not tracks:
            self.logger.log("  Нет треков для обработки")
            return []

        final_tracks = []
        matched_particles = {}
        batch_size = 500
        n_batches = (len(tracks) + batch_size - 1) // batch_size

        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(tracks))
            batch_tracks = tracks[start_idx:end_idx]

            batch_final = self._process_track_batch_vectorized(batch_tracks, matched_particles)
            final_tracks.extend(batch_final)

            # Обновление matched_particles
            for track in batch_final:
                if 'matched_particle_id' in track:
                    matched_particles[track['matched_particle_id']] = len(final_tracks) - 1

            self.logger.log(
                f"    Обработано {end_idx:,}/{len(tracks):,} треков, "
                f"найдено {len(final_tracks):,} действительных"
            )

        self.logger.log(f"  Финальных треков: {len(final_tracks):,} из {len(tracks):,}")

        # Очистка памяти
        del batch_tracks, batch_final
        gc.collect()

        return final_tracks

    def _process_track_batch_vectorized(self, batch_tracks, matched_particles):
        """Векторизованная обработка партии треков."""
        final_tracks = []

        for track in batch_tracks:
            try:
                # Строгая физическая проверка
                if not self._strict_physical_validation_vectorized(track):
                    continue

                # Точное вычисление параметров
                precise_params = self._compute_precise_track_parameters_vectorized(track)
                if precise_params is None:
                    continue

                # Сопоставление с частицей (векторизовано)
                particle_match = self._match_track_to_particle_vectorized(track, precise_params, matched_particles)
                if particle_match is None:
                    continue

                # Создание финальной структуры трека
                final_track = self._create_final_track_structure_vectorized(
                    track, precise_params, particle_match
                )
                final_tracks.append(final_track)

            except Exception:
                continue

        return final_tracks

    def _strict_physical_validation_vectorized(self, track):
        """Векторизованная строгая физическая проверка трека."""
        hit_ids = track['hit_ids']
        n_hits = len(hit_ids)

        if n_hits < 3:
            return False

        # Получение индексов хитов
        hit_indices = np.array(
            [self.data.hit_id_to_index[hid] for hid in hit_ids if hid in self.data.hit_id_to_index],
            dtype='i4'
        )

        if len(hit_indices) < 3:
            return False

        # Координаты хитов
        coords = self.data.hit_coordinates[hit_indices].astype('f4')
        z_coords = coords[:, 2].astype('f4')

        # Проверка монотонности по z
        z_diff = np.diff(z_coords, dtype='f4')
        pos_diffs = np.count_nonzero(z_diff > np.float32(0.0))
        neg_diffs = np.count_nonzero(z_diff < np.float32(0.0))

        if pos_diffs > 0 and neg_diffs > 0:
            if abs(pos_diffs - neg_diffs) > np.float32(3.0):
                return False

        # Проверка резких изгибов
        if n_hits >= 4:
            vectors = coords[1:] - coords[:-1]
            norms = np.linalg.norm(vectors, axis=1, dtype='f4')
            valid_mask = norms > np.float32(1.0)

            if np.any(valid_mask) and np.count_nonzero(valid_mask) >= 2:
                vectors_norm = vectors[valid_mask] / norms[valid_mask, np.newaxis]

                if len(vectors_norm) >= 2:
                    cos_angles = np.sum(vectors_norm[1:] * vectors_norm[:-1], axis=1, dtype='f4')
                    cos_angles = np.clip(cos_angles, np.float32(-1.0), np.float32(1.0))
                    angles = np.arccos(cos_angles, dtype='f4')

                    if np.any(angles > self.max_bend_angle):
                        return False

        # Проверка параметров трека
        params = track.get('params', {})
        pt = np.float32(params.get('pt', 0.0))
        curvature = np.float32(abs(params.get('curvature', 0.0)))
        eta = np.float32(abs(params.get('eta', 0.0)))

        min_pt = self.tracking_params['min_pt'] * self.min_pt_factor
        max_curvature = self.tracking_params['max_curvature'] * self.max_curvature_factor

        if pt < min_pt:
            return False
        if curvature > max_curvature:
            return False
        if eta > self.max_eta:
            return False

        # Проверка корреляции заряда и кривизны
        charge_sign = params.get('charge_sign', 0)
        if charge_sign != 0 and curvature > np.float32(0.0):
            # Знак кривизны должен соответствовать знаку заряда
            expected_sign = self._calculate_expected_charge_sign_vectorized(coords)
            if charge_sign != expected_sign:
                return False

        return True

    def _calculate_expected_charge_sign_vectorized(self, coords):
        """Вычисление ожидаемого знака заряда по правилу правой руки."""
        if len(coords) < 3:
            return 0

        # Векторы между хитами в XY плоскости
        v1 = coords[1, :2] - coords[0, :2]
        v2 = coords[2, :2] - coords[1, :2]

        # Векторное произведение (z-компонента)
        cross_z = v1[0] * v2[1] - v1[1] * v2[0]

        # Правило правой руки: B沿z+, положительный заряд вращается против часовой стрелки
        if cross_z > np.float32(0.0):
            return 1  # Положительный заряд
        elif cross_z < np.float32(0.0):
            return -1  # Отрицательный заряд
        else:
            return 0  # Нейтральный или прямой трек

    def _compute_precise_track_parameters_vectorized(self, track):
        """Векторизованное точное вычисление параметров трека."""
        hit_ids = track['hit_ids']
        hit_indices = np.array(
            [self.data.hit_id_to_index[hid] for hid in hit_ids if hid in self.data.hit_id_to_index],
            dtype='i4'
        )

        if len(hit_indices) < 3:
            return None

        coords = self.data.hit_coordinates[hit_indices].astype('f4')
        n_points = len(coords)

        try:
            # Главное направление через ковариационную матрицу
            centered = coords - np.mean(coords, axis=0, dtype='f4')
            cov_matrix = np.cov(centered.T, dtype='f4')

            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
            main_direction = eigenvectors[:, np.argmax(eigenvalues)].astype('f4')
            direction_norm = np.linalg.norm(main_direction, dtype='f4')

            if direction_norm > np.float32(0.0):
                main_direction = main_direction / direction_norm

            phi = np.arctan2(main_direction[1], main_direction[0], dtype='f4')
            theta = np.arccos(np.clip(main_direction[2], np.float32(-1.0), np.float32(1.0)), dtype='f4')
            eta = np.float32(-np.log(np.tan(theta / np.float32(2.0)))) if np.float32(
                0.0) < theta < np.pi else np.float32(0.0)

            # Кривизна через окружность в XY плоскости
            circle_params = self._fit_circle_to_points_vectorized(coords[:, :2])
            radius_m = circle_params['radius'] / np.float32(1000.0)

            if radius_m > np.float32(0.0):
                pt = self.charge_pt_factor * self.B_field * radius_m
                curvature = np.float32(1.0) / (radius_m * np.float32(1000.0))

                # Знак заряда по правилу правой руки
                charge_sign = self._calculate_expected_charge_sign_vectorized(coords)
            else:
                pt = np.float32(100.0)
                curvature = np.float32(0.0)
                charge_sign = 0

            # Параметры вершины (d0, phi0)
            z = coords[:, 2].astype('f4')
            x = coords[:, 0].astype('f4')
            y = coords[:, 1].astype('f4')
            A = np.vstack([z, np.ones(n_points, dtype='f4')]).T.astype('f4')

            try:
                params_x = np.linalg.lstsq(A, x, rcond=None)[0]
                params_y = np.linalg.lstsq(A, y, rcond=None)[0]
                x0, y0 = params_x[1], params_y[1]
                d0 = np.sqrt(x0 ** 2 + y0 ** 2, dtype='f4')
                phi0 = np.arctan2(y0, x0, dtype='f4')
            except Exception:
                d0 = np.float32(0.0)
                phi0 = phi

            # Хи-квадрат
            chi2 = np.float32(0.0)
            if n_points >= 3:
                try:
                    residuals_x = np.sum((x - (params_x[0] * z + params_x[1])) ** 2, dtype='f4')
                    residuals_y = np.sum((y - (params_y[0] * z + params_y[1])) ** 2, dtype='f4')
                    chi2 = (residuals_x + residuals_y) / np.float32(max(1, n_points - 4))
                except Exception:
                    chi2 = np.float32(0.0)

            return {
                'direction': main_direction.tolist(),
                'phi': float(phi),
                'theta': float(theta),
                'eta': float(eta),
                'pt': max(self.tracking_params['min_pt'], float(pt)),
                'curvature': float(curvature),
                'charge_sign': int(charge_sign),
                'd0': float(d0),
                'phi0': float(phi0),
                'chi2': float(chi2),
                'n_points': int(n_points),
                'mean_point': np.mean(coords, axis=0, dtype='f4').tolist(),
                'circle_center': circle_params.get('center', [np.float32(0.0), np.float32(0.0)]).tolist(),
                'circle_radius': float(circle_params['radius'])
            }

        except Exception:
            return None

    def _fit_circle_to_points_vectorized(self, points_xy):
        """Векторизованная аппроксимация окружности."""
        n = len(points_xy)
        if n < 3:
            return {'center': np.array([np.float32(0.0), np.float32(0.0)], dtype='f4'), 'radius': np.float32(0.0)}

        x = points_xy[:, 0].astype('f4')
        y = points_xy[:, 1].astype('f4')
        A = np.column_stack([np.float32(2.0) * x, np.float32(2.0) * y, np.ones(n, dtype='f4')]).astype('f4')
        b = (x ** 2 + y ** 2).astype('f4')

        try:
            params, residuals, _, _ = np.linalg.lstsq(A, b, rcond=None)
            if len(params) >= 3:
                x0, y0 = params[0], params[1]
                radius = np.sqrt(x0 ** 2 + y0 ** 2 + params[2], dtype='f4')
                return {
                    'center': np.array([x0, y0], dtype='f4'),
                    'radius': float(radius),
                    'residuals': float(residuals[0]) if len(residuals) > 0 else np.float32(0.0)
                }
        except Exception:
            pass

        center = np.mean(points_xy, axis=0, dtype='f4')
        distances = np.sqrt(np.sum((points_xy - center) ** 2, axis=1, dtype='f4'))
        radius = np.mean(distances, dtype='f4')

        return {
            'center': center.astype('f4'),
            'radius': float(radius),
            'residuals': float(np.std(distances, dtype='f4'))
        }

    def _match_track_to_particle_vectorized(self, track, track_params, matched_particles):
        """Векторизованное сопоставление трека с наиболее подходящей частицей."""
        if not self.particle_matching_ready:
            return None

        # Фильтрация частиц с достаточным количеством хитов
        valid_particle_mask = self.particle_nhits >= 3
        valid_indices = np.where(valid_particle_mask)[0]

        if len(valid_indices) == 0:
            return None

        # Параметры трека
        track_pt = np.float32(track_params['pt'])
        track_eta = np.float32(track_params['eta'])
        track_phi = np.float32(track_params['phi'])
        track_charge = np.int32(track_params['charge_sign'])
        track_direction = np.array(track_params['direction'], dtype='f4')

        # Параметры частиц (векторизовано)
        particle_pt = self.particle_pt[valid_indices].astype('f4')
        particle_eta = self.particle_eta[valid_indices].astype('f4')
        particle_phi = self.particle_phi[valid_indices].astype('f4')
        particle_q = self.particle_q[valid_indices].astype('i1')
        particle_direction = self.particle_direction[valid_indices].astype('f4')
        particle_vertex = self.particle_vertices[valid_indices].astype('f4')

        # Разница по pt (векторизовано)
        pt_max = np.maximum(track_pt, particle_pt, dtype='f4')
        pt_max = np.maximum(pt_max, np.float32(0.1))
        pt_diff = np.abs(track_pt - particle_pt, dtype='f4') / pt_max

        # Разница по eta
        eta_diff = np.abs(track_eta - particle_eta, dtype='f4')

        # Разница по phi с учётом цикличности
        phi_diff = np.abs(track_phi - particle_phi, dtype='f4')
        phi_diff = np.minimum(phi_diff, np.float32(2.0 * np.pi) - phi_diff, dtype='f4')

        # Проверка знака заряда
        charge_match = np.ones(len(valid_indices), dtype='f4')
        if track_charge != 0:
            charge_match = (particle_q == 0) | (np.sign(particle_q) == track_charge)
            charge_match = charge_match.astype('f4')

        # Сходство направлений
        dir_similarity = np.dot(particle_direction, track_direction).astype('f4')
        dir_similarity = np.maximum(dir_similarity, np.float32(0.0))

        # Расчёт очков (векторизовано)
        pt_score = np.maximum(np.float32(0.0), np.float32(1.0) - pt_diff, dtype='f4')
        eta_score = np.maximum(np.float32(0.0), np.float32(1.0) - eta_diff / np.float32(2.0), dtype='f4')
        phi_score = np.maximum(np.float32(0.0), np.float32(1.0) - phi_diff, dtype='f4')

        total_score = (
                pt_score * np.float32(0.3) +
                eta_score * np.float32(0.2) +
                phi_score * np.float32(0.2) +
                charge_match * np.float32(0.1) +
                dir_similarity * np.float32(0.2)
        )

        # Расстояние до вершины (векторизовано через cKDTree)
        hit_ids = track['hit_ids'][:2]
        if len(hit_ids) >= 2:
            hit_indices = np.array(
                [self.data.hit_id_to_index[hid] for hid in hit_ids if hid in self.data.hit_id_to_index],
                dtype='i4'
            )
            if len(hit_indices) >= 2:
                hit_coords = self.data.hit_coordinates[hit_indices].astype('f4')
                line_vec = hit_coords[1] - hit_coords[0]
                line_len = np.linalg.norm(line_vec, dtype='f4')

                if line_len > np.float32(1e-10):
                    line_vec_norm = line_vec / line_len
                    vertex_vec = particle_vertex - hit_coords[0]
                    t = np.dot(vertex_vec, line_vec_norm)
                    t = np.clip(t, np.float32(0.0), line_len)
                    closest_point = hit_coords[0] + t[:, np.newaxis] * line_vec_norm
                    vertex_distance = np.linalg.norm(particle_vertex - closest_point, axis=1, dtype='f4')
                else:
                    vertex_distance = np.linalg.norm(particle_vertex - hit_coords[0], axis=1, dtype='f4')
            else:
                vertex_distance = np.full(len(valid_indices), np.float32(1e10), dtype='f4')
        else:
            vertex_distance = np.full(len(valid_indices), np.float32(1e10), dtype='f4')

        vertex_score = np.maximum(np.float32(0.0), np.float32(1.0) - vertex_distance / np.float32(10.0), dtype='f4')
        total_score = total_score + vertex_score * np.float32(0.1)
        total_score = np.clip(total_score, np.float32(0.0), np.float32(1.0))

        # Исключение уже сопоставленных частиц
        for matched_pid in matched_particles.keys():
            if matched_pid in self.particle_ids[valid_indices]:
                matched_idx = np.where(self.particle_ids[valid_indices] == matched_pid)[0]
                total_score[matched_idx] = np.float32(-1.0)

        # Выбор лучшей частицы
        best_idx = np.argmax(total_score)
        best_score = total_score[best_idx]

        if best_score <= np.float32(0.4):
            return None

        original_idx = valid_indices[best_idx]

        return {
            'particle_id': int(self.particle_ids[original_idx]),
            'score': float(best_score),
            'pt_diff': float(pt_diff[best_idx]),
            'eta_diff': float(eta_diff[best_idx]),
            'phi_diff': float(phi_diff[best_idx]),
            'charge_match': float(charge_match[best_idx]),
            'direction_similarity': float(dir_similarity[best_idx]),
            'vertex_distance': float(vertex_distance[best_idx]),
            'particle_index': int(original_idx)
        }

    def _create_final_track_structure_vectorized(self, track, precise_params, particle_match):
        """Векторизованное создание финальной структуры трека."""
        final_track = track.copy()
        final_track['params'].update(precise_params)

        particle_index = particle_match['particle_index']
        final_track['matched_particle_id'] = particle_match['particle_id']
        final_track['match_score'] = particle_match['score']
        final_track['match_details'] = {
            'pt_diff': particle_match['pt_diff'],
            'eta_diff': particle_match['eta_diff'],
            'phi_diff': particle_match['phi_diff'],
            'charge_match': particle_match['charge_match'],
            'direction_similarity': particle_match['direction_similarity'],
            'vertex_distance': particle_match['vertex_distance']
        }

        final_track['particle_info'] = {
            'pt': float(self.particle_pt[particle_index]),
            'eta': float(self.particle_eta[particle_index]),
            'phi': float(self.particle_phi[particle_index]),
            'q': int(self.particle_q[particle_index]),
            'vx': float(self.particle_vertices[particle_index, 0]),
            'vy': float(self.particle_vertices[particle_index, 1]),
            'vz': float(self.particle_vertices[particle_index, 2]),
            'nhits': int(self.particle_nhits[particle_index])
        }

        # Вычисление метрик реконструкции
        particle_id = particle_match['particle_id']
        particle_hit_indices = self.data.particle_hits.get(particle_id, [])
        track_hit_indices = [
            self.data.hit_id_to_index[hid] for hid in track['hit_ids']
            if hid in self.data.hit_id_to_index
        ]

        track_particle_hits = [
            idx for idx in track_hit_indices
            if idx < len(self.data.hits) and
               self.data.hits['particle_id'][idx] == particle_id
        ]

        efficiency = float(
            len(track_particle_hits) / len(particle_hit_indices)) if particle_hit_indices else np.float32(0.0)
        purity = float(len(track_particle_hits) / len(track['hit_ids'])) if track['hit_ids'] else np.float32(0.0)

        final_track['reconstruction_metrics'] = {
            'efficiency': efficiency,
            'purity': purity,
            'found_hits': len(track_particle_hits),
            'total_particle_hits': len(particle_hit_indices)
        }

        # Классификация качества трека
        if efficiency >= np.float32(0.8) and purity >= np.float32(0.9):
            category = 'perfect'
        elif efficiency >= np.float32(0.6) and purity >= np.float32(0.7):
            category = 'good'
        elif efficiency >= np.float32(0.4) or purity >= np.float32(0.5):
            category = 'partial'
        else:
            category = 'noisy'

        final_track['category'] = category
        return final_track

#=======================================================================================================================

class Save:
    """Обработчик финальной проверки, анализа качества и сохранения результатов трекинга."""

    def __init__(self, data, logger, event_id, start_time, truth_raw, tracking_params):
        """
        Инициализация обработчика результатов.

        Args:
             Объект Data с подготовленными массивами
            logger: Объект Logger для вывода сообщений
            event_id: Идентификатор события
            start_time: Время начала вычислений
            truth_raw: Исходные данные truth для сопоставления
            tracking_params: Параметры трекинга
        """
        self.data = data
        self.logger = logger
        self.event_id = event_id
        self.start_time = start_time
        self.truth_raw = truth_raw
        self.tracking_params = tracking_params

        # Статистика качества (8 категорий как в оригинале)
        self.quality_stats = np.zeros(8, dtype=np.int32)
        self.stage_statistics = None

    def compliance_check(self, tracks):
        """Проверка соответствия треков и вычисление статистики качества."""
        self.logger.log("Проверка соответствия и анализ качества треков...")

        if not tracks:
            self._log_detailed_statistics()
            return

        all_reconstructed_hits = set()
        all_valid_hits = self.data.valid_hits_set

        # Векторизованная подготовка данных для анализа
        track_categories = []
        batch_size = 500
        n_batches = (len(tracks) + batch_size - 1) // batch_size

        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(tracks))
            batch_tracks = tracks[start_idx:end_idx]

            for track in batch_tracks:
                hit_analysis = self._analyze_track_hits_vectorized(track['hit_ids'])
                track_category = self._classify_track_vectorized(track, hit_analysis)
                track['category'] = track_category
                track_categories.append(track_category)

                all_reconstructed_hits.update(track['hit_ids'])

            if end_idx % 1000 == 0:
                self.logger.log(f"    Обработано {end_idx:,}/{len(tracks):,} треков")

        # Подсчёт статистики через numpy
        track_categories = np.array(track_categories, dtype='U10')
        self.quality_stats[0] = np.count_nonzero(track_categories == 'perfect')
        self.quality_stats[1] = np.count_nonzero(track_categories == 'partial')
        self.quality_stats[2] = np.count_nonzero(track_categories == 'noisy')
        self.quality_stats[3] = np.count_nonzero(track_categories == 'mixed')

        lost_hits = all_valid_hits - all_reconstructed_hits
        self.quality_stats[4] = len(lost_hits)

        self._count_reconstructable_particles()
        self._log_detailed_statistics()

        del track_categories, batch_tracks
        gc.collect()

    def save_results(self, tracks, stage_statistics):
        """Сохранение всех результатов в файлы и вывод итоговой статистики."""
        self.stage_statistics = stage_statistics

        if not os.path.exists('results'):
            os.makedirs('results')

        timestamp = datetime.now().strftime('%Y-%m-%d_%H.%M')
        base_name = f"results/event_{self.event_id}_{timestamp}"

        try:
            self._save_plot(tracks, base_name)
            self._save_stl(tracks, base_name)
            self._save_csv(tracks, base_name)
            self._save_statistics(tracks, base_name)

            self.logger.log("=" * 70)
            self.logger.log("ТРЕКИНГ УСПЕШНО ЗАВЕРШЕН!")
            self.logger.log("=" * 70)
        except Exception as e:
            self.logger.log(f"ОШИБКА при сохранении результатов: {str(e)}")
            self._save_backup_results(base_name)

    def _analyze_track_hits_vectorized(self, hit_ids):
        """Векторизованный анализ хитов трека."""
        analysis = {
            'particle_hits': defaultdict(list),
            'noise_hits': 0,
            'total_hits': len(hit_ids),
            'primary_particle': None,
            'primary_fraction': 0.0,
            'particle_coverage': {}
        }

        # Векторизованное получение индексов хитов
        hit_indices = np.array(
            [self.data.hit_id_to_index[hid] for hid in hit_ids if hid in self.data.hit_id_to_index],
            dtype='i4'
        )

        if len(hit_indices) == 0:
            return analysis

        # Получение particle_id для всех хитов сразу
        particle_ids = self.data.hits['particle_id'][hit_indices].astype('i4')

        # Разделение на шум и частицы
        noise_mask = particle_ids == 0
        analysis['noise_hits'] = int(np.count_nonzero(noise_mask))

        # Группировка по particle_id
        valid_mask = particle_ids > 0
        if np.any(valid_mask):
            valid_pids = particle_ids[valid_mask]
            valid_hit_ids = np.array(hit_ids)[valid_mask]

            for pid in np.unique(valid_pids):
                pid_mask = valid_pids == pid
                analysis['particle_hits'][int(pid)] = valid_hit_ids[pid_mask].tolist()

        # Определение основной частицы
        if analysis['particle_hits']:
            max_particle = max(analysis['particle_hits'].items(), key=lambda x: len(x[1]))
            analysis['primary_particle'] = max_particle[0]
            total_valid_hits = sum(len(hits) for hits in analysis['particle_hits'].values())
            analysis['primary_fraction'] = len(max_particle[1]) / total_valid_hits if total_valid_hits > 0 else 0.0

        # Покрытие частиц
        for particle_id, found_hits in analysis['particle_hits'].items():
            total_particle_hits = len(self.data.particle_hits.get(particle_id, []))
            analysis['particle_coverage'][particle_id] = (len(found_hits), total_particle_hits)

        return analysis

    def _classify_track_vectorized(self, track, hit_analysis):
        """Векторизованная классификация трека."""
        noise_hits = hit_analysis['noise_hits']
        primary_particle = hit_analysis['primary_particle']
        primary_fraction = hit_analysis['primary_fraction']
        total_particles = len(hit_analysis['particle_hits'])

        if total_particles == 1:
            particle_id = list(hit_analysis['particle_hits'].keys())[0]
            found_hits, total_hits = hit_analysis['particle_coverage'][particle_id]
            completeness = found_hits / total_hits if total_hits > 0 else 0.0

            if noise_hits == 0:
                return 'perfect' if completeness >= 0.95 else 'partial'
            return 'noisy'

        if primary_particle and primary_fraction >= 0.7:
            return 'noisy' if noise_hits > 0 else 'partial'

        return 'mixed'

    def _count_reconstructable_particles(self):
        """Подсчёт реконструируемых и нереконструируемых частиц."""
        reconstructable = 0
        non_reconstructable = 0

        for hit_list in self.data.particle_hits.values():
            if len(hit_list) >= 3:
                reconstructable += 1
            else:
                non_reconstructable += 1

        self.quality_stats[6] = non_reconstructable
        self.quality_stats[7] = reconstructable

    def _log_detailed_statistics(self):
        """Вывод детальной статистики в лог."""
        total_tracks = int(np.sum(self.quality_stats[:4]))
        lost_hits = int(self.quality_stats[4])

        if total_tracks == 0:
            self.logger.log("  Нет реконструированных треков")
            self.logger.log(f"  Потерянных хитов: {lost_hits:,}")
            return

        self.logger.log("  СТАТИСТИКА КАЧЕСТВА ТРЕКОВ:")
        categories = [
            ('Полностью правильные', 0),
            ('Недостроенные', 1),
            ('С шумом', 2),
            ('Пересекающиеся', 3)
        ]

        for name, idx in categories:
            count = int(self.quality_stats[idx])
            percentage = count / total_tracks * 100 if total_tracks > 0 else 0.0
            self.logger.log(f"    {name}: {count:,} ({percentage:.1f}%)")

        self.logger.log(f"    Потерянных хитов: {lost_hits:,}")
        self.logger.log(f"    Хитов-шум в треках: {int(self.quality_stats[5]):,}")

    def _save_plot(self, tracks, base_name):
        """Сохранение графиков треков в различных проекциях (ВСЕ треки)."""
        if not tracks:
            return

        fig = plt.figure(figsize=(16, 12))
        color_map = {'perfect': 'blue', 'partial': 'green', 'noisy': 'orange', 'mixed': 'red', 'lost': 'gray'}

        # XY проекция - ВСЕ треки
        ax1 = plt.subplot(221)
        for track in tracks:
            hits = track.get('hits', [])
            if len(hits) < 2:
                continue
            x = np.array([h['x'] for h in hits], dtype='f4')
            y = np.array([h['y'] for h in hits], dtype='f4')
            color = color_map.get(track.get('category', 'mixed'), 'black')
            ax1.plot(x, y, 'o-', alpha=0.5, linewidth=0.8, markersize=2, color=color)
        ax1.set_xlabel('X (мм)')
        ax1.set_ylabel('Y (мм)')
        ax1.set_title('Проекция XY')
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')

        # YZ проекция - ВСЕ треки
        ax2 = plt.subplot(222)
        for track in tracks:
            hits = track.get('hits', [])
            if len(hits) < 2:
                continue
            y = np.array([h['y'] for h in hits], dtype='f4')
            z = np.array([h['z'] for h in hits], dtype='f4')
            color = color_map.get(track.get('category', 'mixed'), 'black')
            ax2.plot(z, y, 'o-', alpha=0.5, linewidth=0.8, markersize=2, color=color)
        ax2.set_xlabel('Z (мм)')
        ax2.set_ylabel('Y (мм)')
        ax2.set_title('Проекция YZ')
        ax2.grid(True, alpha=0.3)

        # ZX проекция - ВСЕ треки
        ax3 = plt.subplot(223)
        for track in tracks:
            hits = track.get('hits', [])
            if len(hits) < 2:
                continue
            z = np.array([h['z'] for h in hits], dtype='f4')
            x = np.array([h['x'] for h in hits], dtype='f4')
            color = color_map.get(track.get('category', 'mixed'), 'black')
            ax3.plot(z, x, 'o-', alpha=0.5, linewidth=0.8, markersize=2, color=color)
        ax3.set_xlabel('Z (мм)')
        ax3.set_ylabel('X (мм)')
        ax3.set_title('Проекция ZX')
        ax3.grid(True, alpha=0.3)

        # Гистограмма pT
        ax4 = plt.subplot(224)
        pt_values = np.array([t['params']['pt'] for t in tracks if t['params']['pt'] < 50], dtype='f4')
        if len(pt_values) > 0:
            ax4.hist(pt_values, bins=30, alpha=0.7, edgecolor='black', color='steelblue')
            ax4.set_xlabel('pT (GeV/c)')
            ax4.set_ylabel('Количество треков')
            ax4.set_title('Распределение поперечного импульса pT')
            ax4.grid(True, alpha=0.3)

        plt.suptitle(f'Событие {self.event_id} - Треков: {len(tracks):,}', fontsize=14)
        plt.tight_layout()

        legend_elements = [
            plt.Line2D([0], [0], color='blue', lw=4, label='Полностью правильные'),
            plt.Line2D([0], [0], color='green', lw=4, label='Недостроенные'),
            plt.Line2D([0], [0], color='orange', lw=4, label='С шумом'),
            plt.Line2D([0], [0], color='red', lw=4, label='Пересекающиеся')
        ]
        fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98))

        plt.savefig(f"{base_name}_plot.png", dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.log(f"  Сохранён график: {base_name}_plot.png ({len(tracks):,} треков)")

    def _save_stl(self, tracks, base_name):
        """Сохранение 3D-модели треков в формате STL (ВСЕ треки)."""
        try:
            from stl import mesh

            all_faces = []
            total_tracks = len(tracks)

            for track_idx, track in enumerate(tracks):
                hits = track.get('hits', [])
                if len(hits) < 2:
                    continue

                hit_coords = np.array([[h['x'], h['y'], h['z']] for h in hits], dtype='float32')

                for i in range(len(hit_coords) - 1):
                    faces = self._create_hexagonal_prism(hit_coords[i], hit_coords[i + 1], radius=2.0)
                    all_faces.extend(faces)

                # Добавление маркеров на концах
                for i in range(len(hit_coords)):
                    if i < len(hit_coords) - 1:
                        direction = hit_coords[i + 1] - hit_coords[i]
                    elif i > 0:
                        direction = hit_coords[i] - hit_coords[i - 1]
                    else:
                        direction = np.array([0, 0, 1], dtype='float32')

                    norm = np.linalg.norm(direction)
                    if norm > 0:
                        direction = direction / norm
                    else:
                        direction = np.array([0, 0, 1], dtype='float32')

                    faces = self._create_tetrahedron(hit_coords[i], direction, size=5.0)
                    all_faces.extend(faces)

                if (track_idx + 1) % 500 == 0:
                    self.logger.log(f"    Обработано {track_idx + 1:,}/{total_tracks:,} треков для STL")

            if not all_faces:
                self.logger.log("  Нет данных для создания STL-модели")
                return

            faces_array = np.array(all_faces, dtype='float32')
            if len(faces_array) % 3 != 0:
                faces_array = faces_array[:-(len(faces_array) % 3)]

            track_mesh = mesh.Mesh(np.zeros(len(faces_array) // 3, dtype=mesh.Mesh.dtype))
            for i in range(len(track_mesh.vectors)):
                track_mesh.vectors[i] = faces_array[i * 3:(i + 1) * 3]

            track_mesh.save(f"{base_name}_model.stl")
            self.logger.log(f"  Сохранена 3D-модель: {base_name}_model.stl ({len(faces_array) // 3:,} треугольников)")

            del all_faces, faces_array, track_mesh
            gc.collect()

        except ImportError:
            self.logger.log("  Библиотека numpy-stl не установлена. Пропускаем сохранение STL.")
        except Exception as e:
            self.logger.log(f"  Ошибка при сохранении STL: {str(e)}")

    def _create_hexagonal_prism(self, start, end, radius=2.0):
        """Создание шестиугольной призмы между двумя точками."""
        direction = end - start
        length = np.linalg.norm(direction)
        if length < 1e-10:
            return []

        direction = direction / length
        v1 = np.array(
            [-direction[1], direction[0], 0] if abs(direction[0]) > 0.1 or abs(direction[1]) > 0.1 else [1, 0, 0],
            dtype='float32'
        )
        v1 = v1 / np.linalg.norm(v1)
        v2 = np.cross(direction, v1)
        v2 = v2 / np.linalg.norm(v2)

        angles = np.linspace(0, 2 * np.pi, 7)[:-1]
        start_vertices = [start + radius * np.cos(a) * v1 + radius * np.sin(a) * v2 for a in angles]
        end_vertices = [end + radius * np.cos(a) * v1 + radius * np.sin(a) * v2 for a in angles]

        faces = []
        for i in range(6):
            n = (i + 1) % 6
            faces.extend([
                [start_vertices[i], end_vertices[i], end_vertices[n]],
                [start_vertices[i], end_vertices[n], start_vertices[n]]
            ])
        return faces

    def _create_tetrahedron(self, center, direction, size=5.0):
        """Создание тетраэдра для маркера на конце трека."""
        apex = center + direction * size
        v1 = np.array(
            [-direction[1], direction[0], 0] if abs(direction[0]) > 0.1 or abs(direction[1]) > 0.1 else [1, 0, 0],
            dtype='float32'
        )
        v1 = v1 / np.linalg.norm(v1)
        v2 = np.cross(direction, v1)
        v2 = v2 / np.linalg.norm(v2)

        base_size = size * 0.5
        base_vertices = [
            center - v1 * base_size - v2 * base_size * 0.577,
            center + v1 * base_size - v2 * base_size * 0.577,
            center + v2 * base_size * 1.155
        ]

        return [
            [apex, base_vertices[0], base_vertices[1]],
            [apex, base_vertices[1], base_vertices[2]],
            [apex, base_vertices[2], base_vertices[0]],
            [base_vertices[0], base_vertices[1], base_vertices[2]]
        ]

    def _save_csv(self, tracks, base_name):
        """Сохранение данных треков в CSV таблицу."""
        if not tracks:
            self.logger.log("  Нет данных для сохранения в CSV")
            return

        rows = []
        total_tracks = len(tracks)

        for track_idx, track in enumerate(tracks, 1):
            for hit in track.get('hits', []):
                hit_id = int(hit['hit_id'])

                # Поиск truth данных через векторизованный доступ
                truth_row = None
                if not self.truth_raw.empty:
                    truth_mask = self.truth_raw['hit_id'].values == hit_id
                    if np.any(truth_mask):
                        truth_idx = np.where(truth_mask)[0][0]
                        truth_row = self.truth_raw.iloc[truth_idx]

                rows.append({
                    'hit_id': hit_id,
                    'particle_id': int(hit.get('particle_id', 0)),
                    'x': float(hit['x']),
                    'y': float(hit['y']),
                    'z': float(hit['z']),
                    'weight': float(hit.get('charge', 0.0)),
                    'tx': float(truth_row['tx']) if truth_row is not None else 0.0,
                    'ty': float(truth_row['ty']) if truth_row is not None else 0.0,
                    'tz': float(truth_row['tz']) if truth_row is not None else 0.0,
                    'tpx': float(truth_row['tpx']) if truth_row is not None else 0.0,
                    'tpy': float(truth_row['tpy']) if truth_row is not None else 0.0,
                    'tpz': float(truth_row['tpz']) if truth_row is not None else 0.0,
                    'pt': float(track['params']['pt']),
                    'eta': float(track['params']['eta']),
                    'phi': float(track['params']['phi']),
                    'chi2': float(track['params'].get('chi2', 0)),
                    'curvature': float(track['params'].get('curvature', 0)),
                    'track_id': track_idx,
                    'category': track.get('category', 'unknown'),
                    'matched_particle_id': track.get('matched_particle_id', 0),
                    'match_quality': float(track.get('match_score', 0.0))
                })

            if track_idx % 500 == 0:
                self.logger.log(f"    Обработано {track_idx:,}/{total_tracks:,} треков для CSV")

        df = pd.DataFrame(rows)
        df.to_csv(f"{base_name}_tracks.csv", index=False)
        self.logger.log(f"  Сохранена таблица: {base_name}_tracks.csv ({len(df):,} записей)")

        del rows, df
        gc.collect()

    def _save_statistics(self, tracks, base_name):
        """Сохранение детальной статистики в текстовый файл."""
        total_hits = len(self.data.hits)
        noise_mask = self.data.hits['particle_id'] == 0
        noise_hits = int(np.count_nonzero(noise_mask))
        true_hits = total_hits - noise_hits
        valid_hits = int(self.data.total_valid_hits)

        perfect = int(self.quality_stats[0])
        partial = int(self.quality_stats[1])
        noisy = int(self.quality_stats[2])
        mixed = int(self.quality_stats[3])
        lost_hits = int(self.quality_stats[4])
        noise_in_tracks = int(self.quality_stats[5])
        non_recon_particles = int(self.quality_stats[6])
        recon_particles = int(self.quality_stats[7])

        n_tracks = len(tracks)

        # Векторизованный подсчёт хитов в треках
        if n_tracks > 0:
            all_hit_ids = np.concatenate([np.array(t['hit_ids'], dtype='i4') for t in tracks])
            all_hit_indices = np.array(
                [self.data.hit_id_to_index[hid] for hid in all_hit_ids if hid in self.data.hit_id_to_index],
                dtype='i4'
            )
            non_noise_hits_in_tracks = int(np.count_nonzero(
                self.data.hits['particle_id'][all_hit_indices] > 0
            )) if len(all_hit_indices) > 0 else 0

            hit_efficiency = non_noise_hits_in_tracks / valid_hits * 100 if valid_hits > 0 else 0.0
            particle_efficiency = perfect / recon_particles * 100 if recon_particles > 0 else 0.0

            avg_hits = np.mean([len(t['hit_ids']) for t in tracks])
            avg_pt = np.mean([t['params']['pt'] for t in tracks])
            avg_chi2 = np.mean([t['params'].get('chi2', 0) for t in tracks])

            hit_counts = np.array([len(t['hit_ids']) for t in tracks], dtype='i4')
            hit_count_distribution = np.unique(hit_counts, return_counts=True)
        else:
            non_noise_hits_in_tracks = 0
            hit_efficiency = 0.0
            particle_efficiency = 0.0
            avg_hits = 0.0
            avg_pt = 0.0
            avg_chi2 = 0.0
            hit_count_distribution = (np.array([], dtype='i4'), np.array([], dtype='i4'))

        with open(f"{base_name}_stats.txt", 'w', encoding='utf-8') as f:
            f.write("ДЕТАЛЬНАЯ СТАТИСТИКА ТРЕКИНГА\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Событие: {self.event_id}\n")
            f.write(f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("ОБЩАЯ СТАТИСТИКА:\n")
            f.write(f"  Всего хитов: {total_hits:,}\n")
            f.write(f"  Истинные хиты: {true_hits:,}\n")
            f.write(f"  Хиты-шум: {noise_hits:,}\n")
            f.write(f"  Валидные хиты: {valid_hits:,}\n")
            f.write(f"  Реконструируемых частиц: {recon_particles:,}\n")
            f.write(f"  Нереконструируемых частиц: {non_recon_particles:,}\n")
            f.write(f"  Найдено треков: {n_tracks:,}\n")
            f.write(f"  Хитов в треках (без шума): {non_noise_hits_in_tracks:,}\n")
            f.write(f"  Эффективность по хитам: {hit_efficiency:.2f}%\n")
            f.write(f"  Эффективность по частицам: {particle_efficiency:.2f}%\n\n")

            f.write("КАТЕГОРИИ ТРЕКОВ:\n")
            total_categorized = perfect + partial + noisy + mixed
            if total_categorized > 0:
                f.write(f"  Полностью правильные: {perfect:,} ({perfect / total_categorized * 100:.1f}%)\n")
                f.write(f"  Недостроенные: {partial:,} ({partial / total_categorized * 100:.1f}%)\n")
                f.write(f"  С шумом: {noisy:,} ({noisy / total_categorized * 100:.1f}%)\n")
                f.write(f"  Пересекающиеся: {mixed:,} ({mixed / total_categorized * 100:.1f}%)\n")
            f.write(f"  Потерянных хитов: {lost_hits:,}\n")
            f.write(f"  Хитов-шум в треках: {noise_in_tracks:,}\n\n")

            if n_tracks > 0:
                f.write("СТАТИСТИКА ПО ТРЕКАМ:\n")
                f.write(f"  Среднее хитов на трек: {avg_hits:.1f}\n")
                f.write(f"  Средний pT: {avg_pt:.2f} GeV/c\n")
                f.write(f"  Средний χ²/ndf: {avg_chi2:.2f}\n\n")

                f.write("РАСПРЕДЕЛЕНИЕ ХИТОВ:\n")
                for count, n in zip(hit_count_distribution[0], hit_count_distribution[1]):
                    f.write(f"  {count} хитов: {n:,} треков ({n / n_tracks * 100:.1f}%)\n")

            elapsed = datetime.now() - self.start_time
            f.write(f"\nВремя выполнения: {elapsed}\n")

        self.logger.log(f"  Сохранена детальная статистика: {base_name}_stats.txt")

        self.logger.log("=" * 70)
        self.logger.log("ИТОГОВАЯ СТАТИСТИКА:")
        self.logger.log(f"  Истинные хиты: {true_hits:,}")
        self.logger.log(f"  Хиты-шум: {noise_hits:,}")
        self.logger.log(f"  Валидные хиты: {valid_hits:,}")
        self.logger.log(f"  Реконструируемых частиц: {recon_particles:,}")
        self.logger.log(f"  Нереконструируемых частиц: {non_recon_particles:,}")
        self.logger.log(f"  Найдено треков: {n_tracks:,}")
        self.logger.log(f"  Эффективность по хитам: {hit_efficiency:.2f}%")
        self.logger.log(f"  Эффективность по частицам: {particle_efficiency:.2f}% ({perfect:,}/{recon_particles:,})")
        if n_tracks > 0:
            self.logger.log(f"  Среднее хитов на трек: {avg_hits:.1f}")
            self.logger.log(f"  Средний pT: {avg_pt:.2f} GeV/c")
        self.logger.log("=" * 70)

    def _save_backup_results(self, base_name):
        """Сохранение резервной статистики при ошибке."""
        backup_name = f"{base_name}_error"
        with open(f"{backup_name}_stats.txt", 'w', encoding='utf-8') as f:
            f.write("РЕЗЕРВНАЯ СТАТИСТИКА ПРИ ОШИБКЕ\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Событие: {self.event_id}\n")
            f.write(f"Хитов: {len(self.data.hits):,}\n")
            f.write(f"Частиц: {len(self.data.particles_array):,}\n")
            f.write("Треков: 0\n")
            f.write("Эффективность: 0.00%\n")
        self.logger.log(f"  Сохранена резервная статистика: {backup_name}_stats.txt")
