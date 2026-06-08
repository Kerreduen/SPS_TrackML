"""
real_validation.py
Сбор затравок через векторный поиск, валидация по truth-данным, строгая квалификация,
Numba-фильтрация, CSR-триплеты, раздельный табличный отчёт.
"""
import gc
import zipfile
import pandas as pd
import numpy as np
import os
import time
import warnings
from numba import njit, prange, int32, int64, float32
warnings.filterwarnings('ignore')

@njit(fastmath=True, cache=True)
def _generate_zone_duplets_vectorized(zone_x, zone_y, zone_z, zone_global_idx, max_dist_sq):
    """
    Двухпроходный векторный поиск пар хитов внутри зоны по евклидовому расстоянию.
    Первый проход считает валидные пары для точной аллокации, второй - заполняет массивы.
    """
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

@njit(parallel=True, fastmath=True, cache=True)
def _filter_duplets_parallel(d1, d2, z, r, phi, eta, max_z, min_r, max_r, max_dphi, max_deta, min_pt, K_PT, mask):
    """
    Параллельная физическая фильтрация дуплетов по геометрическим (Δz, Δr, Δη, Δφ) 
    и кинематическим (pT по радиусу кривизны) порогам. Результат пишется in-place в mask.
    """
    n = d1.shape[0]
    for i in prange(n):
        h1, h2 = d1[i], d2[i]
        if np.abs(z[h2] - z[h1]) > max_z: continue
        dr = r[h2] - r[h1]
        if dr < min_r or dr > max_r: continue
        dphi = np.abs(phi[h2] - phi[h1])
        if dphi > np.pi: dphi = 2.0 * np.pi - dphi
        if dphi > max_dphi: continue
        if np.abs(eta[h2] - eta[h1]) > max_deta: continue
        r_mean = (r[h1] + r[h2]) * 0.5
        denom = 2.0 * max(np.abs(dr * dphi), 1e-10)
        R_dup = (dr**2 + (r_mean * dphi)**2) / denom
        if K_PT * R_dup < min_pt: continue
        mask[i] = True

@njit(fastmath=True, cache=True)
def _apply_triplet_filter_inline(x1, y1, z1, x2, y2, z2, x3, y3, z3, params, K_PT):
    """
    Инлайн-валидация геометрии и кинематики триплета.
    Проверяет угловую согласованность, радиус кривизны, центр окружности, 
    разброс радиусов, pT, консистентность pT и питч спирали без аллокаций памяти.
    """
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
    # Убрана двойная инверсия: прямая проверка "попадания в запретную зону"
    if params[7] < pt_cons < params[8]:
        return False

    phi1 = np.arctan2(y1, x1)
    phi3 = np.arctan2(y3, x3)
    dphi_wrap = np.arctan2(np.sin(phi3 - phi1), np.cos(phi3 - phi1))
    if np.abs(z3 - z1) / max(np.abs(dphi_wrap), 0.01) > params[9]:
        return False

    return True

@njit(fastmath=True, cache=True)
def _build_csr_from_filtered_pairs(h1_arr, h2_arr, n_hits):
    """
    Построение направленного CSR-графа из отфильтрованных дуплетов.
    Формирует массивы входящих/исходящих рёбер и оффсетов для O(1) доступа к соседям.
    """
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

@njit(parallel=True, fastmath=True, cache=True)
def _count_triplets_csr(centers, in_data, in_off, out_data, out_off, x, y, z, length_sq, params, K_PT):
    """
    Параллельный подсчёт валидных триплетов в CSR-графе.
    Направленность хитов определяется по length_sq, что корректно работает как для +Z, так и для -Z треков.
    """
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
    """
    Заполнение массива триплетов, прошедших CSR-обход и физическую фильтрацию.
    Использует length_sq для строгого контроля последовательности "внутренний -> центр -> внешний".
    """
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

# 6. Валидация дуплетов и триплетов (ИСПРАВЛЕНА КАНОНИЗАЦИЯ КЛЮЧЕЙ)
@njit(parallel=True, fastmath=True, cache=True)
def _count_valid_duplets_numba(d1, d2, truth_codes):
    n = d1.shape[0]
    count = 0
    for i in prange(n):
        h1, h2 = d1[i], d2[i]
        code = (int64(min(h1, h2)) << 32) | int64(max(h1, h2))
        left, right = 0, len(truth_codes)
        found = False
        while left < right:
            mid = (left + right) >> 1
            if truth_codes[mid] < code: left = mid + 1
            elif truth_codes[mid] > code: right = mid
            else: found = True; break
        if found: count += 1
    return count

@njit(parallel=True, fastmath=True, cache=True)
def _count_valid_triplets_numba(t1, t2, t3, truth_codes):
    n = t1.shape[0]
    count = 0
    for i in prange(n):
        h1, h2, h3 = t1[i], t2[i], t3[i]
        # Ключи СТРОГО канонизируются, как в build_truth_codes
        c1 = (int64(min(h1, h2)) << 32) | int64(max(h1, h2))
        c2 = (int64(min(h2, h3)) << 32) | int64(max(h2, h3))
        
        left, right = 0, len(truth_codes)
        f1 = False
        while left < right:
            mid = (left + right) >> 1
            if truth_codes[mid] < c1: left = mid + 1
            elif truth_codes[mid] > c1: right = mid
            else: f1 = True; break
            
        left, right = 0, len(truth_codes)
        f2 = False
        while left < right:
            mid = (left + right) >> 1
            if truth_codes[mid] < c2: left = mid + 1
            elif truth_codes[mid] > c2: right = mid
            else: f2 = True; break
            
        if f1 and f2: count += 1
    return count

@njit(parallel=True, fastmath=True, cache=True)
def _get_valid_duplet_mask(d1, d2, truth_codes):
    """
    Возвращает булеву маску валидных дуплетов.
    Использует каноническую упаковку ID и бинарный поиск в truth_codes.
    """
    n = d1.shape[0]
    mask = np.zeros(n, dtype=np.bool_)
    for i in prange(n):
        h1, h2 = d1[i], d2[i]
        code = (int64(min(h1, h2)) << 32) | int64(max(h1, h2))
        left, right = 0, len(truth_codes)
        while left < right:
            mid = (left + right) >> 1
            if truth_codes[mid] < code: left = mid + 1
            elif truth_codes[mid] > code: right = mid
            else: mask[i] = True; break
    return mask

@njit(parallel=True, fastmath=True, cache=True)
def _get_valid_triplet_mask(t1, t2, t3, truth_codes):
    """
    Возвращает булеву маску валидных триплетов.
    Триплет валиден только если ОБЕ его пары [h1,h2] и [h2,h3] есть в truth_codes.
    """
    n = t1.shape[0]
    mask = np.zeros(n, dtype=np.bool_)
    for i in prange(n):
        h1, h2, h3 = t1[i], t2[i], t3[i]
        c1 = (int64(min(h1, h2)) << 32) | int64(max(h1, h2))
        c2 = (int64(min(h2, h3)) << 32) | int64(max(h2, h3))
        
        left, right = 0, len(truth_codes)
        f1 = False
        while left < right:
            mid = (left + right) >> 1
            if truth_codes[mid] < c1: left = mid + 1
            elif truth_codes[mid] > c1: right = mid
            else: f1 = True; break
        if not f1: continue
            
        left, right = 0, len(truth_codes)
        f2 = False
        while left < right:
            mid = (left + right) >> 1
            if truth_codes[mid] < c2: left = mid + 1
            elif truth_codes[mid] > c2: right = mid
            else: f2 = True; break
        if f2: mask[i] = True
    return mask

class RealValidator:
    def __init__(self):
        """
        Инициализация валидатора: задаются конфигурация зон, физические пороги фильтрации,
        константа магнитного поля, структуры для хранения координат и счётчики статистики.
        """
        self.archive = "train_2.zip"
        self.event_id = 2830
        self.data_dir = "data"
        self.n_zones = 7
        self.B_field = 3.8
        self.K_PT = 0.3 * self.B_field / 1000.0
        
        self.zone_bounds_min = np.array([-3000.0, -2200.0, -1700.0, -700.0, 400.0, 900.0, 1700.0], dtype=np.float32)
        self.zone_bounds_max = np.array([-1700.0, -900.0, -400.0, 700.0, 1700.0, 2200.0, 3000.0], dtype=np.float32)
        self.kd_max_dists = np.array([900.0, 800.0, 600.0, 400.0, 600.0, 800.0, 900.0], dtype=np.float32)
        """
        self.dup_params = {
            'max_deta': np.array([0.10, 0.15, 0.20, 0.25, 0.20, 0.15, 0.10], dtype=np.float32),
            'max_dphi': np.array([0.14, 0.25, 0.30, 0.35, 0.30, 0.22, 0.14], dtype=np.float32),
            'min_radius_delta': np.array([-50.0, -40.0, -15.0, 0.0, -15.0, -40.0, -50.0], dtype=np.float32),
            'max_radius_delta': np.array([250.0, 210.0, 200.0, 200.0, 200.0, 210.0, 250.0], dtype=np.float32),
            'max_z_delta': np.array([800.0, 600.0, 400.0, 300.0, 400.0, 600.0, 800.0], dtype=np.float32),
            'min_pt_duplet': np.array([0.03, 0.04, 0.05, 0.06, 0.05, 0.04, 0.03], dtype=np.float32),
        }
        self.trip_params = {
            'min_triangle_angle': np.array([0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001], dtype=np.float32),
            'max_triangle_angle': np.array([0.70, 0.65, 0.60, 0.50, 0.60, 0.65, 0.70], dtype=np.float32),
            'max_radius_for_pt100': np.array([50000.0, 45000.0, 40000.0, 30000.0, 40000.0, 45000.0, 50000.0], dtype=np.float32),
            'min_pt': np.array([0.15, 0.12, 0.1, 0.08, 0.1, 0.12, 0.15], dtype=np.float32),
            'max_curvature': np.array([0.020, 0.023, 0.024, 0.025, 0.024, 0.023, 0.020], dtype=np.float32),
            'max_d0_base': np.array([600.0, 400.0, 200.0, 80.0, 200.0, 400.0, 600.0], dtype=np.float32),
            'max_radius_std': np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float32),
            'helix_pitch_max': np.array([70000.0, 40000.0, 27000.0, 12000.0, 27000.0, 40000.0, 70000.0], dtype=np.float32),
            'pt_cons_max_low': np.array([0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75], dtype=np.float32),
            'pt_cons_min_high': np.array([1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75], dtype=np.float32),
        }
        """
        self.dup_params = {
            'max_z_delta': np.array([402., 349., 277., 165., 278., 349., 402.], dtype=np.float32),
            'min_radius_delta': np.array([0., 0., 1., 2., 1., 0., 0.], dtype=np.float32),
            'max_radius_delta': np.array([204., 134., 199., 199., 199., 138., 166.], dtype=np.float32),
            'max_dphi': np.array([0.098, 0.109, 0.123, 0.143, 0.129, 0.104, 0.082], dtype=np.float32),
            'max_deta': np.array([0.025, 0.022, 0.024, 0.067, 0.03 , 0.024, 0.026], dtype=np.float32),
            'min_pt_duplet': np.array([0.13, 0.14, 0.15, 0.16, 0.15, 0.14, 0.13], dtype=np.float32),
        }

        self.trip_params = {
            'min_triangle_angle': np.array([0.007, 0.005, 0.005, 0.022, 0.005, 0.005, 0.005], dtype=np.float32),
            'max_triangle_angle': np.array([0.696, 0.646, 0.596, 0.497, 0.596, 0.646, 0.49 ], dtype=np.float32),
            'max_radius_for_pt100': np.array([3165.,  675.,  600., 1012.,  600., 1012., 4668.], dtype=np.float32),
            'max_d0_base': np.array([105.,  22.,  19.,   4.,  19.,  25., 120.], dtype=np.float32),
            'max_radius_std': np.array([0.497, 0.497, 0.497, 0.497, 0.497, 0.497, 0.497], dtype=np.float32),
            'min_pt': np.array([0.35 , 0.137, 0.112, 0.18 , 0.135, 0.165, 0.35 ], dtype=np.float32),
            'max_curvature': np.array([0.002, 0.008, 0.01 , 0.003, 0.008, 0.007, 0.002], dtype=np.float32),
            'helix_pitch_max': np.array([16332., 16800., 13770.,  3041., 13590., 16800., 21175.], dtype=np.float32),
            'pt_cons_max_low': np.array([0.754, 1.45 , 1.45 , 0.754, 1.45 , 1.45 , 0.754], dtype=np.float32),
            'pt_cons_min_high': np.array([0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001], dtype=np.float32),
        }
        
        self.zone_stats = np.zeros(self.n_zones, dtype=[
            ('h', 'i8'), ('d_created', 'i8'), ('d_passed', 'i8'), ('d_valid', 'i8'),
            ('t_created', 'i8'), ('t_passed', 'i8'), ('t_valid', 'i8')
        ])
        self.x = self.y = self.z = self.r = self.phi = self.eta = None
        self.p_ids = None
        self.truth_codes = np.empty(0, dtype=np.int64)
        self.n_truth_codes = 0
        self.n_total_hits = 0
        self.n_truth_hits = 0
        self.n_valid_hits = 0
        self.valid_hit_mask = None
        
        # Аккумуляторы хранят ТОЛЬКО валидные по truth затравки
        self.valid_duplets_acc = []   
        self.valid_triplets_acc = []  
        self.unique_valid_duplets = 0
        self.unique_valid_triplets = 0

    def run(self):
        """
        Точка входа: фиксирует стартовое время, последовательно вызывает загрузку данных,
        построение truth-кодов, обработку каждой зоны, дедупликацию и финальный отчёт.
        """
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] Запуск валидации затравок (событие {self.event_id})...")
        
        print(f"[{time.strftime('%H:%M:%S')}] Загрузка и подготовка данных...")
        self.load_and_prepare_data()
        
        print(f"[{time.strftime('%H:%M:%S')}] Построение truth-кодов...")
        self.build_truth_codes()
        
        for z in range(self.n_zones):
            print(f"[{time.strftime('%H:%M:%S')}] Обработка зоны {z}...")
            self.process_zone(z)
            print(f"[{time.strftime('%H:%M:%S')}] Зона {z} завершена.")
            
        print(f"[{time.strftime('%H:%M:%S')}] Дедупликация и финализация статистики...")
        self._deduplicate_results()
        
        print(f"[{time.strftime('%H:%M:%S')}] Формирование отчёта...")
        self.print_report()
        print(f"Общее время выполнения: {time.time()-t0:.2f} сек\n")

    def load_and_prepare_data(self):
        """
        Прямая загрузка координат и particle_id, вычисление R, Phi, Eta,
        квадрата расстояния до центра (length_sq) и строгое разделение хитов 
        на 'истинные' (p_id != 0) и 'валидные' (треки с количеством хитов > 2).
        """
        archive_path = os.path.join(self.data_dir, self.archive)
        prefix = f"train_2/event{self.event_id:09d}"
        with zipfile.ZipFile(archive_path, 'r') as zf:
            hits_df = pd.read_csv(zf.open(f"{prefix}-hits.csv"))
            truth_df = pd.read_csv(zf.open(f"{prefix}-truth.csv"))
            
        self.n_total_hits = len(hits_df)
        self.x = hits_df['x'].to_numpy(dtype=np.float32)
        self.y = hits_df['y'].to_numpy(dtype=np.float32)
        self.z = hits_df['z'].to_numpy(dtype=np.float32)
        self.p_ids = truth_df['particle_id'].to_numpy(dtype=np.int64)
        
        # Квадрат расстояния до центра (float64 для точности сортировки и сравнений)
        self.length_sq = (self.x.astype(np.float64))**2 + (self.y.astype(np.float64))**2 + (self.z.astype(np.float64))**2
        
        self.n_truth_hits = np.sum(self.p_ids != 0)
        truth_pids = self.p_ids[self.p_ids != 0]
        unique_pids, counts = np.unique(truth_pids, return_counts=True)
        long_tracks = unique_pids[counts > 2]
        self.valid_hit_mask = np.isin(self.p_ids, long_tracks)
        self.n_valid_hits = np.sum(self.valid_hit_mask)
            
        self.r = np.hypot(self.x, self.y, dtype=np.float32)
        self.phi = np.arctan2(self.y, self.x, dtype=np.float32)
        theta = np.clip(np.arctan2(self.r, np.abs(self.z), dtype=np.float32), 1e-6, np.pi - 1e-6)
        self.eta = -np.log(np.tan(theta / 2.0), dtype=np.float32)
        self.eta = np.where(np.isfinite(self.eta), self.eta, 0.0).astype(np.float32)
        
        del hits_df, truth_df
        gc.collect()

    def build_truth_codes(self):
        """
        Построение truth-кодов исключительно для строго последовательных пар хитов [i, i+1]
        внутри валидных треков. Упорядочивание выполняется по self.length_sq, что гарантирует
        физически корректную хронологию генерации хитов независимо от знака Z.
        """
        valid_idx = np.flatnonzero(self.valid_hit_mask)
        if len(valid_idx) == 0:
            self.truth_codes = np.empty(0, dtype=np.int64)
            self.n_truth_codes = 0
            return

        v_pids = self.p_ids[valid_idx]
        v_lens = self.length_sq[valid_idx]
        # Сортировка: первичный ключ - particle_id, вторичный - удаление от центра
        order = np.lexsort((v_lens, v_pids))
        valid_idx = valid_idx[order]
        v_pids = v_pids[order]

        diff = np.diff(v_pids)
        boundaries = np.flatnonzero(diff != 0) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(v_pids)]))

        codes_list = []
        for s, e in zip(starts, ends):
            track_hits = valid_idx[s:e]
            if len(track_hits) >= 2:
                h1 = track_hits[:-1]
                h2 = track_hits[1:]
                codes = np.where(h1 < h2, (h1.astype(np.int64) << 32) | h2.astype(np.int64),
                                 (h2.astype(np.int64) << 32) | h1.astype(np.int64))
                codes_list.append(codes)

        self.truth_codes = np.concatenate(codes_list)
        self.truth_codes.sort()
        self.n_truth_codes = len(self.truth_codes)
        del valid_idx, v_pids, v_lens, order, diff, boundaries, starts, ends

    def process_zone(self, z):
        """
        Обработка зоны: генерация дуплетов, упорядочивание по length_sq, физическая фильтрация,
        CSR-граф, генерация триплетов. Валидные затравки извлекаются через маски и аккумулируются.
        """
        zone_idx = np.flatnonzero((self.z >= self.zone_bounds_min[z]) & (self.z <= self.zone_bounds_max[z])).astype(np.int32)
        self.zone_stats[z]['h'] = len(zone_idx)

        d1, d2 = _generate_zone_duplets_vectorized(
            self.x[zone_idx], self.y[zone_idx], self.z[zone_idx], zone_idx, self.kd_max_dists[z] ** 2.0
        )
        del zone_idx
        self.zone_stats[z]['d_created'] = d1.shape[0]
        if self.zone_stats[z]['d_created'] == 0: return
        
        swap = self.length_sq[d1] > self.length_sq[d2]
        d1[swap], d2[swap] = d2[swap], d1[swap]
        
        mask = np.zeros(d1.shape[0], dtype=np.bool_)
        _filter_duplets_parallel(d1, d2, self.z, self.r, self.phi, self.eta,
                                 self.dup_params['max_z_delta'][z], self.dup_params['min_radius_delta'][z],
                                 self.dup_params['max_radius_delta'][z], self.dup_params['max_dphi'][z],
                                 self.dup_params['max_deta'][z], self.dup_params['min_pt_duplet'][z], self.K_PT, mask)
        self.zone_stats[z]['d_passed'] = np.sum(mask)
        
        if self.zone_stats[z]['d_passed'] > 0:
            f_d1 = d1[mask]
            f_d2 = d2[mask]
            # Маска валидности + подсчёт
            v_mask = _get_valid_duplet_mask(f_d1, f_d2, self.truth_codes[:self.n_truth_codes])
            self.zone_stats[z]['d_valid'] = np.sum(v_mask)
            if self.zone_stats[z]['d_valid'] > 0:
                self.valid_duplets_acc.append((f_d1[v_mask], f_d2[v_mask]))
        else: 
            f_d1 = d1[:0]; f_d2 = d2[:0]
        del d1, d2, mask
        if f_d1.shape[0] == 0:
            self.zone_stats[z]['t_created'] = 0; self.zone_stats[z]['t_passed'] = 0; self.zone_stats[z]['t_valid'] = 0
            return
            
        in_data, in_off, out_data, out_off = _build_csr_from_filtered_pairs(f_d1, f_d2, self.n_total_hits)
        del f_d1, f_d2
        
        in_deg = in_off[1:] - in_off[:-1]; out_deg = out_off[1:] - out_off[:-1]
        centers = np.flatnonzero((in_deg > 0) & (out_deg > 0)).astype(np.int32)
        t_created_count = np.sum(in_deg[centers].astype(np.int64) * out_deg[centers].astype(np.int64))
        self.zone_stats[z]['t_created'] = t_created_count
        del in_deg, out_deg
        
        if len(centers) == 0 or t_created_count == 0:
            self.zone_stats[z]['t_passed'] = 0; self.zone_stats[z]['t_valid'] = 0
            del in_data, in_off, out_data, out_off, centers
            return
            
        t_params = np.array([
            self.trip_params['min_triangle_angle'][z], self.trip_params['max_triangle_angle'][z],
            self.trip_params['max_radius_for_pt100'][z], self.trip_params['max_d0_base'][z],
            self.trip_params['max_radius_std'][z], self.trip_params['min_pt'][z],
            self.trip_params['max_curvature'][z], self.trip_params['pt_cons_max_low'][z],
            self.trip_params['pt_cons_min_high'][z], self.trip_params['helix_pitch_max'][z]
        ], dtype=np.float32)
        
        t_passed_count = _count_triplets_csr(centers, in_data, in_off, out_data, out_off,
                                             self.x, self.y, self.z, self.length_sq, t_params, self.K_PT)
        self.zone_stats[z]['t_passed'] = t_passed_count
        
        if t_passed_count > 0:
            t_arr = np.empty((t_passed_count, 3), dtype=np.int32)
            _fill_triplets_csr(centers, in_data, in_off, out_data, out_off,
                               self.x, self.y, self.z, self.length_sq, t_params, self.K_PT, t_arr)
            v_mask_t = _get_valid_triplet_mask(t_arr[:,0], t_arr[:,1], t_arr[:,2], self.truth_codes[:self.n_truth_codes])
            self.zone_stats[z]['t_valid'] = np.sum(v_mask_t)
            if self.zone_stats[z]['t_valid'] > 0:
                self.valid_triplets_acc.append(t_arr[v_mask_t])
            del t_arr
        del in_data, in_off, out_data, out_off, centers

    def _deduplicate_results(self):
        """
        Глобальная дедупликация аккумулированных валидных затравок.
        Использует канонические 64-битные коды для дуплетов и np.unique для триплетов.
        """
        if self.valid_duplets_acc:
            all_d1 = np.concatenate([d[0] for d in self.valid_duplets_acc])
            all_d2 = np.concatenate([d[1] for d in self.valid_duplets_acc])
            codes = np.where(all_d1 < all_d2, (all_d1.astype(np.int64) << 32) | all_d2,
                             (all_d2.astype(np.int64) << 32) | all_d1)
            self.unique_valid_duplets = len(np.unique(codes))
        else:
            self.unique_valid_duplets = 0

        if self.valid_triplets_acc:
            all_t = np.concatenate(self.valid_triplets_acc)
            self.unique_valid_triplets = len(np.unique(all_t, axis=0))
        else:
            self.unique_valid_triplets = 0
        self.valid_duplets_acc.clear()
        self.valid_triplets_acc.clear()

    def print_report(self):
        """
        Формирование и вывод табличного отчёта: границы зон, статистика поиска/фильтрации,
        валидация по truth-данным и сводные итоги по событию.
        """
        print("\nГРАНИЦЫ И ПАРАМЕТРЫ ЗОН:")
        print("┌──────┬─────────┬─────────┬──────────────┐")
        print("│ Зона │ Граница │ Граница │ R_max (мм)   │")
        print("│      │ левая   │ правая  │              │")
        print("├──────┼─────────┼─────────┼──────────────┤")
        for z in range(self.n_zones):
            print(f"│{z:^6}│{self.zone_bounds_min[z]:^9.0f}│{self.zone_bounds_max[z]:^9.0f}│{self.kd_max_dists[z]:^14.0f}│")
        print("└──────┴─────────┴─────────┴──────────────┘")

        print("\nСТАТИСТИКА ПО ЗОНАМ (ПОИСК И ФИЛЬТРАЦИЯ):")
        print("┌──────┬────────┬──────────────────┬─────────────────┬───────────────────┬──────────────────┐")
        print("│ Зона │  Хиты  │ Дуплетов Создано │ Дуплетов прошло │ Триплетов создано │ Триплетов прошло │")
        print("├──────┼────────┼──────────────────┼─────────────────┼───────────────────┼──────────────────┤")
        for z in range(self.n_zones):
            s = self.zone_stats[z]
            print(f"│{z:^6}│{s['h']:>8}│{s['d_created']:>18}│{s['d_passed']:>17}│{s['t_created']:>19}│{s['t_passed']:>18}│")
        print("└──────┴────────┴──────────────────┴─────────────────┴───────────────────┴──────────────────┘")

        print("\nВАЛИДАЦИЯ ПО ЗОНАМ (TRUTH И ОТСЕВ):")
        print("┌──────┬─────────────┬────────────────┬──────────────────┬─────────────────┬───────────────────┐")
        print("│ Зона │ Валид.Хитов │ Валид.Дуплетов │ Отсеяно Дуплетов │ Валид.Триплетов │ Отсеяно Триплетов │")
        print("├──────┼─────────────┼────────────────┼──────────────────┼─────────────────┼───────────────────┤")
        for z in range(self.n_zones):
            s = self.zone_stats[z]
            d_rej = s['d_created'] - s['d_passed']
            t_rej = s['t_created'] - s['t_passed']
            print(f"│{z:^6}│{s['h']:>13}│{s['d_valid']:>16}│{d_rej:>18}│{s['t_valid']:>17}│{t_rej:>19}│")
        print("└──────┴─────────────┴────────────────┴──────────────────┴─────────────────┴───────────────────┘")
        print(" С=Создано, Про=ПрошлоФиз.Фильтр, Валид.=СовпадаетСTruth, Отсеяно=Создано-Прошедшие")

        print("\nОБЩАЯ СТАТИСТИКА:")
        print(f"  Всего хитов в событии                : {self.n_total_hits}")
        print(f"  Истинных хитов (p_id != 0)           : {self.n_truth_hits}")
        print(f"  Валидных хитов (len трека > 2)       : {self.n_valid_hits}")
        print(f"  -------------------------------------------------------")
        print(f"  Всего прошло физ. фильтр дуплетов    : {self.zone_stats['d_passed'].sum()}")
        print(f"  Всего прошло физ. фильтр триплетов   : {self.zone_stats['t_passed'].sum()}")
        print(f"  Уникальных валидных дуплетов (final) : {self.unique_valid_duplets}")
        print(f"  Уникальных валидных триплетов (final): {self.unique_valid_triplets}")
        print("="*65)


validator = RealValidator()
validator.run()