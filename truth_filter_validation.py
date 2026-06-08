"""
truth_filter_validation.py
Векторная проверка фильтров трекинга: 7 зон, независимый анализ условий, табличный вывод.
Последнее: рефакторинг в ООП-структуру с точной логикой квалификации связей, учётом потерь 
и адаптацией физических формул из truth_validation.py
"""
import zipfile
import pandas as pd
import numpy as np
import os
import time
import warnings
warnings.filterwarnings('ignore')


class TruthFilterValidator:
    def __init__(self):
        # === Конфигурация ===
        self.archive = "train_2.zip"
        self.event_id = 2830
        self.data_dir = "data"
        self.min_hits_particle = 3
        self.n_zones = 7
        self.B_field = 3.8
        self.K_PT = 0.3 * self.B_field / 1000.0  # Константа pT = K * R

        # Границы зон детектора (мм)
        self.zone_bounds_min = np.array([-3000, -2200, -1700, -700,  400, 900, 1700], dtype=np.float32)
        self.zone_bounds_max = np.array([-1700, -900,  -400,  700, 1700, 2200, 3000], dtype=np.float32)

        # Параметры дуплетов
        self.dup_params = {
            # max_deta: допустимая разница псевдобыстроты
            'max_deta': np.array([0.15, 0.25, 0.35, 0.40, 0.35, 0.20, 0.16], dtype=np.float32),
            # max_dphi: допустимая разница азимутального угла
            'max_dphi': np.array([0.22, 0.40, 0.48, 0.50, 0.48, 0.40, 0.25], dtype=np.float32),
            # min/max_radius_delta: допустимый диапазон изменения радиуса (мм)
            'min_radius_delta': np.array([0.0, -40.0, -15.0, 0.0, -15.0, -40.0, 0.0], dtype=np.float32),
            'max_radius_delta': np.array([250.0, 250.0, 220.0, 250.0, 220.0, 250.0, 250.0], dtype=np.float32),
            # max_z_delta: максимальная разница по координате Z (мм)
            'max_z_delta': np.array([800.0, 700.0, 600.0, 400.0, 600.0, 800.0, 800.0], dtype=np.float32),
            # min_pt_duplet: минимальный поперечный импульс для дуплета (ГэВ/c)
            'min_pt_duplet': np.array([0.03, 0.03, 0.03, 0.035, 0.03, 0.03, 0.03], dtype=np.float32),
        }

        # Параметры триплетов
        self.trip_params = {
            # Triangle angle: физически валидные треки имеют угол между сегментами, близкий к pi
            'min_triangle_angle': np.array([0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001], dtype=np.float32),
            'max_triangle_angle': np.array([1.20, 1.20, 1.20, 1.20, 1.20, 1.20, 1.20], dtype=np.float32),
            # max_radius_for_pt100: верхний предел радиуса кривизны (мм)
            'max_radius_for_pt100': np.array([60000.0, 60000.0, 60000.0, 60000.0, 60000.0, 60000.0, 60000.0], dtype=np.float32),
            # min_pt / max_curvature: кинематические пороги
            'min_pt': np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32),
            'max_curvature': np.array([0.025, 0.025, 0.025, 0.025, 0.025, 0.025, 0.025], dtype=np.float32),
            # max_d0_base: предел прицельного параметра d0 (мм)
            'max_d0_base': np.array([1250.0, 1000.0, 800.0, 600.0, 800.0, 1000.0, 1250.0], dtype=np.float32),
            # max_radius_std: допустимое среднеквадратичное отклонение хитов от окружности (мм)
            'max_radius_std': np.array([700.0, 700.0, 700.0, 700.0, 700.0, 700.0, 700.0], dtype=np.float32),
            # helix_pitch_max: максимальный шаг винтовой линии (мм/рад)
            'helix_pitch_max': np.array([70000.0, 60000.0, 30000.0, 20000.0, 41000.0, 62000.0, 70000.0], dtype=np.float32),
            # Бимодальная проверка pt_consistency
            'pt_cons_max_low': np.array([0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85], dtype=np.float32),
            'pt_cons_min_high': np.array([1.60, 1.60, 1.60, 1.60, 1.60, 1.60, 1.60], dtype=np.float32),
        }

        # Массивы данных хитов
        self.x = self.y = self.z = self.r = self.phi = self.eta = self.dist = None
        self.p_ids = self.weights = None
        self.hit_zones = None
        self.unique_pids = None
        self.sorted_particle_indices = {}

        # Связи и квалификация
        self.duplets = self.dup_zones = self.triplets = self.trip_zones = None

        # Учёт потерь и границ
        self.dup_bl = {f"{i}_{i+1}": 0 for i in range(6)}
        self.trip_bl = {f"{i}_{i+1}": 0 for i in range(6)}
        self.dup_bl_unique = 0
        self.trip_bl_unique = 0
        self.dup_fatal = 0
        self.trip_fatal = 0

        # Статистика и результаты
        self.zone_stats = {
            'h': np.zeros(7, dtype=np.int64),
            'd': np.zeros(7, dtype=np.int64),
            't': np.zeros(7, dtype=np.int64)
        }
        self.d_results = []
        self.t_results = []
        self.d_valid_total = 0
        self.t_valid_total = 0
        self.totals = {}

    def run(self):
        """Основной конвейер: последовательный вызов всех этапов обработки."""
        start = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] Запуск векторной валидации события {self.event_id}...")
        self.load_data()
        self.assign_zones()
        self.build_links()
        self.validate_filters()
        self.print_report()
        print(f"Время выполнения: {time.time()-start:.2f} сек\n")

    def load_data(self):
        """Загрузка CSV из архива, фильтрация треков, предвычисление геометрии и eta."""
        archive_path = os.path.join(self.data_dir, self.archive)
        prefix = f"train_2/event{self.event_id:09d}"

        with zipfile.ZipFile(archive_path, 'r') as zf:
            hits = pd.read_csv(zf.open(f"{prefix}-hits.csv"))
            truth = pd.read_csv(zf.open(f"{prefix}-truth.csv"))

        x = hits['x'].values.astype(np.float32)
        y = hits['y'].values.astype(np.float32)
        z = hits['z'].values.astype(np.float32)

        t_dict = dict(zip(truth['hit_id'], zip(truth['particle_id'], truth['weight'])))
        self.p_ids = np.array([t_dict.get(hid, (0, 0.0))[0] for hid in hits['hit_id']], dtype=np.int64)
        self.weights = np.array([t_dict.get(hid, (0, 0.0))[1] for hid in hits['hit_id']], dtype=np.float32)

        valid_mask = self.p_ids > 0
        valid_pids = self.p_ids[valid_mask]
        unique_p, counts = np.unique(valid_pids, return_counts=True)
        self.unique_pids = unique_p[counts >= self.min_hits_particle]

        local_mask = np.isin(self.p_ids, self.unique_pids)
        self.x = x[local_mask]
        self.y = y[local_mask]
        self.z = z[local_mask]
        self.p_ids = self.p_ids[local_mask]
        self.weights = self.weights[local_mask]

        # Предвычисление геометрических параметров
        self.r = np.hypot(self.x, self.y, dtype=np.float32)
        self.phi = np.arctan2(self.y, self.x, dtype=np.float32)
        theta = np.clip(np.arctan2(self.r, np.abs(self.z)), 1e-10, np.pi - 1e-10)
        self.eta = -np.log(np.tan(theta / 2.0), dtype=np.float32)
        self.eta = np.where(np.isfinite(self.eta), self.eta, 0.0)
        self.dist = np.sqrt(self.x**2 + self.y**2 + self.z**2, dtype=np.float32)

        self.totals['all_hits'] = len(hits)
        self.totals['valid_hits'] = len(self.x)

    def assign_zones(self):
        """Определяет принадлежность каждого хита к одной или двум смежным зонам по координате z."""
        in_zone = (self.z[:, None] >= self.zone_bounds_min) & (self.z[:, None] <= self.zone_bounds_max)
        first_idx = np.argmax(in_zone, axis=1)
        zones_count = np.count_nonzero(in_zone, axis=1)
        self.hit_zones = np.column_stack((first_idx, np.where(zones_count == 2, first_idx + 1, -1))).astype(np.int8)

    def build_links(self):
        """Формирует последовательные дуплеты и триплеты, строго квалифицирует зоны и фиксирует потери."""
        for pid in self.unique_pids:
            mask = self.p_ids == pid
            idx = np.flatnonzero(mask)
            if len(idx) >= 2:
                self.sorted_particle_indices[pid] = idx[np.argsort(self.dist[idx])]

        dup_list, dup_zone_list = [], []
        trip_list, trip_zone_list = [], []

        for pid, sorted_idx in self.sorted_particle_indices.items():
            # --- Дуплеты ---
            for i in range(len(sorted_idx) - 1):
                h1, h2 = sorted_idx[i], sorted_idx[i+1]
                z1, z2 = self.hit_zones[h1], self.hit_zones[h2]
                v1 = z1[z1 != -1]; v2 = z2[z2 != -1]
                common = np.intersect1d(v1, v2)

                if len(common) >= 1:
                    dup_zone_list.append([common[0], -1])
                else:
                    dup_zone_list.append([-1, -1])
                    all_valid = np.unique(np.concatenate([v1, v2]))
                    if len(all_valid) == 2 and (all_valid[1] - all_valid[0]) == 1:
                        key = f"{all_valid[0]}_{all_valid[1]}"
                        self.dup_bl[key] += 1
                        self.dup_bl_unique += 1
                    else:
                        self.dup_fatal += 1
                dup_list.append([h1, h2])

            # --- Триплеты ---
            if len(sorted_idx) < 3: continue
            for i in range(len(sorted_idx) - 2):
                h1, h2, h3 = sorted_idx[i], sorted_idx[i+1], sorted_idx[i+2]
                z1, z2, z3 = self.hit_zones[h1], self.hit_zones[h2], self.hit_zones[h3]
                v1 = z1[z1 != -1]; v2 = z2[z2 != -1]; v3 = z3[z3 != -1]

                common = np.intersect1d(np.intersect1d(v1, v2), v3)
                if len(common) >= 1:
                    trip_zone_list.append([common[0], -1])
                else:
                    trip_zone_list.append([-1, -1])
                    all_valid = np.unique(np.concatenate([v1, v2, v3]))
                    gaps = all_valid[1:] - all_valid[:-1] if len(all_valid) > 1 else np.array([])
                    
                    is_fatal = np.any(gaps > 1)
                    if is_fatal:
                        self.trip_fatal += 1
                    elif len(all_valid) >= 2:
                        self.trip_bl_unique += 1
                        for k in range(len(all_valid) - 1):
                            key = f"{all_valid[k]}_{all_valid[k+1]}"
                            self.trip_bl[key] += 1
                trip_list.append([h1, h2, h3])

        self.duplets = np.array(dup_list, dtype=np.int32)
        self.dup_zones = np.array(dup_zone_list, dtype=np.int8)
        self.triplets = np.array(trip_list, dtype=np.int32)
        self.trip_zones = np.array(trip_zone_list, dtype=np.int8)

        for z in range(self.n_zones):
            self.zone_stats['h'][z] = np.sum(self.hit_zones[:, 0] == z)
            self.zone_stats['d'][z] = np.sum(self.dup_zones[:, 0] == z)
            self.zone_stats['t'][z] = np.sum(self.trip_zones[:, 0] == z)

    def validate_filters(self):
        """Векторная проверка дуплетов и триплетов. Каждый фильтр вычисляется независимо."""
        # --- Дуплеты ---
        d_valid = self.dup_zones[:, 0] >= 0
        self.d_valid_total = int(np.sum(d_valid))
        if self.d_valid_total > 0:
            d1, d2 = self.duplets[d_valid, 0], self.duplets[d_valid, 1]
            dz = self.dup_zones[d_valid, 0]

            max_z = self.dup_params['max_z_delta'][dz]
            min_r = self.dup_params['min_radius_delta'][dz]
            max_r = self.dup_params['max_radius_delta'][dz]
            max_phi = self.dup_params['max_dphi'][dz]
            max_eta = self.dup_params['max_deta'][dz]
            min_pt = self.dup_params['min_pt_duplet'][dz]

            # 1. Max Z Delta
            c1 = np.abs(self.z[d2] - self.z[d1]) <= max_z
            # 2. Radius Delta
            dr = self.r[d2] - self.r[d1]
            c2 = (dr >= min_r) & (dr <= max_r)
            # 3. Delta Phi (периодическое сворачивание)
            dphi = np.abs((self.phi[d2] - self.phi[d1] + np.pi) % (2*np.pi) - np.pi)
            c3 = dphi <= max_phi
            # 4. Delta Eta
            c4 = np.abs(self.eta[d2] - self.eta[d1]) <= max_eta
            # 5. Min PT Duplet (адаптировано из truth_validation.py для устойчивости)
            r_mean = (self.r[d1] + self.r[d2]) * 0.5
            denom = 2.0 * np.maximum(np.abs(dr * dphi), 1e-10)
            R_dup = (dr**2 + (r_mean * dphi)**2) / denom
            c5 = self.K_PT * R_dup >= min_pt

            d_masks = [c1, c2, c3, c4, c5]
            d_names = ["Max Z Delta", "Radius Delta", "Delta Phi", "Delta Eta", "Min PT Duplet"]
            self.d_results = [(name, int(np.sum(m)), self.d_valid_total - int(np.sum(m))) for name, m in zip(d_names, d_masks)]

        # --- Триплеты ---
        t_valid = self.trip_zones[:, 0] >= 0
        self.t_valid_total = int(np.sum(t_valid))
        if self.t_valid_total > 0:
            t1, t2, t3 = self.triplets[t_valid, 0], self.triplets[t_valid, 1], self.triplets[t_valid, 2]
            tz = self.trip_zones[t_valid, 0]

            min_ang = self.trip_params['min_triangle_angle'][tz]
            max_ang = self.trip_params['max_triangle_angle'][tz]
            max_rad = self.trip_params['max_radius_for_pt100'][tz]
            min_pt = self.trip_params['min_pt'][tz]
            max_curv = self.trip_params['max_curvature'][tz]
            max_d0 = self.trip_params['max_d0_base'][tz]
            max_r_std = self.trip_params['max_radius_std'][tz]
            helix_max = self.trip_params['helix_pitch_max'][tz]

            # 1. Triangle Angle
            v1x, v1y, v1z = self.x[t2]-self.x[t1], self.y[t2]-self.y[t1], self.z[t2]-self.z[t1]
            v2x, v2y, v2z = self.x[t3]-self.x[t2], self.y[t3]-self.y[t2], self.z[t3]-self.z[t2]
            dot = v1x*v2x + v1y*v2y + v1z*v2z
            cross_norm = np.sqrt((v1y*v2z - v1z*v2y)**2 + (v1z*v2x - v1x*v2z)**2 + (v1x*v2y - v1y*v2x)**2)
            angle = np.arctan2(cross_norm, dot)
            c1 = (angle >= min_ang) & (angle <= max_ang)

            # 2. Area XY
            area_xy = 0.5 * np.abs((self.x[t2]-self.x[t1])*(self.y[t3]-self.y[t1]) - (self.x[t3]-self.x[t1])*(self.y[t2]-self.y[t1]))
            c2 = area_xy >= 1e-10

            # 3. Max Radius
            sa = np.hypot(self.x[t2]-self.x[t1], self.y[t2]-self.y[t1])
            sb = np.hypot(self.x[t3]-self.x[t2], self.y[t3]-self.y[t2])
            sc = np.hypot(self.x[t3]-self.x[t1], self.y[t3]-self.y[t1])
            R_trip = np.where(area_xy > 1e-10, (sa * sb * sc) / (4.0 * area_xy), np.inf)
            c3 = R_trip <= max_rad

            # 4. Impact Parameter (d0)
            D_det = 2.0 * (self.x[t1]*(self.y[t2]-self.y[t3]) + self.x[t2]*(self.y[t3]-self.y[t1]) + self.x[t3]*(self.y[t1]-self.y[t2]))
            safe_D = np.abs(D_det) >= 1e-6
            Ux = np.zeros_like(D_det); Uy = np.zeros_like(D_det)
            Ux[safe_D] = ((self.x[t1]**2+self.y[t1]**2)*(self.y[t2]-self.y[t3]) + (self.x[t2]**2+self.y[t2]**2)*(self.y[t3]-self.y[t1]) + (self.x[t3]**2+self.y[t3]**2)*(self.y[t1]-self.y[t2]))[safe_D] / D_det[safe_D]
            Uy[safe_D] = ((self.x[t1]**2+self.y[t1]**2)*(self.x[t3]-self.x[t2]) + (self.x[t2]**2+self.y[t2]**2)*(self.x[t1]-self.x[t3]) + (self.x[t3]**2+self.y[t3]**2)*(self.x[t2]-self.x[t1]))[safe_D] / D_det[safe_D]
            z_mean = (self.z[t1] + self.z[t2] + self.z[t3]) / 3.0
            c4 = np.abs(R_trip - np.hypot(Ux, Uy)) <= max_d0 * (1.0 + np.abs(z_mean)/3000.0)

            # 5. Radius Std
            r1 = np.hypot(self.x[t1]-Ux, self.y[t1]-Uy)
            r2 = np.hypot(self.x[t2]-Ux, self.y[t2]-Uy)
            r3 = np.hypot(self.x[t3]-Ux, self.y[t3]-Uy)
            rm = (r1 + r2 + r3) / 3.0
            c5 = ((r1-rm)**2 + (r2-rm)**2 + (r3-rm)**2) / 3.0 <= max_r_std**2

            # 6. PT & Curvature
            pt_val = self.K_PT * R_trip
            c6 = (pt_val >= min_pt) & (1.0 / np.maximum(R_trip, 1e-10) <= max_curv)

            # 7. PT Consistency (Бимодальная логика)
            pt12, pt23 = self.K_PT * sa * 0.5, self.K_PT * sb * 0.5
            pt_avg = (pt12 + pt23) * 0.5
            pt_cons = np.where(pt_avg > 0.01, np.abs(pt12 - pt23) / pt_avg, 0.0)
            
            low_max = self.trip_params['pt_cons_max_low'][tz]
            high_min = self.trip_params['pt_cons_min_high'][tz]
            
            c7_low = pt_cons <= low_max
            c7_high = pt_cons >= high_min
            c7 = c7_low | c7_high

            # 8. Helix Pitch
            dphi_wrap = np.arctan2(np.sin(self.phi[t3]-self.phi[t1]), np.cos(self.phi[t3]-self.phi[t1]))
            c8 = np.abs(self.z[t3] - self.z[t1]) / np.maximum(np.abs(dphi_wrap), 0.01) <= helix_max

            t_masks = [c1, c2, c3, c4, c5, c6, c7, c8]
            t_names = ["Triangle Angle", "Area XY", "Max Radius", "Impact Parameter (d0)", "Radius Std", "PT & Curvature", "PT Consistency", "Helix Pitch"]
            self.t_results = [(name, int(np.sum(m)), self.t_valid_total - int(np.sum(m))) for name, m in zip(t_names, t_masks)]

        self.totals['d_valid'] = self.d_valid_total
        self.totals['t_valid'] = self.t_valid_total
        self.totals['d_bl'] = self.dup_bl_unique
        self.totals['t_bl'] = self.trip_bl_unique

    def print_report(self):
        """Вывод статистики по зонам, раздельных результатов фильтров и общей сводки."""
        print("\nСТАТИСТИКА ПО ЗОНАМ:")
        print("┌──────┬─────────┬──────────┬──────────┐")
        print("│ Зона │  Хитов  │ Дуплеты  │ Триплеты │")
        print("├──────┼─────────┼──────────┼──────────┤")
        for z in range(7):
            print(f"│{z:^6}│{self.zone_stats['h'][z]:>9}│{self.zone_stats['d'][z]:>10}│{self.zone_stats['t'][z]:>10}│")
        print("└──────┴─────────┴──────────┴──────────┘")

        print("\nРЕЗУЛЬТАТЫ ФИЛЬТРОВ ДУПЛЕТОВ:")
        print("┌────────────────────────┬─────────┬────────┬─────────┐")
        print("│ Фильтр                 │ Всего   │ Прошло │ Отсеяно │")
        print("├────────────────────────┼─────────┼────────┼─────────┤")
        for name, passed, failed in self.d_results:
            print(f"│ {name:<22} │ {passed+failed:>7} │ {passed:>6} │ {failed:>7} │")
        print("└────────────────────────┴─────────┴────────┴─────────┘")

        print("\nРЕЗУЛЬТАТЫ ФИЛЬТРОВ ТРИПЛЕТОВ:")
        print("┌────────────────────────┬─────────┬────────┬─────────┐")
        print("│ Фильтр                 │ Всего   │ Прошло │ Отсеяно │")
        print("├────────────────────────┼─────────┼────────┼─────────┤")
        for name, passed, failed in self.t_results:
            print(f"│ {name:<22} │ {passed+failed:>7} │ {passed:>6} │ {failed:>7} │")
        print("└────────────────────────┴─────────┴────────┴─────────┘")

        print(f"\nОБЩАЯ СТАТИСТИКА:")
        print(f"  Всего хитов в событии   : {self.totals['all_hits']}")
        print(f"  Валидных хитов          : {self.totals['valid_hits']}")
        print(f"  Валидных дуплетов       : {self.totals['d_valid']}")
        print(f"  Валидных триплетов      : {self.totals['t_valid']}")
        print(f"  Потеряно на границах    : {self.totals['d_bl']} дуплетов, {self.totals['t_bl']} триплетов")
        print(f"  Fatal ошибки            : {self.dup_fatal} дуплетов, {self.trip_fatal} триплетов")
        
        # Баланс потерь (строго из truth_validation.py)
        check_d = self.totals['d_valid'] + self.totals['d_bl'] + self.dup_fatal
        check_t = self.totals['t_valid'] + self.totals['t_bl'] + self.trip_fatal
        print(f"  Баланс дуплетов         : {'OK' if check_d == len(self.duplets) else 'ERROR'} ({check_d}/{len(self.duplets)})")
        print(f"  Баланс триплетов        : {'OK' if check_t == len(self.triplets) else 'ERROR'} ({check_t}/{len(self.triplets)})")
        print(f"{'='*60}")


validator = TruthFilterValidator()
validator.run()