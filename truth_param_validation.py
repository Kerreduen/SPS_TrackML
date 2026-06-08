"""
truth_param_validation.py
Параметрическая валидация фильтров трекинга: 
- Все последовательные связи валидных треков считаются допустимыми
- Фильтры из simulation_run.py применяются только для анализа прохождения, НЕ для отсечения
- Независимый расчёт параметров дуплетов и триплетов по зонам
"""
import zipfile
import pandas as pd
import numpy as np
import os
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

class TruthParamValidator:
    def __init__(self):
        # Конфигурация
        self.archive = "train_2.zip"
        self.event_id = 2820
        self.data_dir = "data"
        self.min_hits_particle = 3
        self.verbose = True
        self.save_plots = True
        self.results_dir = "results"
        
        self.B_field = 3.8
        self.K_PT = 0.3 * self.B_field / 1000.0
        self.n_zones = 7
        
        # Границы зон
        self.zone_bounds_min = np.array([-3000, -2200, -1700, -700,  400, 900, 1700], dtype=np.float32)
        self.zone_bounds_max = np.array([-1700, -900,  -400,  700, 1700, 2200, 3000], dtype=np.float32)
        
        # Параметры фильтров из simulation_run.py (только для анализа)
        self.dup_params = np.array([
            [0.15, 0.20,  -5.0, 250.0, 450.0, 0.030], # Зона 0
            [0.18, 0.25,  -5.0, 220.0, 400.0, 0.035], # Зона 1
            [0.22, 0.30,  -5.0, 200.0, 350.0, 0.040], # Зона 2
            [0.25, 0.35,  -5.0, 180.0, 300.0, 0.045], # Зона 3
            [0.22, 0.30,  -5.0, 200.0,  350.0, 0.040], # Зона 4
            [0.18, 0.25,  -5.0, 220.0, 400.0, 0.035], # Зона 5
            [0.15, 0.20,  -5.0, 250.0, 450.0, 0.030]  # Зона 6
        ], dtype=np.float32)
        self.dup_max_dist_sq = np.array([1000.0, 850.0, 700.0, 500.0, 700.0, 850.0, 1000.0], dtype=np.float32) ** 2
        
        self.trip_params = np.array([
            [0.001, 1.20, 25000.0, 4.5, 3.0, 0.025, 0.025, 0.60, 6000.0],
            [0.001, 1.10, 22000.0, 4.0, 2.5, 0.030, 0.022, 0.55, 5000.0],
            [0.001, 1.00, 20000.0, 3.5, 2.0, 0.035, 0.020, 0.50, 4000.0],
            [0.001, 0.95,  18000.0, 3.0, 1.8, 0.040, 0.018, 0.45, 3500.0],
            [0.001, 1.00, 20000.0, 3.5, 2.0, 0.035, 0.020, 0.50, 4000.0],
            [0.001, 1.10, 22000.0, 4.0, 2.5, 0.030, 0.022, 0.55, 5000.0],
            [0.001, 1.20, 25000.0, 4.5, 3.0, 0.025, 0.025, 0.60, 6000.0]
        ], dtype=np.float32)
        
        # Массивы данных
        self.x = None; self.y = None; self.z = None
        self.r = None; self.phi = None; self.eta = None; self.dist = None
        self.p_ids = None; self.weights = None
        self.hit_zones = None
        
        # Связи (НИКОГДА не отбрасываются)
        self.duplets = None; self.dup_zones = None; self.dup_sim_pass = None
        self.triplets = None; self.trip_zones = None; self.trip_sim_pass = None
        
        # Результаты вычислений
        self.duplet_values = {}; self.duplet_stats = {}
        self.triplet_values = {}; self.triplet_stats = {}
        self.sorted_particle_indices = None
        
        # Счётчики
        self.n_total_hits = 0
        self.n_valid_hits = 0
        self.unique_pids = None

    def run(self):
        self.load_and_prepare_data()
        self.assign_hit_zones()
        self._pre_sort_particle_indices()
        self.build_and_qualify_duplets()
        self.build_and_qualify_triplets()
        self.compute_duplet_parameters()
        self.compute_triplet_parameters()
        self.print_zone_parameter_tables()
        if self.save_plots:
            self.save_parameter_histograms()

    def load_and_prepare_data(self):
        archive_path = os.path.join(self.data_dir, self.archive)
        prefix = f"train_2/event{self.event_id:09d}"
        
        with zipfile.ZipFile(archive_path, 'r') as zf:
            hits_df = pd.read_csv(zf.open(f"{prefix}-hits.csv"))
            truth_df = pd.read_csv(zf.open(f"{prefix}-truth.csv"))

        self.n_total_hits = len(hits_df)
        x = hits_df['x'].values.astype(np.float32)
        y = hits_df['y'].values.astype(np.float32)
        z = hits_df['z'].values.astype(np.float32)

        t_dict = dict(zip(truth_df['hit_id'], zip(truth_df['particle_id'], truth_df['weight'])))
        self.p_ids = np.array([t_dict.get(hid, (0, 0.0))[0] for hid in hits_df['hit_id']], dtype=np.int64)
        self.weights = np.array([t_dict.get(hid, (0, 0.0))[1] for hid in hits_df['hit_id']], dtype=np.float32)

        valid_mask = self.p_ids > 0
        valid_pids = self.p_ids[valid_mask]
        unique_p, counts = np.unique(valid_pids, return_counts=True)
        keep_pids = unique_p[counts >= self.min_hits_particle]
        self.unique_pids = keep_pids

        local_mask = np.isin(self.p_ids, keep_pids)
        self.x = x[local_mask]
        self.y = y[local_mask]
        self.z = z[local_mask]
        self.p_ids = self.p_ids[local_mask]
        self.weights = self.weights[local_mask]
        self.n_valid_hits = len(self.x)

        self.r = np.hypot(self.x, self.y, dtype=np.float32)
        self.phi = np.arctan2(self.y, self.x, dtype=np.float32)
        
        theta = np.clip(np.arctan2(self.r, np.abs(self.z), dtype=np.float32), 1e-10, np.pi - 1e-10)
        tan_half = np.tan(theta / 2.0)
        self.eta = -np.log(tan_half, dtype=np.float32)
        self.eta = np.where(np.isfinite(self.eta), self.eta, 0.0)

        self.dist = np.sqrt(self.x**2 + self.y**2 + self.z**2, dtype=np.float32)

    def assign_hit_zones(self):
        in_zone = (self.z[:, None] >= self.zone_bounds_min) & (self.z[:, None] <= self.zone_bounds_max)
        first_idx = np.argmax(in_zone, axis=1)
        zones_count = np.count_nonzero(in_zone, axis=1)
        self.hit_zones = np.column_stack((first_idx, np.where(zones_count == 2, first_idx + 1, -1))).astype(np.int8)

    def _pre_sort_particle_indices(self):
        self.sorted_particle_indices = {}
        for pid in self.unique_pids:
            mask = self.p_ids == pid
            idx = np.flatnonzero(mask)
            if len(idx) >= 2:
                self.sorted_particle_indices[pid] = idx[np.argsort(self.dist[idx])]

    def build_and_qualify_duplets(self):
        """Формирует ВСЕ дуплеты [n, n+1] для валидных треков. Фильтры только для анализа."""
        dup_list, zone_list = [], []
        for pid, sorted_idx in self.sorted_particle_indices.items():
            for i in range(len(sorted_idx) - 1):
                h1, h2 = sorted_idx[i], sorted_idx[i+1]
                dup_list.append([h1, h2])
                # Зона определяется по первому хиту (надёжно для краёв)
                zone_list.append(self.hit_zones[h1, 0])
                
        self.duplets = np.array(dup_list, dtype=np.int32)
        self.dup_zones = np.array(zone_list, dtype=np.int8)
        
        if len(self.duplets) == 0: return

        h1, h2 = self.duplets[:, 0], self.duplets[:, 1]
        zones = self.dup_zones
        
        dx = self.x[h2] - self.x[h1]; dy = self.y[h2] - self.y[h1]; dz = self.z[h2] - self.z[h1]
        dist_sq = dx**2 + dy**2 + dz**2
        lim_dist = self.dup_max_dist_sq[zones]
        
        dr = self.r[h2] - self.r[h1]
        mir, mar = self.dup_params[zones, 2], self.dup_params[zones, 3]
        dp = np.abs(self.phi[h2] - self.phi[h1])
        dp = np.where(dp > np.pi, 2*np.pi - dp, dp)
        mdp = self.dup_params[zones, 1]
        
        de = np.abs(self.eta[h2] - self.eta[h1])
        lim_e = np.where(self.z[h1] * self.z[h2] < 0.0, self.dup_params[zones, 0]*2.0, self.dup_params[zones, 0])
        maz = self.dup_params[zones, 4]
        
        rm = (self.r[h1] + self.r[h2]) * 0.5
        R = np.where(np.abs(dr) < 1.0,
                     np.maximum(self.r[h1], self.r[h2]) / np.maximum(dp, 0.01),
                     (dr**2 + (rm*dp)**2) / np.maximum(2.0 * np.abs(dr*dp), 1e-6))
        pt = self.K_PT * R
        mpt = self.dup_params[zones, 5]

        # Независимая проверка фильтров (не влияет на валидность!)
        self.dup_sim_pass = (
            (dist_sq <= lim_dist) &
            (dr >= mir) & (dr <= mar) &
            (dp <= mdp) &
            (de <= lim_e) &
            (np.abs(dz) <= maz) &
            (~((np.abs(dr) < 1.0) & (dp < 0.01))) &
            (pt >= mpt)
        )
        if self.verbose:
            passed = np.sum(self.dup_sim_pass)
            print(f"  [Дуплеты] Создано: {len(self.duplets)} | Прошли бы симуляционный фильтр: {passed} ({passed/len(self.duplets)*100:.1f}%)")

    def build_and_qualify_triplets(self):
        """Формирует ВСЕ триплеты [n, n+1, n+2] для валидных треков. Фильтры только для анализа."""
        trip_list, zone_list = [], []
        for pid, sorted_idx in self.sorted_particle_indices.items():
            if len(sorted_idx) < 3: continue
            for i in range(len(sorted_idx) - 2):
                h1, h2, h3 = sorted_idx[i], sorted_idx[i+1], sorted_idx[i+2]
                trip_list.append([h1, h2, h3])
                zone_list.append(self.hit_zones[h1, 0])
                
        self.triplets = np.array(trip_list, dtype=np.int32)
        self.trip_zones = np.array(zone_list, dtype=np.int8)
        
        if len(self.triplets) == 0: return

        t1, t2, t3 = self.triplets[:, 0], self.triplets[:, 1], self.triplets[:, 2]
        zones = self.trip_zones
        p = self.trip_params[zones]

        v1x = self.x[t2]-self.x[t1]; v1y = self.y[t2]-self.y[t1]; v1z = self.z[t2]-self.z[t1]
        v2x = self.x[t3]-self.x[t2]; v2y = self.y[t3]-self.y[t2]; v2z = self.z[t3]-self.z[t2]
        
        dot = v1x*v2x + v1y*v2y + v1z*v2z
        cx = v1y*v2z - v1z*v2y; cy = v1z*v2x - v1x*v2z; cz = v1x*v2y - v1y*v2x
        cn = np.sqrt(cx**2 + cy**2 + cz**2)
        ang = np.arctan2(cn, dot)

        area_xy = 0.5 * np.abs((self.x[t2]-self.x[t1])*(self.y[t3]-self.y[t1]) - (self.x[t3]-self.x[t1])*(self.y[t2]-self.y[t1]))

        sa = np.sqrt(v1x**2 + v1y**2); sb = np.sqrt(v2x**2 + v2y**2)
        sc = np.sqrt((self.x[t3]-self.x[t1])**2 + (self.y[t3]-self.y[t1])**2)
        R = (sa*sb*sc) / np.maximum(4.0*area_xy, 1e-10)

        D = 2.0*(self.x[t1]*(self.y[t2]-self.y[t3]) + self.x[t2]*(self.y[t3]-self.y[t1]) + self.x[t3]*(self.y[t1]-self.y[t2]))  
        safe_D = np.abs(D) >= 1e-6
        Ux = np.zeros_like(D); Uy = np.zeros_like(D)
        Ux[safe_D] = ((self.x[t1]**2+self.y[t1]**2)*(self.y[t2]-self.y[t3]) + (self.x[t2]**2+self.y[t2]**2)*(self.y[t3]-self.y[t1]) + (self.x[t3]**2+self.y[t3]**2)*(self.y[t1]-self.y[t2]))[safe_D] / D[safe_D]
        Uy[safe_D] = ((self.x[t1]**2+self.y[t1]**2)*(self.x[t3]-self.x[t2]) + (self.x[t2]**2+self.y[t2]**2)*(self.x[t1]-self.x[t3]) + (self.x[t3]**2+self.y[t3]**2)*(self.x[t2]-self.x[t1]))[safe_D] / D[safe_D]
        
        d0_center = np.hypot(Ux, Uy)
        d0_offset = np.abs(R - d0_center)
        mean_z = (self.z[t1] + self.z[t2] + self.z[t3]) / 3.0
        max_d0 = p[:, 3] * (1.0 + np.abs(mean_z)/3000.0)

        r1 = np.hypot(self.x[t1]-Ux, self.y[t1]-Uy)
        r2 = np.hypot(self.x[t2]-Ux, self.y[t2]-Uy)
        r3 = np.hypot(self.x[t3]-Ux, self.y[t3]-Uy)
        rm = (r1 + r2 + r3) / 3.0
        var_r = ((r1-rm)**2 + (r2-rm)**2 + (r3-rm)**2) / 3.0
        
        pt = self.K_PT * R
        curv = 1.0 / np.maximum(R, 1e-10)
        pt12 = self.K_PT * sa * 0.5; pt23 = self.K_PT * sb * 0.5
        pt_avg = (pt12 + pt23) * 0.5
        pt_cons = np.where(pt_avg > 0.01, np.abs(pt12 - pt23) / pt_avg, 0.0)

        dphi_wrap = np.arctan2(np.sin(self.phi[t3]-self.phi[t1]), np.cos(self.phi[t3]-self.phi[t1]))
        pitch = np.abs(self.z[t3] - self.z[t1]) / np.maximum(np.abs(dphi_wrap), 0.01)

        # Независимая проверка фильтров
        self.trip_sim_pass = (
            (ang >= p[:,0]) & (ang <= p[:,1]) &
            (area_xy >= 1e-10) &
            (R <= p[:,2]) &
            (safe_D) &
            (d0_offset <= max_d0) &
            (var_r <= p[:,4]**2) &
            (pt >= p[:,5]) & (curv <= p[:,6]) &
            (pt_cons <= p[:,7]) &
            (pitch <= p[:,8])
        )
        if self.verbose:
            passed = np.sum(self.trip_sim_pass)
            print(f"  [Триплеты] Создано: {len(self.triplets)} | Прошли бы симуляционный фильтр: {passed} ({passed/len(self.triplets)*100:.1f}%)")

    def compute_duplet_parameters(self):
        """Векторное вычисление параметров для ВСЕХ дуплетов."""
        d1, d2 = self.duplets[:, 0], self.duplets[:, 1]
        zones = self.dup_zones

        length = np.sqrt((self.x[d2]-self.x[d1])**2 + (self.y[d2]-self.y[d1])**2 + (self.z[d2]-self.z[d1])**2, dtype=np.float32)
        dz = np.abs(self.z[d2] - self.z[d1])
        dr = self.r[d2] - self.r[d1]
        dphi_raw = self.phi[d2] - self.phi[d1]
        dphi = (dphi_raw + np.pi) % (2 * np.pi) - np.pi
        deta = np.abs(self.eta[d2] - self.eta[d1])

        L = np.hypot(self.x[d2] - self.x[d1], self.y[d2] - self.y[d1])
        area_ip = 0.5 * self.r[d1] * self.r[d2] * np.abs(np.sin(self.phi[d1] - self.phi[d2]))
        R_dup = np.where(area_ip > 1e-10, (self.r[d1] * self.r[d2] * L) / (4.0 * area_ip), np.inf)
        pt_est = self.K_PT * R_dup

        self.duplet_values = {}
        self.duplet_stats = {}
        for z in range(self.n_zones):
            mask = zones == z
            if not np.any(mask): continue
            
            vals = {
                'length': length[mask], 'dz': dz[mask], 'dr': dr[mask],
                'dphi': np.abs(dphi[mask]), 'deta': deta[mask], 'pt_est': pt_est[mask]
            }
            self.duplet_values[z] = vals
            self.duplet_stats[z] = {k: (np.nanmin(v), np.nanmean(v), np.nanmax(v)) if len(v)>0 else (np.nan, np.nan, np.nan) 
                                    for k, v in vals.items()}

    def compute_triplet_parameters(self):
        """Векторное вычисление параметров для ВСЕХ триплетов."""
        t1, t2, t3 = self.triplets[:, 0], self.triplets[:, 1], self.triplets[:, 2]
        zones = self.trip_zones

        len12 = np.sqrt((self.x[t2]-self.x[t1])**2 + (self.y[t2]-self.y[t1])**2 + (self.z[t2]-self.z[t1])**2, dtype=np.float32)
        len23 = np.sqrt((self.x[t3]-self.x[t2])**2 + (self.y[t3]-self.y[t2])**2 + (self.z[t3]-self.z[t2])**2, dtype=np.float32)
        length = len12 + len23

        v1x, v1y, v1z = self.x[t2]-self.x[t1], self.y[t2]-self.y[t1], self.z[t2]-self.z[t1]
        v2x, v2y, v2z = self.x[t3]-self.x[t2], self.y[t3]-self.y[t2], self.z[t3]-self.z[t2]
        dot = v1x*v2x + v1y*v2y + v1z*v2z
        cross_norm = np.sqrt((v1y*v2z - v1z*v2y)**2 + (v1z*v2x - v1x*v2z)**2 + (v1x*v2y - v1y*v2x)**2)
        angle = np.arctan2(cross_norm, dot)

        area_xy = 0.5 * np.abs((self.x[t2]-self.x[t1])*(self.y[t3]-self.y[t1]) - (self.x[t3]-self.x[t1])*(self.y[t2]-self.y[t1]))

        sa = np.hypot(self.x[t2]-self.x[t1], self.y[t2]-self.y[t1])
        sb = np.hypot(self.x[t3]-self.x[t2], self.y[t3]-self.y[t2])
        sc = np.hypot(self.x[t3]-self.x[t1], self.y[t3]-self.y[t1])
        radius = np.where(area_xy > 1e-10, (sa * sb * sc) / (4.0 * area_xy), np.inf)

        D_det = 2.0 * (self.x[t1]*(self.y[t2]-self.y[t3]) + self.x[t2]*(self.y[t3]-self.y[t1]) + self.x[t3]*(self.y[t1]-self.y[t2]))  
        safe_D = np.abs(D_det) >= 1e-6
        Ux = np.zeros_like(D_det); Uy = np.zeros_like(D_det)
        Ux[safe_D] = ((self.x[t1]**2+self.y[t1]**2)*(self.y[t2]-self.y[t3]) + (self.x[t2]**2+self.y[t2]**2)*(self.y[t3]-self.y[t1]) + (self.x[t3]**2+self.y[t3]**2)*(self.y[t1]-self.y[t2]))[safe_D] / D_det[safe_D]
        Uy[safe_D] = ((self.x[t1]**2+self.y[t1]**2)*(self.x[t3]-self.x[t2]) + (self.x[t2]**2+self.y[t2]**2)*(self.x[t1]-self.x[t3]) + (self.x[t3]**2+self.y[t3]**2)*(self.x[t2]-self.x[t1]))[safe_D] / D_det[safe_D]
        
        r1 = np.hypot(self.x[t1]-Ux, self.y[t1]-Uy)
        r2 = np.hypot(self.x[t2]-Ux, self.y[t2]-Uy)
        r3 = np.hypot(self.x[t3]-Ux, self.y[t3]-Uy)
        rm = (r1 + r2 + r3) / 3.0
        r_std = np.sqrt(((r1-rm)**2 + (r2-rm)**2 + (r3-rm)**2) / 3.0)
        
        d0_center = np.hypot(Ux, Uy)
        d0_offset = np.abs(radius - d0_center)

        pt_val = self.K_PT * radius
        pt12, pt23 = self.K_PT * sa * 0.5, self.K_PT * sb * 0.5
        pt_avg = (pt12 + pt23) * 0.5
        pt_cons = np.where(pt_avg > 0.01, np.abs(pt12 - pt23) / pt_avg, 0.0)

        dphi_wrap = np.arctan2(np.sin(self.phi[t3]-self.phi[t1]), np.cos(self.phi[t3]-self.phi[t1]))
        pitch = np.abs(self.z[t3] - self.z[t1]) / np.maximum(np.abs(dphi_wrap), 0.01)

        self.triplet_values = {}
        self.triplet_stats = {}
        for z in range(self.n_zones):
            mask = zones == z
            if not np.any(mask): continue
            
            vals = {
                'length': length[mask], 'radius': radius[mask], 'angle': angle[mask],
                'area_xy': area_xy[mask], 'd0_offset': d0_offset[mask], 'r_std': r_std[mask],
                'pt': pt_val[mask], 'pt_cons': pt_cons[mask], 'pitch': pitch[mask]
            }
            self.triplet_values[z] = vals
            self.triplet_stats[z] = {k: (np.nanmin(v), np.nanmean(v), np.nanmax(v)) if len(v)>0 else (np.nan, np.nan, np.nan) 
                                     for k, v in vals.items()}

    def print_zone_parameter_tables(self):
        def format_cell(stats_dict):
            if not stats_dict: return "N/A"
            min_v, mean_v, max_v = stats_dict
            if np.isnan(min_v): return "empty"
            return f"{min_v:.2f}/{mean_v:.2f}/{max_v:.2f}"

        dup_names = ["length", "dz", "dr", "dphi", "deta", "pt_est"]
        trip_names = ["length", "radius", "angle", "area_xy", "d0_offset", "r_std", "pt", "pt_cons", "pitch"]

        print("\n" + "="*80)
        print("СТАТИСТИКА ВАЛИДНЫХ СВЯЗЕЙ (БЕЗ ОТСЕЧЕНИЯ)")
        print("="*80)
        print(f"  Дуплетов всего: {len(self.duplets)} | Триплетов всего: {len(self.triplets)}")
        print("-"*80)

        # Таблица дуплетов
        print("\nПАРАМЕТРЫ ДУПЛЕТОВ ПО ЗОНАМ (min/mean/max) + Прохождение симуляционного фильтра:")
        header = f"│{'Зона':^6}│{'Count':^8}"
        for name in dup_names: header += f"│{name:^22}"
        header += "│SimPass│"
        print("┌" + "─"*6 + "┬" + "─"*8 + ("┬" + "─"*22)*len(dup_names) + "┬" + "─"*7 + "┐")
        print(header + "│")
        print("├" + "─"*6 + "┼" + "─"*8 + ("┼" + "─"*22)*len(dup_names) + "┼" + "─"*7 + "┤")
        
        for z in range(self.n_zones):
            count = np.sum(self.dup_zones == z)
            row = f"│{z:^6}│{count:^8}│"
            for name in dup_names:
                row += f"{format_cell(self.duplet_stats.get(z, {}).get(name)):^22}│"
            sim_pass = np.sum(self.dup_sim_pass[self.dup_zones == z]) if count > 0 else 0
            row += f"{sim_pass:^7}│"
            print(row)
        print("└" + "─"*6 + "┴" + "─"*8 + ("┴" + "─"*22)*len(dup_names) + "┴" + "─"*7 + "┘")

        # Таблица триплетов
        print("\nПАРАМЕТРЫ ТРИПЛЕТОВ ПО ЗОНАМ (min/mean/max) + Прохождение симуляционного фильтра:")
        header = f"│{'Зона':^6}│{'Count':^8}"
        for name in trip_names: header += f"│{name:^22}"
        header += "│SimPass│"
        print("┌" + "─"*6 + "┬" + "─"*8 + ("┬" + "─"*22)*len(trip_names) + "┬" + "─"*7 + "┐")
        print(header + "│")
        print("├" + "─"*6 + "┼" + "─"*8 + ("┼" + "─"*22)*len(trip_names) + "┼" + "─"*7 + "┤")
        
        for z in range(self.n_zones):
            count = np.sum(self.trip_zones == z)
            row = f"│{z:^6}│{count:^8}│"
            for name in trip_names:
                row += f"{format_cell(self.triplet_stats.get(z, {}).get(name)):^22}│"
            sim_pass = np.sum(self.trip_sim_pass[self.trip_zones == z]) if count > 0 else 0
            row += f"{sim_pass:^7}│"
            print(row)
        print("└" + "─"*6 + "┴" + "─"*8 + ("┴" + "─"*22)*len(trip_names) + "┴" + "─"*7 + "┘")
        
        print("\nОБЩАЯ СТАТИСТИКА:")
        print(f"  Архив              : {self.archive}")
        print(f"  Номер событие      : {self.event_id}")
        print(f"  Всего хитов        : {self.n_total_hits}")
        print(f"  Валидных хитов     : {self.n_valid_hits}")
        print("="*80)

    def save_parameter_histograms(self):
        base_dir = os.path.join(self.results_dir, f"parameters_{self.event_id}")
        os.makedirs(base_dir, exist_ok=True)
        
        dup_params = ["length", "dz", "dr", "dphi", "deta", "pt_est"]
        trip_params = ["length", "radius", "angle", "area_xy", "d0_offset", "r_std", "pt", "pt_cons", "pitch"]
        
        def plot_hist(values, param_name, zone, dtype):
            fig, ax = plt.subplots(figsize=(8, 5))
            fin_vals = values[np.isfinite(values)]
            if len(fin_vals) > 0:
                ax.hist(fin_vals, bins=50, edgecolor='black', alpha=0.7)
                ax.set_xlabel(param_name)
                ax.set_ylabel('Count')
                ax.set_title(f"{dtype} zone {zone}: {param_name} (n={len(fin_vals)})")
                ax.grid(axis='y', alpha=0.5)
            else:
                ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f"{dtype} zone {zone}: {param_name}")
            plt.tight_layout()
            fname = os.path.join(base_dir, f"{dtype}_zone{zone}_{param_name}.png")
            plt.savefig(fname, dpi=150)
            plt.close(fig)
        
        print(f"\nСохранение гистограмм в {base_dir}...")
        for z in range(self.n_zones):
            if z in self.duplet_values:
                for param in dup_params:
                    if param in self.duplet_values[z]: plot_hist(self.duplet_values[z][param], param, z, "duplet")
            if z in self.triplet_values:
                for param in trip_params:
                    if param in self.triplet_values[z]: plot_hist(self.triplet_values[z][param], param, z, "triplet")
        
        print(f"  Создано гистограмм: {len(dup_params)*7 + len(trip_params)*7}")
        print(f"  Путь: {base_dir}")

if __name__ == "__main__":
    validator = TruthParamValidator()
    validator.run()