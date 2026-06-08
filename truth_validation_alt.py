"""
truth_validation.py
Обратный инжиниринг фильтров с зонами трекинга: ООП-архитектура, строгая квалификация,
векторная фильтрация по зонам, балансировка потерь, табличный вывод + анализ кинематики и качества.
"""
import zipfile
import pandas as pd
import numpy as np
import os
import time
import warnings
from numba import njit, prange, float32, int32, int64, boolean
warnings.filterwarnings('ignore')

@njit(fastmath=True, cache=True, parallel=True)
def _filter_duplets_numba(dup_local, hits_z, hits_r, hits_phi, hits_eta,
                          max_z_delta, min_radius_delta, max_radius_delta,
                          max_dphi, max_deta, min_pt_duplet, K_PT):
    n = dup_local.shape[0]
    mask = np.zeros(n, dtype=boolean)
    for i in prange(n):
        i1, i2 = dup_local[i, 0], dup_local[i, 1]
        if i1 < 0 or i2 < 0: continue
        if np.abs(hits_z[i2] - hits_z[i1]) > max_z_delta: continue
        dr = hits_r[i2] - hits_r[i1]
        if dr < min_radius_delta or dr > max_radius_delta: continue
        dphi = np.abs(hits_phi[i2] - hits_phi[i1])
        if dphi > np.pi: dphi = 2.0 * np.pi - dphi
        if dphi > max_dphi: continue
        if np.abs(hits_eta[i2] - hits_eta[i1]) > max_deta: continue
        r_mean = (hits_r[i1] + hits_r[i2]) * 0.5
        denom = 2.0 * max(np.abs(dr * dphi), 1e-10)
        R_dup = (dr**2 + (r_mean * dphi)**2) / denom
        if K_PT * R_dup < min_pt_duplet: continue
        mask[i] = True
    return mask

@njit(fastmath=True, cache=True, parallel=True)
def _filter_triplets_numba(tri_local, hits_x, hits_y, hits_z, hits_r,
                           min_triangle_angle, max_triangle_angle, max_radius_for_pt100,
                           min_pt, max_curvature, max_d0_base, max_radius_std,
                           helix_pitch_max, pt_cons_max_low, pt_cons_min_high, K_PT):
    n = tri_local.shape[0]
    mask = np.zeros(n, dtype=boolean)
    for i in prange(n):
        idx1, idx2, idx3 = tri_local[i, 0], tri_local[i, 1], tri_local[i, 2]
        if idx1 < 0 or idx2 < 0 or idx3 < 0: continue
        x1, y1, z1 = hits_x[idx1], hits_y[idx1], hits_z[idx1]
        x2, y2, z2 = hits_x[idx2], hits_y[idx2], hits_z[idx2]
        x3, y3, z3 = hits_x[idx3], hits_y[idx3], hits_z[idx3]

        v1x, v1y, v1z = x2-x1, y2-y1, z2-z1
        v2x, v2y, v2z = x3-x2, y3-y2, z3-z2
        dot = v1x*v2x + v1y*v2y + v1z*v2z
        cx = v1y*v2z - v1z*v2y; cy = v1z*v2x - v1x*v2z; cz = v1x*v2y - v1y*v2x
        cross_norm = np.sqrt(cx*cx + cy*cy + cz*cz)
        angle = np.arctan2(cross_norm, dot)
        if angle < min_triangle_angle or angle > max_triangle_angle: continue

        area_xy = 0.5 * np.abs((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1))
        if area_xy < 1e-10: continue

        sa = np.sqrt((x2-x1)**2 + (y2-y1)**2)
        sb = np.sqrt((x3-x2)**2 + (y3-y2)**2)
        sc = np.sqrt((x3-x1)**2 + (y3-y1)**2)
        R_trip = (sa * sb * sc) / (4.0 * area_xy)
        if R_trip > max_radius_for_pt100: continue

        D_det = 2.0 * (x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2))
        if np.abs(D_det) < 1e-6: continue
        Ux = ((x1*x1+y1*y1)*(y2-y3) + (x2*x2+y2*y2)*(y3-y1) + (x3*x3+y3*y3)*(y1-y2)) / D_det
        Uy = ((x1*x1+y1*y1)*(x3-x2) + (x2*x2+y2*y2)*(x1-x3) + (x3*x3+y3*y3)*(x2-x1)) / D_det
        z_mean = (z1 + z2 + z3) / 3.0
        if np.abs(R_trip - np.sqrt(Ux*Ux + Uy*Uy)) > max_d0_base * (1.0 + np.abs(z_mean)/3000.0): continue

        r1 = np.sqrt((x1-Ux)**2 + (y1-Uy)**2)
        r2 = np.sqrt((x2-Ux)**2 + (y2-Uy)**2)
        r3 = np.sqrt((x3-Ux)**2 + (y3-Uy)**2)
        rm = (r1 + r2 + r3) / 3.0
        r_std_sq = ((r1-rm)**2 + (r2-rm)**2 + (r3-rm)**2) / 3.0
        if r_std_sq > max_radius_std**2: continue

        pt_val = K_PT * R_trip
        if pt_val < min_pt or (1.0 / max(R_trip, 1e-10)) > max_curvature: continue

        pt12 = K_PT * sa * 0.5
        pt23 = K_PT * sb * 0.5
        pt_avg = (pt12 + pt23) * 0.5
        pt_cons = 0.0
        if pt_avg > 0.01:
            pt_cons = np.abs(pt12 - pt23) / pt_avg
        low_ok = pt_cons <= pt_cons_max_low
        high_ok = pt_cons >= pt_cons_min_high
        if not (low_ok or high_ok): continue

        phi1 = np.arctan2(y1, x1)
        phi3 = np.arctan2(y3, x3)
        dphi_wrap = np.arctan2(np.sin(phi3-phi1), np.cos(phi3-phi1))
        if np.abs(z3 - z1) / max(np.abs(dphi_wrap), 0.01) > helix_pitch_max: continue

        mask[i] = True
    return mask

class TruthValidator:
    def __init__(self):
        self.archive = "train_2.zip"
        self.event_id = 2820
        self.data_dir = "data"
        self.min_hits_particle = 3
        self.n_zones = 7
        self.B_field = 3.8
        self.K_PT = 0.3 * self.B_field / 1000.0  # 0.00114
        
        self.zone_bounds_min = np.array([-3000, -2200, -1700, -700,  400, 900, 1700], dtype=np.float32)
        self.zone_bounds_max = np.array([-1700, -900,  -400,  700, 1700, 2200, 3000], dtype=np.float32)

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

        self.x = self.y = self.z = self.r = self.phi = self.eta = self.dist = None
        self.p_ids = self.weights = None
        self.hit_zones = None
        self.sorted_particle_indices = {}
        
        self.duplets = None; self.dup_zones = None
        self.triplets = None; self.trip_zones = None
        self.dup_bl = {f"{i}_{i+1}": 0 for i in range(6)}
        self.trip_bl = {f"{i}_{i+1}": 0 for i in range(6)}
        self.dup_bl_unique = 0
        self.trip_bl_unique = 0
        self.dup_fatal = 0; self.trip_fatal = 0
        
        self.zone_stats = np.zeros(self.n_zones, dtype=[
            ('h', 'i4'), ('d_c', 'i4'), ('d_p', 'i4'), ('d_f', 'i4'),
            ('t_c', 'i4'), ('t_p', 'i4'), ('t_f', 'i4')
        ])
        
        self.n_total_hits = 0; self.n_valid_hits = 0
        # Накопитель прошедших фильтрацию триплетов для последующего анализа
        self.passed_triplets = []

    def run(self):
        print(f"[{time.strftime('%H:%M:%S')}] Запуск валидации события {self.event_id}... ")
        t0 = time.time()
        self.load_and_prepare_data()
        self.assign_hit_zones()
        self._pre_sort_particle_indices()
        self.build_and_qualify_duplets()
        self.build_and_qualify_triplets()
        self.apply_zone_filters()
        self.analyze_candidate_kinematics_and_quality()  # <-- НОВЫЙ ВЫЗОВ
        self.print_report()
        print(f"Время выполнения: {time.time()-t0:.2f} сек\n")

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

        local_mask = np.isin(self.p_ids, keep_pids)
        self.x = x[local_mask]; self.y = y[local_mask]; self.z = z[local_mask]
        self.p_ids = self.p_ids[local_mask]; self.weights = self.weights[local_mask]
        self.n_valid_hits = len(self.x)

        self.r = np.hypot(self.x, self.y, dtype=np.float32)
        self.phi = np.arctan2(self.y, self.x, dtype=np.float32)
        theta = np.clip(np.arctan2(self.r, np.abs(self.z), dtype=np.float32), 1e-10, np.pi - 1e-10)
        self.eta = -np.log(np.tan(theta / 2.0), dtype=np.float32)
        self.eta = np.where(np.isfinite(self.eta), self.eta, 0.0)
        self.dist = np.hypot(self.r, self.z, dtype=np.float32)

    def assign_hit_zones(self):
        in_zone = (self.z[:, None] >= self.zone_bounds_min) & (self.z[:, None] <= self.zone_bounds_max)
        first_idx = np.argmax(in_zone, axis=1)
        zones_count = np.count_nonzero(in_zone, axis=1)
        self.hit_zones = np.column_stack((first_idx, np.where(zones_count == 2, first_idx + 1, -1))).astype(np.int8)
        
        for z in range(self.n_zones):
            self.zone_stats[z]['h'] = np.sum(self.hit_zones[:, 0] == z)

    def _pre_sort_particle_indices(self):
        self.sorted_particle_indices = {}
        unique_pids = np.unique(self.p_ids[self.p_ids > 0])
        keep_mask = np.isin(unique_pids, np.unique(self.p_ids)[np.unique(self.p_ids, return_counts=True)[1] >= self.min_hits_particle])
        valid_pids = unique_pids[keep_mask]
        
        for pid in valid_pids:
            mask = self.p_ids == pid
            idx = np.flatnonzero(mask)
            if len(idx) >= 2:
                self.sorted_particle_indices[pid] = idx[np.argsort(self.dist[idx])]

    def build_and_qualify_duplets(self):
        dup_list, zone_list = [], []
        for pid, sorted_idx in self.sorted_particle_indices.items():
            for i in range(len(sorted_idx) - 1):
                h1, h2 = sorted_idx[i], sorted_idx[i+1]
                z1, z2 = self.hit_zones[h1], self.hit_zones[h2]
                v1 = z1[z1 != -1]; v2 = z2[z2 != -1]
                common = np.intersect1d(v1, v2)
                
                if len(common) >= 1:
                    zone_list.append([common[0], -1])
                else:
                    zone_list.append([-1, -1])
                    all_valid = np.unique(np.concatenate([v1, v2]))  
                    if len(all_valid) == 2 and (all_valid[1] - all_valid[0]) == 1:
                        key = f"{all_valid[0]}_{all_valid[1]}"
                        self.dup_bl[key] += 1
                        self.dup_bl_unique += 1
                    else:
                        self.dup_fatal += 1
                dup_list.append([h1, h2])
                
        self.duplets = np.array(dup_list, dtype=np.int32)
        self.dup_zones = np.array(zone_list, dtype=np.int8)

    def build_and_qualify_triplets(self):
        trip_list, zone_list = [], []
        for pid, sorted_idx in self.sorted_particle_indices.items():
            if len(sorted_idx) < 3: continue
            for i in range(len(sorted_idx) - 2):
                h1, h2, h3 = sorted_idx[i], sorted_idx[i+1], sorted_idx[i+2]
                z1, z2, z3 = self.hit_zones[h1], self.hit_zones[h2], self.hit_zones[h3]
                v1 = z1[z1 != -1]; v2 = z2[z2 != -1]; v3 = z3[z3 != -1]
                
                common = np.intersect1d(np.intersect1d(v1, v2), v3)  
                if len(common) >= 1:
                    zone_list.append([common[0], -1])
                else:
                    zone_list.append([-1, -1])
                    all_valid = np.unique(np.concatenate([v1, v2, v3]))
                    gaps = all_valid[1:] - all_valid[:-1] if len(all_valid) > 1 else np.array([])
                    
                    if np.any(gaps > 1):
                        self.trip_fatal += 1
                    elif len(all_valid) >= 2:
                        self.trip_bl_unique += 1
                        for k in range(len(all_valid) - 1):
                            key = f"{all_valid[k]}_{all_valid[k+1]}"
                            self.trip_bl[key] += 1
                trip_list.append([h1, h2, h3])
                    
        self.triplets = np.array(trip_list, dtype=np.int32)
        self.trip_zones = np.array(zone_list, dtype=np.int8)

    def apply_zone_filters(self):
        self.passed_triplets = []
        valid_d = self.dup_zones[:, 0] != -1
        valid_t = self.trip_zones[:, 0] != -1
        
        for z in range(self.n_zones):
            d_mask = valid_d & (self.dup_zones[:, 0] == z)
            if np.any(d_mask):
                d_local = self.duplets[d_mask]
                self.zone_stats[z]['d_c'] = np.sum(d_mask)
                passed = _filter_duplets_numba(
                    d_local, self.z, self.r, self.phi, self.eta,
                    self.dup_params['max_z_delta'][z], self.dup_params['min_radius_delta'][z],
                    self.dup_params['max_radius_delta'][z], self.dup_params['max_dphi'][z],
                    self.dup_params['max_deta'][z], self.dup_params['min_pt_duplet'][z],
                    self.K_PT
                )
                p_count = np.sum(passed)
                self.zone_stats[z]['d_p'] = p_count
                self.zone_stats[z]['d_f'] = self.zone_stats[z]['d_c'] - p_count

            t_mask = valid_t & (self.trip_zones[:, 0] == z)
            if np.any(t_mask):
                t_local = self.triplets[t_mask]
                self.zone_stats[z]['t_c'] = np.sum(t_mask)
                passed = _filter_triplets_numba(
                    t_local, self.x, self.y, self.z, self.r,
                    self.trip_params['min_triangle_angle'][z], self.trip_params['max_triangle_angle'][z], 
                    self.trip_params['max_radius_for_pt100'][z], self.trip_params['min_pt'][z],
                    self.trip_params['max_curvature'][z], self.trip_params['max_d0_base'][z],
                    self.trip_params['max_radius_std'][z], self.trip_params['helix_pitch_max'][z],
                    self.trip_params['pt_cons_max_low'][z], self.trip_params['pt_cons_min_high'][z],
                    self.K_PT
                )
                p_count = np.sum(passed)
                self.zone_stats[z]['t_p'] = p_count
                self.zone_stats[z]['t_f'] = self.zone_stats[z]['t_c'] - p_count
                
                # Сохраняем прошедшие триплеты для анализа кинематики и качества
                self.passed_triplets.append(t_local[passed])

    def analyze_candidate_kinematics_and_quality(self):
        """Анализ кинематики и качества валидных кандидатов, идентичный log_candidates_analysis."""
        print("\n" + "="*60)
        print("АНАЛИЗ КИНЕМАТИКИ И КАЧЕСТВА ВАЛИДНЫХ КАНДИДАТОВ: ")
        
        if not self.passed_triplets:
            print("Нет прошедших триплетов для анализа.")
            return

        all_passed = np.concatenate(self.passed_triplets)
        n_candidates = len(all_passed)
        
        # 1. Уникальные хиты в кандидатах
        all_hits = np.concatenate([all_passed[:, 0], all_passed[:, 1], all_passed[:, 2]])
        unique_hits = np.unique(all_hits)
        
        # 2. Кинематика валидных хитов (pt = K_PT * r, как в ParametricMethod.py)
        pt_vals = self.K_PT * self.r[unique_hits]
        pt_mean, pt_std = np.mean(pt_vals), np.std(pt_vals)
        eta_mean, eta_std = np.mean(self.eta[unique_hits]), np.std(self.eta[unique_hits])
        phi_mean, phi_std = np.mean(self.phi[unique_hits]), np.std(self.phi[unique_hits])

        print(f"уникальных хитов в кандидатах: {len(unique_hits)}")
        print(f"  ├─ pt: {pt_mean:.3f}±{pt_std:.3f} ГэВ/c")
        print(f"  ├─ η:  {eta_mean:.3f}±{eta_std:.3f}")
        print(f"  └─ φ:  {phi_mean:.3f}±{phi_std:.3f} рад")

        # 3. Расчёт качества кандидатов (Score) по формуле _finalize_candidates
        h1, h2, h3 = all_passed[:, 0], all_passed[:, 1], all_passed[:, 2]
        x1, y1, z1 = self.x[h1], self.y[h1], self.z[h1]
        x2, y2, z2 = self.x[h2], self.y[h2], self.z[h2]
        x3, y3, z3 = self.x[h3], self.y[h3], self.z[h3]
        
        v1x = x2-x1; v1y = y2-y1; v1z = z2-z1
        v2x = x3-x2; v2y = y3-y2; v2z = z3-z2
        
        # Angle Score
        norm1 = np.sqrt(v1x**2 + v1y**2 + v1z**2)
        norm2 = np.sqrt(v2x**2 + v2y**2 + v2z**2)
        cos_angle = np.clip((v1x*v2x + v1y*v2y + v1z*v2z) / (norm1 * norm2), -1.0, 1.0)
        angle_score = np.clip(1.0 - np.abs(180.0 - np.degrees(np.arccos(cos_angle))) / 40.0, 0.0, 1.0)
        
        # d0 Score
        D_det = 2.0 * (x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2))
        D_det = np.where(np.abs(D_det) < 1e-6, 1.0, D_det)
        Ux = ((x1*x1+y1*y1)*(y2-y3) + (x2*x2+y2*y2)*(y3-y1) + (x3*x3+y3*y3)*(y1-y2)) / D_det
        Uy = ((x1*x1+y1*y1)*(x3-x2) + (x2*x2+y2*y2)*(x1-x3) + (x3*x3+y3*y3)*(x2-x1)) / D_det
        d0 = np.sqrt(Ux*Ux + Uy*Uy)
        z_mean = (z1+z2+z3)/3.0
        d0_threshold = 600.0 * (1.0 + np.abs(z_mean) / 3000.0)
        d0_score = np.clip(1.0 - d0 / d0_threshold, 0.0, 1.0)
        
        # r_std Score
        r1 = np.sqrt((x1-Ux)**2 + (y1-Uy)**2)
        r2 = np.sqrt((x2-Ux)**2 + (y2-Uy)**2)
        r3 = np.sqrt((x3-Ux)**2 + (y3-Uy)**2)
        rm = (r1+r2+r3)/3.0
        r_std = np.sqrt(((r1-rm)**2 + (r2-rm)**2 + (r3-rm)**2)/3.0)
        r_std_score = np.clip(1.0 - r_std / 0.5, 0.0, 1.0)
        
        # Composite Score
        scores = angle_score * 0.4 + d0_score * 0.3 + r_std_score * 0.3
        score_mean = np.mean(scores)
        score_std = np.std(scores)
        trips_per_hit = 3.0 * n_candidates / len(unique_hits) if len(unique_hits) > 0 else 0.0

        print(f"\nкачество кандидатов (n={n_candidates}):")
        print(f"  ├─ score: {score_mean:.3f}±{score_std:.3f}")
        print(f"  └─ триплетов на хит: {trips_per_hit:.2f}")
        print("="*60)

    def print_report(self):
        print("\nГРАНИЦЫ И ПАРАМЕТРЫ ЗОН: ")
        print("┌──────┬─────────┬─────────┐")
        print("│ Зона │ Граница │ Граница │")
        print("│      │ левая   │ правая  │")
        print("├──────┼─────────┼─────────┤")
        for z in range(self.n_zones):
            print(f"│{z:^6}│{self.zone_bounds_min[z]:^9.0f}│{self.zone_bounds_max[z]:^9.0f}│")
        print("└──────┴─────────┴─────────┘")

        print("\nСТАТИСТИКА ПО ЗОНАМ: ")
        print("┌──────┬─────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┐")
        print("│ Зона │  Хитов  │ Дуплеты  │ Дуплеты  │ Дуплеты  │ Триплеты │ Триплеты │ Триплеты │")
        print("│      │         │ Создано  │ Прошло   │ отсеяно  │ Создано  │ прошло   │ отсеяно  │")
        print("├──────┼─────────┼──────────┼──────────┼──────────┼──────────┼──────────┼──────────┤")
        for z in range(self.n_zones):
            s = self.zone_stats[z]
            print(f"│{z:^6}│{s['h']:>9}│{s['d_c']:>10}│{s['d_p']:>10}│{s['d_f']:>10}│{s['t_c']:>10}│{s['t_p']:>10}│{s['t_f']:>10}│")
        print("└──────┴─────────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┘")

        print("\nПОТЕРИ НА ГРАНИЦАХ ЗОН: ")
        print("┌─────────┬─────────┬──────────┐")
        print("│ Граница │ Дуплеты │ Триплеты │")
        print("├─────────┼─────────┼──────────┤")
        for i in range(6):
            b_key = f"{i}_{i+1}"
            print(f"│ {b_key:^7} │ {self.dup_bl.get(b_key, 0):>7} │ {self.trip_bl.get(b_key, 0):>8} │")
        print("└─────────┴─────────┴──────────┘")

        valid_d = np.sum(self.dup_zones[:, 0] != -1)
        valid_t = np.sum(self.trip_zones[:, 0] != -1)
        check_d = valid_d + self.dup_bl_unique + self.dup_fatal
        check_t = valid_t + self.trip_bl_unique + self.trip_fatal

        print("\nОБЩАЯ СТАТИСТИКА: ")
        print(f"  Всего хитов в событии   : {self.n_total_hits}")
        print(f"  Валидных хитов          : {self.n_valid_hits}")
        print(f"  Валидных дуплетов       : {valid_d}")
        print(f"  Прошло фильтр дуплетов  : {int(np.sum(self.zone_stats['d_p']))}")
        print(f"  Отсеяно дуплетов        : {int(np.sum(self.zone_stats['d_f']))}")
        print(f"  Потеряно на границах    : {self.dup_bl_unique}")
        print(f"  Fatal дуплеты           : {self.dup_fatal}")
        print(f"  БАЛАНС ДУПЛЕТОВ         : {'OK' if check_d == len(self.duplets) else 'ERROR'} ({check_d}/{len(self.duplets)})")
        
        print(f"  Валидных триплетов      : {valid_t}")
        print(f"  Прошло фильтр триплетов : {int(np.sum(self.zone_stats['t_p']))}")
        print(f"  Отсеяно триплетов       : {int(np.sum(self.zone_stats['t_f']))}")
        print(f"  Потеряно на границах    : {self.trip_bl_unique}")
        print(f"  Fatal триплеты          : {self.trip_fatal}")
        print(f"  БАЛАНС ТРИПЛЕТОВ        : {'OK' if check_t == len(self.triplets) else 'ERROR'} ({check_t}/{len(self.triplets)})")
        print(f"Дуплеты: {np.sum(self.zone_stats['d_p'])/len(self.duplets)*100:2.2f}% │ Триплеты: {np.sum(self.zone_stats['t_p'])/len(self.triplets)*100:2.2f}%")
        print("="*60)

if __name__ == "__main__":
    validator = TruthValidator()
    validator.run()