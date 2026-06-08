"""
truth_zone_validation.py
Валидация распределения границ и потерь дуплетов/триплетов с
детальным анализом причин потерь (по границам/зонам/fatal) для каждого ребра.
"""
import zipfile
import pandas as pd
import numpy as np
import os
import time
import warnings
warnings.filterwarnings('ignore')

class ZoneValidator:
    def __init__(self):
        # Конфигурация
        self.archive = "train_2.zip"
        self.event_id = 2827
        self.data_dir = "data"
        self.min_hits_particle = 3
        
        # Зоны
        self.n_zones = 7
        #self.zone_bounds_min = np.array([-3000, -1900, -1600, -600,  450, 1000, 1600], dtype=np.float32)
        #self.zone_bounds_max = np.array([-1600, -1000,  -450,  600, 1600, 1900, 3000], dtype=np.float32)
        self.zone_bounds_min = np.array([-3000, -2200, -1700, -700,  400, 900, 1700], dtype=np.float32)
        self.zone_bounds_max = np.array([-1700, -900,  -400,  700, 1700, 2200, 3000], dtype=np.float32)
        
        # Массивы данных
        self.x = self.y = self.z = self.r = self.phi = self.eta = self.dist = None
        self.p_ids = self.weights = self.hit_ids = None
        self.hit_zones = None
        self.sorted_particle_indices = None
        
        # Связи и квалификация
        self.duplets = None; self.dup_zones = None
        self.triplets = None; self.trip_zones = None
        
        # Потери по конкретным границам (для таблиц и баланса)
        self.dup_bl = {f"{i}_{i+1}": 0 for i in range(6)}
        self.trip_bl = {f"{i}_{i+1}": 0 for i in range(6)}
        
        # Счётчики потерь (для строгого баланса)
        self.dup_fatal = 0; self.trip_fatal = 0
        self.dup_boundary = 0; self.trip_boundary = 0
        
        # Списки для экспорта в XLSX
        self.dup_loss_records = []
        self.trip_loss_records = []
        
        # Статистика по зонам
        self.zone_stats = np.zeros(self.n_zones, dtype=[
            ('h', 'i4'), ('d_c', 'i4'), ('t_c', 'i4')
        ])
        
        # Счётчики
        self.n_total_hits = 0; self.n_valid_hits = 0

    def run(self):
        print(f"[{time.strftime('%H:%M:%S')}] Запуск валидации события {self.event_id}...")
        t0 = time.time()
        self.load_and_prepare_data()
        self.assign_hit_zones()
        self._pre_sort_particle_indices()
        self.build_and_qualify_duplets()
        self.build_and_qualify_triplets()
        
        self.save_duplet_losses()
        self.save_triplet_losses()
        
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
        self.hit_ids = hits_df['hit_id'].values

        t_dict = dict(zip(truth_df['hit_id'], zip(truth_df['particle_id'], truth_df['weight'])))
        p_ids = np.array([t_dict.get(hid, (0, 0.0))[0] for hid in hits_df['hit_id']], dtype=np.int64)
        self.weights = np.array([t_dict.get(hid, (0, 0.0))[1] for hid in hits_df['hit_id']], dtype=np.float32)

        valid_mask = p_ids > 0
        valid_pids = p_ids[valid_mask]
        unique_p, counts = np.unique(valid_pids, return_counts=True)
        keep_pids = unique_p[counts >= self.min_hits_particle]

        local_mask = np.isin(p_ids, keep_pids)
        self.x = x[local_mask]; self.y = y[local_mask]; self.z = z[local_mask]
        self.p_ids = p_ids[local_mask]; self.weights = self.weights[local_mask]
        self.hit_ids = self.hit_ids[local_mask]
        self.n_valid_hits = len(self.x)

        self.r = np.hypot(self.x, self.y, dtype=np.float32)
        self.phi = np.arctan2(self.y, self.x, dtype=np.float32)
        theta = np.clip(np.arctan2(self.r, np.abs(self.z), dtype=np.float32), 1e-10, np.pi - 1e-10)
        self.eta = -np.log(np.tan(theta / 2.0), dtype=np.float32)
        self.eta = np.where(np.isfinite(self.eta), self.eta, 0.0)
        self.dist = np.hypot(self.r, self.z, dtype=np.float32)

    def assign_hit_zones(self):
        in_zone = (self.z[:, None] >= self.zone_bounds_min) & (self.z[:, None] <= self.zone_bounds_max)
        zones_count = np.sum(in_zone, axis=1)
        first_idx = np.argmax(in_zone, axis=1)
        first_idx[zones_count == 0] = -1
        
        self.hit_zones = np.column_stack((first_idx, np.where(zones_count == 2, first_idx + 1, -1))).astype(np.int8)
        for z in range(self.n_zones):
            self.zone_stats[z]['h'] = np.sum(self.hit_zones[:, 0] == z)

    def _pre_sort_particle_indices(self):
        self.sorted_particle_indices = {}
        unique_pids = np.unique(self.p_ids[self.p_ids > 0])
        keep_mask = np.isin(unique_pids, np.unique(self.p_ids)[np.unique(self.p_ids, return_counts=True)[1] >= self.min_hits_particle])
        valid_pids = unique_pids[keep_mask]
        
        for pid in valid_pids:
            idx = np.where(self.p_ids == pid)[0]
            if len(idx) >= 2:
                self.sorted_particle_indices[pid] = idx[np.argsort(self.dist[idx])]

    # 🔑 Новая утилита: классификация пары хитов (ребра)
    def _classify_pair(self, z1, z2):
        v1 = z1[z1 != -1]
        v2 = z2[z2 != -1]
        common = np.intersect1d(v1, v2)
        if len(common) >= 1:
            return str(common[0])  # Валидная зона
        all_v = np.unique(np.concatenate([v1, v2]))
        if len(all_v) == 2 and (all_v[1] - all_v[0]) == 1:
            return f"{all_v[0]}_{all_v[1]}"  # Граница
        return "fatal"  # Разрыв > 1 или вне зон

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
                        self.dup_boundary += 1
                    else:
                        self.dup_fatal += 1
                    
                    # 🔑 Запись причины потери
                    reason = self._classify_pair(self.hit_zones[h1], self.hit_zones[h2])
                    self.dup_loss_records.append([
                        pid, self.hit_ids[h1], self.hit_ids[h2], self.z[h1], self.z[h2], reason
                    ])
                dup_list.append([h1, h2])

        self.duplets = np.array(dup_list, dtype=np.int32)
        self.dup_zones = np.array(zone_list, dtype=np.int8)
        for z in range(self.n_zones):
            self.zone_stats[z]['d_c'] = np.sum(self.dup_zones[:, 0] == z)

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
                    else:
                        self.trip_boundary += 1
                        for k in range(len(all_valid) - 1):
                            key = f"{all_valid[k]}_{all_valid[k+1]}"
                            self.trip_bl[key] += 1
                    
                    # 🔑 Классификация каждого ребра отдельно
                    r1 = self._classify_pair(self.hit_zones[h1], self.hit_zones[h2])
                    r2 = self._classify_pair(self.hit_zones[h2], self.hit_zones[h3])
                    self.trip_loss_records.append([
                        pid, self.hit_ids[h1], self.hit_ids[h2], self.hit_ids[h3],
                        self.z[h1], self.z[h2], self.z[h3], r1, r2
                    ])
                trip_list.append([h1, h2, h3])

        self.triplets = np.array(trip_list, dtype=np.int32)
        self.trip_zones = np.array(zone_list, dtype=np.int8)
        for z in range(self.n_zones):
            self.zone_stats[z]['t_c'] = np.sum(self.trip_zones[:, 0] == z)

    def save_duplet_losses(self):
        if not self.dup_loss_records:
            print("Потери дуплетов отсутствуют.")
            return
        os.makedirs("results", exist_ok=True)
        cols = ['particle_id', 'hit_id_1', 'hit_id_2', 'z_1', 'z_2', 'loss_reason']
        df = pd.DataFrame(self.dup_loss_records, columns=cols)
        path = os.path.join("results", f"duplet_losses_event{self.event_id}.xlsx")
        df.to_excel(path, index=False)
        print(f"Сохранено {len(df)} потерянных дуплетов в {path}")

    def save_triplet_losses(self):
        if not self.trip_loss_records:
            print("Потери триплетов отсутствуют.")
            return
        os.makedirs("results", exist_ok=True)
        cols = ['particle_id', 'hit_id_1', 'hit_id_2', 'hit_id_3', 'z_1', 'z_2', 'z_3', 'reason_edge_1_2', 'reason_edge_2_3']
        df = pd.DataFrame(self.trip_loss_records, columns=cols)
        path = os.path.join("results", f"triplet_losses_event{self.event_id}.xlsx")
        df.to_excel(path, index=False)
        print(f"Сохранено {len(df)} потерянных триплетов в {path}")

    def print_report(self):
        print("\nСТАТИСТИКА ПО ЗОНАМ:")
        print("┌──────┬─────────┬─────────┬─────────┬──────────┬──────────┐")
        print("│ Зона │  Z min  │  Z max  │  Хиты   │ Дуплеты  │ Триплеты │")
        print("├──────┼─────────┼─────────┼─────────┼──────────┼──────────┤")
        for z in range(self.n_zones):
            s = self.zone_stats[z]
            print(f"│{z:^6}│{self.zone_bounds_min[z]:>8.0f} │{self.zone_bounds_max[z]:>8.0f} │{s['h']:>8} │{s['d_c']:>9} │{s['t_c']:>9} │")
        print("└──────┴─────────┴─────────┴─────────┴──────────┴──────────┘")

        print("\nПОТЕРИ НА ГРАНИЦАХ ЗОН:")
        print("┌─────────┬─────────┬──────────┐")
        print("│ Граница │ Дуплеты │ Триплеты │")
        print("├─────────┼─────────┼──────────┤")
        for i in range(6):
            b_key = f"{i}_{i+1}"
            print(f"│ {b_key:^7} │ {self.dup_bl.get(b_key, 0):>7} │ {self.trip_bl.get(b_key, 0):>8} │")
        print("└─────────┴─────────┴──────────┘")

        valid_d = np.sum(self.dup_zones[:, 0] != -1)
        valid_t = np.sum(self.trip_zones[:, 0] != -1)
        check_d = valid_d + self.dup_boundary + self.dup_fatal
        check_t = valid_t + self.trip_boundary + self.trip_fatal

        print("\nОБЩАЯ СТАТИСТИКА:")
        print(f"  Всего хитов в событии   : {self.n_total_hits}")
        print(f"  Валидных хитов          : {self.n_valid_hits}")
        print(f"  Валидных дуплетов       : {valid_d}")
        print(f"  Потеряно на границах    : {self.dup_boundary}")
        print(f"  Fatal дуплеты           : {self.dup_fatal}")
        print(f"  БАЛАНС ДУПЛЕТОВ         : {'OK' if check_d == len(self.duplets) else 'ERROR'} ({check_d}/{len(self.duplets)})")
        
        print(f"  Валидных триплетов      : {valid_t}")
        print(f"  Потеряно на границах    : {self.trip_boundary}")
        print(f"  Fatal триплеты          : {self.trip_fatal}")
        print(f"  БАЛАНС ТРИПЛЕТОВ        : {'OK' if check_t == len(self.triplets) else 'ERROR'} ({check_t}/{len(self.triplets)})")
        print("="*60)

if __name__ == "__main__":
    validator = ZoneValidator()
    validator.run()