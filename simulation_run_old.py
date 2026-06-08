import os
import time
import gc
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from numba import njit, float32, int64, bool_

# ── Потоковое ядро: глобальные индексы, один проход по хитам, два прохода по памяти ──
@njit(cache=True, fastmath=True)
def _stream_duplets_global_numba(x, y, z, r, phi, eta, zone_ids, max_dist_sq, dup_params, 
                                 sel_mask, K_PT, n_hits):
    # ── ПРОХОД 1: ТОЧНЫЙ ПОДСЧЁТ ──
    c_raw = 0; c_raw_viz = 0; c_filt = 0; c_filt_viz = 0

    for h1 in range(n_hits):
        z_id = zone_ids[h1]
        if z_id == -1: continue
        
        lim = max_dist_sq[z_id]
        max_de, max_dp, min_r, max_r, max_z, min_pt = dup_params[z_id]
        is_sel = sel_mask[h1]
        x1, y1, z1 = x[h1], y[h1], z[h1]
        r1, ph1, et1 = r[h1], phi[h1], eta[h1]

        for h2 in range(h1 + 1, n_hits):
            dx = x1 - x[h2]; dy = y1 - y[h2]; dz = z1 - z[h2]
            dist_sq = dx*dx + dy*dy + dz*dz
            if dist_sq > lim: continue
            
            c_raw += 1
            if is_sel: c_raw_viz += 1
            
            # ── INLINE-ФИЛЬТРЫ (Этап 3) ──
            r2, ph2, et2 = r[h2], phi[h2], eta[h2]
            dr = r2 - r1
            if dr < min_r or dr > max_r: continue
            
            dphi = abs(ph2 - ph1)
            if dphi > np.pi: dphi = 2.0*np.pi - dphi
            if dphi > max_dp: continue
            
            # Адаптивный eta-допуск: удваиваем лимит для пар, пересекающих z=0
            deta = abs(et2 - et1)
            eta_limit = max_de
            if (z1 * z[h2]) < 0.0:
                eta_limit = max_de * 2.0
            if deta > eta_limit: continue
            
            if abs(dz) > max_z: continue
            
            # Устойчивая оценка pT / радиуса кривизны
            # Исключаем вырожденные коллинеарные пары с малым dr и dphi (источник "перпендикулярных" артефактов)
            if abs(dr) < 1.0 and dphi < 0.01: continue 
            
            rm = (r1 + r2) * 0.5
            if abs(dr) < 1.0:
                # Если радиальный шаг минимален, используем оценку через угол и средний радиус
                R = max(r1, r2) / max(dphi, 0.01)
            else:
                den = 2.0 * abs(dr * dphi)
                R = (dr**2 + (rm*dphi)**2) / max(den, 1e-6)
                
            if K_PT * R < min_pt: continue
            
            c_filt += 1
            if is_sel: c_filt_viz += 1

    # ── ВЫДЕЛЕНИЕ ПАМЯТИ РОВНО ПО СЧЁТЧИКАМ ──
    raw_h1 = np.empty(c_raw, dtype=np.int64); raw_h2 = np.empty(c_raw, dtype=np.int64)
    raw_h1_viz = np.empty(c_raw_viz, dtype=np.int64); raw_h2_viz = np.empty(c_raw_viz, dtype=np.int64)
    filt_h1 = np.empty(c_filt, dtype=np.int64); filt_h2 = np.empty(c_filt, dtype=np.int64)
    filt_h1_viz = np.empty(c_filt_viz, dtype=np.int64); filt_h2_viz = np.empty(c_filt_viz, dtype=np.int64)

    ir, iv, if_, ifv = 0, 0, 0, 0

    # ── ПРОХОД 2: ЗАПОЛНЕНИЕ (идентичная логика) ──
    for h1 in range(n_hits):
        z_id = zone_ids[h1]
        if z_id == -1: continue
        
        lim = max_dist_sq[z_id]
        max_de, max_dp, min_r, max_r, max_z, min_pt = dup_params[z_id]
        is_sel = sel_mask[h1]
        x1, y1, z1 = x[h1], y[h1], z[h1]
        r1, ph1, et1 = r[h1], phi[h1], eta[h1]

        for h2 in range(h1 + 1, n_hits):
            dx = x1 - x[h2]; dy = y1 - y[h2]; dz = z1 - z[h2]
            dist_sq = dx*dx + dy*dy + dz*dz
            if dist_sq > lim: continue
                
            if is_sel:
                raw_h1[ir] = h1; raw_h2[ir] = h2; ir += 1
                
            r2, ph2, et2 = r[h2], phi[h2], eta[h2]
            dr = r2 - r1
            if dr < min_r or dr > max_r: continue
            
            dphi = abs(ph2 - ph1)
            if dphi > np.pi: dphi = 2.0*np.pi - dphi
            if dphi > max_dp: continue
            
            deta = abs(et2 - et1)
            eta_limit = max_de
            if (z1 * z[h2]) < 0.0:
                eta_limit = max_de * 2.0
            if deta > eta_limit: continue
            
            if abs(dz) > max_z: continue
            
            if abs(dr) < 1.0 and dphi < 0.01: continue 
            rm = (r1 + r2) * 0.5
            if abs(dr) < 1.0:
                R = max(r1, r2) / max(dphi, 0.01)
            else:
                den = 2.0 * abs(dr * dphi)
                R = (dr**2 + (rm*dphi)**2) / max(den, 1e-6)
                
            if K_PT * R < min_pt: continue
                
            filt_h1[if_] = h1; filt_h2[if_] = h2; if_ += 1
            if is_sel:
                filt_h1_viz[ifv] = h1; filt_h2_viz[ifv] = h2; ifv += 1
                
    return raw_h1, raw_h2, raw_h1_viz, raw_h2_viz, filt_h1, filt_h2, filt_h1_viz, filt_h2_viz, c_raw, c_filt

class GraphicsValidator:
    def __init__(self):
        # Конфигурация
        self.event_id = 2820
        self.archive = "train_2.zip"
        self.data_dir = "data"
        self.min_hits_particle = 3
        self.n_vis_hits = 100
        self.seed = 42
        self.rng = np.random.RandomState(self.seed)

        # Физические константы
        self.B_field = 3.8
        self.K_PT = 0.3 * self.B_field / 1000.0

        # Зонирование по Z (7 зон)
        self.zone_bounds_min = np.array([-3000, -2200, -1700, -700, 400, 900, 1700], dtype=np.float32)
        self.zone_bounds_max = np.array([-1700, -900, -400, 700, 1700, 2200, 3000], dtype=np.float32)
        self.n_zones = 7

        # Параметры дуплетов: [max_de, max_dp, min_r, max_r, max_z, min_pt]
        # min_r установлен в -5.0 для допуска малого обратного рассеяния без асимметрии
        self.dup_params = np.array([
            [0.15, 0.20,  -5.0, 250.0, 450.0, 0.030], # Зона 0
            [0.18, 0.25,  -5.0, 220.0, 400.0, 0.035], # Зона 1
            [0.22, 0.30,  -5.0, 200.0, 350.0, 0.040], # Зона 2
            [0.25, 0.35,  -5.0, 180.0, 300.0, 0.045], # Зона 3 (центр)
            [0.22, 0.30,  -5.0, 200.0, 350.0, 0.040], # Зона 4
            [0.18, 0.25,  -5.0, 220.0, 400.0, 0.035], # Зона 5
            [0.15, 0.20,  -5.0, 250.0, 450.0, 0.030]  # Зона 6
        ], dtype=np.float32)

        self.trip_params = np.array([
            [0.001, 1.20, 25000.0, 4.5, 3.0, 0.025, 0.025, 0.60, 6000.0],
            [0.001, 1.10, 22000.0, 4.0, 2.5, 0.030, 0.022, 0.55, 5000.0],
            [0.001, 1.00, 20000.0, 3.5, 2.0, 0.035, 0.020, 0.50, 4000.0],
            [0.001, 0.95, 18000.0, 3.0, 1.8, 0.040, 0.018, 0.45, 3500.0],
            [0.001, 1.00, 20000.0, 3.5, 2.0, 0.035, 0.020, 0.50, 4000.0],
            [0.001, 1.10, 22000.0, 4.0, 2.5, 0.030, 0.022, 0.55, 5000.0],
            [0.001, 1.20, 25000.0, 4.5, 3.0, 0.025, 0.025, 0.60, 6000.0]
        ], dtype=np.float32)

        self.dup_max_dist_sq = np.array([900.0, 800.0, 600.0, 400.0, 600.0, 800.0, 900.0], dtype=np.float32) ** 2

        # Глобальные исходные данные
        self.x = self.y = self.z = self.particles = None
        self.r = self.phi = self.eta = self.len_sq = None
        self.truth_mask = self.noise_mask = self.valid_mask = self.zone_masks = None
        self.sel_hit_mask = np.array([], dtype=bool)

        # Счётчики
        self.n_total_hits = 0
        self.n_noise = 0
        self.n_truth = 0
        self.n_valid = 0
        self.n_tracks_total = 0
        self.n_tracks_valid = 0

    def load_data(self):
        archive_path = os.path.join(self.data_dir, self.archive)
        if not os.path.exists(archive_path):
            raise FileNotFoundError(f"Архив не найден: {archive_path}")

        prefix = f"train_2/event{self.event_id:09d}"
        with zipfile.ZipFile(archive_path, 'r') as zf:
            hits_df = pd.read_csv(zf.open(f"{prefix}-hits.csv"))
            truth_df = pd.read_csv(zf.open(f"{prefix}-truth.csv"))

        # Прямое сохранение в глобальные массивы без модификаций
        self.x = hits_df['x'].values.astype(np.float32)
        self.y = hits_df['y'].values.astype(np.float32)
        self.z = hits_df['z'].values.astype(np.float32)
        self.particles = truth_df['particle_id'].values.astype(np.int64)
        self.n_total_hits = len(self.x)
        del hits_df, truth_df
        gc.collect()

        # Глобальные маски
        self.truth_mask = self.particles > 0
        self.noise_mask = ~self.truth_mask

        # Валидация треков (>= min_hits_particle)
        truth_pids = self.particles[self.truth_mask]
        if len(truth_pids) > 0:
            unique_pids, pid_counts = np.unique(truth_pids, return_counts=True)
            valid_pids = unique_pids[pid_counts >= self.min_hits_particle]
            self.valid_mask = np.isin(self.particles, valid_pids)
            self.n_tracks_total = len(unique_pids)
            self.n_tracks_valid = len(valid_pids)
        else:
            self.valid_mask = np.zeros(self.n_total_hits, dtype=bool)
            self.n_tracks_total = 0
            self.n_tracks_valid = 0

        # Подсчёт статистики
        self.n_noise = np.count_nonzero(self.noise_mask)
        self.n_truth = np.count_nonzero(self.truth_mask)
        self.n_valid = np.count_nonzero(self.valid_mask)

        # Зонные маски (2D булев массив shape: (n_zones, n_total_hits))
        self.zone_masks = np.empty((self.n_zones, self.n_total_hits), dtype=bool)
        for i in range(self.n_zones):
            self.zone_masks[i] = (self.z >= self.zone_bounds_min[i]) & (self.z <= self.zone_bounds_max[i])

    def prepare_data(self):
        # Векторные вычисления физических параметров для ВСЕХ хитов (глобально)
        self.r = np.hypot(self.x, self.y).astype(np.float32)
        self.phi = np.arctan2(self.y, self.x).astype(np.float32)

        # Theta & Eta (защита от деления на ноль и переполнения логарифма)
        z_abs = np.where(self.z == 0, 1e-9, np.abs(self.z))
        theta = np.arctan2(self.r, z_abs)
        theta = np.clip(theta, 1e-5, np.pi - 1e-5)
        raw_eta = -np.log(np.tan(theta * 0.5))
        self.eta = np.where(np.isfinite(raw_eta), raw_eta, 0.0).astype(np.float32)

        self.len_sq = (self.x**2 + self.y**2 + self.z**2).astype(np.float32)

        # Инициализация глобальной маски визуализации (длина n_total_hits)
        self.sel_hit_mask = np.zeros(self.n_total_hits, dtype=bool)
        n_sel = min(self.n_vis_hits, self.n_total_hits)
        if n_sel > 0:
            # Для стабильности графического вывода выбираем из валидных хитов,
            # но маска остаётся глобальной и индексирует исходные данные напрямую.
            valid_global_idx = np.where(self.valid_mask)[0]
            if len(valid_global_idx) > 0:
                sel_local = self.rng.choice(len(valid_global_idx), min(n_sel, len(valid_global_idx)), replace=False)
                self.sel_hit_mask[valid_global_idx[sel_local]] = True
    
    def run(self):
        t0 = time.time()
        os.makedirs("results", exist_ok=True)
        print(f"[{time.strftime('%H:%M:%S')}] Запуск Этапа 0: Инициализация и подготовка (Event {self.event_id})")
        self.load_data()
        self.prepare_data()
        try:
            self.pipeline_simulation()
            dt = time.time() - t0
            print(f"\n[{time.strftime('%H:%M:%S')}] Полный цикл завершён за {dt:.2f} сек.")
            print(f"  Всего хитов в архиве      : {self.n_total_hits}")
            print(f"  Шумовые хиты (pid=0)      : {self.n_noise}")
            print(f"  Истинные хиты (pid>0)     : {self.n_truth}")
            print(f"  Валидные хитов (>=3)      : {self.n_valid}")
            print(f"  Всего уникальных треков   : {self.n_tracks_total}")
            print(f"  Валидных треков           : {self.n_tracks_valid}")
        except Exception as e:
            print(f"\n[!] Критическая ошибка: {e}")
            raise
        finally:
            gc.collect()
    
    def pipeline_simulation(self):
        print(f"\n[{time.strftime('%H:%M:%S')}] Запуск конвейера симуляции...")
        t_start = time.time()
        os.makedirs("results", exist_ok=True)

        # Этап 1
        self.stage1()
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 1/11 завершён.")

        h_off, h_idx, n_raw, n_filt = self.stage2_3()
        print(f"  [Статистика] Создано дуплетов (Этап 2): {n_raw}")
        print(f"  [Статистика] Прошло фильтрацию (Этап 3): {n_filt}")
        print(f"  [{time.strftime('%H:%M:%S')}] Этапы 2 и 3 из 11 завершены.")

        # Этап 4
        t_h1, t_h2, t_h3 = self.stage4(h_off, h_idx)
        n_trip_raw = len(t_h1)
        print(f"  [Статистика] Всего триплетов после Этапа 4: {n_trip_raw}")
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 4/11 завершён.")
        del h_off, h_idx; gc.collect()

        # Этап 5
        f_h1, f_h2, f_h3 = self.stage5(t_h1, t_h2, t_h3)
        n_trip_filt = len(f_h1)
        print(f"  [Статистика] Всего триплетов после Этапа 5: {n_trip_filt}")
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 5/11 завершён.")
        del t_h1, t_h2, t_h3; gc.collect()

        t_elapsed = time.time() - t_start
        print(f"\n[{time.strftime('%H:%M:%S')}] Конвейер симуляции остановлен после Этапа 5/11 за {t_elapsed:.2f} сек.")

    def _colorize_by_z(self, z_vals):
        t = np.clip(np.abs(z_vals) / 3000.0, 0.0, 1.0)
        colors = np.zeros((len(t), 4))
        colors[:, 0] = 0.0
        colors[:, 1] = t
        colors[:, 2] = 1.0 - t
        colors[:, 3] = 1.0
        return colors

    def _create_projection(self, plane):
        fig, ax = plt.subplots(figsize=(12, 10), dpi=120)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3, linestyle='--')
        
        if plane == 'XY':
            ax.set_xlim(-1000, 1000)
            ax.set_ylim(-1000, 1000)
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
        elif plane == 'YZ':
            ax.set_xlim(-3000, 3000)
            ax.set_ylim(-1000, 1000)
            ax.set_xlabel('Z')
            ax.set_ylabel('Y')
        elif plane == 'ZX':
            ax.set_xlim(-3000, 3000)
            ax.set_ylim(-1000, 1000)
            ax.set_xlabel('Z')
            ax.set_ylabel('X')
        else:
            raise ValueError(f"Неизвестная проекция: {plane}")
            
        return fig, ax
    
    def _assign_zones_global(self):
        # Жёсткий приоритет зон по ТЗ:
        # z >= 0 : [3, 4, 5, 6]
        # z < 0  : [3, 2, 1, 0]
        global_zone_ids = np.full(self.n_total_hits, -1, dtype=np.int8)
        for i in range(self.n_total_hits):
            z_val = self.z[i]
            if z_val >= 0.0:
                for z_idx in (3, 4, 5, 6):
                    if self.zone_bounds_min[z_idx] <= z_val <= self.zone_bounds_max[z_idx]:
                        global_zone_ids[i] = z_idx
                        break
            else:
                for z_idx in (3, 2, 1, 0):
                    if self.zone_bounds_min[z_idx] <= z_val <= self.zone_bounds_max[z_idx]:
                        global_zone_ids[i] = z_idx
                        break
        return global_zone_ids

    def stage1(self):
        # Индексы выбранных хитов теперь берутся из глобальной маски (длина n_total_hits)
        hit_indices = np.where(self.sel_hit_mask)[0]
        if len(hit_indices) == 0:
            print("  [!] Нет хитов для визуализации на Этапе 1.")
            return

        # Прямая индексация глобальных массивов без локальных копий
        x_sel = self.x[hit_indices]
        y_sel = self.y[hit_indices]
        z_sel = self.z[hit_indices]
        colors = self._colorize_by_z(z_sel)
        n_elem = len(hit_indices)
        title_prefix = "Stage 1: Selected Hits"

        for plane in ['XY', 'YZ', 'ZX']:
            fig, ax = self._create_projection(plane)
            if plane == 'XY':
                ax.scatter(x_sel, y_sel, c=colors, s=15, alpha=0.85, edgecolors='white', linewidths=0.3)
            elif plane == 'YZ':
                ax.scatter(z_sel, y_sel, c=colors, s=15, alpha=0.85, edgecolors='white', linewidths=0.3)
            elif plane == 'ZX':
                ax.scatter(z_sel, x_sel, c=colors, s=15, alpha=0.85, edgecolors='white', linewidths=0.3)

            ax.set_title(f"{title_prefix} [{plane}] - {n_elem} hits", fontsize=12, pad=8)
            filename = f"results/stage_01_{plane.lower()}.png"
            fig.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close(fig)
            gc.collect()
            print(f"  Сохранено: {filename}")

    def stage2_3(self):
        # 1. Глобальное назначение зон (один раз, вне ядра)
        global_zone_ids = self._assign_zones_global()

        # 2. Потоковое вычисление + фильтрация + захват viz
        (raw_h1, raw_h2, raw_h1_viz, raw_h2_viz, 
         filt_h1, filt_h2, filt_h1_viz, filt_h2_viz, 
         c_raw, c_filt) = _stream_duplets_global_numba(
            self.x, self.y, self.z, self.r, self.phi, self.eta, 
            global_zone_ids, self.dup_max_dist_sq, self.dup_params,
            self.sel_hit_mask, self.K_PT, self.n_total_hits
        )

        # 3. Визуализация Этапа 2 (сырые дуплеты)
        if len(raw_h1_viz) > 0:
            z_sel = self.z[raw_h1_viz]
            colors = self._colorize_by_z(z_sel)
            for plane in ['XY', 'YZ', 'ZX']:
                fig, ax = self._create_projection(plane)
                if plane == 'XY': c1, c2, r1, r2 = self.x[raw_h1_viz], self.x[raw_h2_viz], self.y[raw_h1_viz], self.y[raw_h2_viz]
                elif plane == 'YZ': c1, c2, r1, r2 = self.z[raw_h1_viz], self.z[raw_h2_viz], self.y[raw_h1_viz], self.y[raw_h2_viz]
                else: c1, c2, r1, r2 = self.z[raw_h1_viz], self.z[raw_h2_viz], self.x[raw_h1_viz], self.x[raw_h2_viz]
                lines = np.stack([np.column_stack((c1, r1)), np.column_stack((c2, r2))], axis=1)
                ax.add_collection(LineCollection(lines, colors=colors[:, :3], linewidths=1.0, alpha=0.75))
                ax.set_title(f"Stage 2: Raw Duplets [{plane}] - {c_raw} pairs", fontsize=12, pad=8)
                fig.savefig(f"results/stage_02_{plane.lower()}.png", dpi=150, bbox_inches='tight')
                plt.close(fig); gc.collect()

        # 4. Визуализация Этапа 3 (отфильтрованные дуплеты)
        if len(filt_h1_viz) > 0:
            z_sel = self.z[filt_h1_viz]
            colors = self._colorize_by_z(z_sel)
            for plane in ['XY', 'YZ', 'ZX']:
                fig, ax = self._create_projection(plane)
                if plane == 'XY': c1, c2, r1, r2 = self.x[filt_h1_viz], self.x[filt_h2_viz], self.y[filt_h1_viz], self.y[filt_h2_viz]
                elif plane == 'YZ': c1, c2, r1, r2 = self.z[filt_h1_viz], self.z[filt_h2_viz], self.y[filt_h1_viz], self.y[filt_h2_viz]
                else: c1, c2, r1, r2 = self.z[filt_h1_viz], self.z[filt_h2_viz], self.x[filt_h1_viz], self.x[filt_h2_viz]
                lines = np.stack([np.column_stack((c1, r1)), np.column_stack((c2, r2))], axis=1)
                ax.add_collection(LineCollection(lines, colors=colors[:, :3], linewidths=1.0, alpha=0.75))
                ax.set_title(f"Stage 3: Filtered Duplets [{plane}] - {c_filt} pairs", fontsize=12, pad=8)
                fig.savefig(f"results/stage_03_{plane.lower()}.png", dpi=150, bbox_inches='tight')
                plt.close(fig); gc.collect()

        # 5. Сборка глобального CSR (размер n_total_hits + 1)
        sort_idx = np.argsort(filt_h1, kind='stable')
        h1_sorted = filt_h1[sort_idx]
        h2_sorted = filt_h2[sort_idx]
        
        h1_off = np.empty(self.n_total_hits + 1, dtype=np.int64)
        h1_off[0] = 0
        h1_off[1:] = np.cumsum(np.bincount(h1_sorted, minlength=self.n_total_hits))
        
        return h1_off, h2_sorted, c_raw, c_filt

    def stage4(self, h_off, h_idx):
        # Генерация триплетов через центральный хит h2
        t_h1, t_h2, t_h3 = _build_triplets_kernel(h_off, h_idx, self.n_valid)
        if len(t_h1) == 0:
            print("  [!] Триплеты не найдены на Этапе 4.")
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        # Визуализация (фильтрация по sel_hit_mask + дедубликация)
        viz_mask = self.sel_hit_mask[t_h1]
        v1, v2, v3 = t_h1[viz_mask], t_h2[viz_mask], t_h3[viz_mask]
        if len(v1) > 0:
            viz_trips = np.column_stack((v1, v2, v3))
            viz_unique = np.unique(viz_trips, axis=0)
            v1, v2, v3 = viz_unique[:, 0], viz_unique[:, 1], viz_unique[:, 2]
            n_viz = len(v1)

            z_sel = self.z_v[v1]
            colors = self._colorize_by_z(z_sel)
            title_prefix = "Stage 4: Generated Triplets"

            for plane in ['XY', 'YZ', 'ZX']:
                fig, ax = self._create_projection(plane)
                if plane == 'XY':
                    c1, c2, c3 = self.x_v[v1], self.x_v[v2], self.x_v[v3]
                    r1, r2, r3 = self.y_v[v1], self.y_v[v2], self.y_v[v3]
                elif plane == 'YZ':
                    c1, c2, c3 = self.z_v[v1], self.z_v[v2], self.z_v[v3]
                    r1, r2, r3 = self.y_v[v1], self.y_v[v2], self.y_v[v3]
                else:
                    c1, c2, c3 = self.z_v[v1], self.z_v[v2], self.z_v[v3]
                    r1, r2, r3 = self.x_v[v1], self.x_v[v2], self.x_v[v3]

                seg1 = np.column_stack([np.column_stack((c1, r1)), np.column_stack((c2, r2))])
                seg2 = np.column_stack([np.column_stack((c2, r2)), np.column_stack((c3, r3))])
                lines = np.stack([seg1, seg2], axis=1).reshape(-1, 2, 2)
                
                lc = LineCollection(lines, colors=np.repeat(colors[:, :3], 2, axis=0), linewidths=1.0, alpha=0.75)
                ax.add_collection(lc)
                ax.set_title(f"{title_prefix} [{plane}] - {n_viz} triplets", fontsize=12, pad=8)
                filename = f"results/stage_04_{plane.lower()}.png"
                fig.savefig(filename, dpi=150, bbox_inches='tight')
                plt.close(fig)
                gc.collect()
                print(f"  Сохранено: {filename}")
        else:
            print("  [!] Нет триплетов для визуализации на Этапе 4.")

        return t_h1, t_h2, t_h3

    def stage5(self, t_h1, t_h2, t_h3):
        mask = _filter_triplets_kernel(
            t_h1, t_h2, t_h3, self.x_v, self.y_v, self.z_v, self.r_v, self.phi_v,
            self.K_PT, self.trip_params, self.zone_bounds_min, self.zone_bounds_max
        )

        f_h1, f_h2, f_h3 = t_h1[mask], t_h2[mask], t_h3[mask]
        if len(f_h1) == 0:
            print("  [!] Триплеты не прошли фильтрацию на Этапе 5.")
            return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)

        # Визуализация
        viz_mask = self.sel_hit_mask[f_h1]
        v1, v2, v3 = f_h1[viz_mask], f_h2[viz_mask], f_h3[viz_mask]
        if len(v1) > 0:
            viz_trips = np.column_stack((v1, v2, v3))
            viz_unique = np.unique(viz_trips, axis=0)
            v1, v2, v3 = viz_unique[:, 0], viz_unique[:, 1], viz_unique[:, 2]
            n_viz = len(v1)

            z_sel = self.z_v[v1]
            colors = self._colorize_by_z(z_sel)
            title_prefix = "Stage 5: Filtered Triplets"

            for plane in ['XY', 'YZ', 'ZX']:
                fig, ax = self._create_projection(plane)
                if plane == 'XY':
                    c1, c2, c3 = self.x_v[v1], self.x_v[v2], self.x_v[v3]
                    r1, r2, r3 = self.y_v[v1], self.y_v[v2], self.y_v[v3]
                elif plane == 'YZ':
                    c1, c2, c3 = self.z_v[v1], self.z_v[v2], self.z_v[v3]
                    r1, r2, r3 = self.y_v[v1], self.y_v[v2], self.y_v[v3]
                else:
                    c1, c2, c3 = self.z_v[v1], self.z_v[v2], self.z_v[v3]
                    r1, r2, r3 = self.x_v[v1], self.x_v[v2], self.x_v[v3]

                seg1 = np.column_stack([np.column_stack((c1, r1)), np.column_stack((c2, r2))])
                seg2 = np.column_stack([np.column_stack((c2, r2)), np.column_stack((c3, r3))])
                lines = np.stack([seg1, seg2], axis=1).reshape(-1, 2, 2)
                
                lc = LineCollection(lines, colors=np.repeat(colors[:, :3], 2, axis=0), linewidths=1.0, alpha=0.75)
                ax.add_collection(lc)
                ax.set_title(f"{title_prefix} [{plane}] - {n_viz} triplets", fontsize=12, pad=8)
                filename = f"results/stage_05_{plane.lower()}.png"
                fig.savefig(filename, dpi=150, bbox_inches='tight')
                plt.close(fig)
                gc.collect()
                print(f"  Сохранено: {filename}")
        else:
            print("  [!] Нет триплетов для визуализации на Этапе 5.")

        return f_h1, f_h2, f_h3


validator = GraphicsValidator()
validator.run()