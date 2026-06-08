"""
graphics_result.py
Исправлена логика визуализации кадров, направление продления, фильтрация этапа 11.
Добавлен экспорт 2D-проекций (XY, XZ, YZ) в виде PNG.
Исправлены синтаксические ошибки и согласованы размерности цветов/сегментов.
"""
import zipfile
import pandas as pd
import numpy as np
import os
import time
import gc
import warnings
import plotly.graph_objects as go
from matplotlib.colors import to_hex
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

warnings.filterwarnings('ignore')

class GraphicsValidator:
    def __init__(self):
        self.archive = "train_2.zip"
        self.event_id = 2820
        self.data_dir = "data"
        self.min_hits_particle = 3
        self.n_zones = 7
        self.B_field = 3.8
        self.K_PT = 0.3 * self.B_field / 1000.0
        self.shown_tracks = 40
        self.rng = np.random.RandomState(50)
        
        self.zone_bounds_min = np.array([-3000, -2200, -1700, -700, 400, 900, 1700], dtype=np.float32)
        self.zone_bounds_max = np.array([-1700, -900, -400, 700, 1700, 2200, 3000], dtype=np.float32)
        
        self.dup_params = np.array([
            [0.10, 0.14, -50.0, 250.0, 800.0, 0.03], [0.15, 0.25, -40.0, 210.0, 600.0, 0.04],
            [0.20, 0.30, -15.0, 200.0,   400.0, 0.05], [0.25, 0.35,  0.0,  200.0, 300.0, 0.06],
            [0.20, 0.30, -15.0, 200.0, 400.0, 0.05], [0.15, 0.22, -40.0, 210.0, 600.0, 0.04],
            [0.10, 0.14, -50.0, 250.0,   800.0, 0.03]
        ], dtype=np.float32)
        
        self.trip_params = np.array([
            [0.001, 0.70, 50000.0, 0.15, 0.020, 600.0, 0.5, 70000.0, 0.75, 1.75],
            [0.001, 0.65, 45000.0, 0.12, 0.023, 400.0, 0.5, 40000.0, 0.75, 1.75],
            [0.001, 0.60, 40000.0, 0.10, 0.024, 200.0, 0.5, 27000.0, 0.75, 1.75],
            [0.001, 0.50, 30000.0, 0.08, 0.025,  80.0, 0.5, 12000.0, 0.75, 1.75],
            [0.001, 0.60, 40000.0, 0.10, 0.024, 200.0, 0.5, 27000.0, 0.75, 1.75],
            [0.001, 0.65, 45000.0, 0.12, 0.023, 400.0, 0.5, 40000.0, 0.75, 1.75],
            [0.001, 0.70, 50000.0, 0.15, 0.020, 600.0, 0.5, 70000.0, 0.75, 1.75]
        ], dtype=np.float32)
        
        self.dup_max_dist_sq = np.array([900.0, 800.0, 600.0, 400.0, 600.0, 800.0, 900.0], dtype=np.float32) ** 2
        
        self.x = self.y = self.z = self.particles = None
        self.truth_hit = self.noise_hit = self.valid_hit = None
        self.phi = self.eta = self.r = self.length_sq = None
        self.track_offsets = np.array([], dtype=np.int64)
        self.track_counts = np.array([], dtype=np.int64)
        
        self.n_total_hits = 0; self.n_valid_hits = 0; self.n_tracks = 0; self.n_displayed_tracks = 0
        self.selected_tracks = np.array([], dtype=np.int64)
        self.selected_hit_mask = np.zeros(0, dtype=bool)
         
        self.x_v = self.y_v = self.z_v = self.p_v = None
        self.z_min = self.z_max = self.x_min = self.x_max = self.y_min = self.y_max = 0.0

    def run(self):
        print(f"[{time.strftime('%H:%M:%S')}] запуск модуля визуализации события {self.event_id}")
        t0 = time.time()
        os.makedirs("results", exist_ok=True)
        self.load_and_prepare_data()
        self.visualize_tracks()
        print(f"\n[{time.strftime('%H:%M:%S')}] подготовка и визуализация завершены")
        print(f"  всего хитов в архиве   : {self.n_total_hits}")
        print(f"  валидных хитов (>=3)   : {self.n_valid_hits}")
        print(f"  валидных треков        : {self.n_tracks}")
        print(f"  отображаемых треков    : {self.n_displayed_tracks}")
        print(f"  время выполнения       : {time.time()-t0:.2f} сек")

    def load_and_prepare_data(self):
        print("  [1/2] чтение и подготовка данных")
        archive_path = os.path.join(self.data_dir, self.archive)
        prefix = f"train_2/event{self.event_id:09d}"
        
        with zipfile.ZipFile(archive_path, 'r') as zf:
            hits_df = pd.read_csv(zf.open(f"{prefix}-hits.csv"))
            truth_df = pd.read_csv(zf.open(f"{prefix}-truth.csv"))
            
        self.n_total_hits = len(hits_df)
        self.x = hits_df['x'].values.astype(np.float32)
        self.y = hits_df['y'].values.astype(np.float32)
        self.z = hits_df['z'].values.astype(np.float32)
        self.particles = truth_df['particle_id'].values.astype(np.int64)
        del hits_df, truth_df; gc.collect()
        
        self.truth_hit = self.particles > 0; self.noise_hit = ~self.truth_hit
        valid_pids, counts = np.unique(self.particles[self.truth_hit], return_counts=True)
        self.valid_hit = np.isin(self.particles, valid_pids[counts >= self.min_hits_particle])
        self.n_valid_hits = np.sum(self.valid_hit)
        
        self.r = np.hypot(self.x, self.y, dtype=np.float32)
        self.phi = np.arctan2(self.y, self.x, dtype=np.float32)
        theta = np.clip(np.arctan2(self.r, np.abs(self.z), dtype=np.float32), 1e-10, np.pi - 1e-10)
        self.eta = np.where(np.isfinite((eta := -np.log(np.tan(theta / 2.0), dtype=np.float32))), eta, 0.0)
        
        self.length_sq = self.x**2 + self.y**2 + self.z**2
        valid_indices = np.where(self.valid_hit)[0]
        valid_particles = self.particles[self.valid_hit]
        valid_length_sq = self.length_sq[self.valid_hit]
        
        order = np.lexsort((valid_length_sq, valid_particles))
        sorted_valid_indices = valid_indices[order]
        sorted_valid_particles = valid_particles[order]
        
        _, self.track_offsets = np.unique(sorted_valid_particles, return_index=True)
        self.track_offsets = np.append(self.track_offsets, len(sorted_valid_indices))
        self.track_counts = np.diff(self.track_offsets)
        self.n_tracks = len(self.track_counts)
        self.valid_sorted_indices = sorted_valid_indices
        
        self.selected_hit_mask = np.zeros(self.n_valid_hits, dtype=bool)
        print(f"    успешно загружено: {self.n_valid_hits} валидных хитов из {self.n_total_hits}, {self.n_tracks} треков")

    def visualize_tracks(self):
        print("  [2/2] генерация 3D визуализации и 2D проекций")
        mono_mask = np.zeros(self.n_tracks, dtype=bool)
        for i in range(self.n_tracks):
            start_idx, end_idx = self.track_offsets[i], self.track_offsets[i+1]
            hit_indices = self.valid_sorted_indices[start_idx:end_idx]
            d = np.diff(self.z[hit_indices])
            mono_mask[i] = np.all(d >= 0) or np.all(d <= 0)
            
        selected = self.rng.permutation(np.where(mono_mask)[0])[:self.shown_tracks]
        self.n_displayed_tracks = len(selected)
        self.selected_tracks = selected
        
        valid_cumsum = np.cumsum(self.valid_hit)
        selected_hit_indices = np.concatenate([
            self.valid_sorted_indices[self.track_offsets[i]:self.track_offsets[i+1]] for i in selected
        ])
        selected_valid_indices = valid_cumsum[selected_hit_indices] - 1
        self.selected_hit_mask[selected_valid_indices] = True
        
        colors = [to_hex(cm.hsv(i / max(1, self.n_displayed_tracks - 1))) for i in range(self.n_displayed_tracks)]
        
        # --- 3D Plotly Export ---
        fig_3d = go.Figure()
        for i, idx_track in enumerate(selected):
            start_idx, end_idx = self.track_offsets[idx_track], self.track_offsets[idx_track+1]
            hit_indices = self.valid_sorted_indices[start_idx:end_idx]
            fig_3d.add_trace(go.Scatter3d(x=self.z[hit_indices], y=self.x[hit_indices], z=self.y[hit_indices],
                mode='lines', line=dict(color=colors[i], width=2), showlegend=False))
            
        fig_3d.update_layout(title=f"event {self.event_id} ({self.n_displayed_tracks} tracks)",
            scene=dict(xaxis_title="Z", yaxis_title="X", zaxis_title="Y", aspectmode="data"),
            template="plotly_white", showlegend=False, margin=dict(l=0, r=0, b=0, t=40))
        fig_3d.write_html("results/tracks_3d.html", include_plotlyjs="cdn")
        print("    сохранено: results/tracks_3d.html")
        
        # --- Подготовка данных для 2D проекций ---
        all_segs_3d = []
        all_colors = []
        for i, idx_track in enumerate(selected):
            start_idx, end_idx = self.track_offsets[idx_track], self.track_offsets[idx_track+1]
            hit_indices = self.valid_sorted_indices[start_idx:end_idx]
            # Порядок осей [Z, X, Y] соответствует настройкам 3D-графика
            pts_3d = np.column_stack([self.z[hit_indices], self.x[hit_indices], self.y[hit_indices]])

            if len(pts_3d) > 1:
                # Формируем сегменты: (N_segments, 2, 3)
                segs = np.stack([pts_3d[:-1], pts_3d[1:]], axis=1)
                all_segs_3d.append(segs)
                all_colors.extend([colors[i]] * len(segs))

        if all_segs_3d:
            all_segs_3d = np.vstack(all_segs_3d)
            self._export_projections(all_segs_3d, all_colors, "results/tracks_2d", f"event {self.event_id}")

    def _export_projections(self, segs_3d, colors, base_filename, title_prefix):
        """Сохраняет три 2D-проекции (XY, XZ, YZ) через matplotlib."""
        # segs_3d имеет форму (N, 2, 3) и соответствует осям [Z, X, Y]
        planes = [
            ("xy", 1, 2, "X", "Y"), # X (idx 1), Y (idx 2)
            ("xz", 1, 0, "X", "Z"), # X (idx 1), Z (idx 0)
            ("yz", 2, 0, "Y", "Z")  # Y (idx 2), Z (idx 0)
        ]

        for plane_name, ix, iy, xlabel, ylabel in planes:
            fig, ax = plt.subplots(figsize=(8, 8), facecolor="#FFFFFF")
            ax.set_facecolor("#FFFFFF")

            # Проецируем сегменты на выбранную плоскость
            segs_2d = segs_3d[:, :, [ix, iy]]
            lines = [(s[0], s[1]) for s in segs_2d]

            lc = LineCollection(lines, colors=colors, linewidths=1.5, alpha=0.9)
            ax.add_collection(lc)

            ax.autoscale_view()
            ax.set_title(f"{title_prefix} ({plane_name.upper()} projection)", fontsize=13, pad=8)
            ax.set_xlabel(xlabel, fontsize=11)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

            out_path = f"{base_filename}_{plane_name}.png"
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        print(f"    сохранено: {base_filename}_*.png")

if __name__ == "__main__":
    validator = GraphicsValidator()
    validator.run()