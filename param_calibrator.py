"""
calibrate_seeds_final.py
Линейная калибровка порогов с точным зеркалированием логики real_validation.py.
Исправлена ошибка перекрытия переменных, добавлены защитные ограничения и чёткий вывод.
"""
import gc
import zipfile
import pandas as pd
import numpy as np
import os
import time
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1. КОНФИГУРАЦИЯ
# ==========================================
ARCHIVE = "train_2.zip"
EVENT_ID = 2830
DATA_DIR = "data"
B_FIELD = 3.8
K_PT = 0.3 * B_FIELD / 1000.0

ZONE_MIN = np.array([-3000.0, -2200.0, -1700.0, -700.0, 400.0, 900.0, 1700.0], dtype=np.float32)
ZONE_MAX = np.array([-1700.0, -900.0, -400.0, 700.0, 1700.0, 2200.0, 3000.0], dtype=np.float32)

INT_PARAMS = {'min_radius_delta', 'max_radius_delta', 'max_z_delta', 
              'max_radius_for_pt100', 'max_d0_base', 'helix_pitch_max'}

TARGET_D = (0.900, 0.905)
TARGET_T = (0.700, 0.705)

INIT_DUP = {
    'max_z_delta': np.array([800, 600, 400, 300, 400, 600, 800], dtype=np.float32),
    'min_radius_delta': np.array([-50, -40, -15, 0, -15, -40, -50], dtype=np.float32),
    'max_radius_delta': np.array([250, 210, 200, 200, 200, 210, 250], dtype=np.float32),
    'max_dphi': np.array([0.14, 0.25, 0.30, 0.35, 0.30, 0.22, 0.14], dtype=np.float32),
    'max_deta': np.array([0.10, 0.15, 0.20, 0.25, 0.20, 0.15, 0.10], dtype=np.float32),
    'min_pt_duplet': np.array([0.03, 0.04, 0.05, 0.06, 0.05, 0.04, 0.03], dtype=np.float32)
}

INIT_TRIP = {
    'min_triangle_angle': np.array([0.001]*7, dtype=np.float32),
    'max_triangle_angle': np.array([0.70, 0.65, 0.60, 0.50, 0.60, 0.65, 0.70], dtype=np.float32),
    'max_radius_for_pt100': np.array([50000, 45000, 40000, 30000, 40000, 45000, 50000], dtype=np.float32),
    'max_d0_base': np.array([600, 400, 200, 80, 200, 400, 600], dtype=np.float32),
    'max_radius_std': np.array([0.5]*7, dtype=np.float32),
    'min_pt': np.array([0.15, 0.12, 0.1, 0.08, 0.1, 0.12, 0.15], dtype=np.float32),
    'max_curvature': np.array([0.020, 0.023, 0.024, 0.025, 0.024, 0.023, 0.020], dtype=np.float32),
    'helix_pitch_max': np.array([70000, 40000, 27000, 12000, 27000, 40000, 70000], dtype=np.float32),
    'pt_cons_max_low': np.array([0.75]*7, dtype=np.float32),
    'pt_cons_min_high': np.array([1.75]*7, dtype=np.float32)
}

# ==========================================
# 2. ЗАГРУЗКА И МЕТРИКИ (ИСПРАВЛЕНО ПЕРЕКРЫТИЕ ИМЁН)
# ==========================================
def load_data():
    print("[1/3] Загрузка данных...")
    archive_path = os.path.join(DATA_DIR, ARCHIVE)
    prefix = f"train_2/event{EVENT_ID:09d}"
    with zipfile.ZipFile(archive_path, 'r') as zf:
        hits_df = pd.read_csv(zf.open(f"{prefix}-hits.csv"))
        truth_df = pd.read_csv(zf.open(f"{prefix}-truth.csv"))
        
    x = hits_df['x'].to_numpy(dtype=np.float32)
    y = hits_df['y'].to_numpy(dtype=np.float32)
    z = hits_df['z'].to_numpy(dtype=np.float32)
    p_ids = truth_df['particle_id'].to_numpy(dtype=np.int64)
    length_sq = (x.astype(np.float64))**2 + (y.astype(np.float64))**2 + (z.astype(np.float64))**2
    
    r = np.hypot(x, y, dtype=np.float32)
    phi = np.arctan2(y, x, dtype=np.float32)
    theta = np.clip(np.arctan2(r, np.abs(z), dtype=np.float32), 1e-6, np.pi - 1e-6)
    eta = -np.log(np.tan(theta / 2.0), dtype=np.float32)
    eta = np.where(np.isfinite(eta), eta, 0.0).astype(np.float32)
    
    truth_pids = p_ids[p_ids != 0]
    unique_pids, counts = np.unique(truth_pids, return_counts=True)
    long_tracks = unique_pids[counts > 2]
    valid_mask = np.isin(p_ids, long_tracks)
    
    del hits_df, truth_df; gc.collect()
    return x, y, z, r, phi, eta, p_ids, length_sq, valid_mask

def compute_truth_metrics(x, y, z_arr, r, phi, eta, p_ids, length_sq, valid_mask, z_min, z_max):
    print("[2/3] Вычисление truth-метрик...")
    v_idx = np.flatnonzero(valid_mask)
    v_pids = p_ids[v_idx]
    v_lens = length_sq[v_idx]
    order = np.lexsort((v_lens, v_pids))
    v_idx, v_pids = v_idx[order], v_pids[order]
    
    diff = np.diff(v_pids)
    bounds = np.flatnonzero(diff != 0) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(v_pids)]))
    
    dup_m = {i: {} for i in range(7)}
    trip_m = {i: {} for i in range(7)}
    stats = np.zeros(7, dtype=[('h','i8'),('v_d','i8'),('v_t','i8')])
    
    # ИСПОЛЬЗУЕМ z_idx ДЛЯ ЦИКЛА, ЧТОБЫ НЕ ПЕРЕКРЫТЬ z_arr
    for z_idx in range(7):
        mask_z = (z_arr[v_idx] >= z_min[z_idx]) & (z_arr[v_idx] <= z_max[z_idx])
        h_in_z = v_idx[mask_z]
        stats[z_idx]['h'] = len(h_in_z)
        if len(h_in_z) == 0: continue
        
        hit_set = set(h_in_z)
        d1, d2 = [], []
        t1, t2, t3 = [], [], []
        
        for s, e in zip(starts, ends):
            track = v_idx[s:e]
            t_in = [h for h in track if h in hit_set]
            if len(t_in) < 2: continue
            for i in range(len(t_in)-1): d1.append(t_in[i]); d2.append(t_in[i+1])
            if len(t_in) >= 3:
                for i in range(len(t_in)-2):
                    t1.append(t_in[i]); t2.append(t_in[i+1]); t3.append(t_in[i+2])
                    
        d1, d2 = np.array(d1, dtype=np.int64), np.array(d2, dtype=np.int64)
        if len(d1) > 0:
            stats[z_idx]['v_d'] = len(d1)
            dz = np.abs(z_arr[d2] - z_arr[d1])
            dr = r[d2] - r[d1]
            dphi = np.abs(phi[d2] - phi[d1])
            dphi = np.where(dphi > np.pi, 2*np.pi - dphi, dphi)
            deta = np.abs(eta[d2] - eta[d1])
            r_mean = (r[d1] + r[d2]) * 0.5
            denom = 2.0 * np.maximum(np.abs(dr * dphi), 1e-10)
            R_dup = (dr**2 + (r_mean * dphi)**2) / denom
            dup_m[z_idx] = {'dz': dz, 'dr': dr, 'dphi': dphi, 'deta': deta, 'pt': K_PT * R_dup}
            
        t1, t2, t3 = np.array(t1, dtype=np.int64), np.array(t2, dtype=np.int64), np.array(t3, dtype=np.int64)
        if len(t1) > 0:
            stats[z_idx]['v_t'] = len(t1)
            v1x, v1y, v1z = x[t2]-x[t1], y[t2]-y[t1], z_arr[t2]-z_arr[t1]
            v2x, v2y, v2z = x[t3]-x[t2], y[t3]-y[t2], z_arr[t3]-z_arr[t2]
            dot = v1x*v2x + v1y*v2y + v1z*v2z
            cx, cy, cz = v1y*v2z-v1z*v2y, v1z*v2x-v1x*v2z, v1x*v2y-v1y*v2x
            cross = np.sqrt(cx**2 + cy**2 + cz**2)
            angle = np.arctan2(cross, dot)
            
            area_xy = 0.5 * np.abs((x[t2]-x[t1])*(y[t3]-y[t1]) - (x[t3]-x[t1])*(y[t2]-y[t1]))
            sa = np.hypot(x[t2]-x[t1], y[t2]-y[t1])
            sb = np.hypot(x[t3]-x[t2], y[t3]-y[t2])
            sc = np.hypot(x[t3]-x[t1], y[t3]-y[t1])
            R_trip = (sa * sb * sc) / np.maximum(4.0 * area_xy, 1e-10)
            
            D_det = 2.0 * (x[t1]*(y[t2]-y[t3]) + x[t2]*(y[t3]-y[t1]) + x[t3]*(y[t1]-y[t2]))
            Ux = ((x[t1]**2+y[t1]**2)*(y[t2]-y[t3]) + (x[t2]**2+y[t2]**2)*(y[t3]-y[t1]) + (x[t3]**2+y[t3]**2)*(y[t1]-y[t2])) / np.maximum(np.abs(D_det), 1e-6)
            Uy = ((x[t1]**2+y[t1]**2)*(x[t3]-x[t2]) + (x[t2]**2+y[t2]**2)*(x[t1]-x[t3]) + (x[t3]**2+y[t3]**2)*(x[t2]-x[t1])) / np.maximum(np.abs(D_det), 1e-6)
            
            z_mean = (z_arr[t1] + z_arr[t2] + z_arr[t3]) / 3.0
            d0_raw = np.abs(R_trip - np.hypot(Ux, Uy))
            d0_scaled = d0_raw / (1.0 + np.abs(z_mean) / 3000.0)
            
            r1, r2, r3 = np.hypot(x[t1]-Ux, y[t1]-Uy), np.hypot(x[t2]-Ux, y[t2]-Uy), np.hypot(x[t3]-Ux, y[t3]-Uy)
            rm = (r1+r2+r3)/3.0
            std_r = np.sqrt(((r1-rm)**2 + (r2-rm)**2 + (r3-rm)**2)/3.0)
            
            pt_val = K_PT * R_trip
            pt12, pt23 = K_PT * sa * 0.5, K_PT * sb * 0.5
            pt_avg = (pt12 + pt23) * 0.5
            pt_cons = np.where(pt_avg > 0.01, np.abs(pt12 - pt23)/pt_avg, 0.0)
            
            phi1, phi3 = np.arctan2(y[t1], x[t1]), np.arctan2(y[t3], x[t3])
            dphi_w = np.arctan2(np.sin(phi3-phi1), np.cos(phi3-phi1))
            pitch = np.abs(z_arr[t3] - z_arr[t1]) / np.maximum(np.abs(dphi_w), 0.01)
            
            trip_m[z_idx] = {'angle': angle, 'R': R_trip, 'd0': d0_scaled, 'std_r': std_r, 
                             'pt': pt_val, 'curv': 1.0/np.maximum(R_trip, 1e-10), 'pt_cons': pt_cons, 'pitch': pitch}
    return dup_m, trip_m, stats

# ==========================================
# 3. ЯДРО ОПТИМИЗАЦИИ
# ==========================================
def optimize_param(arr, start_val, param_name, t_low, t_high, extra_mask=None, max_iter=100):
    if len(arr) == 0: return float(start_val), 0, 0.0
    total = len(arr)
    is_int = param_name in INT_PARAMS
    min_step = 1.0 if is_int else 0.001
    
    tighten_dir = param_name.startswith('min_') or param_name in ('pt_cons_max_low', 'max_curvature')
    current = float(start_val)
    step = max(min_step, abs(current) * 0.01)
    if not is_int: step = round(step, 3)
    
    def calc_recall(val):
        if param_name == 'pt_cons_max_low': cond = arr <= val
        elif param_name == 'pt_cons_min_high': cond = extra_mask | (arr >= val)
        else: cond = (arr >= val) if tighten_dir else (arr <= val)
        if extra_mask is not None and param_name != 'pt_cons_min_high': cond = cond & extra_mask
        return np.sum(cond) / total

    last_val, last_rec = current, calc_recall(current)
    if t_low <= last_rec <= t_high: return last_val, int(last_rec * total), last_rec

    for _ in range(max_iter):
        candidate = current + step if tighten_dir else current - step
        if is_int: candidate = int(round(candidate))
        else: candidate = round(candidate, 3)
            
        m_min, m_max = np.min(arr), np.max(arr)
        candidate = max(m_min - 1.0, min(m_max + 1.0, candidate))
        if not is_int and candidate < 0.001: candidate = 0.001
            
        rec = calc_recall(candidate)
        if t_low <= rec <= t_high: return candidate, int(rec * total), rec
            
        if rec < t_low:
            tighten_dir = not tighten_dir
            step = max(min_step, step / 2.0)
            
        current = candidate
        if not is_int: step = round(step, 3)
        last_val, last_rec = candidate, rec
        
    return last_val, int(last_rec * total), last_rec

# ==========================================
# 4. ЗАПУСК И ВЫВОД
# ==========================================
def run_calibration():
    x, y, z, r, phi, eta, p_ids, length_sq, valid_mask = load_data()
    # Передаём z как z_arr внутрь функции
    dup_m, trip_m, stats = compute_truth_metrics(x, y, z, r, phi, eta, p_ids, length_sq, valid_mask, ZONE_MIN, ZONE_MAX)
    
    print("\n📊 СТАТИСТИКА ПО ЗОНАМ (TRUTH):")
    print(f"{'Зона':<4} | {'Хиты':>6} | {'Валид.Дупл':>11} | {'Валид.Трипл':>12}")
    print("-" * 42)
    for i in range(7):
        print(f"{i:<4} | {stats[i]['h']:>6} | {stats[i]['v_d']:>11} | {stats[i]['v_t']:>12}")
        
    HEADER = f"{'Зона':<4} | {'Параметр':<22} | {'Значение':>10} | {'Прошло':>6} | {'ВалидПрошло':>12} | {'%Валид':>5}"
    SEP     = "-----|-----------------------|------------|----------|--------------|-------"
    
    print("\n🔍 КАЛИБРОВКА ДУПЛЕТОВ (Цель 90.0%-90.5%):")
    print(HEADER)
    print(SEP)
    
    dup_res = {k: v.copy() for k, v in INIT_DUP.items()}
    
    p1, p2 = 'min_radius_delta', 'max_radius_delta'
    for z_idx in range(7):
        arr = dup_m[z_idx].get('dr')
        if arr is None or len(arr)==0: continue
        v1, pass1, rec1 = optimize_param(arr, dup_res[p1][z_idx], p1, TARGET_D[0], TARGET_D[1])
        dup_res[p1][z_idx] = v1
        mask1 = (arr >= v1)
        v2, pass2, rec2 = optimize_param(arr, dup_res[p2][z_idx], p2, TARGET_D[0], TARGET_D[1], mask1)
        dup_res[p2][z_idx] = v2
        print(f"{z_idx:<4} | {p1:<22} | {v1:>10.3f} | {pass1:>6} | {int(rec1*len(arr)) if rec1>0 else 0:>12} | {rec1*100:>5.1f}%")
        print(f"{z_idx:<4} | {p2:<22} | {v2:>10.3f} | {pass2:>6} | {int(rec2*len(arr)) if rec2>0 else 0:>12} | {rec2*100:>5.1f}%")
    print(SEP)
    
    for param, key in {'max_z_delta':'dz', 'max_dphi':'dphi', 'max_deta':'deta', 'min_pt_duplet':'pt'}.items():
        for z_idx in range(7):
            arr = dup_m[z_idx].get(key)
            if arr is None or len(arr)==0: continue
            v, passed, rec = optimize_param(arr, dup_res[param][z_idx], param, TARGET_D[0], TARGET_D[1])
            dup_res[param][z_idx] = v
            print(f"{z_idx:<4} | {param:<22} | {v:>10.3f} | {passed:>6} | {int(rec*len(arr)) if rec>0 else 0:>12} | {rec*100:>5.1f}%")
    print(SEP)
    
    print("\n🔍 КАЛИБРОВКА ТРИПЛЕТОВ (Цель 70.0%-70.5%):")
    print(HEADER)
    print(SEP)
    
    trip_res = {k: v.copy() for k, v in INIT_TRIP.items()}
    
    p1, p2 = 'min_triangle_angle', 'max_triangle_angle'
    for z_idx in range(7):
        arr = trip_m[z_idx].get('angle')
        if arr is None or len(arr)==0: continue
        v1, pass1, rec1 = optimize_param(arr, trip_res[p1][z_idx], p1, TARGET_T[0], TARGET_T[1])
        trip_res[p1][z_idx] = v1
        mask1 = (arr >= v1)
        v2, pass2, rec2 = optimize_param(arr, trip_res[p2][z_idx], p2, TARGET_T[0], TARGET_T[1], mask1)
        trip_res[p2][z_idx] = v2
        print(f"{z_idx:<4} | {p1:<22} | {v1:>10.3f} | {pass1:>6} | {int(rec1*len(arr)) if rec1>0 else 0:>12} | {rec1*100:>5.1f}%")
        print(f"{z_idx:<4} | {p2:<22} | {v2:>10.3f} | {pass2:>6} | {int(rec2*len(arr)) if rec2>0 else 0:>12} | {rec2*100:>5.1f}%")
    print(SEP)
    
    p1, p2 = 'pt_cons_max_low', 'pt_cons_min_high'
    for z_idx in range(7):
        arr = trip_m[z_idx].get('pt_cons')
        if arr is None or len(arr)==0: continue
        v1, pass1, rec1 = optimize_param(arr, trip_res[p1][z_idx], p1, TARGET_T[0], TARGET_T[1])
        trip_res[p1][z_idx] = v1
        mask_low = (arr <= v1)
        v2, pass2, rec2 = optimize_param(arr, trip_res[p2][z_idx], p2, TARGET_T[0], TARGET_T[1], mask_low)
        trip_res[p2][z_idx] = v2
        print(f"{z_idx:<4} | {p1:<22} | {v1:>10.3f} | {pass1:>6} | {int(rec1*len(arr)) if rec1>0 else 0:>12} | {rec1*100:>5.1f}%")
        print(f"{z_idx:<4} | {p2:<22} | {v2:>10.3f} | {pass2:>6} | {int(rec2*len(arr)) if rec2>0 else 0:>12} | {rec2*100:>5.1f}%")
    print(SEP)
    
    for param, key in {'max_radius_for_pt100':'R', 'max_d0_base':'d0', 'max_radius_std':'std_r', 
                       'min_pt':'pt', 'max_curvature':'curv', 'helix_pitch_max':'pitch'}.items():
        for z_idx in range(7):
            arr = trip_m[z_idx].get(key)
            if arr is None or len(arr)==0: continue
            v, passed, rec = optimize_param(arr, trip_res[param][z_idx], param, TARGET_T[0], TARGET_T[1])
            trip_res[param][z_idx] = v
            print(f"{z_idx:<4} | {param:<22} | {v:>10.3f} | {passed:>6} | {int(rec*len(arr)) if rec>0 else 0:>12} | {rec*100:>5.1f}%")
    print(SEP)
    
    return dup_res, trip_res

if __name__ == "__main__":
    t0 = time.time()
    dp, tp = run_calibration()
    print(f"\n✅ Калибровка завершена за {time.time()-t0:.2f} сек.")
    print("\n📦 ГОТОВЫЕ ПАРАМЕТРЫ:")
    print("self.dup_params = {")
    for k, v in dp.items(): print(f"    '{k}': {repr(v)},")
    print("}")
    print("\nself.trip_params = {")
    for k, v in tp.items(): print(f"    '{k}': {repr(v)},")
    print("}")