import os
import time
import gc
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from numba import njit, prange, float32, int64, bool_

@njit(fastmath=True)
def _process_stages_2_3(x, y, z, r, phi, eta, zone_ids, sel_mask,
                        dup_params, dup_max_dist_sq, K_PT, n):
    # ── ПРОХОД 1: Точный подсчёт размеров ──
    cnt_raw = cnt_filt = 0
    cnt_raw_viz = cnt_filt_viz = 0
    pi, pi2 = 3.14159265, 6.2831853
    
    for i in range(n):
        z1, r1, p1, e1 = z[i], r[i], phi[i], eta[i]
        zone = zone_ids[i]
        lim = dup_max_dist_sq[zone]
        mde, mdp, mir, mar, maz, mpt = dup_params[zone]
        is_sel = sel_mask[i]
        
        for j in range(n):
            if i == j: continue
            dx, dy, dz = x[i]-x[j], y[i]-y[j], z1-z[j]
            if dx*dx + dy*dy + dz*dz > lim: continue
            
            cnt_raw += 1
            if is_sel: cnt_raw_viz += 1
            
            r2, p2, e2 = r[j], phi[j], eta[j]
            dr = r2 - r1
            # ── ДИНАМИЧЕСКИЙ 3D-ФИЛЬТР: баланс dr/dz ──
            abs_dz = abs(dz)
            abs_dr = abs(dr)
            z_abs = abs(z1)
            # 1. Запрет "перескоков" через Z=0 с малым dR
            # Точки с |Z|>100 не должны пересекать ноль без заметного шага по радиусу
            if z1 * z[j] < 0.0 and z_abs > 100.0 and abs_dr < 45.0:
                continue
            # 2. Центральный регион (|Z| < 700): отсекаем "вертикальные" связи
            # Нельзя: большой dZ при малом dR (трек почти параллелен Z, не направлен в центр)
            if z_abs < 700.0:
                max_dz = 50.0 + 2.5 * abs_dr
                if abs_dz > max_dz:
                    continue
            # 3. Эндкапы (|Z| > 600): отсекаем "плоские" связи
            # Нельзя: большой dR при малом dZ (шум/пересечение в одном дисковом слое)
            if z_abs > 600.0:
                # Чем дальше от центра, тем жёстче лимит на dR при фиксированном dZ
                base_dr_lim = 12.0 * (1.0 - 0.4 * (z_abs / 3000.0 if z_abs < 3000.0 else 1.0))
                max_dr = base_dr_lim + 1.0 * abs_dz
                if abs_dr > max_dr:
                    continue
            if dr  < mir or dr  > mar: continue
            dp = abs(p2 - p1)
            if dp > pi: dp = pi2 - dp
            if dp > mdp: continue
            de = abs(e2 - e1)
            lim_e = mde * 2.0 if z1 * z[j] < 0.0 else mde
            if de > lim_e: continue
            if abs(dz) > maz: continue
            if abs(dr) < 1.0 and dp < 0.01: continue
            
            rm = (r1 + r2) * 0.5
            if abs(dr) < 1.0: R = max(r1, r2) / max(dp, 0.01)
            else: R = (dr*dr + (rm*dp)**2) / max(2.0*abs(dr*dp), 1e-6)
            if K_PT * R < mpt: continue
            
            cnt_filt += 1
            if is_sel: cnt_filt_viz += 1

    # Выделение памяти точно под результат
    h1 = np.empty(cnt_filt, dtype=np.int32)
    h2 = np.empty(cnt_filt, dtype=np.int32)
    viz_raw = np.empty((cnt_raw_viz, 6), dtype=np.float32)
    viz_filt = np.empty((cnt_filt_viz, 6), dtype=np.float32)
    
    # ── ПРОХОД 2: Заполнение ──
    idx = idx_vr = idx_vf = 0
    for i in range(n):
        z1, r1, p1, e1 = z[i], r[i], phi[i], eta[i]
        zone = zone_ids[i]
        lim = dup_max_dist_sq[zone]
        mde, mdp, mir, mar, maz, mpt = dup_params[zone]
        is_sel = sel_mask[i]
        
        for j in range(n):
            if i == j: continue
            dx, dy, dz = x[i]-x[j], y[i]-y[j], z1-z[j]
            if dx*dx + dy*dy + dz*dz > lim: continue
            
            if is_sel:
                viz_raw[idx_vr] = x[i], y[i], z[i], x[j], y[j], z[j]
                idx_vr += 1
            
            r2, p2, e2 = r[j], phi[j], eta[j]
            dr = r2 - r1
            # ── ДИНАМИЧЕСКИЙ 3D-ФИЛЬТР: баланс dr/dz ──
            abs_dz = abs(dz)
            abs_dr = abs(dr)
            z_abs = abs(z1)
            # 1. Запрет "перескоков" через Z=0 с малым dR
            # Точки с |Z|>100 не должны пересекать ноль без заметного шага по радиусу
            if z1 * z[j] < 0.0 and z_abs > 100.0 and abs_dr < 45.0:
                continue
            # 2. Центральный регион (|Z| < 700): отсекаем "вертикальные" связи
            # Нельзя: большой dZ при малом dR (трек почти параллелен Z, не направлен в центр)
            if z_abs < 700.0:
                max_dz = 50.0 + 2.5 * abs_dr
                if abs_dz > max_dz:
                    continue
            # 3. Эндкапы (|Z| > 600): отсекаем "плоские" связи
            # Нельзя: большой dR при малом dZ (шум/пересечение в одном дисковом слое)
            if z_abs > 600.0:
                # Чем дальше от центра, тем жёстче лимит на dR при фиксированном dZ
                base_dr_lim = 12.0 * (1.0 - 0.4 * (z_abs / 3000.0 if z_abs < 3000.0 else 1.0))
                max_dr = base_dr_lim + 1.0 * abs_dz
                if abs_dr > max_dr:
                    continue
            if dr  < mir or dr  > mar: continue
            dp = abs(p2 - p1)
            if dp > pi: dp = pi2 - dp
            if dp > mdp: continue
            de = abs(e2 - e1)
            lim_e = mde * 2.0 if z1 * z[j] < 0.0 else mde
            if de > lim_e: continue
            if abs(dz) > maz: continue
            if abs(dr) < 1.0 and dp < 0.01: continue
            
            rm = (r1 + r2) * 0.5
            if abs(dr) < 1.0: R = max(r1, r2) / max(dp, 0.01)
            else: R = (dr*dr + (rm*dp)**2) / max(2.0*abs(dr*dp), 1e-6)
            if K_PT * R < mpt: continue
            
            h1[idx] = i; h2[idx] = j; idx += 1
            if is_sel:
                viz_filt[idx_vf] = x[i], y[i], z[i], x[j], y[j], z[j]
                idx_vf += 1
                
    return h1, h2, cnt_raw, cnt_filt, viz_raw, viz_filt

@njit(fastmath=True)
def _process_stages_4_5(x, y, z, zone_ids, sel_mask, trip_params, K_PT,
                        h1, h2, csr_offsets, csr_indices, n_hits):
    n_dups = h1.shape[0]
    cnt_raw = cnt_filt = cnt_raw_viz = cnt_filt_viz = 0

    # ── ПРОХОД 1: Подсчёт ──
    for i in range(n_dups):
        src, mid = h1[i], h2[i]
        x1, y1, z1 = x[src], y[src], z[src]
        x2, y2, z2 = x[mid], y[mid], z[mid]
        p = trip_params[zone_ids[src]]
        is_sel = sel_mask[src]
        for j in range(csr_offsets[mid], csr_offsets[mid+1]):
            dst = csr_indices[j]
            if dst == src or dst == mid: continue
            x3, y3, z3 = x[dst], y[dst], z[dst]
            cnt_raw += 1
            if is_sel: cnt_raw_viz += 1

            v1x, v1y, v1z = x2-x1, y2-y1, z2-z1
            v2x, v2y, v2z = x3-x2, y3-y2, z3-z2
            dot = v1x*v2x + v1y*v2y + v1z*v2z
            cx = v1y*v2z - v1z*v2y; cy = v1z*v2x - v1x*v2z; cz = v1x*v2y - v1y*v2x
            cn = np.sqrt(cx*cx + cy*cy + cz*cz)
            ang = np.arctan2(cn, dot)
            if ang < p[0] or ang > p[1]: continue
            area = 0.5 * np.abs((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1))
            if area < 1e-10: continue
            sa = np.sqrt(v1x*v1x + v1y*v1y); sb = np.sqrt(v2x*v2x + v2y*v2y)
            sc = np.sqrt((x3-x1)**2 + (y3-y1)**2)
            R = (sa*sb*sc) / (4.0*area)
            if R > p[2]: continue
            D = 2.0*(x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2))
            if np.abs(D) < 1e-6: continue
            Ux = ((x1*x1+y1*y1)*(y2-y3) + (x2*x2+y2*y2)*(y3-y1) + (x3*x3+y3*y3)*(y1-y2)) / D
            Uy = ((x1*x1+y1*y1)*(x3-x2) + (x2*x2+y2*y2)*(x1-x3) + (x3*x3+y3*y3)*(x2-x1)) / D
            if np.abs(R - np.sqrt(Ux*Ux + Uy*Uy)) > p[3]*(1.0 + np.abs((z1+z2+z3)/3.0)/3000.0): continue
            r1 = np.sqrt((x1-Ux)**2 + (y1-Uy)**2)
            r2 = np.sqrt((x2-Ux)**2 + (y2-Uy)**2)
            r3 = np.sqrt((x3-Ux)**2 + (y3-Uy)**2)
            rm = (r1+r2+r3)/3.0
            if ((r1-rm)**2 + (r2-rm)**2 + (r3-rm)**2)/3.0 > p[4]**2: continue
            pt = K_PT * R
            if pt < p[5] or (1.0/max(R, 1e-10)) > p[6]: continue
            pt12 = K_PT * sa * 0.5; pt23 = K_PT * sb * 0.5
            pt_avg = (pt12+pt23)*0.5
            pt_c = np.abs(pt12-pt23)/pt_avg if pt_avg > 0.01 else 0.0
            if pt_c > p[7]: continue
            phi1 = np.arctan2(y1, x1); phi3 = np.arctan2(y3, x3)
            dp = np.arctan2(np.sin(phi3-phi1), np.cos(phi3-phi1))
            if np.abs(z3-z1)/max(np.abs(dp), 0.01) > p[8]: continue
            cnt_filt += 1
            if is_sel: cnt_filt_viz += 1

    # Выделение памяти
    tr_h1 = np.empty(cnt_filt, dtype=np.int32)
    tr_h2 = np.empty(cnt_filt, dtype=np.int32)
    tr_h3 = np.empty(cnt_filt, dtype=np.int32)
    viz_r = np.empty((cnt_raw_viz, 9), dtype=np.float32)
    viz_f = np.empty((cnt_filt_viz, 9), dtype=np.float32)

    # ── ПРОХОД 2: Заполнение ──
    idx = idx_r = idx_f = 0
    for i in range(n_dups):
        src, mid = h1[i], h2[i]
        x1, y1, z1 = x[src], y[src], z[src]
        x2, y2, z2 = x[mid], y[mid], z[mid]
        p = trip_params[zone_ids[src]]
        is_sel = sel_mask[src]
        for j in range(csr_offsets[mid], csr_offsets[mid+1]):
            dst = csr_indices[j]
            if dst == src or dst == mid: continue
            x3, y3, z3 = x[dst], y[dst], z[dst]
            if is_sel: viz_r[idx_r] = x1, y1, z1, x2, y2, z2, x3, y3, z3; idx_r += 1

            v1x, v1y, v1z = x2-x1, y2-y1, z2-z1
            v2x, v2y, v2z = x3-x2, y3-y2, z3-z2
            dot = v1x*v2x + v1y*v2y + v1z*v2z
            cx = v1y*v2z - v1z*v2y; cy = v1z*v2x - v1x*v2z; cz = v1x*v2y - v1y*v2x
            cn = np.sqrt(cx*cx + cy*cy + cz*cz)
            ang = np.arctan2(cn, dot)
            if ang < p[0] or ang > p[1]: continue
            area = 0.5 * np.abs((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1))
            if area < 1e-10: continue
            sa = np.sqrt(v1x*v1x + v1y*v1y); sb = np.sqrt(v2x*v2x + v2y*v2y)
            sc = np.sqrt((x3-x1)**2 + (y3-y1)**2)
            R = (sa*sb*sc) / (4.0*area)
            if R > p[2]: continue
            D = 2.0*(x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2))
            if np.abs(D) < 1e-6: continue
            Ux = ((x1*x1+y1*y1)*(y2-y3) + (x2*x2+y2*y2)*(y3-y1) + (x3*x3+y3*y3)*(y1-y2)) / D
            Uy = ((x1*x1+y1*y1)*(x3-x2) + (x2*x2+y2*y2)*(x1-x3) + (x3*x3+y3*y3)*(x2-x1)) / D
            if np.abs(R - np.sqrt(Ux*Ux + Uy*Uy)) > p[3]*(1.0 + np.abs((z1+z2+z3)/3.0)/3000.0): continue
            r1 = np.sqrt((x1-Ux)**2 + (y1-Uy)**2)
            r2 = np.sqrt((x2-Ux)**2 + (y2-Uy)**2)
            r3 = np.sqrt((x3-Ux)**2 + (y3-Uy)**2)
            rm = (r1+r2+r3)/3.0
            if ((r1-rm)**2 + (r2-rm)**2 + (r3-rm)**2)/3.0 > p[4]**2: continue
            pt = K_PT * R
            if pt < p[5] or (1.0/max(R, 1e-10)) > p[6]: continue
            pt12 = K_PT * sa * 0.5; pt23 = K_PT * sb * 0.5
            pt_avg = (pt12+pt23)*0.5
            pt_c = np.abs(pt12-pt23)/pt_avg if pt_avg > 0.01 else 0.0
            if pt_c > p[7]: continue
            phi1 = np.arctan2(y1, x1); phi3 = np.arctan2(y3, x3)
            dp = np.arctan2(np.sin(phi3-phi1), np.cos(phi3-phi1))
            if np.abs(z3-z1)/max(np.abs(dp), 0.01) > p[8]: continue

            tr_h1[idx] = src; tr_h2[idx] = mid; tr_h3[idx] = dst; idx += 1
            if is_sel: viz_f[idx_f] = x1, y1, z1, x2, y2, z2, x3, y3, z3; idx_f += 1

    return tr_h1, tr_h2, tr_h3, cnt_raw, cnt_filt, viz_r, viz_f

@njit(fastmath=True)
def _compute_stage6_scores(x, y, z, h1, h2, h3, K_PT, trip_params, zone_ids, n):
    scores = np.empty(n, dtype=np.float32)
    for i in range(n):
        s, m, d = h1[i], h2[i], h3[i]
        x1,y1,z1 = x[s], y[s], z[s]
        x2,y2,z2 = x[m], y[m], z[m]
        x3,y3,z3 = x[d], y[d], z[d]
        p = trip_params[zone_ids[s]]

        v1x,v1y,v1z = x2-x1, y2-y1, z2-z1
        v2x,v2y,v2z = x3-x2, y3-y2, z3-z2
        dot = v1x*v2x + v1y*v2y + v1z*v2z
        cx = v1y*v2z - v1z*v2y; cy = v1z*v2x - v1x*v2z; cz = v1x*v2y - v1y*v2x
        cn = np.sqrt(cx*cx + cy*cy + cz*cz)
        ang = np.arctan2(cn, dot)

        area = 0.5 * np.abs((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1))
        sa = np.sqrt(v1x*v1x + v1y*v1y); sb = np.sqrt(v2x*v2x + v2y*v2y)
        sc = np.sqrt((x3-x1)**2 + (y3-y1)**2)
        R = (sa*sb*sc) / max(4.0*area, 1e-10)

        D = 2.0*(x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2))
        Ux = ((x1*x1+y1*y1)*(y2-y3) + (x2*x2+y2*y2)*(y3-y1) + (x3*x3+y3*y3)*(y1-y2)) / max(D, 1e-10)
        Uy = ((x1*x1+y1*y1)*(x3-x2) + (x2*x2+y2*y2)*(x1-x3) + (x3*x3+y3*y3)*(x2-x1)) / max(D, 1e-10)
        d0 = np.sqrt(Ux*Ux + Uy*Uy)

        r1 = np.sqrt((x1-Ux)**2 + (y1-Uy)**2)
        r2 = np.sqrt((x2-Ux)**2 + (y2-Uy)**2)
        r3 = np.sqrt((x3-Ux)**2 + (y3-Uy)**2)
        rm = (r1+r2+r3)*0.333333
        var_r = ((r1-rm)**2 + (r2-rm)**2 + (r3-rm)**2)*0.333333

        # ── Компоненты скоринга S_k ──
        Q_geom = max(0.0, 1.0 - ang / p[1])
        Q_d0 = max(0.0, 1.0 - d0 / 50.0)
        Q_rstd = max(0.0, 1.0 - np.sqrt(var_r) / max(R, 1.0))
        chi2 = var_r / max(R**2, 1e-6)
        Q_chi2 = max(0.0, 1.0 - chi2 / 5.0)
        Q_pure = 1.0 # Прокси: все хиты прошли валидацию зон

        scores[i] = 0.2*Q_geom + 0.2*Q_d0 + 0.2*Q_rstd + 0.2*Q_chi2 + 0.2*Q_pure
    return scores

@njit(fastmath=True)
def _apply_top_k_per_hit(h1_sorted, scores_sorted, n_hits, max_per_hit, thresh):
    mask = np.zeros(len(h1_sorted), dtype=bool_)
    cnt = np.zeros(n_hits, dtype=np.int32)
    for i in range(len(h1_sorted)):
        h = h1_sorted[i]
        if cnt[h] < max_per_hit and scores_sorted[i] > thresh:
            mask[i] = True
            cnt[h] += 1
    return mask

@njit(fastmath=True)
def _precompute_edges(cur_idx, candidates, x, y, z, r, len_sq, phi, eta, zone_ids,
                      vx, vy, vz, v_len, R_cur, z_dir, phi_cur, eta_cur, K_PT):
    """
    Предвычисляет параметры для всех потенциальных рёбер cur → candidate.
    Возвращает:
        valid_mask : bool-маска допустимых кандидатов
        edge_score : скоринг для каждого кандидата (0.0 если невалиден)
        edge_dr    : разность радиусов (для последующей сборки цепочек)
        edge_ang   : угол отклонения (для скоринга цепочки)
        edge_dz    : смещение по Z
    """
    n_cand = len(candidates)
    valid_mask = np.zeros(n_cand, dtype=bool_)
    edge_score = np.zeros(n_cand, dtype=float32)
    edge_dr = np.zeros(n_cand, dtype=float32)
    edge_ang = np.zeros(n_cand, dtype=float32)
    edge_dz = np.zeros(n_cand, dtype=float32)
    
    pi = 3.14159265
    pi2 = 6.2831853
    
    for k in range(n_cand):
        j = candidates[k]
        
        # Быстрые фильтры
        if zone_ids[j] != zone_ids[cur_idx]: continue
        if r[j] >= R_cur - 5.0 or r[j] < 50.0: continue
        if len_sq[j] >= len_sq[cur_idx]: continue  # Строго ближе к центру в 3D
        
        dx, dy, dz = x[j]-x[cur_idx], y[j]-y[cur_idx], z[j]-z[cur_idx]
        d2 = dx*dx + dy*dy + dz*dz
        if d2 < 100.0 or d2 > 14400.0: continue  # 10..120 мм
        
        # Направление: только inward (dot > 0)
        dot = vx*dx + vy*dy + vz*dz
        if dot <= 0.0: continue
        
        # Угол отклонения
        cx = vy*dz - vz*dy
        cy = vz*dx - vx*dz
        cz = vx*dy - vy*dx
        ang = np.arctan2(np.sqrt(cx*cx + cy*cy + cz*cz), dot)
        if ang > 0.40: continue  # ~23°
        
        # Скоринг вектора
        dr = R_cur - r[j]
        s_dir  = 1.0 - (ang / 0.40)
        s_step = max(0.0, 1.0 - abs(dr - 50.0)/60.0)
        
        # Учёт периодичности phi
        d_phi = phi[j] - phi_cur
        if d_phi > pi: d_phi -= pi2
        if d_phi < -pi: d_phi += pi2
        s_phi = max(0.0, 1.0 - abs(d_phi)/0.12)
        s_z = max(0.0, 1.0 - abs(dz)/120.0)
        
        score = 0.45*s_dir + 0.25*s_step + 0.15*s_phi + 0.15*s_z
        
        valid_mask[k] = True
        edge_score[k] = score
        edge_dr[k] = dr
        edge_ang[k] = ang
        edge_dz[k] = dz
        
    return valid_mask, edge_score, edge_dr, edge_ang, edge_dz

@njit(fastmath=True)
def _stage8_extend(h1, h2, h3, x, y, z, phi, eta, r, len_sq, zone_ids, win_in,
                   max_steps, score_thresh, K_PT):
    n = len(h1)
    full_chains = np.full((n, max_steps + 3), -1, dtype=np.int32)
    ext_cnt = np.zeros(n, dtype=np.int32)
    status_codes = np.zeros(n, dtype=np.int8)
    PI, PI2 = 3.14159265, 6.2831853

    for i in range(n):
        cur, prev = h1[i], h2[i]
        R_cur, Z_cur = r[cur], z[cur]
        z_dir = np.sign(Z_cur - z[prev] + 1e-9)
        R_start, Z_start = R_cur, Z_cur

        # ── 1. КОРРЕКТНЫЙ ЗНАК ЗАКРУТКИ (Cross Product в XY) ──
        # Вектор h3->h2 и h2->h1
        dx1, dy1 = x[prev] - x[h3[i]], y[prev] - y[h3[i]]
        dx2, dy2 = x[cur] - x[prev], y[cur] - y[prev]
        cross_z = dx1 * dy2 - dy1 * dx2
        curv_sign = np.sign(cross_z)

        # Фиксируем триплет
        full_chains[i, max_steps]   = h1[i]
        full_chains[i, max_steps+1] = h2[i]
        full_chains[i, max_steps+2] = h3[i]

        steps = 0
        last_sc = -1.0
        loc_pmin, loc_pmax = win_in[i, 0], win_in[i, 1]
        loc_emin, loc_emax = win_in[i, 2], win_in[i, 3]

        for step in range(max_steps):
            if R_cur < 45.0: break
            if (Z_cur * z_dir) < 0.0: break

            vx = x[cur]-x[prev]; vy = y[cur]-y[prev]; vz = z[cur]-z[prev]
            v_len2 = vx*vx + vy*vy + vz*vz
            if v_len2 < 1e-6: break

            # ── 2. АДАПТИВНЫЕ ГРАНИЦЫ (разблокировка эндкапов и периферии) ──
            r_norm = min(2.0, R_cur / 600.0)
            z_norm = min(1.5, abs(Z_cur) / 600.0)

            dr_min = 2.0 + 4.0 * r_norm          # Разрешает малый ΔR в эндкапах
            dr_max = 35.0 + 130.0 * r_norm       # Широко на периферии
            dz_max = 90.0 + 190.0 * z_norm       # Растёт с |Z|
            
            # Убрали жёсткие dz_min и dz*Z_cur>0, которые блокировали эндкапы

            # ── 3. ДИНАМИЧЕСКИЕ ВЕСА ──
            w_len = 0.38
            w_r   = max(0.12, 0.32 - 0.18 * r_norm)
            w_z   = max(0.12, 0.18 + 0.22 * z_norm)
            w_curv= 0.15
            w_sum = w_len + w_r + w_z + w_curv
            w_len /= w_sum; w_r /= w_sum; w_z /= w_sum; w_curv /= w_sum

            opt_r = 20.0 + 45.0 * r_norm
            opt_z = 30.0 + 70.0 * z_norm

            best_idx, best_sc = -1, -1.0
            for j in range(len(x)):
                if zone_ids[j] != zone_ids[cur]: continue
                if phi[j] < loc_pmin or phi[j] > loc_pmax: continue
                if eta[j] < loc_emin or eta[j] > loc_emax: continue

                dr = R_cur - r[j]
                dz = z[j] - Z_cur
                dphi = phi[j] - phi[cur]
                if dphi > PI: dphi -= PI2
                if dphi < -PI: dphi += PI2

                # Физические фильтры (мягкие)
                if dr < dr_min or dr > dr_max: continue
                if abs(dz) > dz_max: continue
                if len_sq[j] >= len_sq[cur]: continue  # Строгое 3D inward

                dx, dy = x[j]-x[cur], y[j]-y[cur]
                d2 = dx*dx + dy*dy + dz*dz
                if d2 < 300.0 or d2 > 30000.0: continue

                dot = vx*dx + vy*dy + vz*dz
                if dot <= 0.0: continue
                if x[cur]*x[j] + y[cur]*y[j] <= 0.0: continue # Нет пересечения центра

                # ── 4. СКОРИНГ ──
                lsq_drop = len_sq[cur] - len_sq[j]
                lsq_target = max(700.0, len_sq[cur] * 0.09)
                s_len = max(0.0, min(1.0, lsq_drop / lsq_target))

                s_r = max(0.0, 1.0 - abs(dr - opt_r) / (0.65 * dr_max))
                s_z = max(0.0, 1.0 - abs(dz - opt_z) / (0.75 * dz_max))

                # Мягкий штраф за смену закрутки (вместо жёсткого continue)
                new_cross = vx*dy - vy*dx
                s_curv = 1.0
                if curv_sign != 0:
                    if (new_cross * curv_sign) < 0.0: 
                        s_curv = 0.45  # Резкий штраф за противоположный изгиб
                    elif abs(new_cross) < abs(cross_z) * 0.3:
                        s_curv = 0.80  # Лёгкий штраф за сильное выпрямление

                score = w_len*s_len + w_r*s_r + w_z*s_z + w_curv*s_curv
                if score > best_sc: best_sc, best_idx = score, j

            # Абсолютный порог
            if best_idx == -1 or best_sc < score_thresh: break

            full_chains[i, max_steps - 1 - step] = best_idx
            prev, cur = cur, best_idx
            steps += 1
            R_cur, Z_cur = r[cur], z[cur]
            last_sc = best_sc

            # Микро-расширение окон
            loc_pmin -= 0.003; loc_pmax += 0.003
            loc_emin -= 0.003; loc_emax += 0.003

        ext_cnt[i] = steps

        # ── 5. СТАТУСЫ ──
        if steps > 0 and last_sc >= score_thresh: status_codes[i] = 0
        elif R_start < 80: status_codes[i] = 1
        elif abs(Z_start) > 500 and r[h1[i]] < 100: status_codes[i] = 2
        elif best_idx == -1: status_codes[i] = 3
        else: status_codes[i] = 4

    return full_chains, ext_cnt, status_codes

@njit(fastmath=True)
def _stage9_extend(h1, h2, h3, x, y, z, phi, eta, r, len_sq, zone_ids, win_in,
                   max_steps, score_thresh, K_PT):
    """
    Продление треков во внешнюю область (outward) начиная с h3.
    Учитывает согласованность с inward-продлением и сохраняет handedness закрутки.
    """
    n = len(h1)
    out_chains = np.full((n, max_steps), -1, dtype=np.int32)
    out_cnt = np.zeros(n, dtype=np.int32)
    out_status = np.zeros(n, dtype=np.int8)
    PI, PI2 = 3.14159265, 6.2831853

    for i in range(n):
        cur, prev = h3[i], h2[i]
        R_cur, Z_cur = r[cur], z[cur]
        z_dir = np.sign(Z_cur - z[prev] + 1e-9)
        R_start, Z_start = R_cur, Z_cur

        # 1. Знак закрутки из триплета (h1->h2->h3)
        dx1, dy1 = x[h2[i]] - x[h1[i]], y[h2[i]] - y[h1[i]]
        dx2, dy2 = x[h3[i]] - x[h2[i]], y[h3[i]] - y[h2[i]]
        cross_z = dx1 * dy2 - dy1 * dx2
        curv_sign = np.sign(cross_z)

        # 2. Динамическое окно поиска на основе вектора h2->h3
        phi_c, eta_c = phi[cur], eta[cur]
        dx = x[cur] - x[prev]; dy = y[cur] - y[prev]; dz = z[cur] - z[prev]
        L = np.sqrt(dx*dx + dy*dy + dz*dz) + 1e-9
        phi_vec = np.arctan2(dy, dx)
        phi_shift = phi_vec * 0.15
        eta_shift = (dz / L) * 0.08
        r_scale = max(0.8, min(300.0 / (R_cur + 50.0), 2.5))
        slope = abs(dz) / L
        dphi = (0.10 + 0.10 * slope) * r_scale
        deta = (0.12 + 0.08 * slope) * r_scale
        loc_pmin = phi_c - dphi * 0.8 + phi_shift
        loc_pmax = phi_c + dphi * 1.2 + phi_shift
        loc_emin = eta_c - deta + eta_shift
        loc_emax = eta_c + deta + eta_shift

        steps = 0
        last_sc = -1.0
        for step in range(max_steps):
            # Границы детектора
            if R_cur > 950.0: break
            if abs(Z_cur) > 2900.0: break
            if (Z_cur * z_dir) < 0.0: break # Запрет на разворот к центру

            vx = x[cur] - x[prev]; vy = y[cur] - y[prev]; vz = z[cur] - z[prev]
            v_len2 = vx*vx + vy*vy + vz*vz
            if v_len2 < 1e-6: break

            # 3. Адаптивные границы (OUTWARD)
            r_norm = min(2.0, R_cur / 500.0)
            z_norm = min(1.5, abs(Z_cur) / 600.0)
            dr_min = 2.0 + 4.0 * r_norm          # Минимальный шаг наружу
            dr_max = 40.0 + 100.0 * r_norm       # Максимальный шаг по R
            dz_max = 100.0 + 150.0 * z_norm      # Максимальный шаг по |Z|

            # 4. Динамические веса (len_sq доминирует, баланс R/Z)
            w_len = 0.40
            w_r   = max(0.10, 0.30 - 0.15 * r_norm)
            w_z   = max(0.10, 0.15 + 0.15 * z_norm)
            w_curv= 0.15
            w_sum = w_len + w_r + w_z + w_curv
            w_len /= w_sum; w_r /= w_sum; w_z /= w_sum; w_curv /= w_sum

            opt_dr = 25.0 + 50.0 * r_norm
            opt_dz = 40.0 + 60.0 * z_norm

            best_idx, best_sc = -1, -1.0
            for j in range(len(x)):
                if zone_ids[j] != zone_ids[cur]: continue
                if phi[j] < loc_pmin or phi[j] > loc_pmax: continue
                if eta[j] < loc_emin or eta[j] > loc_emax: continue

                dr = r[j] - R_cur
                dz = z[j] - Z_cur
                dphi = phi[j] - phi[cur]
                if dphi > PI: dphi -= PI2
                if dphi < -PI: dphi += PI2

                # OUTWARD-фильтры
                if dr < dr_min or dr > dr_max: continue
                if abs(dz) > dz_max: continue
                if len_sq[j] <= len_sq[cur]: continue # Строгое удаление от центра

                dx_c, dy_c = x[j]-x[cur], y[j]-y[cur]
                d2 = dx_c*dx_c + dy_c*dy_c + dz*dz
                if d2 < 400.0 or d2 > 25000.0: continue

                dot = vx*dx_c + vy*dy_c + vz*dz
                if dot <= 0.0: continue # Движение строго вперёд

                # Контроль handedness (мягкий штраф за смену знака)
                new_cross = vx*dy_c - vy*dx_c
                if curv_sign != 0 and (new_cross * curv_sign) < -1.0: continue

                cx = vy*dz - vz*dy_c; cy = vz*dx_c - vx*dz; cz = vx*dy_c - vy*dx_c
                ang = np.arctan2(np.sqrt(cx*cx+cy*cy+cz*cz), dot)
                if ang > 0.60: continue

                # 5. Скоринг
                lsq_gain = len_sq[j] - len_sq[cur]
                lsq_target = max(800.0, len_sq[cur] * 0.08)
                s_len = max(0.0, min(1.0, lsq_gain / lsq_target))

                s_r = max(0.0, 1.0 - abs(dr - opt_dr) / (0.7 * dr_max))
                s_z = max(0.0, 1.0 - abs(dz - opt_dz) / (0.8 * dz_max))
                s_curv = 1.0 if (curv_sign == 0) or (new_cross * curv_sign >= 0) else 0.50

                score = w_len*s_len + w_r*s_r + w_z*s_z + w_curv*s_curv
                if score > best_sc: best_sc, best_idx = score, j

            if best_idx == -1 or best_sc < score_thresh: break

            out_chains[i, step] = best_idx
            prev, cur = cur, best_idx
            steps += 1
            R_cur, Z_cur, phi_cur = r[cur], z[cur], phi[cur]
            last_sc = best_sc

            # Микро-расширение окон (компенсация рассеяния)
            loc_pmin -= 0.004; loc_pmax += 0.004
            loc_emin -= 0.004; loc_emax += 0.004

        out_cnt[i] = steps
        # Статусы
        if steps > 0 and last_sc >= score_thresh: out_status[i] = 0
        elif R_start > 900: out_status[i] = 1 # near_boundary_R
        elif abs(Z_start) > 2800: out_status[i] = 2 # near_boundary_Z
        elif best_idx == -1: out_status[i] = 3 # no_candidates
        else: out_status[i] = 4 # low_quality

    return out_chains, out_cnt, out_status

@njit(fastmath=True)
def process_conflicts_pass(active_mask, track_lens, track_starts, track_data, 
                           x, y, z, n_hits, rank_thresh, conflict_thresh):
    """
    Один проход итеративного разрешения конфликтов.
    Возвращает: updated_active_mask, n_removed, n_conflicts_found
    """
    n_tracks = len(active_mask)
    
    # 1. Подсчёт вхождений хитов для активных треков
    counts = np.zeros(n_hits, dtype=np.int32)
    for i in range(n_tracks):
        if not active_mask[i]: 
            continue
        start = track_starts[i]
        end = start + track_lens[i]
        for k in range(start, end):
            counts[track_data[k]] += 1
            
    # 2. Построение CSR-отступов
    offsets = np.zeros(n_hits + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(counts)
    total_entries = offsets[-1]
    
    # 3. Заполнение индексов треков (какой трек содержит какой хит)
    indices = np.empty(total_entries, dtype=np.int32)
    curr_pos = offsets[:-1].copy()
    for i in range(n_tracks):
        if not active_mask[i]: 
            continue
        start = track_starts[i]
        end = start + track_lens[i]
        for k in range(start, end):
            h = track_data[k]
            pos = curr_pos[h]
            indices[pos] = i
            curr_pos[h] = pos + 1
            
    # 4. Поиск конфликтных хитов (>=2 трека)
    n_conflicts = 0
    for h in range(n_hits):
        if counts[h] >= 2: 
            n_conflicts += 1
            
    if n_conflicts == 0:
        return active_mask, 0, 0
        
    conflict_hits = np.empty(n_conflicts, dtype=np.int32)
    idx = 0
    for h in range(n_hits):
        if counts[h] >= 2:
            conflict_hits[idx] = h
            idx += 1
            
    # 5. Обработка каждого конфликта
    MAX_PER_HIT = 64  # Безопасный буфер для локальной сортировки
    c_tracks = np.empty(MAX_PER_HIT, dtype=np.int32)
    c_scores = np.empty(MAX_PER_HIT, dtype=np.float64)
    
    t_rank_sum = np.zeros(n_tracks, dtype=np.float64)
    t_conf_cnt = np.zeros(n_tracks, dtype=np.int32)
    
    for c in range(n_conflicts):
        h = conflict_hits[c]
        start = offsets[h]
        end = offsets[h+1]
        n_inv = min(end - start, MAX_PER_HIT)
        
        # Извлекаем треки и считаем smoothness
        for k in range(n_inv):
            t_id = indices[start + k]
            t_start = track_starts[t_id]
            t_end = t_start + track_lens[t_id]
            
            # Поиск позиции хита h в треке
            pos = -1
            for p in range(t_start, t_end):
                if track_data[p] == h:
                    pos = p
                    break
                    
            if pos <= 0 or pos >= t_end - 1:
                c_scores[k] = 0.95  # Граничный хит считаем плавным
            else:
                # Вычисление угла изгиба (smoothness)
                h_prev = track_data[pos-1]
                h_next = track_data[pos+1]
                v1x = x[h]-x[h_prev]; v1y = y[h]-y[h_prev]; v1z = z[h]-z[h_prev]
                v2x = x[h_next]-x[h]; v2y = y[h_next]-y[h]; v2z = z[h_next]-z[h]
                dot = v1x*v2x + v1y*v2y + v1z*v2z
                n1 = np.sqrt(v1x**2 + v1y**2 + v1z**2) + 1e-9
                n2 = np.sqrt(v2x**2 + v2y**2 + v2z**2) + 1e-9
                
                # 🔑 ИСПРАВЛЕНО: замена np.clip на max/min для скаляров (Numba-совместимо)
                cos_a = max(-1.0, min(dot / (n1 * n2), 1.0))
                angle = np.arccos(cos_a)
                c_scores[k] = max(0.0, 1.0 - angle / np.pi)
            c_tracks[k] = t_id
            
        # Локальная сортировка по убыванию smoothness (присваиваем ранги)
        for a in range(n_inv - 1):
            for b in range(a + 1, n_inv):
                if c_scores[b] > c_scores[a]:
                    c_scores[a], c_scores[b] = c_scores[b], c_scores[a]
                    c_tracks[a], c_tracks[b] = c_tracks[b], c_tracks[a]
                    
        # Накопление глобальных рангов
        for r in range(n_inv):
            t_id = c_tracks[r]
            t_rank_sum[t_id] += (r + 1.0)
            t_conf_cnt[t_id] += 1
            
    # 6. Удаление треков с плохими показателями
    n_removed = 0
    for i in range(n_tracks):
        if not active_mask[i]: 
            continue
        if t_conf_cnt[i] >= conflict_thresh:
            avg_rank = t_rank_sum[i] / t_conf_cnt[i]
            if avg_rank > rank_thresh:
                active_mask[i] = False
                n_removed += 1
                
    return active_mask, n_removed, n_conflicts

class TrackingSimulation:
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
        self.dup_params = np.array([
            [0.15, 0.20,  -10.0, 250.0, 800.0, 0.030], # Зона 0
            [0.18, 0.25,  -10.0, 220.0, 650.0, 0.035], # Зона 1
            [0.22, 0.30,  -5.0, 200.0, 450.0, 0.040], # Зона 2
            [0.25, 0.35,  -5.0, 180.0, 300.0, 0.045], # Зона 3
            [0.22, 0.30,  -5.0, 200.0, 450.0, 0.040], # Зона 4
            [0.18, 0.25,  -10.0, 220.0, 650.0, 0.035], # Зона 5
            [0.15, 0.20,  -10.0, 250.0, 800.0, 0.030]  # Зона 6
        ], dtype=np.float32)
        # параметры триплетов: [min_ang, max_ang, max_r, max_d0, max_rs, min_pt, max_curv, pt_cons, pitch_lim]
        self.trip_params = np.array([
            [0.001, 1.20, 18000.0, 4.5, 3.0, 0.025, 0.025, 0.60, 6000.0],
            [0.001, 1.15, 15000.0, 4.0, 2.5, 0.030, 0.022, 0.55, 5000.0],
            [0.001, 1.05, 12000.0, 3.5, 2.0, 0.035, 0.020, 0.50, 4000.0],
            [0.001, 0.95, 10000.0, 3.0, 1.8, 0.040, 0.018, 0.45, 3500.0],
            [0.001, 1.05, 12000.0, 3.5, 2.0, 0.035, 0.020, 0.50, 4000.0],
            [0.001, 1.15, 15000.0, 4.0, 2.5, 0.030, 0.022, 0.55, 5000.0],
            [0.001, 1.20, 18000.0, 4.5, 3.0, 0.025, 0.025, 0.60, 6000.0]
        ], dtype=np.float32)

        self.dup_max_dist_sq = np.array([1000.0, 850.0, 700.0, 500.0, 700.0, 850.0, 1000.0], dtype=np.float32) ** 2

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
        
        self.stage2_3()
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 2-3/11 завершён.")
        
        self.stage4_5()
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 4-5/11 завершён.")
        
        self.stage6()
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 6/11 завершён.")
    
        self.stage7()
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 7/11 завершён.")
        
        self.stage8()
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 8/11 завершён.")
        
        self.stage9()
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 9/11 завершён.")
        
        self.stage10()
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 10/11 завершён.")
        
        self.stage11()
        print(f"  [{time.strftime('%H:%M:%S')}] Этап 11/11 завершён.")

        t_elapsed = time.time() - t_start
        print(f"\n[{time.strftime('%H:%M:%S')}] Конвейер симуляции остановлен после Этапа 11/11 за {t_elapsed:.2f} сек.")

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

    def stage1(self):
        print(f"  [Запуск] Этап 1: Визуализация начальной выборки хитов")
        # 1. Векторизованная выборка данных по маске (быстрее циклов)
        # Маска sel_hit_mask уже содержит ровно n_vis_hits (100) True значений
        mask = self.sel_hit_mask
        x = self.x[mask]
        y = self.y[mask]
        z = self.z[mask]
        # Подсчёт количества объектов для заголовка
        n_objects = np.count_nonzero(mask)
        # 2. Вычисление цветов через вашу функцию (векторизованно)
        colors = self._colorize_by_z(z)
        # Формирование строки заголовка согласно требованию
        title_str = f"Event {self.event_id}, Stage 1, Objects: {n_objects}"
        # Список проекций для генерации
        planes = ['XY', 'YZ', 'ZX']
        """
        for plane in planes:
            # Создаём фигуру через вашу функцию
            fig, ax = self._create_projection(plane)
            # Определяем координаты для текущей проекции
            if plane == 'XY':
                p1, p2 = x, y
            elif plane == 'YZ':
                p1, p2 = z, y
            elif plane == 'ZX':
                p1, p2 = z, x
            # 3. Визуализация с оптимизацией
            # rasterized=True: рендерит точки как растровый слой, что критично для N > 100k
            # edgecolors='none': убирает обводку маркеров, ускоряя отрисовку в разы
            ax.scatter(p1, p2, c=colors, s=15, edgecolors='none', rasterized=True)
            ax.set_title(title_str)
            # 4. Сохранение и очистка памяти
            # bbox_inches='tight' убирает лишние поля
            save_path = os.path.join("results", f"stage1_{plane}.png")
            fig.savefig(save_path, dpi=120, bbox_inches='tight')
            # Обязательно закрываем фигуру, чтобы не перегружать память в конвейере из 11 этапов
            plt.close(fig)
        """
        print(f"  [Готово] Этап 1 завершён. Сохранено 3 проекции. Хитов: {n_objects}")
    
    def _assign_zones(self):
        ids = np.full(self.n_total_hits, -1, dtype=np.int16)
        z = self.z
        # Приоритет присвоения: 3 -> [4, 2] -> [5, 1] -> [6, 0]
        # Центральная зона 3 имеет высший приоритет на пересечениях
        order = [3, 4, 2, 5, 1, 6, 0] 
        for zone_id in order:
            mask = (z >= self.zone_bounds_min[zone_id]) & (z <= self.zone_bounds_max[zone_id])
            ids[mask & (ids == -1)] = zone_id
            
        # Fallback для хитов вне всех границ
        ids[ids == -1] = 3 
        self.zone_ids = ids

    def stage2_3(self):
        print(f"  [Запуск] Этапы 2-3: Дуплеты и фильтрация")
        if not hasattr(self, 'zone_ids'): self._assign_zones()

        # Запуск ядра
        self.dup_h1, self.dup_h2, n_raw, n_filt, viz_raw, viz_filt = _process_stages_2_3(
            self.x, self.y, self.z, self.r, self.phi, self.eta, self.zone_ids, self.sel_hit_mask,
            self.dup_params, self.dup_max_dist_sq, self.K_PT, self.n_total_hits)
            
        print(f"  [Лог] Сырые дуплеты: {n_raw} | Фильтрованные: {n_filt}")
        """
        # Генерация Stage 2 (Raw)
        for plane in ['XY', 'YZ', 'ZX']:
            fig, ax = self._create_projection(plane)
            cols = self._colorize_by_z(viz_raw[:, 2])
            if plane == 'XY': p1, p2, q1, q2 = viz_raw[:, 0], viz_raw[:, 3], viz_raw[:, 1], viz_raw[:, 4]
            elif plane == 'YZ': p1, p2, q1, q2 = viz_raw[:, 2], viz_raw[:, 5], viz_raw[:, 1], viz_raw[:, 4]
            else: p1, p2, q1, q2 = viz_raw[:, 2], viz_raw[:, 5], viz_raw[:, 0], viz_raw[:, 3]
            segs = np.column_stack([p1, q1, p2, q2]).reshape(-1, 2, 2)
            ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.8, alpha=0.6, rasterized=True))
            ax.set_title(f"Event {self.event_id}, Stage 2, Objects: {n_raw}")
            fig.savefig(os.path.join("results", f"stage2_{plane}.png"), dpi=120, bbox_inches='tight')
            plt.close(fig)

        # Генерация Stage 3 (Filtered)
        for plane in ['XY', 'YZ', 'ZX']:
            fig, ax = self._create_projection(plane)
            cols = self._colorize_by_z(viz_filt[:, 2])
            if plane == 'XY': p1, p2, q1, q2 = viz_filt[:, 0], viz_filt[:, 3], viz_filt[:, 1], viz_filt[:, 4]
            elif plane == 'YZ': p1, p2, q1, q2 = viz_filt[:, 2], viz_filt[:, 5], viz_filt[:, 1], viz_filt[:, 4]
            else: p1, p2, q1, q2 = viz_filt[:, 2], viz_filt[:, 5], viz_filt[:, 0], viz_filt[:, 3]
            segs = np.column_stack([p1, q1, p2, q2]).reshape(-1, 2, 2)
            ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.8, alpha=0.6, rasterized=True))
            ax.set_title(f"Event {self.event_id}, Stage 3, Objects: {n_filt}")
            fig.savefig(os.path.join("results", f"stage3_{plane}.png"), dpi=120, bbox_inches='tight')
            plt.close(fig)
        """
        print(f"  [Готово] Этапы 2-3 завершены.")

    def stage4_5(self):
        print(f"  [Запуск] Этапы 4-5: Триплеты и фильтрация")
        sort_idx = np.argsort(self.dup_h1)
        csr_offsets = np.zeros(self.n_total_hits + 1, dtype=np.int32)
        np.cumsum(np.bincount(self.dup_h1[sort_idx], minlength=self.n_total_hits), out=csr_offsets[1:])
        csr_indices = self.dup_h2[sort_idx]

        (self.tr_h1, self.tr_h2, self.tr_h3, n_raw, n_filt, viz_r, viz_f) = _process_stages_4_5(
            self.x, self.y, self.z, self.zone_ids, self.sel_hit_mask, self.trip_params,
            self.K_PT, self.dup_h1, self.dup_h2, csr_offsets, csr_indices, self.n_total_hits)
        print(f"  [Лог] Сырые триплеты: {n_raw} | Фильтрованные: {n_filt}")
        """
        # ── Stage 4 (Raw) ──
        for plane in ['XY', 'YZ', 'ZX']:
            fig, ax = self._create_projection(plane)
            cols = self._colorize_by_z(viz_r[:, 2])
            if plane == 'XY': c, d = viz_r[:, [0,3,6]], viz_r[:, [1,4,7]]
            elif plane == 'YZ': c, d = viz_r[:, [2,5,8]], viz_r[:, [1,4,7]]
            else: c, d = viz_r[:, [2,5,8]], viz_r[:, [0,3,6]]
            n = len(c)
            if n > 0:
                segs = np.empty((2 * n, 2, 2), dtype=np.float32)
                segs[0::2, 0, 0], segs[0::2, 0, 1] = c[:,0], d[:,0]
                segs[0::2, 1, 0], segs[0::2, 1, 1] = c[:,1], d[:,1]
                segs[1::2, 0, 0], segs[1::2, 0, 1] = c[:,1], d[:,1]
                segs[1::2, 1, 0], segs[1::2, 1, 1] = c[:,2], d[:,2]
                ax.add_collection(LineCollection(segs, colors=np.repeat(cols, 2, axis=0), lw=0.8, alpha=0.6, rasterized=True))
            ax.set_title(f"Event {self.event_id}, Stage 4, Objects: {n_raw}")
            fig.savefig(os.path.join("results", f"stage4_{plane}.png"), dpi=120, bbox_inches='tight')
            plt.close(fig)

        # ── Stage 5 (Filtered) ──
        for plane in ['XY', 'YZ', 'ZX']:
            fig, ax = self._create_projection(plane)
            cols = self._colorize_by_z(viz_f[:, 2])
            if plane == 'XY': c, d = viz_f[:, [0,3,6]], viz_f[:, [1,4,7]]
            elif plane == 'YZ': c, d = viz_f[:, [2,5,8]], viz_f[:, [1,4,7]]
            else: c, d = viz_f[:, [2,5,8]], viz_f[:, [0,3,6]]
            n = len(c)
            if n > 0:
                segs = np.empty((2 * n, 2, 2), dtype=np.float32)
                segs[0::2, 0, 0], segs[0::2, 0, 1] = c[:,0], d[:,0]
                segs[0::2, 1, 0], segs[0::2, 1, 1] = c[:,1], d[:,1]
                segs[1::2, 0, 0], segs[1::2, 0, 1] = c[:,1], d[:,1]
                segs[1::2, 1, 0], segs[1::2, 1, 1] = c[:,2], d[:,2]
                ax.add_collection(LineCollection(segs, colors=np.repeat(cols, 2, axis=0), lw=0.8, alpha=0.6, rasterized=True))
            ax.set_title(f"Event {self.event_id}, Stage 5, Objects: {n_filt}")
            fig.savefig(os.path.join("results", f"stage5_{plane}.png"), dpi=120, bbox_inches='tight')
            plt.close(fig)
        """
        print(f"  [Готово] Этапы 4-5 завершены.")
    
    def stage6(self):
        print(f"  [Запуск] Этап 6: Скоринг и отбор лучших триплетов")
        scores = _compute_stage6_scores(self.x, self.y, self.z, self.tr_h1, self.tr_h2, self.tr_h3,
                                        self.K_PT, self.trip_params, self.zone_ids, len(self.tr_h1))
        srt = np.argsort(-scores)
        h1_s = self.tr_h1[srt]; h2_s = self.tr_h2[srt]; h3_s = self.tr_h3[srt]; sc_s = scores[srt]
        keep = _apply_top_k_per_hit(h1_s, sc_s, self.n_total_hits, 100, 0.32)
        idx = np.where(keep)[0]
        self.tr_h1 = h1_s[idx]; self.tr_h2 = h2_s[idx]; self.tr_h3 = h3_s[idx]
        n_filt = len(idx)
        print(f"  [Лог] Сырые триплеты: {len(scores)} | Отфильтровано: {n_filt}")

        # ── Визуализация (исправлено: любой хит из sel_hit_mask) ──
        vis_mask = self.sel_hit_mask[self.tr_h1] | self.sel_hit_mask[self.tr_h2] | self.sel_hit_mask[self.tr_h3]
        v_idx = np.where(vis_mask)[0]
        vh1, vh2, vh3 = self.tr_h1[v_idx], self.tr_h2[v_idx], self.tr_h3[v_idx]
        cols = self._colorize_by_z(self.z[vh1])
        n_vis = len(vh1)
        #"""
        for plane in ['XY', 'YZ', 'ZX']:
            fig, ax = self._create_projection(plane)
            if plane == 'XY': c, d = np.column_stack([self.x[vh1], self.x[vh2], self.x[vh3]]), np.column_stack([self.y[vh1], self.y[vh2], self.y[vh3]])
            elif plane == 'YZ': c, d = np.column_stack([self.z[vh1], self.z[vh2], self.z[vh3]]), np.column_stack([self.y[vh1], self.y[vh2], self.y[vh3]])
            else: c, d = np.column_stack([self.z[vh1], self.z[vh2], self.z[vh3]]), np.column_stack([self.x[vh1], self.x[vh2], self.x[vh3]])
            if n_vis > 0:
                segs = np.empty((2*n_vis, 2, 2), dtype=np.float32)
                segs[0::2, 0, 0], segs[0::2, 0, 1] = c[:,0], d[:,0]
                segs[0::2, 1, 0], segs[0::2, 1, 1] = c[:,1], d[:,1]
                segs[1::2, 0, 0], segs[1::2, 0, 1] = c[:,1], d[:,1]
                segs[1::2, 1, 0], segs[1::2, 1, 1] = c[:,2], d[:,2]
                ax.add_collection(LineCollection(segs, colors=cols, lw=0.8, alpha=0.6, rasterized=True))
            ax.set_title(f"Event {self.event_id}, Stage 6, Objects: {n_vis}")
            fig.savefig(os.path.join("results", f"stage6_{plane}.png"), dpi=120, bbox_inches='tight')
            plt.close(fig)
        #"""
        print(f"  [Готово] Этап 6 завершён.")

    def stage7(self):
        print(f"  [Запуск] Этап 7: Построение векторно-адаптивных окон поиска ")
        h1, h2 = self.tr_h1, self.tr_h2
        R = self.r[h1]
        phi_c, eta_c = self.phi[h1], self.eta[h1]

        # Вектор направления (h2 -> h1)
        dx = self.x[h1] - self.x[h2]
        dy = self.y[h1] - self.y[h2]
        dz = self.z[h1] - self.z[h2]
        L = np.sqrt(dx*dx + dy*dy + dz*dz) + 1e-6

        # Азимутальный угол вектора движения
        phi_vec = np.arctan2(dy, dx)
        
        # Смещение центра окна в направлении предсказанного следующего хита
        # Учитываем, что трек искривляется, поэтому центр сдвигаем вперёд по вектору
        phi_shift = phi_vec * 0.20
        eta_shift = (dz / L) * 0.12

        # Динамические ширины: зависят от радиуса и наклона
        # При малом R угловой шаг растёт (dphi ~ ds/R) -> окно должно расширяться
        r_scale = np.clip(350.0 / (R + 50.0), 0.6, 2.2)
        slope = np.abs(dz) / L

        dphi_base = (0.09 + 0.13 * slope) * r_scale
        deta_base = (0.13 + 0.09 * slope) * r_scale

        # Асимметрия: вперед по движению шире, назад уже (учёт предсказания и шума)
        win_phi_min = phi_c - dphi_base * 0.7 + phi_shift
        win_phi_max = phi_c + dphi_base * 1.3 + phi_shift
        win_eta_min = eta_c - deta_base + eta_shift
        win_eta_max = eta_c + deta_base + eta_shift

        # Нормализация phi в [-pi, pi] для безопасного сравнения в Numba
        win_phi_min = np.arctan2(np.sin(win_phi_min), np.cos(win_phi_min))
        win_phi_max = np.arctan2(np.sin(win_phi_max), np.cos(win_phi_max))

        self.win_in = np.column_stack([win_phi_min, win_phi_max, win_eta_min, win_eta_max])
        print(f"  [Готово] Этап 7 завершён. Векторные окна для {len(h1)} кандидатов.")
    
    def stage8(self):
        print(f"  [Запуск] Этап 8: Продление к центру (Baseline-Adaptive) ")
        if len(self.tr_h1) == 0:
            print("  [!] Этап 8 пропущен: нет валидных триплетов.")
            return

        self.full_chains, n_ext, status_codes = _stage8_extend(
            self.tr_h1, self.tr_h2, self.tr_h3, self.x, self.y, self.z,
            self.phi, self.eta, self.r, self.len_sq, self.zone_ids, self.win_in,
            max_steps=5, score_thresh=0.10, K_PT=self.K_PT)
            
        s0 = np.sum(status_codes == 0)
        s1 = np.sum(status_codes == 1)
        s2 = np.sum(status_codes == 2)
        s3 = np.sum(status_codes == 3)
        s4 = np.sum(status_codes == 4)
        print(f"  [Статистика] Продлено: {s0} | Центр: {s1} | Вдоль Z: {s2} | Нет канд.: {s3} | Низкое кач.: {s4} | Ср. шагов: {n_ext.mean():.2f}")

        # Визуализация: продлённые + близкие к центру
        vis_mask = (status_codes == 0) | (status_codes == 1)
        idx = np.where(vis_mask)[0]
        n_vis = len(idx)
        if n_vis == 0: return
        """
        for plane in ['XY','YZ','ZX']:
            fig, ax = self._create_projection(plane)
            if plane == 'XY': X, Y = self.x, self.y
            elif plane == 'YZ': X, Y = self.z, self.y
            else: X, Y = self.z, self.x
            
            for k in range(n_vis):
                i = idx[k]
                chain = self.full_chains[i]
                valid_hits = chain[chain != -1]
                if len(valid_hits) <= 3: continue

                triplet_hits = valid_hits[-3:]  # [h1, h2, h3]
                ext_hits = valid_hits[:-3]      # [s_k, ..., s_1]

                h1_idx = triplet_hits[0]
                z_val = self.z[h1_idx]
                t = np.clip(np.abs(z_val) / 3000.0, 0.0, 1.0)
                col_triplet = (0.0, t, 1.0 - t)

                # Триплет (тонкий)
                segs_t = np.empty((2, 2, 2), dtype=np.float32)
                segs_t[0,0,0], segs_t[0,0,1] = X[triplet_hits[0]], Y[triplet_hits[0]]
                segs_t[0,1,0], segs_t[0,1,1] = X[triplet_hits[1]], Y[triplet_hits[1]]
                segs_t[1,0,0], segs_t[1,0,1] = X[triplet_hits[1]], Y[triplet_hits[1]]
                segs_t[1,1,0], segs_t[1,1,1] = X[triplet_hits[2]], Y[triplet_hits[2]]
                ax.add_collection(LineCollection(segs_t, colors=[col_triplet], linewidths=0.4, alpha=0.6, rasterized=True))

                # Продление (красно-фиолетовое #922b3e)
                if len(ext_hits) > 0:
                    line_hits = np.concatenate([ext_hits, [triplet_hits[0]]])
                    segs_e = np.empty((len(line_hits)-1, 2, 2), dtype=np.float32)
                    segs_e[:,0,0] = X[line_hits[:-1]]; segs_e[:,0,1] = Y[line_hits[:-1]]
                    segs_e[:,1,0] = X[line_hits[1:]];  segs_e[:,1,1] = Y[line_hits[1:]]
                    ax.add_collection(LineCollection(segs_e, colors=[(0.57, 0.17, 0.24)], linewidths=1.0, alpha=0.85, rasterized=True))

            ax.set_title(f"Event {self.event_id}, Stage 8, Extended: {n_vis} ")
            fig.savefig(os.path.join("results", f"stage8_{plane}.png"), dpi=120, bbox_inches='tight')
            plt.close(fig)
        """
        print(f"  [Готово] Этап 8 завершён. ")
        
    def stage9(self):
        print(f"  [Запуск] Этап 9: Продление во вне (Outward) ")
        if len(self.tr_h1) == 0:
            print("  [!] Этап 9 пропущен: нет кандидатов.")
            return

        self.out_chains, self.out_cnt, self.out_status = _stage9_extend(
            self.tr_h1, self.tr_h2, self.tr_h3, self.x, self.y, self.z,
            self.phi, self.eta, self.r, self.len_sq, self.zone_ids, self.win_in,
            max_steps=5, score_thresh=0.10, K_PT=self.K_PT)
            
        s0 = np.sum(self.out_status == 0)
        s1 = np.sum(self.out_status == 1)
        s2 = np.sum(self.out_status == 2)
        s3 = np.sum(self.out_status == 3)
        s4 = np.sum(self.out_status == 4)
        print(f"  [Статистика] Продлено: {s0} | Граница R: {s1} | Граница Z: {s2} | Нет канд.: {s3} | Низкое кач.: {s4} | Ср. шагов: {self.out_cnt.mean():.2f} ")

        vis_mask = self.out_status == 0
        idx = np.where(vis_mask)[0]
        n_vis = len(idx)
        if n_vis == 0: return
        """
        for plane in ['XY','YZ','ZX']:
            fig, ax = self._create_projection(plane)
            if plane == 'XY': X, Y = self.x, self.y
            elif plane == 'YZ': X, Y = self.z, self.y
            else: X, Y = self.z, self.x
            
            for k in range(n_vis):
                i = idx[k]
                chain = self.full_chains[i]
                valid_in = chain[chain != -1]
                triplet_hits = valid_in[-3:]
                ext_in = valid_in[:-3]

                out_valid = self.out_chains[i]
                out_hits = out_valid[out_valid != -1]

                h1_idx = triplet_hits[0]
                z_val = self.z[h1_idx]
                t = np.clip(np.abs(z_val) / 3000.0, 0.0, 1.0)
                col_triplet = (0.0, t, 1.0 - t)

                # Триплет
                segs_t = np.empty((2, 2, 2), dtype=np.float32)
                segs_t[0,0,0], segs_t[0,0,1] = X[triplet_hits[0]], Y[triplet_hits[0]]
                segs_t[0,1,0], segs_t[0,1,1] = X[triplet_hits[1]], Y[triplet_hits[1]]
                segs_t[1,0,0], segs_t[1,0,1] = X[triplet_hits[1]], Y[triplet_hits[1]]
                segs_t[1,1,0], segs_t[1,1,1] = X[triplet_hits[2]], Y[triplet_hits[2]]
                ax.add_collection(LineCollection(segs_t, colors=[col_triplet], linewidths=0.4, alpha=0.6, rasterized=True))

                # Inward (красно-фиолетовый)
                if len(ext_in) > 0:
                    line_in = np.concatenate([ext_in, [triplet_hits[0]]])
                    segs_e = np.empty((len(line_in)-1, 2, 2), dtype=np.float32)
                    segs_e[:,0,0] = X[line_in[:-1]]; segs_e[:,0,1] = Y[line_in[:-1]]
                    segs_e[:,1,0] = X[line_in[1:]];  segs_e[:,1,1] = Y[line_in[1:]]
                    ax.add_collection(LineCollection(segs_e, colors=[(0.57, 0.17, 0.24)], linewidths=1.0, alpha=0.85, rasterized=True))

                # Outward (бирюзовый #1a7fa3 -> RGB 0.10, 0.50, 0.64)
                if len(out_hits) > 0:
                    line_out = np.concatenate([[triplet_hits[2]], out_hits])
                    segs_o = np.empty((len(line_out)-1, 2, 2), dtype=np.float32)
                    segs_o[:,0,0] = X[line_out[:-1]]; segs_o[:,0,1] = Y[line_out[:-1]]
                    segs_o[:,1,0] = X[line_out[1:]];  segs_o[:,1,1] = Y[line_out[1:]]
                    ax.add_collection(LineCollection(segs_o, colors=[(0.10, 0.50, 0.64)], linewidths=1.0, alpha=0.85, rasterized=True))

            ax.set_title(f"Event {self.event_id}, Stage 9, Outward: {n_vis} ")
            fig.savefig(os.path.join("results", f"stage9_{plane}.png"), dpi=120, bbox_inches='tight')
            plt.close(fig)
        """
        print(f"  [Готово] Этап 9 завершён. ")
    
    def stage10(self):
        print(f"  [Запуск] Этап 10: Разрешение конфликтов ")
        # 1. Сборка полных треков (Inward + Outward)
        full_tracks = []
        for i in range(len(self.tr_h1)):
            in_chain = self.full_chains[i]
            valid_in = in_chain[in_chain != -1][::-1]  # Разворот: h1 -> s_1...
            out_valid = self.out_chains[i]
            valid_out = out_valid[out_valid != -1]
            
            if len(valid_out) > 0:
                full_track = np.concatenate([valid_in, valid_out[1:]])
            else:
                full_track = valid_in
                
            if len(full_track) >= 3:
                full_tracks.append(full_track)
                
        print(f"  [Лог] Сформировано {len(full_tracks)} полных треков перед Этапом 10. ")
        if len(full_tracks) == 0:
            self.final_tracks = []
            print("  [!] Нет треков для разрешения конфликтов.")
            return

        # Подготовка CSR-структур для Numba
        track_lens = np.array([len(t) for t in full_tracks], dtype=np.int32)
        track_data = np.concatenate(full_tracks)
        track_starts = np.zeros(len(full_tracks), dtype=np.int32)
        track_starts[1:] = np.cumsum(track_lens[:-1])
        
        active_mask = np.ones(len(full_tracks), dtype=bool)
        n_hits = len(self.x)
        
        # Параметры разрешения
        max_passes = 10
        rank_thresh = 2.2      # Средний ранг > 2.2 -> удаляем
        conflict_thresh = 3    # Участвует в >=3 конфликтах -> проверяем
        
        print(f"  [Запуск] Итеративное разрешение (порог ранга: {rank_thresh}, мин. конфликтов: {conflict_thresh})...")
        
        for p in range(max_passes):
            active_mask, n_rem, n_conf = process_conflicts_pass(
                active_mask, track_lens, track_starts, track_data, 
                self.x, self.y, self.z, n_hits, rank_thresh, conflict_thresh)
            print(f"    [Проход {p+1}] Конфликтов: {n_conf}, Удалено: {n_rem}, Осталось: {np.count_nonzero(active_mask)}")
            if n_rem == 0:
                print("  [!] Стабилизация достигнута. Дальнейшие проходы не требуются.")
                break
                
        self.final_tracks = [full_tracks[i] for i in range(len(full_tracks)) if active_mask[i]]
        print(f"  [Итог] Осталось чистых треков: {len(self.final_tracks)} ")
        
        # Визуализация результата
        self._plot_stage10_tracks()
        print(f"  [Готово] Этап 10 завершён. ")
    
    def _plot_stage10_tracks(self):
        if len(self.final_tracks) == 0:
            print("  [!] Нет треков для визуализации Этапа 10.")
            return
            
        n_vis = len(self.final_tracks)
        # Ограничение для графического движка (чтобы не перегрузить память)
        MAX_VIS = 3000
        if n_vis > MAX_VIS:
            print(f"  [Лог] Визуализация ограничена до {MAX_VIS} треков из {n_vis} для стабильности рендера.")
            vis_tracks = self.final_tracks[:MAX_VIS]
        else:
            vis_tracks = self.final_tracks
            
        # Цветовая привязка к Z начального хита
        z_first = np.array([self.z[t[0]] for t in vis_tracks])
        t_norm = np.clip(np.abs(z_first) / 3000.0, 0.0, 1.0)
        colors = np.zeros((len(vis_tracks), 4), dtype=np.float32)
        colors[:, 0] = 0.0
        colors[:, 1] = t_norm
        colors[:, 2] = 1.0 - t_norm
        colors[:, 3] = 0.85  # Alpha
        
        for plane in ['XY', 'YZ', 'ZX']:
            fig, ax = self._create_projection(plane)
            if plane == 'XY': X, Y = self.x, self.y
            elif plane == 'YZ': X, Y = self.z, self.y
            else: X, Y = self.z, self.x
            
            # Векторизованная сборка всех сегментов
            seg_counts = np.array([len(t)-1 for t in vis_tracks], dtype=np.int32)
            n_segs = np.sum(seg_counts)
            flat_segs = np.empty((n_segs, 2, 2), dtype=np.float32)
            flat_cols = np.empty((n_segs, 4), dtype=np.float32)
            
            offset = 0
            for k, track in enumerate(vis_tracks):
                L = len(track) - 1
                if L == 0: continue
                flat_segs[offset:offset+L, 0, 0] = X[track[:-1]]
                flat_segs[offset:offset+L, 0, 1] = Y[track[:-1]]
                flat_segs[offset:offset+L, 1, 0] = X[track[1:]]
                flat_segs[offset:offset+L, 1, 1] = Y[track[1:]]
                flat_cols[offset:offset+L] = colors[k]
                offset += L
                
            if n_segs > 0:
                ax.add_collection(LineCollection(flat_segs, colors=flat_cols, linewidths=0.7, alpha=0.75, rasterized=True))
                
            ax.set_title(f"Event {self.event_id}, Stage 10, Clean Tracks: {n_vis}")
            fig.savefig(os.path.join("results", f"stage10_{plane}.png"), dpi=120, bbox_inches='tight')
            plt.close(fig)

    def stage11(self):
        print(f"  [Запуск] Этап 11: Финальная валидация и статистика ")
        if not hasattr(self, 'final_tracks') or len(self.final_tracks) == 0:
            print("  [!] Этап 11 пропущен: нет треков для валидации.")
            return

        valid_mask = self.valid_mask
        noise_mask = self.noise_mask
        x, y, z, r = self.x, self.y, self.z, self.r

        clean_tracks = []
        track_scores = []
        track_metrics = []

        for track in self.final_tracks:
            n = len(track)
            if n < 3: continue  # Минимум 3 хита, без верхнего предела

            tr = r[track]
            tz = z[track]

            # ── 1. ЖЁСТКИЙ ФИЛЬТР "ЗАПУТАННОСТИ" ──
            dr = np.abs(np.diff(tr))
            dz = np.abs(np.diff(tz))
            # Если радиальный шаг ≥ 3x шага по Z → трек застрял/запутался в слое
            if np.any(dr >= 3.0 * (dz + 1e-6)):
                continue

            # ── 2. МЕТРИКИ И СКОРИНГ (мягкий, для ранжирования) ──
            # Гладкость (углы между сегментами)
            if n < 4:
                smoothness = 0.90
            else:
                tx, ty = x[track], y[track]
                dx = np.diff(tx); dy = np.diff(ty); dz_vec = np.diff(tz)
                segs = np.column_stack([dx, dy, dz_vec])
                dots = np.sum(segs[:-1] * segs[1:], axis=1)
                norms = np.sqrt(np.sum(segs**2, axis=1))
                cos_ang = np.clip(dots / (norms[:-1] * norms[1:] + 1e-9), -1.0, 1.0)
                angles = np.arccos(cos_ang)
                smoothness = max(0.0, 1.0 - np.mean(angles) / np.pi)

            # Доля шума и чистота
            noise_frac = np.mean(noise_mask[track])
            purity = 1.0 - noise_frac

            # Кинематическая стабильность (разброс длин сегментов)
            dx = np.diff(x[track]); dy = np.diff(y[track]); dz_vec = np.diff(tz)
            seg_lens = np.sqrt(dx**2 + dy**2 + dz_vec**2)
            avg_len = np.mean(seg_lens)
            kin_cons = max(0.0, 1.0 - np.std(seg_lens) / (avg_len + 1e-9))

            # ── ФИНАЛЬНЫЙ СКОРИНГ ──
            # Длина не ограничена, нормализация только для веса в сумме
            len_weight = min(1.0, n / 12.0)
            score = (0.30 * smoothness +
                     0.30 * purity +
                     0.25 * kin_cons +
                     0.15 * len_weight)

            # Очень низкий порог: отсекаем только явный мусор, сохраняем >50% треков
            if score > 0.30:
                clean_tracks.append(track)
                track_scores.append(score)
                track_metrics.append((n, noise_frac, smoothness, kin_cons, purity))

        self.clean_tracks = clean_tracks
        print(f"  [Лог] Валидация завершена. Осталось треков: {len(clean_tracks)} из {len(self.final_tracks)}")

        if len(clean_tracks) == 0:
            print("  [!] Не осталось треков после фильтрации.")
            return

        # ── 3. ДЕТАЛЬНАЯ СТАТИСТИКА ──
        lengths     = [m[0] for m in track_metrics]
        noise_fracs = [m[1] for m in track_metrics]
        smooths     = [m[2] for m in track_metrics]
        kin_vals    = [m[3] for m in track_metrics]
        purities    = [m[4] for m in track_metrics]
        scores_arr  = np.array(track_scores)

        total_hits = int(np.sum(lengths))
        total_valid = int(np.sum([np.sum(valid_mask[t]) for t in clean_tracks]))
        total_noise = total_hits - total_valid
        track_purity = total_valid / (total_hits + 1e-9)

        print(f"\n  [Статистика Этапа 11] ")
        print(f"    Длина треков (хиты)  : ср. {np.mean(lengths):.2f} | медиана {np.median(lengths)} | макс {np.max(lengths)}")
        print(f"    Гладкость (0..1)     : ср. {np.mean(smooths):.3f} | медиана {np.median(smooths):.3f}")
        print(f"    Кинем. соглас.       : ср. {np.mean(kin_vals):.3f}")
        print(f"    Ср. доля шума        : {np.mean(noise_fracs):.3f} (σ={np.std(noise_fracs):.3f})")
        print(f"    Ср. чистота трека    : {np.mean(purities):.3f}")
        print(f"    Скоринг (0..1)       : ср. {np.mean(scores_arr):.3f} | Q25={np.percentile(scores_arr,25):.3f} | Q75={np.percentile(scores_arr,75):.3f}")

        print(f"\n  [Метрика точности (по хитам)] ")
        print(f"    Всего хитов в треках : {total_hits}")
        print(f"    Валидные хиты        : {total_valid} ({track_purity*100:.1f}%)")
        print(f"    Шумовые хиты         : {total_noise} ({(1-track_purity)*100:.1f}%)")
        print(f"    Чистота треков (Purity): {track_purity:.4f}")

        # Визуализация
        self._plot_stage11_tracks()
        print(f"  [Готово] Этап 11 завершён. ")
    
    def _plot_stage11_tracks(self):
        if len(self.clean_tracks) == 0: return
            
        n_vis = len(self.clean_tracks)
        MAX_VIS = 5000  # Защита от зависания matplotlib при огромном N
        vis_tracks = self.clean_tracks[:MAX_VIS] if n_vis > MAX_VIS else self.clean_tracks
        if n_vis > MAX_VIS:
            print(f"  [Лог] Визуализация ограничена до {MAX_VIS} треков из {n_vis} для стабильности рендера.")
            
        z_first = np.array([self.z[t[0]] for t in vis_tracks])
        t_norm = np.clip(np.abs(z_first) / 3000.0, 0.0, 1.0)
        colors = np.zeros((len(vis_tracks), 4), dtype=np.float32)
        colors[:, 0] = 0.0
        colors[:, 1] = t_norm
        colors[:, 2] = 1.0 - t_norm
        colors[:, 3] = 0.85  # Alpha
        
        for plane in ['XY', 'YZ', 'ZX']:
            fig, ax = self._create_projection(plane)
            X, Y = (self.x, self.y) if plane=='XY' else (self.z, self.y) if plane=='YZ' else (self.z, self.x)
            
            # Векторизованная сборка сегментов
            seg_counts = np.array([len(t)-1 for t in vis_tracks], dtype=np.int32)
            n_segs = np.sum(seg_counts)
            if n_segs == 0: continue
            
            flat_segs = np.empty((n_segs, 2, 2), dtype=np.float32)
            flat_cols = np.empty((n_segs, 4), dtype=np.float32)
            
            offset = 0
            for k, track in enumerate(vis_tracks):
                L = len(track) - 1
                flat_segs[offset:offset+L, 0, 0] = X[track[:-1]]
                flat_segs[offset:offset+L, 0, 1] = Y[track[:-1]]
                flat_segs[offset:offset+L, 1, 0] = X[track[1:]]
                flat_segs[offset:offset+L, 1, 1] = Y[track[1:]]
                flat_cols[offset:offset+L] = colors[k]
                offset += L
                
            ax.add_collection(LineCollection(flat_segs, colors=flat_cols, linewidths=0.6, alpha=0.75, rasterized=True))
            ax.set_title(f"Event {self.event_id}, Stage 11, Final Tracks: {n_vis}")
            fig.savefig(os.path.join("results", f"stage11_{plane}.png"), dpi=120, bbox_inches='tight')
            plt.close(fig)

validator = TrackingSimulation()
validator.run()