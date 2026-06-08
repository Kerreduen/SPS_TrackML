@njit(parallel=True, fastmath=True, cache=True)
def _filter_duplets_parallel(d1, d2, z, r, phi, eta, max_z, min_r, max_r, max_dphi, max_deta, min_pt, K_PT, mask):
    # параллельная физическая фильтрация дуплетов по геометрическим и кинематическим порогам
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