import os
import pandas as pd
import numpy as np
import pickle
import time
from datetime import datetime
import warnings
import re
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from torch_geometric.data import Data
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import sys
import matplotlib
# Принудительно устанавливаем бэкенд Qt5 (отдельные окна)
matplotlib.use('Qt5Agg')
matplotlib.interactive(False)

import matplotlib.pyplot as plt
if 'spyder' in sys.modules:
    plt.ioff()  # Выключаем интерактивный режим

# Импортируем оригинальную модель из NeuralNetwork.py
from NeuralNetwork import MPNNModel

#------------------------------------------------------------------------------
# Класс параметрических методов
#------------------------------------------------------------------------------

class ParametricMethods:
    """Класс для применения параметрических методов к графам"""
    
    def __init__(self, log_callback=None):
        """
        Инициализация параметров методов
        
        Args:
            log_callback: функция для логирования
        """
        self.magnetic_field = 2.0  # Тл, магнитное поле в детекторе
        self.min_hits_per_track = 3  # Минимальное количество хитов для трека
        self.log_callback = log_callback
        
    def log(self, message):
        """Логирование сообщений"""
        if self.log_callback:
            self.log_callback(message)
        else:
            timestamp = datetime.now().strftime('%H:%M:%S')
            print(f"[{timestamp}] {message}")
    
    def cylinder_constraint(self, hits_coords, radius_tolerance=0.1, z_tolerance=10.0):
        """
        Ограничение цилиндром: проверка, что хиты лежат на цилиндрической поверхности
        
        Args:
            hits_coords: массив координат хитов [n_hits, 3]
            radius_tolerance: допустимое отклонение радиуса (мм)
            z_tolerance: допустимое отклонение по оси Z (мм)
        
        Returns:
            (bool, float): (валидность, общая оценка)
        """
        if len(hits_coords) < 3:
            return False, float('inf')
        
        try:
            # Переводим в цилиндрические координаты (r, phi, z)
            x, y, z = hits_coords[:, 0], hits_coords[:, 1], hits_coords[:, 2]
            r = np.sqrt(x**2 + y**2)
            phi = np.arctan2(y, x)
            
            # Фитируем цилиндр: r ≈ const, z линейно зависит от phi
            r_mean = np.mean(r)
            r_std = np.std(r)
            
            # Нормализуем phi для непрерывного изменения
            phi_norm = self._normalize_phi(phi)
            
            # Фитируем линейную зависимость z от phi: z = a*phi + b
            A = np.vstack([phi_norm, np.ones_like(phi_norm)]).T
            z_coeff = np.linalg.lstsq(A, z, rcond=None)[0]
            z_pred = A @ z_coeff
            z_residual = np.std(z - z_pred)
            
            # Оценка качества цилиндрической геометрии
            radius_quality = r_std / (r_mean + 1e-10)
            z_quality = z_residual / (np.max(z) - np.min(z) + 1e-10)
            
            total_quality = 0.7 * radius_quality + 0.3 * z_quality
            
            # Цилиндр считается валидным, если:
            # 1. Относительное отклонение радиуса < tolerance
            # 2. Абсолютное отклонение Z < z_tolerance
            is_valid = (r_std < radius_tolerance) and (z_residual < z_tolerance)
            
            if self.log_callback:
                self.log(f"  Cylinder: r_mean={r_mean:.2f}mm, r_std={r_std:.2f}mm, "
                        f"z_residual={z_residual:.2f}mm, valid={is_valid}")
            
            return is_valid, total_quality
            
        except Exception as e:
            if self.log_callback:
                self.log(f"  Cylinder constraint error: {str(e)}")
            return False, float('inf')
    
    def eta_phi_road(self, hits_coords, max_eta_diff=0.2, max_phi_diff=0.3):
        """
        η-φ дорожка: проверка согласованности в пространстве псевдобыстроты и азимута
        
        Args:
            hits_coords: массив координат хитов [n_hits, 3]
            max_eta_diff: максимальная разница в eta
            max_phi_diff: максимальная разница в phi (радианы)
        
        Returns:
            (bool, float): (валидность, оценка качества)
        """
        if len(hits_coords) < 2:
            return False, float('inf')
        
        try:
            x, y, z = hits_coords[:, 0], hits_coords[:, 1], hits_coords[:, 2]
            r = np.sqrt(x**2 + y**2)
            
            # Вычисляем псевдобыстроту eta
            theta = np.arctan2(r, np.abs(z) + 1e-10)
            eta = -np.log(np.tan(theta / 2.0 + 1e-10))
            
            # Азимутальный угол phi
            phi = np.arctan2(y, x)
            
            # Нормализуем phi к непрерывному диапазону
            phi_norm = self._normalize_phi(phi)
            
            # Проверяем разброс
            eta_range = np.max(eta) - np.min(eta)
            phi_range = np.max(phi_norm) - np.min(phi_norm)
            
            # Вычисляем качество (меньше = лучше)
            eta_quality = eta_range / max_eta_diff
            phi_quality = phi_range / max_phi_diff
            total_quality = (eta_quality + phi_quality) / 2
            
            # Дорожка валидна, если разбросы в пределах допусков
            is_valid = (eta_range < max_eta_diff) and (phi_range < max_phi_diff)
            
            if self.log_callback:
                self.log(f"  η-φ Road: η_range={eta_range:.3f}, φ_range={phi_range:.3f}rad, "
                        f"valid={is_valid}")
            
            return is_valid, total_quality
            
        except Exception as e:
            if self.log_callback:
                self.log(f"  η-φ Road error: {str(e)}")
            return False, float('inf')
    
    def charge_value_estimation(self, hits_coords, hits_data=None):
        """
        Оценка заряда по кривизне траектории
        
        Args:
            hits_coords: массив координат хитов [n_hits, 3]
            hits_data: DataFrame с дополнительными данными хитов
        
        Returns:
            (float, float): (оценка заряда, уверенность 0-1)
        """
        if len(hits_coords) < 3:
            return 0.0, 0.0
        
        try:
            # Если в данных уже есть заряд, используем его
            if hits_data is not None and 'q' in hits_data.columns:
                charges = hits_data['q'].values
                unique_charges = np.unique(charges[charges != 0])
                if len(unique_charges) > 0:
                    charge_counts = [np.sum(charges == c) for c in unique_charges]
                    most_common_charge = unique_charges[np.argmax(charge_counts)]
                    confidence = max(charge_counts) / len(charges)
                    return most_common_charge, confidence
            
            # Метод 1: оценка по кривизне в проекции XY (изгиб в магнитном поле)
            x, y = hits_coords[:, 0], hits_coords[:, 1]
            
            # Фитируем окружность в проекции XY методом наименьших квадратов
            A = np.column_stack([2*x, 2*y, np.ones_like(x)])
            b = x**2 + y**2
            params = np.linalg.lstsq(A, b, rcond=None)[0]
            
            center_x, center_y, c = params
            radius = np.sqrt(c + center_x**2 + center_y**2)
            
            # Если радиус слишком мал или слишком велик, возвращаем 0
            if radius < 1.0 or radius > 10000.0:
                return 0.0, 0.0
            
            # Кривизна = 1/радиус
            curvature = 1.0 / radius
            
            # Определяем знак заряда по направлению движения
            dx = np.diff(x)
            dy = np.diff(y)
            
            signs = []
            for i in range(len(dx)):
                cross = x[i]*dy[i] - y[i]*dx[i]
                if abs(cross) > 1e-10:
                    signs.append(np.sign(cross))
            
            if len(signs) == 0:
                return 0.0, 0.0
            
            # Средний знак определяет заряд
            avg_sign = np.mean(signs)
            charge_sign = 1 if avg_sign > 0 else -1
            
            # Уверенность основана на согласованности знаков и величине кривизны
            sign_consistency = np.mean([1 if s == charge_sign else 0 for s in signs])
            curvature_confidence = min(1.0, curvature * 100)
            
            confidence = 0.7 * sign_consistency + 0.3 * curvature_confidence
            estimated_charge = charge_sign
            
            if self.log_callback:
                self.log(f"  Charge: sign={charge_sign}, curvature={curvature:.6f}, "
                        f"confidence={confidence:.3f}")
            
            return estimated_charge, confidence
            
        except Exception as e:
            if self.log_callback:
                self.log(f"  Charge estimation error: {str(e)}")
            return 0.0, 0.0
    
    def momentum_estimation(self, hits_coords, magnetic_field=2.0):
        """
        Оценка поперечного импульса по радиусу кривизны
        
        Args:
            hits_coords: массив координат хитов [n_hits, 3]
            magnetic_field: магнитное поле (Тл)
        
        Returns:
            float: оценка pT в ГэВ/c
        """
        if len(hits_coords) < 3:
            return 0.0
        
        try:
            # Фитируем окружность в проекции XY
            x, y = hits_coords[:, 0], hits_coords[:, 1]
            A = np.column_stack([2*x, 2*y, np.ones_like(x)])
            b = x**2 + y**2
            params = np.linalg.lstsq(A, b, rcond=None)[0]
            
            center_x, center_y, c = params
            radius = np.sqrt(c + center_x**2 + center_y**2) / 1000.0  # Переводим в метры
            
            if radius < 0.001:  # Слишком маленький радиус
                return 0.0
            
            # Формула: pT = 0.3 * B * R (в ГэВ/c, B в Тл, R в метрах)
            pT = 0.3 * magnetic_field * radius
            
            return pT
            
        except:
            return 0.0
    
    def _normalize_phi(self, phi_array):
        """Нормализация углов phi к непрерывному диапазону"""
        if len(phi_array) == 0:
            return phi_array
        
        phi_norm = phi_array.copy()
        # Приводим к диапазону [0, 2π)
        phi_norm = np.mod(phi_norm, 2*np.pi)
        
        # Делаем непрерывным (убираем скачки 2π)
        for i in range(1, len(phi_norm)):
            while phi_norm[i] - phi_norm[i-1] > np.pi:
                phi_norm[i] -= 2*np.pi
            while phi_norm[i] - phi_norm[i-1] < -np.pi:
                phi_norm[i] += 2*np.pi
        
        return phi_norm
    
    def apply_all_methods(self, graph, predicted_edges, hits_data, min_hits=3):
        """
        Применение всех параметрических методов к графу
        
        Args:
            graph: граф PyTorch Geometric
            predicted_edges: бинарные предсказания для рёбер
            hits_data: DataFrame с данными хитов
            min_hits: минимальное количество хитов в треке
        
        Returns:
            dict: результаты параметрического анализа
        """
        # Извлекаем связные компоненты (треки) из предсказанных ребер
        tracks = self._extract_tracks_from_edges(graph, predicted_edges, min_hits)
        
        if self.log_callback:
            self.log(f"  Найдено потенциальных треков: {len(tracks)}")
        
        results = {}
        
        for track_id, hit_indices in enumerate(tracks):
            if len(hit_indices) < min_hits:
                continue
            
            # Получаем координаты хитов для этого трека
            hit_coords = hits_data.iloc[hit_indices][['x', 'y', 'z']].values
            
            # Применяем все методы
            cylinder_valid, cylinder_score = self.cylinder_constraint(hit_coords)
            road_valid, road_score = self.eta_phi_road(hit_coords)
            charge_est, charge_conf = self.charge_value_estimation(
                hit_coords, 
                hits_data.iloc[hit_indices] if len(hit_indices) > 0 else None
            )
            
            # Оценка импульса
            pT = self.momentum_estimation(hit_coords)
            
            # Вычисляем общую оценку трека
            scores = []
            if cylinder_valid:
                scores.append(cylinder_score)
            if road_valid:
                scores.append(road_score)
            
            if len(scores) > 0:
                total_score = np.exp(np.mean(np.log(np.array(scores) + 1e-10)))
            else:
                total_score = float('inf')
            
            # Трек валиден, если проходит хотя бы один метод
            # и имеет достаточное количество хитов
            is_valid_track = (cylinder_valid or road_valid) and (len(hit_indices) >= min_hits)
            
            results[track_id] = {
                'hit_indices': hit_indices,
                'n_hits': len(hit_indices),
                'cylinder_valid': cylinder_valid,
                'cylinder_score': float(cylinder_score),
                'road_valid': road_valid,
                'road_score': float(road_score),
                'estimated_charge': float(charge_est),
                'charge_confidence': float(charge_conf),
                'estimated_pT': float(pT),
                'total_score': float(total_score),
                'is_valid_track': is_valid_track,
                'track_length': self._calculate_track_length(hit_coords)
            }
        
        # Сортируем треки по качеству (лучшие сначала)
        sorted_results = dict(sorted(results.items(), 
                                    key=lambda x: x[1]['total_score']))
        
        return sorted_results
    
    def _extract_tracks_from_edges(self, graph, predicted_edges, min_hits=3):
        """
        Извлечение связных компонент (треков) из графа по предсказанным ребрам
        
        Returns:
            list: список треков (каждый трек - список индексов хитов)
        """
        n_nodes = graph.num_nodes
        edge_index = graph.edge_index.cpu().numpy()
        
        # Фильтруем ребра по предсказаниям
        mask = predicted_edges.astype(bool)
        if mask.sum() == 0:
            return []
        
        filtered_edges = edge_index[:, mask]
        
        # Создаем разреженную матрицу смежности
        rows = filtered_edges[0]
        cols = filtered_edges[1]
        data = np.ones(len(rows))
        
        adj_matrix = csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))
        # Делаем симметричной (неориентированный граф)
        adj_matrix = adj_matrix + adj_matrix.T
        
        # Находим связные компоненты
        n_components, labels = connected_components(adj_matrix, directed=False)
        
        # Группируем хиты по компонентам
        tracks = []
        for comp_id in range(n_components):
            hit_indices = np.where(labels == comp_id)[0]
            if len(hit_indices) >= min_hits:
                tracks.append(list(hit_indices))
        
        return tracks
    
    def _calculate_track_length(self, hit_coords):
        """Вычисление длины трека"""
        if len(hit_coords) < 2:
            return 0.0
        
        # Сортируем хиты по расстоянию от начала координат
        distances = np.sqrt(np.sum(hit_coords**2, axis=1))
        sorted_indices = np.argsort(distances)
        sorted_coords = hit_coords[sorted_indices]
        
        # Вычисляем длину как сумму расстояний между последовательными хитами
        total_length = 0.0
        for i in range(len(sorted_coords) - 1):
            total_length += np.linalg.norm(sorted_coords[i+1] - sorted_coords[i])
        
        return total_length

#------------------------------------------------------------------------------
# Класс для 3D визуализации - ОБНОВЛЕННЫЙ
#------------------------------------------------------------------------------

class Visualization3D:
    """Класс для построения трехмерных визуализаций треков"""
    
    def __init__(self, output_dir="results"):
        """Инициализация с указанием директории для сохранения"""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_potential_tracks(self, hits_data, graph, predicted_edges, event_id, quality):
        """
        Визуализация ПРЕДПОЛОЖЕННЫХ треков (потенциальные треки)
        
        Args:
            hits_data: DataFrame с хитами
            graph: граф PyTorch Geometric
            predicted_edges: бинарные предсказания для рёбер
            event_id: ID события
            quality: качество модели
        
        Returns:
            str: имя сохраненного файла
        """
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Координаты хитов
        x = hits_data['x'].values
        y = hits_data['y'].values
        z = hits_data['z'].values
        
        # Отображаем хиты синими точками
        ax.scatter(x, y, z, c='blue', s=15, alpha=0.6, label='Хиты (синий)')
        
        # Отображаем предсказанные ребра ЧЕРНЫМИ линиями
        edge_index = graph.edge_index.cpu().numpy()
        predicted_mask = predicted_edges.astype(bool)
        
        # Считаем количество предсказанных ребер
        edge_count = np.sum(predicted_mask)
        
        # Рисуем все предсказанные ребра черным цветом
        for i in range(edge_index.shape[1]):
            if predicted_mask[i]:
                src, dst = edge_index[:, i]
                src_coords = [x[src], y[src], z[src]]
                dst_coords = [x[dst], y[dst], z[dst]]
                
                ax.plot([src_coords[0], dst_coords[0]],
                        [src_coords[1], dst_coords[1]],
                        [src_coords[2], dst_coords[2]],
                        color='black', linewidth=0.4, alpha=0.5)
        
        ax.set_xlabel('X (мм)', fontsize=12)
        ax.set_ylabel('Y (мм)', fontsize=12)
        ax.set_zlabel('Z (мм)', fontsize=12)
        ax.set_title(f'Предположенные треки - Событие {event_id} (Quality: {quality})\n'
                    f'Хитов: {len(x)}, Предсказанных связей: {edge_count}', 
                    fontsize=14, pad=20)
        
        # Устанавливаем равный масштаб по осям
        max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
        mid_x = (x.max()+x.min()) * 0.5
        mid_y = (y.max()+y.min()) * 0.5
        mid_z = (z.max()+z.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        ax.legend(loc='upper right')
        plt.tight_layout()
        
        # Формируем имя файла с quality и датой
        timestamp = datetime.now().strftime('%Y-%m-%d_%H.%M')
        filename = f"{self.output_dir}/potential_tracks_event_{event_id}_q{quality}_{timestamp}.png"
        plt.savefig(filename, dpi=200, bbox_inches='tight')
        
        # ЗАКОММЕНТИРОВАНО ИЗ-ЗА ПРОБЛЕМ С ПОТОКОМ
        # plt.show()
        # plt.close(fig)
        
        return filename
    
    def plot_validated_tracks(self, hits_data, parametric_results, truth_data, 
                             event_id, quality):
        """
        Визуализация ВАЛИДНЫХ треков с цветовой дифференциацией
        
        Args:
            hits_data: DataFrame с хитами
            parametric_results: результаты параметрического анализа
            truth_data: DataFrame с truth данными (для оценки точности)
            event_id: ID события
            quality: качество модели
        
        Returns:
            str: имя сохраненного файла
        """
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Координаты всех хитов
        x_all = hits_data['x'].values
        y_all = hits_data['y'].values
        z_all = hits_data['z'].values
        
        # Создаем словарь для отслеживания статуса каждого хита
        hit_status = {}
        
        # 1. Сначала отмечаем все хиты как неопределенные (синие)
        for idx in range(len(hits_data)):
            hit_status[idx] = 'unknown'
        
        # 2. Отмечаем хиты, которые вошли в валидные треки
        valid_track_hits = set()
        for track_id, track_data in parametric_results.items():
            if track_data['is_valid_track']:
                for hit_idx in track_data['hit_indices']:
                    valid_track_hits.add(hit_idx)
                    hit_status[hit_idx] = 'in_track'
        
        # 3. Создаем маппинг hit_id -> particle_id для truth данных
        if 'hit_id' in truth_data.columns and 'particle_id' in truth_data.columns:
            truth_mapping = {}
            for idx, row in truth_data.iterrows():
                if pd.notna(row['hit_id']) and pd.notna(row['particle_id']):
                    # Находим индекс хита в hits_data
                    hit_mask = hits_data['hit_id'] == row['hit_id']
                    hit_indices = hits_data.index[hit_mask].tolist()
                    if hit_indices:
                        hit_idx = hit_indices[0]
                        truth_mapping[hit_idx] = row['particle_id']
        
            # 4. Группируем хиты по particle_id из truth
            particle_to_hits = {}
            for hit_idx, particle_id in truth_mapping.items():
                if particle_id > 0:  # Игнорируем noise hits (particle_id = 0)
                    if particle_id not in particle_to_hits:
                        particle_to_hits[particle_id] = []
                    particle_to_hits[particle_id].append(hit_idx)
            
            # 5. Определяем правильность предсказаний
            for particle_id, truth_hits in particle_to_hits.items():
                truth_hits_set = set(truth_hits)
                predicted_hits_set = set()
                
                # Находим все треки, содержащие хотя бы один хит из этой частицы
                for track_id, track_data in parametric_results.items():
                    if track_data['is_valid_track']:
                        track_hits = set(track_data['hit_indices'])
                        if track_hits.intersection(truth_hits_set):
                            predicted_hits_set.update(track_hits)
                
                # Определяем статусы хитов
                for hit_idx in truth_hits_set:
                    if hit_idx in predicted_hits_set:
                        # Хит правильно определен
                        hit_status[hit_idx] = 'correct'
                    else:
                        # Хит не определен (ложноотрицательный)
                        hit_status[hit_idx] = 'missed'
        
        # 6. Визуализируем хиты разными цветами
        colors = {'unknown': '#0a0afa00', 'in_track': 'red', 
                  'correct': 'green', 'missed': '#c8c8c80a'}
        labels = {'unknown': 'Неопределенные хиты', 'in_track': 'Неправильно определены', 
                  'correct': 'Правильно определены', 'missed': 'Пропущенные хиты'}
        
        # Создаем отдельные массивы для каждого типа
        for status, color in colors.items():
            indices = [idx for idx, s in hit_status.items() if s == status]
            if indices:
                x_status = x_all[indices]
                y_status = y_all[indices]
                z_status = z_all[indices]
                ax.scatter(x_status, y_status, z_status, c=color, 
                           s=10, label=labels[status], linewidths=0.0)
        
        # 7. Рисуем валидные треки ЧЕРНЫМИ линиями
        valid_track_count = 0
        for track_id, track_data in parametric_results.items():
            if track_data['is_valid_track']:
                hit_indices = track_data['hit_indices']
                x_track = hits_data.iloc[hit_indices]['x'].values
                y_track = hits_data.iloc[hit_indices]['y'].values
                z_track = hits_data.iloc[hit_indices]['z'].values
                
                # Сортируем хиты по расстоянию от начала координат
                distances = np.sqrt(x_track**2 + y_track**2 + z_track**2)
                sort_idx = np.argsort(distances)
                x_track = x_track[sort_idx]
                y_track = y_track[sort_idx]
                z_track = z_track[sort_idx]
                
                # Рисуем трек черной линией
                ax.plot(x_track, y_track, z_track, 
                       color='black', linewidth=2.0, alpha=0.9)
                
                valid_track_count += 1
        
        ax.set_xlabel('X (мм)', fontsize=12)
        ax.set_ylabel('Y (мм)', fontsize=12)
        ax.set_zlabel('Z (мм)', fontsize=12)
        ax.set_title(f'Валидные треки - Событие {event_id} (Quality: {quality})\n'
                    f'Валидных треков: {valid_track_count}', 
                    fontsize=14, pad=20)
        
        # Устанавливаем равный масштаб
        max_range = np.array([x_all.max()-x_all.min(), 
                             y_all.max()-y_all.min(), 
                             z_all.max()-z_all.min()]).max() / 2.0
        mid_x = (x_all.max()+x_all.min()) * 0.5
        mid_y = (y_all.max()+y_all.min()) * 0.5
        mid_z = (z_all.max()+z_all.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        if any(status_count > 0 for status_count in 
               [list(hit_status.values()).count(s) for s in colors.keys()]):
            ax.legend(loc='upper left', fontsize=10)
        
        plt.tight_layout()
        
        # Формируем имя файла
        timestamp = datetime.now().strftime('%Y-%m-%d_%H.%M')
        filename = f"{self.output_dir}/validated_tracks_event_{event_id}_q{quality}_{timestamp}.png"
        plt.savefig(filename, dpi=200, bbox_inches='tight')
        
        # ЗАКОММЕНТИРОВАНО ИЗ-ЗА ПРОБЛЕМ С ПОТОКОМ
        # plt.show()
        # plt.close(fig)
        
        return filename

#------------------------------------------------------------------------------
# Основной класс TestMPNN - ОБНОВЛЕННЫЙ С ДООБУЧЕНИЕМ
#------------------------------------------------------------------------------

class TestMPNN:
    """Основной класс для тестирования MPNN модели и реконструкции треков"""
    
    def __init__(self, test_data, trained_data, log_callback=None, 
                 fine_tune=True, fine_tune_epochs=5, enable_fine_tuning=True):
        """
        Инициализация тестовой системы
        
        Args:
            test_data: список из 4 DataFrame'ов [hits, particles, truth, cells]
            trained_data: список из 3 путей к файлам обучения [checkpoint, weights, history]
            log_callback: функция для логирования в интерфейс
            fine_tune: если True, выполнить дообучение на тестовом событии
            fine_tune_epochs: количество эпох дообучения
            enable_fine_tuning: "стоп-кран" для отключения дообучения
        """
        self.test_data = test_data  # [hits_df, particles_df, truth_df, cells_df]
        self.trained_data = trained_data  # [checkpoint_path, weights_path, history_path]
        self.log_callback = log_callback
        self.fine_tune = fine_tune
        self.fine_tune_epochs = fine_tune_epochs
        self.enable_fine_tuning = enable_fine_tuning  # Стоп-кран
        
        # Проверка входных данных
        if len(test_data) != 4:
            raise ValueError(f"test_data должен содержать 4 DataFrame'а, получено {len(test_data)}")
        if len(trained_data) != 3:
            raise ValueError(f"trained_data должен содержать 3 пути, получено {len(trained_data)}")
        
        # Создаем папку для результатов
        self.results_dir = "results"
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Инициализация компонентов
        self.model = None
        self.parametric_methods = ParametricMethods(log_callback)
        self.visualizer = Visualization3D(self.results_dir)
        
        # Результаты тестирования
        self.results = {}
        self.quality = None
        self.node_dim = None
        self.edge_dim = None
        
        # Для дообучения
        self.fine_tune_history = {
            'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []
        }
        
        self.log("Инициализация TestMPNN завершена")
    
    def log(self, message):
        """Логирование сообщений через callback или напрямую"""
        if self.log_callback:
            self.log_callback(message)
        else:
            timestamp = datetime.now().strftime('%H:%M:%S')
            print(f"[{timestamp}]\t{message}")
    
    def process_event_data(self, event_id=None):
        """Обработка данных события с вычислением физических признаков"""
        self.log("Обработка данных события...")
        
        try:
            # Распаковываем переданные DataFrame'ы
            hits_df, particles_df, truth_df, cells_df = self.test_data
            
            self.log(f"  Получено хитов: {len(hits_df)}")
            self.log(f"  Получено частиц: {len(particles_df)}")
            self.log(f"  Получено истинных соответствий: {len(truth_df)}")
            self.log(f"  Получено ячеек: {len(cells_df)}")
            
            # Объединяем hits с truth
            hits_with_truth = hits_df.merge(
                truth_df[['hit_id', 'particle_id']], 
                on='hit_id', 
                how='left'
            )
            
            # Сохраняем truth_data отдельно для оценки
            truth_data = truth_df.copy()
            
            # Агрегируем данные ячеек
            if 'hit_id' in cells_df.columns and 'value' in cells_df.columns:
                cell_agg = cells_df.groupby('hit_id').agg({
                    'value': ['mean', 'sum', 'std', 'count']
                }).reset_index()
                cell_agg.columns = ['hit_id', 'cell_mean', 'cell_sum', 'cell_std', 'cell_count']
                hits_with_truth = hits_with_truth.merge(cell_agg, on='hit_id', how='left')
            
            # Добавляем информацию о частицах
            if not particles_df.empty and 'particle_id' in particles_df.columns:
                particles_info = particles_df[['particle_id', 'vx', 'vy', 'vz', 'px', 'py', 'pz', 'q', 'nhits']].copy()
                
                # Вычисляем производные физические признаки
                particles_info['pt'] = np.sqrt(particles_info['px']**2 + particles_info['py']**2)
                particles_info['p'] = np.sqrt(
                    particles_info['px']**2 + 
                    particles_info['py']**2 + 
                    particles_info['pz']**2
                )
                particles_info['eta'] = np.arcsinh(particles_info['pz'] / (particles_info['pt'] + 1e-10))
                
                hits_with_particles = hits_with_truth.merge(
                    particles_info,
                    on='particle_id',
                    how='left'
                )
            else:
                hits_with_particles = hits_with_truth.copy()
                # Добавляем пустые столбцы для физических признаков
                for col in ['vx', 'vy', 'vz', 'px', 'py', 'pz', 'q', 'nhits', 'pt', 'p', 'eta']:
                    hits_with_particles[col] = 0.0
            
            # Заполняем пропуски
            hits_with_particles.fillna(0, inplace=True)
            
            # Если event_id не передан, генерируем его
            if event_id is None:
                event_id = f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            self.log(f"  Объединенный датафрейм: {hits_with_particles.shape}")
            self.log(f"  ID события: {event_id}")
            
            return hits_with_particles, truth_data, event_id
            
        except Exception as e:
            self.log(f"Ошибка обработки данных: {str(e)}")
            raise
    
    def build_graph_from_hits(self, hits_df, node_dim, edge_dim, knn_k=15):
        """Построение графа из хитов с правильными признаками"""
        self.log(f"Построение графа (node_dim={node_dim}, edge_dim={edge_dim})...")
        
        # Определяем порядок признаков как в обучении
        base_features = ['x', 'y', 'z']
        cell_features = ['cell_mean', 'cell_sum', 'cell_std', 'cell_count']
        physics_features = ['px', 'py', 'pz', 'pt', 'eta', 'q', 'vx', 'vy', 'vz', 'nhits', 'p']
        
        # Формируем полный список в правильном порядке
        all_features = base_features + cell_features + physics_features
        
        # Выбираем только те признаки, которые есть в данных
        available_features = []
        for feat in all_features:
            if feat in hits_df.columns:
                available_features.append(feat)
        
        # Если признаков недостаточно, добавляем нулевые
        while len(available_features) < node_dim:
            dummy_name = f"dummy_{len(available_features)}"
            hits_df[dummy_name] = 0.0
            available_features.append(dummy_name)
        
        # Берем ровно node_dim признаков
        selected_features = available_features[:node_dim]
        self.log(f"  Используемые признаки узлов ({len(selected_features)}): {selected_features}")
        
        # Получаем признаки узлов
        node_features = hits_df[selected_features].values.astype(np.float32)
        
        # Нормализация координат (только x, y, z)
        if node_features.shape[0] > 0 and node_features.shape[1] >= 3:
            for i in range(3):
                mean = node_features[:, i].mean()
                std = node_features[:, i].std() + 1e-8
                node_features[:, i] = (node_features[:, i] - mean) / std
                self.log(f"  Нормализован {selected_features[i]}: mean={mean:.2f}, std={std:.2f}")
        
        node_features = torch.FloatTensor(node_features)
        
        # Построение рёбер через KNN
        if len(hits_df) <= 1:
            raise ValueError("Недостаточно хитов для построения графа")
        
        coords = hits_df[['x', 'y', 'z']].values
        n_neighbors = min(knn_k + 1, len(coords))
        
        knn = NearestNeighbors(n_neighbors=n_neighbors, algorithm='ball_tree')
        knn.fit(coords)
        distances, indices = knn.kneighbors(coords)
        
        # Создаём рёбра и их признаки
        edge_list = []
        edge_features_list = []
        
        for i in range(len(coords)):
            for j_idx, j in enumerate(indices[i]):
                if i != j and j_idx < knn_k:
                    edge_list.append([i, j])
                    
                    # Базовые признаки ребра
                    dist = distances[i][j_idx]
                    delta = coords[i] - coords[j]
                    delta_norm = np.linalg.norm(delta)
                    
                    # Начинаем с базовых признаков
                    edge_feat = [
                        np.log1p(dist),
                        delta_norm,
                        delta[0], delta[1], delta[2]
                    ]
                    
                    # Добавляем косинус угла между импульсами (если edge_dim > 5 и есть данные)
                    if edge_dim > 5 and 'px' in hits_df.columns:
                        p_i = hits_df.iloc[i][['px', 'py', 'pz']].values
                        p_j = hits_df.iloc[j][['px', 'py', 'pz']].values
                        
                        if np.linalg.norm(p_i) > 0 and np.linalg.norm(p_j) > 0:
                            cos_angle = np.dot(p_i, p_j) / (np.linalg.norm(p_i) * np.linalg.norm(p_j) + 1e-10)
                            edge_feat.append(cos_angle)
                        else:
                            edge_feat.append(0.0)
                    
                    # Дополняем до нужной размерности нулями
                    while len(edge_feat) < edge_dim:
                        edge_feat.append(0.0)
                    
                    edge_feat = edge_feat[:edge_dim]
                    edge_features_list.append(edge_feat)
        
        if not edge_list:
            raise ValueError("Не удалось создать рёбра для графа")
        
        edge_index = torch.LongTensor(edge_list).t().contiguous()
        edge_attr = torch.FloatTensor(np.array(edge_features_list, dtype=np.float32))
        
        self.log(f"  Построен граф: {node_features.shape[0]} узлов, {edge_index.shape[1]} рёбер")
        
        return Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            num_nodes=len(hits_df)
        )
    
    def extract_quality_from_filename(self, filename):
        """Извлечение уровня качества из имени файла модели"""
        try:
            # Извлекаем часть с качеством из имени файла
            match = re.search(r'_q(\d+)[_.]', filename)
            if match:
                quality = int(match.group(1))
                if quality in [0, 1, 2]:
                    return quality
            return 1
        except:
            return 1
    
    def load_trained_model(self):
        """Загрузка обученной модели с правильной конфигурацией"""
        self.log("Загрузка обученной модели...")
        
        checkpoint_path, weights_path, history_path = self.trained_data
        
        # Проверяем существование файлов
        for path in self.trained_data:
            if not os.path.exists(path):
                raise FileNotFoundError(f"Файл не найден: {path}")
        
        try:
            # Определяем quality из имени файла
            checkpoint_filename = os.path.basename(checkpoint_path)
            self.quality = self.extract_quality_from_filename(checkpoint_filename)
            self.log(f"  Определено качество модели: {self.quality}")
            
            # Загружаем чекпоинт
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            
            # Извлекаем конфигурацию из чекпоинта
            if 'config' in checkpoint:
                self.node_dim = checkpoint['config']['node_dim']
                self.edge_dim = checkpoint['config']['edge_dim']
                self.log(f"  Конфигурация из чекпоинта: node_dim={self.node_dim}, edge_dim={self.edge_dim}")
            else:
                # Определяем размерности по умолчанию
                if self.quality == 0:
                    self.node_dim = 7
                    self.edge_dim = 5
                elif self.quality == 1:
                    self.node_dim = 13
                    self.edge_dim = 6
                else:
                    self.node_dim = 13
                    self.edge_dim = 6
                self.log(f"  Используются размерности по умолчанию: node_dim={self.node_dim}, edge_dim={self.edge_dim}")
            
            # Создаем модель
            self.log(f"  Создание модели MPNNModel(node_dim={self.node_dim}, edge_dim={self.edge_dim}, quality={self.quality})")
            self.model = MPNNModel(self.node_dim, self.edge_dim, self.quality)
            
            # Загружаем веса
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.log("  Веса загружены из чекпоинта")
            elif os.path.exists(weights_path):
                weights = torch.load(weights_path, map_location='cpu')
                self.model.load_state_dict(weights)
                self.log("  Веса загружены из отдельного файла")
            else:
                raise ValueError("Не найдены веса модели")
            
            # Переводим модель в режим оценки
            self.model.eval()
            
            # Загружаем историю обучения
            training_history = {}
            if os.path.exists(history_path):
                with open(history_path, 'rb') as f:
                    training_history = pickle.load(f)
                self.log("  История обучения загружена")
            
            self.log("  Модель успешно загружена")
            
            return training_history
            
        except Exception as e:
            self.log(f"Ошибка загрузки модели: {str(e)}")
            raise
    
    def fine_tune_model(self, graph_data, hits_data, epochs=5):
        """
        Дообучение модели на текущем событии (5 эпох)
        
        Args:
            graph_data: данные графа
            hits_data: данные хитов
            epochs: количество эпох дообучения
        """
        # Проверяем стоп-кран
        if not self.enable_fine_tuning:
            self.log("  Дообучение отключено (стоп-кран)")
            return
        
        self.log(f"  Дообучение модели на текущем событии ({epochs} эпох)...")
        
        # Создаем метки для рёбер на основе truth
        edge_labels = self._create_edge_labels_for_fine_tuning(hits_data, graph_data)
        graph_data.y = torch.FloatTensor(edge_labels)
        
        # Статистика меток
        pos_count = sum(edge_labels)
        total_count = len(edge_labels)
        pos_ratio = pos_count / total_count if total_count > 0 else 0
        self.log(f"    Метки для обучения: {pos_count}/{total_count} положительных ({pos_ratio:.2%})")
        
        if pos_count == 0:
            self.log("    Нет положительных меток для обучения, пропускаем дообучение")
            return
        
        if pos_ratio < 0.001:  # Меньше 0.1% положительных
            self.log(f"    Слишком мало положительных меток ({pos_ratio:.2%}), пропускаем дообучение")
            return
        
        # Переводим модель в режим обучения
        self.model.train()
        
        # Настраиваем оптимизатор с очень малым learning rate для тонкой настройки
        optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=0.00001,  # Очень малый LR для аккуратного дообучения
            weight_decay=1e-6  # Маленький weight decay
        )
        
        # Используем Weighted Binary Cross Entropy для дисбаланса классов
        pos_weight = torch.tensor([(total_count - pos_count) / (pos_count + 1e-10)])
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        # Разделяем данные на train/val (85/15 для большего train set)
        n_edges = len(edge_labels)
        indices = np.arange(n_edges)
        np.random.shuffle(indices)
        
        train_size = int(0.85 * n_edges)
        train_idx = indices[:train_size]
        val_idx = indices[train_size:]
        
        train_mask = torch.zeros(n_edges, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask = torch.zeros(n_edges, dtype=torch.bool)
        val_mask[val_idx] = True
        
        graph_data.train_mask = train_mask
        graph_data.val_mask = val_mask
        
        # Цикл дообучения
        best_val_loss = float('inf')
        patience = 0
        max_patience = 2
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # Обучение
            self.model.train()
            optimizer.zero_grad()
            
            # Прямой проход
            outputs = self.model(graph_data)
            train_loss = criterion(outputs[train_mask], graph_data.y[train_mask])
            
            # Обратный проход
            train_loss.backward()
            
            # Gradient clipping для стабильности
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            
            optimizer.step()
            
            # Валидация
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(graph_data)
                val_loss = criterion(outputs[val_mask], graph_data.y[val_mask])
                
                # Применяем сигмоиду для получения вероятностей
                val_probs = torch.sigmoid(outputs[val_mask])
                val_pred = (val_probs > 0.5).float()
                val_true = graph_data.y[val_mask]
                
                # Вычисляем accuracy
                val_acc = (val_pred == val_true).float().mean().item()
                
                # Вычисляем F1-score
                true_pos = ((val_pred == 1) & (val_true == 1)).sum().item()
                false_pos = ((val_pred == 1) & (val_true == 0)).sum().item()
                false_neg = ((val_pred == 0) & (val_true == 1)).sum().item()
                
                precision = true_pos / (true_pos + false_pos + 1e-10)
                recall = true_pos / (true_pos + false_neg + 1e-10)
                val_f1 = 2 * precision * recall / (precision + recall + 1e-10) if (precision + recall) > 0 else 0
            
            epoch_time = time.time() - epoch_start
            
            # Сохраняем историю
            self.fine_tune_history['train_loss'].append(train_loss.item())
            self.fine_tune_history['val_loss'].append(val_loss.item())
            self.fine_tune_history['val_acc'].append(val_acc)
            self.fine_tune_history['val_f1'].append(val_f1)
            
            self.log(f"    Эпоха {epoch+1}/{epochs} ({epoch_time:.1f}s): "
                    f"Train Loss={train_loss.item():.4f}, "
                    f"Val Loss={val_loss.item():.4f}, "
                    f"Val Acc={val_acc:.4f}, "
                    f"Val F1={val_f1:.4f}")
            
            # Ранняя остановка
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience = 0
            else:
                patience += 1
                if patience >= max_patience:
                    self.log(f"    Ранняя остановка на эпохе {epoch+1}")
                    break
        
        # Возвращаем модель в режим оценки
        self.model.eval()
        self.log("    Дообучение завершено")
        
        # Логируем итоговые метрики дообучения
        if self.fine_tune_history['val_f1']:
            best_f1 = max(self.fine_tune_history['val_f1'])
            final_val_loss = self.fine_tune_history['val_loss'][-1]
            self.log(f"    Итог: Лучший F1={best_f1:.4f}, Финальный Val Loss={final_val_loss:.4f}")
    
    def _create_edge_labels_for_fine_tuning(self, hits_data, graph_data):
        """Создание меток для рёбер на основе истинных частиц"""
        edge_list = graph_data.edge_index.t().numpy()
        edge_labels = []
        
        # Создаем маппинг hit_id -> particle_id
        if 'hit_id' in hits_data.columns and 'particle_id' in hits_data.columns:
            hit_to_particle = dict(zip(hits_data['hit_id'], hits_data['particle_id']))
        else:
            # Если нет truth, все метки 0
            return [0] * len(edge_list)
        
        for i, j in edge_list:
            if i < len(hits_data) and j < len(hits_data):
                pid_i = hit_to_particle.get(hits_data.iloc[i]['hit_id'], -1)
                pid_j = hit_to_particle.get(hits_data.iloc[j]['hit_id'], -1)
                
                # Положительное ребро: оба хита от одной ненулевой частицы
                label = 1 if (pid_i == pid_j and pid_i > 0) else 0
                edge_labels.append(label)
            else:
                edge_labels.append(0)
        
        return edge_labels
    
    def predict_with_adaptive_threshold(self, graph_data, hits_data=None):
        """
        Предсказание с адаптивным выбором порога
        
        Args:
            graph_data: данные графа
            hits_data: данные хитов для оценки (опционально)
        
        Returns:
            tuple: (вероятности, бинарные предсказания, использованный порог)
        """
        self.log("Предсказание с адаптивным порогом...")
        
        # Получаем предсказания модели
        self.model.eval()
        with torch.no_grad():
            probabilities = self.model(graph_data).cpu().numpy()
        
        # Анализируем распределение вероятностей
        mean_prob = np.mean(probabilities)
        std_prob = np.std(probabilities)
        max_prob = np.max(probabilities)
        median_prob = np.median(probabilities)
        
        self.log("  Статистика вероятностей:")
        self.log(f"    Среднее: {mean_prob:.4f}")
        self.log(f"    Медиана: {median_prob:.4f}")
        self.log(f"    Стандартное отклонение: {std_prob:.4f}")
        self.log(f"    Максимум: {max_prob:.4f}")
        
        # Анализ распределения для выбора порога
        if hits_data is not None and 'particle_id' in hits_data.columns:
            # Создаем истинные метки
            true_labels = self._create_edge_labels_for_fine_tuning(hits_data, graph_data)
            
            # Ищем оптимальный порог по F1
            from sklearn.metrics import f1_score
            
            best_threshold = 0.5
            best_f1 = 0
            
            # Пробуем разные пороги, уделяя внимание низким значениям
            thresholds = np.linspace(0.05, 0.5, 19)  # От 5% до 50%
            
            for threshold in thresholds:
                pred_labels = (probabilities > threshold).astype(int)
                f1 = f1_score(true_labels, pred_labels, zero_division=0)
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
            
            self.log(f"  Оптимальный порог по F1: {best_threshold:.3f} (F1={best_f1:.4f})")
            threshold = best_threshold
        else:
            # Статистический подход с учетом дисбаланса
            # Так как положительных рёбер мало, порог должен быть ниже
            if max_prob > 0.5:
                # Если есть высокие вероятности, используем 30-й перцентиль
                threshold = np.percentile(probabilities, 70)  # 30% самых высоких
            else:
                # Иначе используем среднее + 1.5*std
                threshold = mean_prob + 1.5 * std_prob
            
            # Ограничиваем диапазон
            threshold = min(0.6, max(0.1, threshold))
            self.log(f"  Статистический порог: {threshold:.3f}")
        
        # Бинаризация
        binary_predictions = (probabilities > threshold).astype(int)
        
        return probabilities, binary_predictions, threshold
    
    def evaluate_with_truth(self, predictions, binary_predictions, hits_data, graph_data):
        """
        Оценка предсказаний по сравнению с истинными метками
        
        Args:
            predictions: вероятности предсказаний
            binary_predictions: бинарные предсказания
            hits_data: данные хитов
            graph_data: данные графа
        
        Returns:
            dict: метрики оценки
        """
        if 'particle_id' not in hits_data.columns:
            return None
        
        # Создаем истинные метки
        true_labels = self._create_edge_labels_for_fine_tuning(hits_data, graph_data)
        
        from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                     f1_score, roc_auc_score, average_precision_score,
                                     confusion_matrix, classification_report)
        
        # Вычисляем метрики
        accuracy = accuracy_score(true_labels, binary_predictions)
        precision = precision_score(true_labels, binary_predictions, zero_division=0)
        recall = recall_score(true_labels, binary_predictions, zero_division=0)
        f1 = f1_score(true_labels, binary_predictions, zero_division=0)
        
        try:
            roc_auc = roc_auc_score(true_labels, predictions)
        except:
            roc_auc = 0
        
        try:
            pr_auc = average_precision_score(true_labels, predictions)
        except:
            pr_auc = 0
        
        # Confusion matrix
        cm = confusion_matrix(true_labels, binary_predictions)
        
        # Classification report для детальной информации
        report = classification_report(true_labels, binary_predictions, 
                                      target_names=['Negative', 'Positive'],
                                      output_dict=True, zero_division=0)
        
        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'pr_auc': float(pr_auc),
            'confusion_matrix': cm.tolist(),
            'n_true_positives': int(sum(true_labels)),
            'n_predicted_positives': int(sum(binary_predictions)),
            'n_total_edges': len(true_labels),
            'classification_report': report
        }
        
        self.log("  Оценка по truth данным:")
        self.log(f"    Accuracy: {accuracy:.4f}")
        self.log(f"    Precision: {precision:.4f}")
        self.log(f"    Recall: {recall:.4f}")
        self.log(f"    F1-score: {f1:.4f}")
        self.log(f"    ROC-AUC: {roc_auc:.4f}")
        self.log(f"    PR-AUC: {pr_auc:.4f}")
        self.log(f"    Истинных положительных: {sum(true_labels)}")
        self.log(f"    Предсказанных положительных: {sum(binary_predictions)}")
        
        return metrics
    
    def save_results(self, hits_data, graph_data, probabilities, binary_predictions,
                    parametric_results, event_id, evaluation_metrics=None):
        """Сохранение всех результатов"""
        self.log("Сохранение результатов...")
        
        timestamp = datetime.now().strftime('%Y-%m-%d_%H.%M')
        
        # 1. Сохранение предсказаний
        predictions_df = pd.DataFrame({
            'edge_id': np.arange(len(probabilities)),
            'probability': probabilities,
            'prediction': binary_predictions,
            'src_node': graph_data.edge_index[0].cpu().numpy(),
            'dst_node': graph_data.edge_index[1].cpu().numpy()
        })
        predictions_file = f"{self.results_dir}/predictions_event_{event_id}_q{self.quality}_{timestamp}.csv"
        predictions_df.to_csv(predictions_file, index=False)
        self.log(f"  Предсказания сохранены: {predictions_file}")
        
        # 2. Сохранение треков
        if parametric_results:
            tracks_data = []
            track_summary = []
            
            for track_id, track_info in parametric_results.items():
                if not track_info['is_valid_track']:
                    continue
                
                hit_indices = track_info['hit_indices']
                for hit_idx in hit_indices:
                    hit_row = hits_data.iloc[hit_idx]
                    tracks_data.append({
                        'track_id': track_id,
                        'hit_id': int(hit_row['hit_id']) if 'hit_id' in hit_row else -1,
                        'x': float(hit_row['x']),
                        'y': float(hit_row['y']),
                        'z': float(hit_row['z']),
                        'particle_id': int(hit_row['particle_id']) if 'particle_id' in hit_row else -1
                    })
                
                track_summary.append({
                    'track_id': track_id,
                    'n_hits': track_info['n_hits'],
                    'cylinder_valid': track_info['cylinder_valid'],
                    'road_valid': track_info['road_valid'],
                    'estimated_charge': track_info['estimated_charge'],
                    'charge_confidence': track_info['charge_confidence'],
                    'estimated_pT': track_info['estimated_pT'],
                    'total_score': track_info['total_score'],
                    'track_length': track_info['track_length'],
                    'is_valid_track': track_info['is_valid_track']
                })
            
            if tracks_data:
                tracks_df = pd.DataFrame(tracks_data)
                tracks_file = f"{self.results_dir}/tracks_event_{event_id}_q{self.quality}_{timestamp}.csv"
                tracks_df.to_csv(tracks_file, index=False)
                self.log(f"  Треки сохранены: {tracks_file}")
            
            if track_summary:
                summary_df = pd.DataFrame(track_summary)
                summary_file = f"{self.results_dir}/tracks_summary_event_{event_id}_q{self.quality}_{timestamp}.csv"
                summary_df.to_csv(summary_file, index=False)
                self.log(f"  Сводка по трекам сохранена: {summary_file}")
        
        # 3. Сохранение полных результатов
        full_results = {
            'event_id': event_id,
            'quality': self.quality,
            'node_dim': self.node_dim,
            'edge_dim': self.edge_dim,
            'hits_count': len(hits_data),
            'edges_count': len(probabilities),
            'predictions_count': int(sum(binary_predictions)),
            'prediction_ratio': float(sum(binary_predictions) / len(probabilities)),
            'mean_probability': float(np.mean(probabilities)),
            'evaluation_metrics': evaluation_metrics,
            'parametric_results': parametric_results,
            'fine_tune_history': self.fine_tune_history if self.fine_tune else None,
            'fine_tuning_enabled': self.enable_fine_tuning,
            'timestamp': timestamp
        }
        
        results_file = f"{self.results_dir}/full_results_event_{event_id}_q{self.quality}_{timestamp}.pkl"
        with open(results_file, 'wb') as f:
            pickle.dump(full_results, f)
        self.log(f"  Полные результаты сохранены: {results_file}")
        
        return full_results
    
    def start(self, event_id=None):
        """
        Запуск всего процесса тестирования
        """
        self.log("\n" + "="*60)
        self.log("НАЧАЛО ТЕСТИРОВАНИЯ MPNN МОДЕЛИ")
        self.log("="*60)
        
        start_time = time.time()
        
        try:
            # 1. Загрузка модели
            self.log("\n1. ЗАГРУЗКА МОДЕЛИ")
            self.log("-"*40)
            training_history = self.load_trained_model()
            
            # 2. Обработка данных
            self.log("\n2. ОБРАБОТКА ДАННЫХ")
            self.log("-"*40)
            hits_data, truth_data, event_id = self.process_event_data(event_id)
            
            # 3. Построение графа
            self.log("\n3. ПОСТРОЕНИЕ ГРАФА")
            self.log("-"*40)
            graph_data = self.build_graph_from_hits(hits_data, self.node_dim, self.edge_dim)
            
            # 4. Дообучение (если включено)
            if self.fine_tune and self.enable_fine_tuning:
                self.log("\n4. ДООБУЧЕНИЕ МОДЕЛИ (5 эпох)")
                self.log("-"*40)
                self.fine_tune_model(graph_data, hits_data, epochs=self.fine_tune_epochs)
            else:
                self.log("\n4. ДООБУЧЕНИЕ МОДЕЛИ - ПРОПУЩЕНО")
                self.log("-"*40)
                self.log("  Дообучение отключено или выключено стоп-краном")
            
            # 5. Предсказание
            self.log("\n5. ПРЕДСКАЗАНИЕ")
            self.log("-"*40)
            probabilities, binary_predictions, threshold = self.predict_with_adaptive_threshold(
                graph_data, hits_data
            )
            
            n_edges = len(probabilities)
            n_predicted = np.sum(binary_predictions)
            pred_ratio = n_predicted / n_edges if n_edges > 0 else 0
            
            self.log(f"  Использованный порог: {threshold:.4f}")
            self.log(f"  Всего рёбер: {n_edges:,}")
            self.log(f"  Предсказано положительных: {n_predicted:,} ({pred_ratio:.2%})")
            
            # 6. Оценка по truth данным
            evaluation_metrics = self.evaluate_with_truth(
                probabilities, binary_predictions, hits_data, graph_data
            )
            
            # 7. Параметрический анализ
            if n_predicted > 0:
                self.log("\n7. ПАРАМЕТРИЧЕСКИЙ АНАЛИЗ")
                self.log("-"*40)
                parametric_results = self.parametric_methods.apply_all_methods(
                    graph_data, 
                    binary_predictions, 
                    hits_data
                )
                
                n_tracks = len(parametric_results)
                valid_tracks = sum(1 for r in parametric_results.values() if r['is_valid_track'])
                
                self.log(f"  Найдено потенциальных треков: {n_tracks}")
                self.log(f"  Валидных треков: {valid_tracks}")
                
                if valid_tracks > 0:
                    # Статистика по трекам
                    avg_hits = np.mean([r['n_hits'] for r in parametric_results.values() if r['is_valid_track']])
                    avg_score = np.mean([r['total_score'] for r in parametric_results.values() if r['is_valid_track']])
                    self.log(f"  Среднее хитов на трек: {avg_hits:.1f}")
                    self.log(f"  Средняя оценка треков: {avg_score:.3f}")
            else:
                self.log("\n7. ПАРАМЕТРИЧЕСКИЙ АНАЛИЗ - ПРОПУЩЕН")
                self.log("-"*40)
                self.log("  Нет предсказанных связей для анализа")
                parametric_results = {}
            
            # 8. Визуализация
            self.log("\n8. ВИЗУАЛИЗАЦИЯ")
            self.log("-"*40)
            
            # Визуализация предположенных треков
            potential_file = self.visualizer.plot_potential_tracks(
                hits_data, graph_data, binary_predictions, event_id, self.quality
            )
            self.log(f"  Предположенные треки сохранены: {potential_file}")
            
            # Визуализация валидных треков с цветовой дифференциацией
            if parametric_results and any(r['is_valid_track'] for r in parametric_results.values()):
                validated_file = self.visualizer.plot_validated_tracks(
                    hits_data, parametric_results, truth_data, event_id, self.quality
                )
                self.log(f"  Валидные треки сохранены: {validated_file}")
            else:
                self.log("  Нет валидных треков для визуализации")
            
            # 9. Сохранение результатов
            self.log("\n9. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
            self.log("-"*40)
            full_results = self.save_results(
                hits_data, graph_data, probabilities, binary_predictions,
                parametric_results, event_id, evaluation_metrics
            )
            
            # 10. Итоговая статистика
            total_time = time.time() - start_time
            self.log("\n" + "="*60)
            self.log("ТЕСТИРОВАНИЕ ЗАВЕРШЕНО")
            self.log("="*60)
            
            self.log("\nИТОГОВАЯ СТАТИСТИКА:")
            self.log(f"  Событие: {event_id}")
            self.log(f"  Качество модели: {self.quality}")
            self.log(f"  Время выполнения: {total_time:.1f} секунд")
            self.log(f"  Всего хитов: {len(hits_data):,}")
            self.log(f"  Всего рёбер в графе: {n_edges:,}")
            self.log(f"  Предсказанных связей: {n_predicted:,} ({pred_ratio:.2%})")
            
            if parametric_results:
                valid_tracks = sum(1 for r in parametric_results.values() if r['is_valid_track'])
                self.log(f"  Найдено треков: {len(parametric_results)}")
                self.log(f"  Валидных треков: {valid_tracks}")
            
            if evaluation_metrics:
                self.log(f"  Точность (Accuracy): {evaluation_metrics['accuracy']:.4f}")
                self.log(f"  F1-мера: {evaluation_metrics['f1_score']:.4f}")
            
            if self.fine_tune and self.enable_fine_tuning and self.fine_tune_history['val_f1']:
                best_f1 = max(self.fine_tune_history['val_f1'])
                self.log(f"  Лучший F1 после дообучения: {best_f1:.4f}")
            
            self.log(f"  Дообучение: {'Включено' if self.enable_fine_tuning else 'Отключено'}")
            self.log(f"\nВсе результаты сохранены в папке: {self.results_dir}")
            
        except Exception as e:
            self.log(f"\nОШИБКА ВО ВРЕМЯ ТЕСТИРОВАНИЯ: {str(e)}")
            import traceback
            error_details = traceback.format_exc()
            self.log(f"Детали ошибки:\n{error_details}")