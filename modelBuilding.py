from numpy import hypot, ceil as nCeil
from matplotlib.pyplot import figure, show, get_current_fig_manager
import numpy as np
import trimesh
from datetime import datetime as dtime


class Simulation:
    def __init__(self, hits_df, name):
        """
        Инициализация моделирования для данных Hits

        :param hits_df: DataFrame с данными о точках попадания
        :param name: Имя набора данных (ключ)
        """
        self.hits = hits_df
        self.name = name
        self.mesh = None

    def generate_tetrahedrons(self):
        """
        Генерация тетраэдров на основе точек попадания
        """
        # Извлекаем координаты точек из DataFrame
        points = self.hits[['x', 'y', 'z']].values

        # Массивы для хранения вершин и граней
        all_vertices = []
        all_faces = []

        # Функция для генерации ортогональных векторов
        def get_ortho_vectors(direction):
            dir_normalized = direction / np.linalg.norm(direction)
            axis = np.array([1, 0, 0]) if abs(dir_normalized[0]) < 0.9 else np.array([0, 1, 0])
            v1 = np.cross(dir_normalized, axis)
            v1 /= np.linalg.norm(v1)
            v2 = np.cross(dir_normalized, v1)
            return v1, v2

        # Параметры тетраэдра
        base_radius = 1.0  # Расстояние от центра основания до вершин
        height = 3.0  # Высота тетраэдра

        for point in points:
            if np.allclose(point, [0, 0, 0]):
                continue  # Пропускаем точку в источнике

            direction = point
            dir_norm = direction / np.linalg.norm(direction)

            # Генерируем базис для плоскости основания
            v1, v2 = get_ortho_vectors(dir_norm)

            # Центр основания
            base_center = point - dir_norm * height

            # Вершины основания
            base_vertices = [
                base_center + v1 * base_radius,
                base_center + (-0.5 * v1 + (np.sqrt(3) / 2) * v2) * base_radius,
                base_center + (-0.5 * v1 - (np.sqrt(3) / 2) * v2) * base_radius
            ]

            # Индексы вершин текущего тетраэдра
            vertex_indices = [len(all_vertices) + i for i in range(4)]

            # Добавляем вершины: точка + вершины основания
            all_vertices.extend([point, *base_vertices])

            # Формируем грани (4 треугольника)
            all_faces.extend([
                [vertex_indices[0], vertex_indices[1], vertex_indices[2]],
                [vertex_indices[0], vertex_indices[2], vertex_indices[3]],
                [vertex_indices[0], vertex_indices[3], vertex_indices[1]],
                [vertex_indices[1], vertex_indices[2], vertex_indices[3]]
            ])

        # Создаем и оптимизируем модель
        self.mesh = trimesh.Trimesh(vertices=all_vertices, faces=all_faces)
        self.mesh.merge_vertices()  # Объединение дублирующихся вершин

    def plot_points(self):
        """
        Визуализация точек попадания с цветовой кодировкой
        """
        distances = hypot(self.hits['x'], self.hits['y'])
        color = nCeil(distances).astype(int)

        fig = figure(figsize=[7, 7], tight_layout=True)
        axes = fig.add_subplot(projection='3d',
                               xlabel="X", ylabel="Y", zlabel="Z")

        axes.scatter(self.hits['x'], self.hits['y'], self.hits['z'],
                     c=color, s=0.4, alpha=0.8, cmap='jet')

        figManager = get_current_fig_manager()
        figManager.window.showMaximized()

    def run(self):
        """
        Основной метод запуска моделирования
        """
        # Генерация тетраэдров
        self.generate_tetrahedrons()

        # Сохранение модели
        filename = f'{self.name}_{dtime.now().strftime("%Y-%m-%d-%H.%M")}.ply'
        self.mesh.export(filename)

        # Визуализация точек
        self.plot_points()
        show()

        # Формирование отчета
        report = (
            f"Моделирование системы завершено!\n"
            f"Набор данных: {self.name}\n"
            f"Количество точек: {len(self.hits)}\n"
            f"Сгенерировано тетраэдров: {len(self.mesh.faces)}\n"
            f"Модель сохранена как: {filename}\n"
        )
        return report
