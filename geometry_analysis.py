# -*- coding: utf-8 -*-
"""
Created on Fri Jan 16 17:43:13 2026

@author: Kerre
"""

import pandas as pd
import matplotlib.pyplot as plt
import zipfile
import os
import numpy as np
from itertools import combinations
import sys

def print_detectors_info():
    """Функция для вывода информации о детекторах из detectors.csv"""
    try:
        detectors_df = pd.read_csv("add_information/detectors.csv")
        print("=" * 60)
        print("ИНФОРМАЦИЯ О ДЕТЕКТОРАХ:")
        print("=" * 60)
        for volume_id in sorted(detectors_df['volume_id'].unique()):
            print(f'Группа "{volume_id}":')
            volume_data = detectors_df[detectors_df['volume_id'] == volume_id]
            for layer_id in sorted(volume_data['layer_id'].unique()):
                layer_count = len(volume_data[volume_data['layer_id'] == layer_id])
                print(f'\tСлой "{layer_id}" содержит {layer_count} модулей;')
        print()
    except FileNotFoundError:
        print("Файл detectors.csv не найден в папке add_information/")
        return False
    return True

def find_hits_file(event_id):
    """Поиск файла hits в архивах по номеру события"""
    # Форматируем номер события до 9 знаков с ведущими нулями
    event_id_str = f"{int(event_id):09d}"
    hits_filename = f"event{event_id_str}-hits.csv"
    
    # Список архивов для поиска
    archives = ["train_1.zip", "train_2.zip", "train_3.zip", "train_4.zip", "train_5.zip"]
    
    for archive_name in archives:
        archive_path = f"data/{archive_name}"
        if not os.path.exists(archive_path):
            continue
            
        # Извлекаем имя папки внутри архива (без .zip)
        folder_name = archive_name[:-4]
        
        # Полный путь к файлу внутри архива
        full_path_in_archive = f"{folder_name}/{hits_filename}"
        
        try:
            with zipfile.ZipFile(archive_path, 'r') as zf:
                if full_path_in_archive in zf.namelist():
                    print(f"Найден файл: {archive_path}/{full_path_in_archive}")
                    with zf.open(full_path_in_archive) as f:
                        hits_df = pd.read_csv(f)
                    return hits_df, hits_filename[:-4]  # Возвращаем DataFrame и базовое имя
        except Exception as e:
            print(f"Ошибка при чтении архива {archive_path}: {e}")
            continue
    
    print(f"Файл hits для события {event_id} не найден ни в одном архиве.")
    return None, None

def plot_groups_pair(g1, g2, group_hits1, group_hits2, base_name, output_dir="add_information"):
    """Построение графика для пары групп с цветовым определением слоев"""
    # Объединяем данные двух групп
    combined_hits = pd.concat([group_hits1, group_hits2], ignore_index=True)
    
    # Создаем уникальный идентификатор для каждого слоя
    combined_hits['layer_label'] = combined_hits.apply(
        lambda row: f"{int(row['volume_id'])}-{int(row['layer_id'])}", axis=1
    )
    
    # Получаем список уникальных слоев
    unique_layers = combined_hits['layer_label'].unique()
    
    # Создаем цветовую карту для слоев
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_layers)))
    layer_color_map = {layer: colors[i] for i, layer in enumerate(unique_layers)}
    
    # Создаем фигуру
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Рисуем точки для каждого слоя отдельно
    scatter_plots = []
    for layer in unique_layers:
        layer_data = combined_hits[combined_hits['layer_label'] == layer]
        scatter = ax.scatter(
            layer_data['x'], 
            layer_data['y'], 
            layer_data['z'],
            c=[layer_color_map[layer]],  # Один цвет для всего слоя
            s=8,
            label=layer,
            alpha=0.7
        )
        scatter_plots.append(scatter)
    
    # Настройка графика
    ax.set_xlabel('X (мм)', fontsize=12, labelpad=10)
    ax.set_ylabel('Y (мм)', fontsize=12, labelpad=10)
    ax.set_zlabel('Z (мм)', fontsize=12, labelpad=10)
    
    total_points = len(combined_hits)
    title = f'Группы {g1} и {g2} - {total_points} попаданий'
    ax.set_title(title, fontsize=14, pad=20)
    
    # Настройка вида
    ax.view_init(elev=25, azim=45)
    ax.grid(True, alpha=0.3)
    
    # Создаем легенду вне графика
    # Используем bbox_to_anchor для размещения легенды справа от графика
    legend = ax.legend(
        handles=scatter_plots,
        title="Группа-Слой",
        fontsize=9,
        title_fontsize=10,
        loc='upper left',
        bbox_to_anchor=(1.05, 1),
        borderaxespad=0.,
        ncol=1,
        frameon=True,
        fancybox=True,
        shadow=True)
    
    plt.tight_layout()
    
    # Сохраняем график
    plot_filename = f"{output_dir}/{base_name}_G{g1}-{g2}.png"
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)
    
    return plot_filename

def main():
    # Шаг 1: Вывод информации о детекторах
    if not print_detectors_info():
        return
    
    # Шаг 2: Запрос номера события
    event_id = input("\nВведите номер события (4 цифры): ").strip()
    
    if len(event_id) != 4 or not event_id.isdigit():
        print("Ошибка: Номер события должен состоять из 4 цифр")
        return
    
    # Шаг 3: Поиск и загрузка файла hits
    hits_df, base_name = find_hits_file(event_id)
    if hits_df is None:
        return
    
    print(f"\nЗагружено {len(hits_df)} попаданий из события {event_id}")
    
    # Шаг 4: Вывод иерархической структуры
    print("\n" + "=" * 60)
    print("ИЕРАРХИЧЕСКАЯ СТРУКТУРА СОБЫТИЯ:")
    print("=" * 60)
    
    volume_stats = hits_df.groupby(['volume_id', 'layer_id']).agg({
        'module_id': 'nunique',
        'hit_id': 'count'
    }).reset_index()
    
    current_volume = None
    for _, row in volume_stats.iterrows():
        volume_id = int(row['volume_id'])
        layer_id = int(row['layer_id'])
        modules = int(row['module_id'])
        hits_count = int(row['hit_id'])
        
        if volume_id != current_volume:
            if current_volume is not None:
                print()
            print(f'Группа "{volume_id}" включает в себя:')
            current_volume = volume_id
        
        print(f'\tСлой "{layer_id}" содержит:')
        print(f'\t\t{modules} модулей и {hits_count} попаданий;')
    
    # Шаг 5: Определение групп для анализа
    selected_groups = [7, 8, 9, 12, 13, 14, 16, 17, 18]
    
    # Фильтруем данные только для выбранных групп
    filtered_hits = hits_df[hits_df['volume_id'].isin(selected_groups)].copy()
    filtered_hits['volume_id'] = filtered_hits['volume_id'].astype(int)
    filtered_hits['layer_id'] = filtered_hits['layer_id'].astype(int)
    
    print("\n" + "=" * 60)
    print(f"АНАЛИЗ ВЫБРАННЫХ ГРУПП: {selected_groups}")
    print("=" * 60)
    
    # Сохраняем отфильтрованные данные
    output_dir = "add_information"
    os.makedirs(output_dir, exist_ok=True)
    
    sifted_filename = f"{output_dir}/{base_name}_sifted.csv"
    filtered_hits.to_csv(sifted_filename, index=False)
    print(f"\nОтфильтрованные данные сохранены в: {sifted_filename}")
    print(f"Общее количество точек в выбранных группах: {len(filtered_hits)}")
    
    # Шаг 6: Создание пар групп и построение графиков
    print("\n" + "=" * 60)
    print("ПОСТРОЕНИЕ ГРАФИКОВ ДЛЯ ПАР ГРУПП:")
    print("=" * 60)
    
    # Создаем все возможные пары из выбранных групп
    pairs = list(combinations(selected_groups, 2))
    print(f"Будет создано {len(pairs)} графиков")
    
    created_plots = []
    for g1, g2 in pairs:
        # Получаем данные для каждой группы
        group_hits1 = filtered_hits[filtered_hits['volume_id'] == g1]
        group_hits2 = filtered_hits[filtered_hits['volume_id'] == g2]
        
        if len(group_hits1) == 0 and len(group_hits2) == 0:
            print(f"Пропуск пары {g1}-{g2}: обе группы отсутствуют в данных")
            continue
        
        if len(group_hits1) == 0:
            print(f"Предупреждение: группа {g1} отсутствует в данных")
            continue
            
        if len(group_hits2) == 0:
            print(f"Предупреждение: группа {g2} отсутствует в данных")
            continue
        
        print(f"\nОбработка пары групп {g1} и {g2}:")
        print(f"  Группа {g1}: {len(group_hits1)} точек")
        print(f"  Группа {g2}: {len(group_hits2)} точек")
        
        # Строим график
        try:
            plot_path = plot_groups_pair(g1, g2, group_hits1, group_hits2, base_name, output_dir)
            created_plots.append(plot_path)
            print(f"  График сохранен: {plot_path}")
        except Exception as e:
            print(f"  Ошибка при построении графика: {e}")
    
    # Шаг 7: Сводная информация
    print("\n" + "=" * 60)
    print("ЗАВЕРШЕНО УСПЕШНО")
    print("=" * 60)
    print(f"Номер события: {event_id}")
    print(f"Всего точек в выбранных группах: {len(filtered_hits)}")
    print(f"Создано графиков: {len(created_plots)}")
    print(f"Все графики сохранены в папке: {output_dir}/")
    print(f"Отфильтрованные данные: {sifted_filename}")

if __name__ == "__main__":
    main()