import zipfile
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Путь к директории с данными
data_dir = "data"

# Список архивов для обработки
archives = ["train_1.zip", "train_2.zip", "train_3.zip", "train_4.zip", "train_5.zip"]

# Список для хранения данных по всем событиям
all_events_data = []

# Счётчик общего количества событий
total_events = 0

print("Начинаю обработку архивы TrackML данных...")

# Обрабатываем каждый архив
for archive_name in archives:
    archive_path = os.path.join(data_dir, archive_name)

    if not os.path.exists(archive_path):
        print(f"Файл {archive_path} не найден. Пропускаю...")
        continue

    print(f"\nОбработка архива: {archive_name}")

    # Открываем архив
    with zipfile.ZipFile(archive_path, 'r') as zip_file:
        # Получаем список всех файлов в архиве
        file_list = zip_file.namelist()

        # Фильтруем только CSV файлы
        csv_files = [f for f in file_list if f.endswith('.csv')]

        # Группируем файлы по событиям
        events_dict = {}

        for file_path in csv_files:
            # Извлекаем имя файла без пути
            filename = os.path.basename(file_path)

            # Извлекаем номер события из имени файла
            # Формат: event000004590-cells.csv
            if filename.startswith('event'):
                # Убираем 'event' и '.csv'
                event_part = filename[5:-4]  # теперь: 000004590-cells

                # Разделяем на номер события и тип данных
                event_id_str, data_type = event_part.split('-')

                # Конвертируем в число (убираем ведущие нули)
                event_id = int(event_id_str)

                # Добавляем в словарь
                if event_id not in events_dict:
                    events_dict[event_id] = {}

                events_dict[event_id][data_type] = file_path

        print(f"Найдено {len(events_dict)} событий в архиве {archive_name}")

        # Обрабатываем каждое событие
        for event_id in tqdm(sorted(events_dict.keys()), desc=f"События в {archive_name}"):
            event_files = events_dict[event_id]

            # Проверяем, что есть все необходимые файлы
            required_files = ['hits', 'truth', 'particles', 'cells']
            if not all(req in event_files for req in required_files):
                print(f"Предупреждение: для события {event_id} не хватает файлов. Пропускаю...")
                continue

            # Читаем данные для текущего события
            try:
                # 1. Event hits
                with zip_file.open(event_files['hits']) as f:
                    hits_df = pd.read_csv(f)

                # 2. Event truth (нам нужен только weight, но не для вычислений по условию)
                # Пропускаем, так как не требуется для вычислений

                # 3. Event particles
                with zip_file.open(event_files['particles']) as f:
                    particles_df = pd.read_csv(f)

                # 4. Event cells
                with zip_file.open(event_files['cells']) as f:
                    cells_df = pd.read_csv(f)

                # Вычисляем значения для текущего события

                # 1. Количество хитов
                n_hits = len(hits_df)

                # 2. Количество частиц
                n_particles = len(particles_df)

                # 3. Статистика по энергии попадания (value из cells)
                cells_value_max = cells_df['value'].max()
                cells_value_min = cells_df['value'].min()
                cells_value_mean = cells_df['value'].mean()

                # 4. Статистика по заряду частиц (q из particles)
                particles_q_max = particles_df['q'].max()
                particles_q_min = particles_df['q'].min()
                particles_q_mean = particles_df['q'].mean()

                # 5. Статистика по количеству хитов в треках (nhits из particles)
                particles_nhits_max = particles_df['nhits'].max()
                particles_nhits_min = particles_df['nhits'].min()
                particles_nhits_mean = particles_df['nhits'].mean()

                # Сохраняем данные для текущего события
                event_data = [
                    event_id,                    # 0 - номер события
                    n_hits,                      # 1 - количество хитов
                    n_particles,                 # 2 - количество частиц
                    cells_value_max,             # 3 - максимальная энергия
                    cells_value_min,             # 4 - минимальная энергия
                    cells_value_mean,            # 5 - средняя энергия
                    particles_q_max,             # 6 - максимальный заряд
                    particles_q_min,             # 7 - минимальный заряд
                    particles_q_mean,            # 8 - средний заряд
                    particles_nhits_max,         # 9 - максимальное количество хитов в треке
                    particles_nhits_min,         # 10 - минимальное количество хитов в треке
                    particles_nhits_mean         # 11 - среднее количество хитов в треке
                ]

                all_events_data.append(event_data)
                total_events += 1

            except Exception as e:
                print(f"Ошибка при обработке события {event_id}: {e}")

print(f"\nОбработка завершена. Всего обработано событий: {total_events}")

# Проверяем, что получили ожидаемое количество событий
if total_events != 8850:
    print(f"Внимание: ожидалось 8850 событий, но получено {total_events}")

# Создаем DataFrame из собранных данных
columns = [
    'event_id',
    'n_hits',
    'n_particles',
    'cells_value_max',
    'cells_value_min',
    'cells_value_mean',
    'particles_q_max',
    'particles_q_min',
    'particles_q_mean',
    'particles_nhits_max',
    'particles_nhits_min',
    'particles_nhits_mean'
]

events_df = pd.DataFrame(all_events_data, columns=columns)

# Сортируем по номеру события
events_df = events_df.sort_values('event_id').reset_index(drop=True)

# Сохраняем в Excel файл
output_file = "trackml_events_summary.xlsx"
print(f"\nСохранение результатов в файл: {output_file}")
events_df.to_excel(output_file, index=False)

# Вычисляем статистику по всем событиям (исключая event_id)
print("\n" + "="*80)
print("СТАТИСТИКА ПО ВСЕМ СОБЫТИЯМ:")
print("="*80)

# Список столбцов для статистики (все кроме event_id)
stat_columns = columns[1:]

# Вычисляем статистику для каждого столбца
for col in stat_columns:
    mean_val = events_df[col].mean()
    max_val = events_df[col].max()
    min_val = events_df[col].min()

    print(f"\n{col}:")
    print(f"  Среднее: {mean_val:.6f}")
    print(f"  Максимальное: {max_val:.6f}")
    print(f"  Минимальное: {min_val:.6f}")

# Выводим общую сводку
print("\n" + "="*80)
print("ОБЩАЯ СВОДКА:")
print("="*80)
print(f"Всего событий: {total_events}")
print(f"Размер итоговой таблицы: {events_df.shape[0]} строк × {events_df.shape[1]} столбцов")
print(f"Файл с результатами сохранён как: {output_file}")

# Дополнительно: выводим статистику в виде таблицы
print("\n" + "="*80)
print("СВОДНАЯ ТАБЛИЦА СТАТИСТИКИ:")
print("="*80)

summary_data = []
for col in stat_columns:
    summary_data.append([
        col,
        f"{events_df[col].mean():.6f}",
        f"{events_df[col].max():.6f}",
        f"{events_df[col].min():.6f}"
    ])

summary_df = pd.DataFrame(summary_data, columns=['Параметр', 'Среднее', 'Максимальное', 'Минимальное'])
print(summary_df.to_string(index=False))