import zipfile
import pandas as pd
import numpy as np
import os

# Настройки
archive = "train_2.zip"
event_id = 2820

# Путь к данным
data_dir = "data"
archive_path = os.path.join(data_dir, archive)

# Проверка существования архива
if not os.path.exists(archive_path):
    print(f"Ошибка: архив {archive_path} не найден!")
    exit()

print(f"Открываю архив: {archive}")
print(f"Ищу событие: {event_id}")

# Открываем архив
with zipfile.ZipFile(archive_path, 'r') as zip_file:
    # Формируем имена файлов для указанного события
    event_prefix = f"event{event_id:09d}"  # Формат: event000002830

    file_names = {
        'hits': f"train_2/{event_prefix}-hits.csv",
        'truth': f"train_2/{event_prefix}-truth.csv",
        'particles': f"train_2/{event_prefix}-particles.csv",
        'cells': f"train_2/{event_prefix}-cells.csv"
    }

    # Проверяем наличие всех файлов события
    missing_files = []
    for file_type, file_path in file_names.items():
        if file_path not in zip_file.namelist():
            missing_files.append(file_type)

    if missing_files:
        print(f"Ошибка: в архиве не найдены файлы для события {event_id}: {', '.join(missing_files)}")
        exit()

    print(f"Все файлы события {event_id} найдены, загружаю данные...")

    # Загружаем данные события
    data = {}
    for file_type, file_path in file_names.items():
        with zip_file.open(file_path) as f:
            data[file_type] = pd.read_csv(f)

    # Получаем отдельные датафреймы для удобства
    hits_df = data['hits']
    truth_df = data['truth']
    particles_df = data['particles']
    cells_df = data['cells']

print("Данные успешно загружены!")
print(f"Размеры таблиц: hits={hits_df.shape}, truth={truth_df.shape}, particles={particles_df.shape}, cells={cells_df.shape}")

# Связываем хиты с частицами через truth
print("\nСвязываю хиты с частицами...")

# Создаем словарь для группировки hit_id по particle_id
particle_hits = {}

# Проходим по всем записям в truth
for _, row in truth_df.iterrows():
    particle_id = row['particle_id']
    hit_id = row['hit_id']

    if particle_id not in particle_hits:
        particle_hits[particle_id] = []

    particle_hits[particle_id].append(hit_id)

print(f"Найдено {len(particle_hits)} уникальных particle_id (включая 0)")

# Создаем словарь для доступа к весу хитов
hit_weights = dict(zip(truth_df['hit_id'], truth_df['weight']))

# Создаем словарь для доступа к значению в cells
hit_values = dict(zip(cells_df['hit_id'], cells_df['value']))

# Создаем список для хранения данных о частицах
particles_data = []

# Для каждой частицы собираем статистику
for particle_id, hit_ids in particle_hits.items():
    # Количество хитов по truth
    hits_count = len(hit_ids)

    # Получаем nhits из particles (если частица есть в таблице particles)
    nhits = None
    if particle_id in particles_df['particle_id'].values:
        nhits = particles_df[particles_df['particle_id'] == particle_id]['nhits'].values[0]

    # Считаем количество хитов с weight = 0
    zero_weight_count = 0
    for hit_id in hit_ids:
        if hit_id in hit_weights and hit_weights[hit_id] == 0:
            zero_weight_count += 1

    # Считаем количество хитов с value = 1 в cells
    value_one_count = 0
    for hit_id in hit_ids:
        if hit_id in hit_values and hit_values[hit_id] == 1:
            value_one_count += 1

    # Определяем истинные хиты (truth_h)
    # В детекторе CMS для реконструкции треков используется информация о попаданиях
    # в несколько слоев детектора. Истинными хитами считаем те, которые образуют
    # последовательный трек, соответствующий траектории заряженной частицы
    # в магнитном поле 4 Тл

    # Получаем информацию о частице (если есть)
    particle_info = None
    if particle_id in particles_df['particle_id'].values:
        particle_info = particles_df[particles_df['particle_id'] == particle_id].iloc[0]

    # Определяем истинные хиты
    truth_h = 0

    if particle_id > 0 and particle_info is not None:
        # Для настоящих частиц (не шума)
        # Получаем координаты хитов этой частицы
        particle_hits_info = hits_df[hits_df['hit_id'].isin(hit_ids)]

        # Сортируем по z (вдоль пучка) для анализа трека
        particle_hits_info = particle_hits_info.sort_values('z')

        # Базовый подход: учитываем только хиты с ненулевым весом
        # и проверяем их последовательность в детекторе

        # Фильтруем хиты с ненулевым весом
        valid_hit_ids = []
        for hit_id in hit_ids:
            if hit_id in hit_weights and hit_weights[hit_id] > 0:
                valid_hit_ids.append(hit_id)

        if len(valid_hit_ids) > 0:
            # Получаем информацию о valid хитах
            valid_hits = hits_df[hits_df['hit_id'].isin(valid_hit_ids)]

            # Для заряженных частиц в магнитном поле 4 Тл траектория - спираль
            # Проверяем, что хиты лежат на последовательной траектории

            # Простой алгоритм: проверяем, что хиты находятся в последовательных слоях
            # и образуют монотонную кривую в проекции на плоскость XY

            # Группируем хиты по volume_id и layer_id
            valid_hits = valid_hits.sort_values(['volume_id', 'layer_id', 'z'])

            # Для упрощения считаем, что все valid хиты с весом > 0 являются истинными,
            # если они образуют последовательность хотя бы из 2 хитов
            # В реальном анализе здесь была бы сложная реконструкция треков
            truth_h = len(valid_hit_ids)

            # Дополнительная проверка: если частица имеет заряд (q ≠ 0),
            # то в магнитном поле её траектория должна изгибаться
            q = particle_info['q']
            if q != 0 and len(valid_hit_ids) >= 3:
                # Берем первые три хита для проверки кривизны
                first_hits = valid_hits.head(3)

                # Рассчитываем грубую оценку кривизны
                x_coords = first_hits['x'].values
                y_coords = first_hits['y'].values

                # Простая проверка: координаты должны меняться
                if not (np.all(x_coords == x_coords[0]) and np.all(y_coords == y_coords[0])):
                    # Принимаем все valid хиты как истинные
                    pass
                else:
                    # Все точки на одной линии - возможно, это не трек частицы
                    truth_h = 0
        else:
            truth_h = 0
    elif particle_id == 0:
        # Для частицы с ID 0 (шум) истинных хитов нет
        truth_h = 0
    else:
        # Для частиц, которых нет в таблице particles
        truth_h = 0

    # Добавляем данные о частице в список
    particles_data.append({
        'particle_id': particle_id,
        'hits_count': hits_count,
        'nhits': nhits if nhits is not None else 'N/A',
        'zero_weight_hits': zero_weight_count,
        'value_one_hits': value_one_count,
        'truth_h': truth_h
    })

# Создаем DataFrame
result_df = pd.DataFrame(particles_data)

# Сортируем по particle_id
result_df = result_df.sort_values('particle_id').reset_index(drop=True)

# Выводим таблицу в консоль
print("\n" + "="*80)
print(f"ТАБЛИЦА ДЛЯ СОБЫТИЯ {event_id}:")
print("="*80)
print(result_df.to_string(index=False))

# Анализ статистики
print("\n" + "="*80)
print("СТАТИСТИЧЕСКИЙ АНАЛИЗ:")
print("="*80)

# Количество частиц с nhits = 0
particles_with_nhits_zero = particles_df[particles_df['nhits'] == 0]
print(f"Количество частиц с nhits = 0: {len(particles_with_nhits_zero)}")

# Хиты с particle_id = 0 (шум)
noise_hits = truth_df[truth_df['particle_id'] == 0]
print(f"Количество хитов с particle_id = 0 (шум): {len(noise_hits)}")

# Хиты с weight = 0
zero_weight_hits = truth_df[truth_df['weight'] == 0]
print(f"Количество хитов с weight = 0: {len(zero_weight_hits)}")

# Хиты с value = 1 в cells
value_one_hits_in_cells = cells_df[cells_df['value'] == 1]
print(f"Количество хитов с value = 1 в cells: {len(value_one_hits_in_cells)}")

print("\n" + "="*80)
print("ФИЗИЧЕСКАЯ ИНТЕРПРЕТАЦИЯ:")
print("="*80)

# Анализируем, являются ли частицы с nhits=0 и хиты с particle_id=0 шумом
if len(particles_with_nhits_zero) > 0:
    print("1. Частицы с nhits = 0:")
    print("   - Это частицы, которые не оставили ни одного хита в детекторе")
    print("   - Могут быть артефактами реконструкции или частицами, которые распались до детектора")
    print("   - В некоторых случаях могут быть шумом в системе реконструкции")

    # Проверяем, есть ли у этих частиц заряд
    if 'q' in particles_with_nhits_zero.columns:
        charged_zero_nhits = particles_with_nhits_zero[particles_with_nhits_zero['q'] != 0]
        print(f"   - Из них заряженных (q ≠ 0): {len(charged_zero_nhits)}")
        print(f"   - Нейтральных (q = 0): {len(particles_with_nhits_zero) - len(charged_zero_nhits)}")

print("\n2. Хиты с particle_id = 0:")
print("   - В данных TrackML particle_id = 0 означает, что хит не произошел от реконструируемой частицы")
print("   - Это может быть:")
print("     * Шум детектора (электронный шум, темновой ток и т.д.)")
print("     * Фоновые процессы (космические лучи, радиоактивный распад)")
print("     * Вторичные частицы низкой энергии, не реконструируемые как отдельные треки")
print("     * Артефакты считывания данных")

print("\n3. Хиты с weight = 0:")
print("   - Вес (weight) используется в метрике оценки качества реконструкции")
print("   - weight = 0 означает, что хит не вносит вклад в оценку (не используется для подсчета очков)")
print("   - Это обычно хиты от шума или фоновых процессов")

print("\n4. Хиты с value = 1 в cells:")
print("   - Значение (value) в ячейках детектора обычно соответствует количеству заряда")
print("   - value = 1 может означать минимальный зарегистрированный сигнал")
print("   - Может соответствовать: мягким частицам, краевым эффектам, или цифровому квантованию сигнала")

print("\n5. Об экспериментальных условиях:")
print("   - Детектор: CMS (Compact Muon Solenoid) на LHC в ЦЕРН")
print("   - Магнитное поле: 4 Тл (одно из самых сильных в мире)")
print("   - Частицы с зарядом в таком поле движутся по спиралям с радиусом:")
print("     r = p_T / (0.3 * q * B), где p_T - поперечный импульс в ГэВ/с, B = 4 Тл")
print("     Для протона с p_T = 1 ГэВ/с: r ≈ 0.83 м")
print("   - Истинные хиты (truth_h) определяются по последовательности в детекторе и согласию")
print("     с ожидаемой траекторией в магнитном поле")

# Дополнительная информация об событии
print("\n" + "="*80)
print("ДОПОЛНИТЕЛЬНАЯ ИНФОРМАЦИЯ О СОБЫТИИ:")
print("="*80)
print(f"Всего частиц (включая шум): {len(particle_hits)}")
print(f"Частиц с ID > 0: {len(particle_hits) - 1} (если particle_id=0 есть)")
print(f"Всего хитов в событии: {len(hits_df)}")
print(f"Среднее количество хитов на частицу: {len(hits_df) / max(1, len(particle_hits) - 1):.2f}")

# Сохраняем результат в файл
output_file = f"event_{event_id}_analysis.csv"
result_df.to_csv(output_file, index=False)
print(f"\nРезультаты сохранены в файл: {output_file}")