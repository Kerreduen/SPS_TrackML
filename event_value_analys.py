import zipfile
import os
import pandas as pd
import numpy as np

# Устанавливаем event_id
event_id = 2830

# Путь к архиву
archive_path = os.path.join("data", "train_2.zip")

print(f"Обработка события {event_id}...")

# Открываем архив и извлекаем данные
with zipfile.ZipFile(archive_path, 'r') as zip_file:
    event_prefix = f"event{event_id:09d}"  # Формат: event000002830

    file_names = {
        'hits': f"train_2/{event_prefix}-hits.csv",
        'truth': f"train_2/{event_prefix}-truth.csv",
        'particles': f"train_2/{event_prefix}-particles.csv",
        'cells': f"train_2/{event_prefix}-cells.csv"
    }

    print("Чтение данных из архива...")

    with zip_file.open(file_names['hits']) as hits_file, \
            zip_file.open(file_names['cells']) as cells_file, \
            zip_file.open(file_names['truth']) as truth_file, \
            zip_file.open(file_names['particles']) as particles_file:
        # Загрузка таблиц с необходимыми колонками
        print("Загрузка hits...")
        hits = pd.read_csv(hits_file, usecols=['hit_id', 'x', 'y', 'z', 'volume_id', 'layer_id'])
        print(f"  Загружено строк hits: {len(hits)}")

        print("Загрузка cells...")
        cells = pd.read_csv(cells_file, usecols=['hit_id', 'value'])
        print(f"  Загружено строк cells: {len(cells)}")

        print("Загрузка truth...")
        truth = pd.read_csv(truth_file, usecols=['hit_id', 'particle_id', 'weight'])
        print(f"  Загружено строк truth: {len(truth)}")

        print("Загрузка particles...")
        particles = pd.read_csv(particles_file, usecols=['particle_id', 'q'])
        print(f"  Загружено строк particles: {len(particles)}")

        # --- Агрегация данных из cells ---
        print("Агрегация cells: среднее value и количество ячеек (n_cells)...")
        cells_agg = cells.groupby('hit_id').agg(
            value=('value', 'mean'),
            n_cells=('value', 'count')
        ).reset_index()
        print(f"  После агрегации: {len(cells_agg)} уникальных hit_id")

        # --- Объединение hits и truth (сохраняем все хиты) ---
        print("Объединение hits и truth...")
        hits_stat = pd.merge(hits, truth, on='hit_id', how='left')
        print(f"  После объединения: {len(hits_stat)} строк")

        # --- Добавление агрегированных данных из cells ---
        print("Добавление данных из cells...")
        hits_stat = pd.merge(hits_stat, cells_agg, on='hit_id', how='left')
        print(f"  После добавления cells: {len(hits_stat)} строк")

        # --- Вычисление расстояний ---
        print("Вычисление расстояний...")
        hits_stat['zero_len'] = np.sqrt(
            hits_stat['x'] ** 2 + hits_stat['y'] ** 2 + hits_stat['z'] ** 2)  # 3D расстояние
        hits_stat['r'] = np.sqrt(hits_stat['x'] ** 2 + hits_stat['y'] ** 2)  # плоский радиус

        # --- Добавление заряда q из particles ---
        print("Добавление информации о заряде (q) из particles...")
        hits_stat = pd.merge(hits_stat, particles, on='particle_id', how='left')
        print(f"  После добавления q: {len(hits_stat)} строк")

        # --- Обработка particle_id: NaN -> 0, сохраняем числовую копию для сортировки ---
        hits_stat['particle_id'] = hits_stat['particle_id'].fillna(0).astype(np.int64)
        hits_stat['particle_id_num'] = hits_stat['particle_id']  # копия для сортировки

        # --- Сортировка: по частице, затем по zero_len (ближе -> дальше) ---
        print("Сортировка по particle_id и zero_len...")
        hits_stat = hits_stat.sort_values(['particle_id_num', 'zero_len']).reset_index(drop=True)

        # --- Вычисление hit_len (расстояние до предыдущего хита в частице) ---
        print("Вычисление hit_len (расстояние до предыдущего хита в частице)...")
        # Для каждой группы (частицы) вычисляем расстояние между последовательными хитами
        hits_stat['hit_len'] = hits_stat.groupby('particle_id_num').apply(
            lambda g: np.sqrt(
                (g['x'] - g['x'].shift(1)) ** 2 +
                (g['y'] - g['y'].shift(1)) ** 2 +
                (g['z'] - g['z'].shift(1)) ** 2
            ).fillna(0)  # для первого хита в группе ставим 0
        ).reset_index(level=0, drop=True)

        # Для шума (particle_id = 0) принудительно обнуляем hit_len (не должно быть расстояний между разными шумовыми хитами)
        hits_stat.loc[hits_stat['particle_id_num'] == 0, 'hit_len'] = 0.0

        # --- Преобразование particle_id в строку (чтобы избежать экспоненциальной записи) ---
        hits_stat['particle_id'] = hits_stat['particle_id'].astype(str)

        # --- Упорядочивание колонок согласно заданию (с hit_len в конце) ---
        column_order = [
            'particle_id', 'hit_id', 'x', 'y', 'z',
            'volume_id', 'layer_id', 'weight', 'q',
            'value', 'n_cells', 'r', 'zero_len', 'hit_len'
        ]
        hits_stat = hits_stat[column_order]

        # --- Удаляем исходные DataFrame для освобождения памяти ---
        del hits, cells, truth, particles, cells_agg

# ============================================================================
# ВЫВОД СТАТИСТИКИ ПО ЧАСТИЦАМ В КОНСОЛЬ
# ============================================================================
print("\n" + "=" * 70)
print("СТАТИСТИКА ПО ЧАСТИЦАМ")
print("=" * 70)

# Восстанавливаем числовую версию particle_id для группировки
hits_stat['particle_id_num'] = hits_stat['particle_id'].astype(np.int64)

# Группировка по частицам
particle_stats = hits_stat.groupby('particle_id_num').agg(
    q=('q', 'first'),
    weight_list=('weight', lambda x: list(x)),  # уже упорядочены по zero_len
    hit_count=('hit_id', 'count')
).reset_index()

particle_stats['particle_id'] = particle_stats['particle_id_num'].astype(str)
particle_stats = particle_stats[['particle_id', 'q', 'hit_count', 'weight_list']]

# Удаляем временную числовую колонку
hits_stat.drop(columns=['particle_id_num'], inplace=True)

total_particles = len(particle_stats[particle_stats['particle_id'] != '0'])
print(f"Всего частиц (particle_id ≠ 0): {total_particles}")
print(f"Всего записей в статистике (включая шум): {len(particle_stats)}")
print(f"Ожидаемое количество частиц для event_id=2830: 9492")
print("\nПервые 10 частиц (упорядочены по возрастанию ID):")
print("-" * 90)

for idx, row in particle_stats.head(10).iterrows():
    weights = row['weight_list']
    if len(weights) > 5:
        w_str = str(weights[:5])[:-1] + ", ...]"
    else:
        w_str = str(weights)
    print(f"{row['particle_id']:>12}  |  q = {row['q']:>2}  |  хитов: {row['hit_count']:3}  |  weight: {w_str}")

print("-" * 90)
print(f"... и ещё {len(particle_stats) - 10} частиц")
print("=" * 70)

# ============================================================================
# СОХРАНЕНИЕ В EXCEL
# ============================================================================
excel_filename = f"event{event_id}_hits_stat_final.xlsx"
print(f"\nСохранение данных в Excel-файл: {excel_filename}")

try:
    with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
        hits_stat.to_excel(writer, sheet_name=f'Event_{event_id}', index=False)

        # Автоподбор ширины колонок
        worksheet = writer.sheets[f'Event_{event_id}']
        for column in worksheet.columns:
            max_length = 0
            col_letter = column[0].column_letter
            for cell in column:
                try:
                    if cell.value and len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 35)
            worksheet.column_dimensions[col_letter].width = adjusted_width

        worksheet.freeze_panes = 'A2'

    print(f"✓ Файл {excel_filename} успешно сохранён")
    print(f"  Размер таблицы: {hits_stat.shape[0]} строк × {hits_stat.shape[1]} колонок")

except Exception as e:
    print(f"✗ Ошибка при сохранении Excel: {e}")
    print("Сохранение в CSV как запасной вариант...")
    csv_filename = f"event{event_id}_hits_stat_final.csv"
    hits_stat.to_csv(csv_filename, index=False)
    print(f"✓ Данные сохранены в {csv_filename}")

print("\n" + "=" * 70)
print("ПРОВЕРКА КЛЮЧЕВЫХ ТРЕБОВАНИЙ:")
print("=" * 70)
print(f"1. Количество строк (все хиты): {len(hits_stat)} — {'✓' if len(hits_stat) == 97919 else '✗'}")
print(
    f"2. Дубликаты hit_id: {hits_stat['hit_id'].duplicated().sum()} — {'✓' if hits_stat['hit_id'].duplicated().sum() == 0 else '✗'}")
print(
    f"3. particle_id — первый столбец: {hits_stat.columns[0]} — {'✓' if hits_stat.columns[0] == 'particle_id' else '✗'}")
print(
    f"4. particle_id имеет строковый тип: {hits_stat['particle_id'].dtype} — {'✓' if hits_stat['particle_id'].dtype == 'object' else '✗'}")
print(
    f"5. Присутствуют volume_id и layer_id: {'volume_id' in hits_stat.columns and 'layer_id' in hits_stat.columns} — {'✓' if 'volume_id' in hits_stat.columns and 'layer_id' in hits_stat.columns else '✗'}")
print(f"6. Последний столбец — hit_len: {hits_stat.columns[-1]} — {'✓' if hits_stat.columns[-1] == 'hit_len' else '✗'}")
print(
    f"7. Для particle_id=0 значение hit_len = 0: проверка первых 5 строк с id=0: {hits_stat[hits_stat['particle_id'] == '0']['hit_len'].iloc[:5].values} ...")
print("=" * 70)
print("Обработка завершена.")