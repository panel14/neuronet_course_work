import os
from pathlib import Path
import csv

data_dir = Path("data/raw")
metadata_path = data_dir / "metadata.csv"

print("=" * 60)
print("ПРОВЕРКА СТРУКТУРЫ ДАННЫХ")
print("=" * 60)

metadata_ids = []
if metadata_path.exists():
    with open(metadata_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            metadata_ids.append(row['id'])
    print(f"\n✅ metadata.csv найден")
    print(f"   Количество записей: {len(metadata_ids)}")
    print(f"   ID авторов в metadata: {metadata_ids}")
else:
    print(f"\n❌ Файл metadata.csv не найден: {metadata_path}")

author_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith('author_')])
print(f"\n📁 Найдено папок авторов: {len(author_dirs)}")
print(f"   Папки: {[d.name for d in author_dirs]}")

print("\n" + "=" * 60)
print("ПРОВЕРКА СООТВЕТСТВИЯ")
print("=" * 60)

metadata_ids_set = set(metadata_ids)
dir_ids = {d.name for d in author_dirs}

missing_in_metadata = dir_ids - metadata_ids_set
missing_dirs = metadata_ids_set - dir_ids

if missing_in_metadata:
    print(f"\n⚠️  Авторы в папках, но отсутствуют в metadata.csv:")
    for author_id in sorted(missing_in_metadata):
        print(f"   - {author_id}")

if missing_dirs:
    print(f"\n⚠️  Авторы в metadata.csv, но папки не найдены:")
    for author_id in sorted(missing_dirs):
        print(f"   - {author_id}")

if not missing_in_metadata and not missing_dirs:
    print("\n✅ Все авторы из metadata.csv имеют соответствующие папки")

print("\n" + "=" * 60)
print("ПРОВЕРКА СТРУКТУРЫ ПАПОК")
print("=" * 60)

required_folders = ['images', 'texts', 'videos']
issues = []

for author_dir in author_dirs:
    author_id = author_dir.name
    print(f"\n[{author_id}]")
    
    for folder in required_folders:
        folder_path = author_dir / folder
        if not folder_path.exists():
            print(f"   ❌ Отсутствует папка: {folder}/")
            issues.append(f"{author_id}: отсутствует {folder}/")
        else:
            files = list(folder_path.iterdir())
            file_count = len([f for f in files if f.is_file()])
            print(f"   ✅ {folder}/ ({file_count} файлов)")
            
            if folder == 'images':
                image_exts = ['.jpg', '.jpeg', '.png', '.bmp']
                image_files = [f for f in files if f.suffix.lower() in image_exts]
                print(f"      Изображения: {len(image_files)}")
            elif folder == 'texts':
                text_files = [f for f in files if f.suffix.lower() == '.txt']
                print(f"      Тексты: {len(text_files)}")
            elif folder == 'videos':
                video_exts = ['.mp4', '.avi', '.mov', '.mkv']
                video_files = [f for f in files if f.suffix.lower() in video_exts]
                json_files = [f for f in files if f.suffix.lower() == '.json']
                print(f"      Видео: {len(video_files)}, JSON аннотации: {len(json_files)}")

print("\n" + "=" * 60)
print("ИТОГ")
print("=" * 60)

if issues:
    print(f"\n⚠️  Найдено проблем: {len(issues)}")
    for issue in issues:
        print(f"   - {issue}")
else:
    print("\n✅ Структура данных корректна")

if missing_in_metadata:
    print(f"\n⚠️  КРИТИЧНО: В metadata.csv отсутствуют {len(missing_in_metadata)} авторов!")
    print("   Модель будет обучаться только на данных из metadata.csv")
