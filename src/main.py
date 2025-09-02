import cv2
import os
from src.yolo_detector import YOLODetector
from src.utils import load_classes

def show_menu():
    print("ОБНАРУЖЕНИЕ ОБЪЕКТОВ С ПОМОЩЬЮ YOLOv4")
    print("1. Обнаружение всех объектов")
    print("2. Обнаружение объектов заданных классов")
    print("3. Обнаружение с разными порогами уверенности")
    print("0. Выход")

def show_classes_menu(classes):
    print("\nДоступные классы:")
    for i, class_name in enumerate(classes[:80]):
        print(f"{i}: {class_name}")
    print(f"Всего классов: {len(classes)}")

def load_image():
    while True:
        image_path = input("Введите путь к изображению: ").strip()
        if not image_path:
            return None
        
        if os.path.exists(image_path):
            image = cv2.imread(image_path)
            if image is not None:
                print(f"Изображение загружено. Размер: {image.shape[1]}x{image.shape[0]}")
                return image
            else:
                print("Ошибка загрузки изображения!")
        else:
            print("Файл не найден!")

def save_result(image, original_path, suffix=""):
    try:
        output_dir = "output"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        base_name = os.path.splitext(os.path.basename(original_path))[0]
        output_path = os.path.join(output_dir, f"{base_name}_result{suffix}.jpg")
        
        cv2.imwrite(output_path, image)
        print(f"Результат сохранен: {output_path}")
        return output_path
    except Exception as e:
        print(f"Ошибка сохранения: {e}")
        return None

def get_target_classes(classes):
    show_classes_menu(classes)
    
    while True:
        ids_input = input("\nВведите ID классов через пробел (например: 0 2 5): ").strip()
        if not ids_input:
            return None
        
        try:
            target_ids = [int(x.strip()) for x in ids_input.split()]
            valid_ids = [id for id in target_ids if 0 <= id < len(classes)]
            if len(valid_ids) != len(target_ids):
                print("Некоторые ID некорректны! Проверьте диапазон (0-79)")
                continue
            return valid_ids
        except ValueError:
            print("Введите корректные числовые ID!")

def main():
    print("Загрузка модели YOLOv4...")
    
    config_file = "config/yolov4.cfg"
    weights_file = "weights/yolov4.weights"
    classes_file = "config/coco.names"
    
    if not all(os.path.exists(f) for f in [config_file, weights_file, classes_file]):
        print("Не все файлы были найдены")
        return
    
    try:
        detector = YOLODetector(config_file, weights_file, classes_file)
        classes = load_classes(classes_file)
        print("Модель загружена")
        print(f"Загружено {len(classes)} классов")
        
    except Exception as e:
        print(f"Модель не загружена: {e}")
        return
    
    while True:
        show_menu()
        choice = input("\nВыберите действие (0-3): ").strip()
        
        if choice == "0":
            print("Завершение")
            break
        
        elif choice == "1":
            print("\nОбнаружение всех объектов")
            image = load_image()
            if image is None:
                continue
            
            confidence = float(input("Введите порог уверенности (0.0-1.0, по умолчанию 0.5): ") or "0.5")
            
            print("Выполняется обнаружение объектов...")
            try:
                result_image, detected_objects = detector.detect_objects(image, confidence_threshold=confidence)
                
                print(f"Обнаружено объектов: {len(detected_objects)}")
                for obj in detected_objects:
                    print(f"  - {obj['class_name']} (уверенность: {obj['confidence']:.2f})")
                
                save_path = save_result(result_image, "result_all_objects")
                if save_path:
                    print(f"Результат сохранен как: {save_path}")
                    
            except Exception as e:
                print(f"Ошибка обнаружения: {e}")
        
        elif choice == "2":
            print("\nОбнаружение объектов заданных классов")
            image = load_image()
            if image is None:
                continue
            
            target_classes = get_target_classes(classes)
            if target_classes is None:
                print("Отменено пользователем")
                continue
            
            confidence = float(input("Введите порог уверенности (0.0-1.0, по умолчанию 0.5): ") or "0.5")
            
            print(f"Поиск классов: {[classes[i] for i in target_classes]}")
            print("Выполняется обнаружение объектов")
            
            try:
                result_image, detected_objects = detector.detect_objects(
                    image, 
                    confidence_threshold=confidence,
                    target_classes=target_classes
                )
                
                print(f"Обнаружено объектов: {len(detected_objects)}")
                for obj in detected_objects:
                    print(f"  - {obj['class_name']} (уверенность: {obj['confidence']:.2f})")
                
                class_names = "_".join([classes[i] for i in target_classes])
                save_path = save_result(result_image, f"result_{class_names}")
                if save_path:
                    print(f"Результат сохранен как: {save_path}")
                    
            except Exception as e:
                print(f"Ошибка обнаружения: {e}")
        
        elif choice == "3":
            print("\nОбнаружение с разными порогами уверенности")
            image = load_image()
            if image is None:
                continue
            
            thresholds_input = input("Введите пороги уверенности через пробел (по умолчанию: 0.3 0.5 0.7 0.9): ").strip()
            if thresholds_input:
                try:
                    thresholds = [float(x) for x in thresholds_input.split()]
                except ValueError:
                    print("Некорректный ввод, используем значения по умолчанию")
                    thresholds = [0.3, 0.5, 0.7, 0.9]
            else:
                thresholds = [0.3, 0.5, 0.7, 0.9]
            
            print(f"Тестирование с порогами: {thresholds}")
            print("Выполняется обнаружение...")
            
            try:
                results = detector.detect_with_multiple_thresholds(image, thresholds)
                
                print("\nРезультаты:")
                for result in results:
                    print(f"Порог {result['threshold']}: {result['count']} объектов")
                
                for result in results:
                    save_path = save_result(
                        result['image'], 
                        f"result_threshold_{result['threshold']}",
                        f"_conf_{result['threshold']}"
                    )
                    
            except Exception as e:
                print(f"Ошибка обнаружения: {e}")
        
        else:
            print("Неверный выбор")

if __name__ == "__main__":
    main()