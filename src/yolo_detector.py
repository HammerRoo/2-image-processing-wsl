import cv2
import numpy as np
from src.utils import draw_bounding_box, get_colors

class YOLODetector:
    def __init__(self, config_file, weights_file, classes_file):
        # Загрузка сети
        self.net = cv2.dnn.readNetFromDarknet(config_file, weights_file)
        
        with open(classes_file, 'r') as f:
            self.classes = [line.strip() for line in f.readlines()]
        
        self.colors = get_colors(self.classes)
        
        self.layer_names = self.net.getLayerNames()
        
        unconnected_layers = self.net.getUnconnectedOutLayers()
        if len(unconnected_layers.shape) == 2:
            # Для новых версий OpenCV
            self.output_layers = [self.layer_names[i[0] - 1] for i in unconnected_layers]
        else:
            # Для старых версий OpenCV
            self.output_layers = [self.layer_names[i - 1] for i in unconnected_layers]
    
    def detect_objects(self, image, confidence_threshold=0.5, nms_threshold=0.4, target_classes=None):
        height, width = image.shape[:2]
        # Создание blob-объекта для передачи в сеть
        blob = cv2.dnn.blobFromImage(image, 0.00392, (608, 608), (0, 0, 0), True, crop=False)
        
        # Передача изображения в сеть
        self.net.setInput(blob)
        
        # Получение предсказаний
        outs = self.net.forward(self.output_layers)
        
        class_ids = []
        confidences = []
        boxes = []
        
        # Обработка выходов сети (3 масштаба предсказания)
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > confidence_threshold:
                    if target_classes is not None:
                        if class_id not in target_classes:
                            continue
                    
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    class_ids.append(class_id)
                    confidences.append(float(confidence))
                    boxes.append([x, y, w, h])
        
        # Подавление немаксимумов
        indices = cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, nms_threshold)
        
        result_image = image.copy()
        detected_objects = []
        
        if len(indices) > 0:
            if hasattr(indices, 'flatten'):
                indices_flat = indices.flatten()
            else:
                indices_flat = [i for i in indices]
            
            for i in indices_flat:
                if isinstance(i, (list, np.ndarray)):
                    idx = int(i[0]) if len(i) > 0 else int(i)
                else:
                    idx = int(i)
                
                if idx >= len(boxes):
                    continue
                    
                box = boxes[idx]
                x, y, w, h = box
                class_id = class_ids[idx]
                confidence = confidences[idx]
                
                draw_bounding_box(
                    result_image, class_id, confidence, 
                    x, y, x + w, y + h, 
                    self.classes, self.colors
                )
                
                detected_objects.append({
                    'class_id': class_id,
                    'class_name': self.classes[class_id],
                    'confidence': confidence,
                    'bbox': [x, y, w, h]
                })
        
        return result_image, detected_objects
    
    def detect_with_multiple_thresholds(self, image, thresholds=[0.3, 0.5, 0.7, 0.9]):
        results = []
        
        for threshold in thresholds:
            print(f"Обнаружение с порогом уверенности: {threshold}")
            result_image, detected_objects = self.detect_objects(image, confidence_threshold=threshold)
            results.append({
                'threshold': threshold,
                'image': result_image,
                'objects': detected_objects,
                'count': len(detected_objects)
            })
        
        return results