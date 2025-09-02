import cv2
import numpy as np

def load_classes(classes_file):
    with open(classes_file, 'r') as f:
        classes = [line.strip() for line in f.readlines()]
    return classes

def draw_bounding_box(image, class_id, confidence, x, y, x_plus_w, y_plus_h, classes, colors):
    x = int(x)
    y = int(y)
    x_plus_w = int(x_plus_w)
    y_plus_h = int(y_plus_h)
    
    label = f"{classes[class_id]} {confidence:.2f}"
    
    if isinstance(colors[class_id], np.ndarray):
        color = (int(colors[class_id][0]), int(colors[class_id][1]), int(colors[class_id][2]))
    else:
        color = (0, 255, 0)
    
    cv2.rectangle(image, (x, y), (x_plus_w, y_plus_h), color, 2)
    
    cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

def get_colors(classes):
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(len(classes), 3), dtype='uint8')
    return colors

def resize_image_for_yolo(image, size=608):
    new_size = ((size // 32) * 32, (size // 32) * 32)
    return cv2.resize(image, new_size), new_size