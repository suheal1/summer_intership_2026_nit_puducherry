import os
import base64
import time
import cv2
import numpy as np
import torch
from flask import Flask, request, jsonify, render_template

# YOLOv7 imports
from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.plots import plot_one_box
from utils.torch_utils import select_device, time_synchronized

app = Flask(__name__)

# Configure upload and model parameters
WEIGHTS = 'yolov7.pt'
DEVICE_ID = 'cpu'  # Default to CPU; can be changed to '0' for CUDA if available

print("Initializing YOLOv7 Detector...")
device = select_device(DEVICE_ID)
half = device.type != 'cpu'

# Load model
model = attempt_load(WEIGHTS, map_location=device)
stride = int(model.stride.max())
imgsz = check_img_size(640, s=stride)

if half:
    model.half()
model.eval()

# Get names and colors
names = model.module.names if hasattr(model, 'module') else model.names
colors = [[np.random.randint(0, 255) for _ in range(3)] for _ in names]

# Warmup model
if device.type != 'cpu':
    model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))

print("YOLOv7 Detector initialized successfully.")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file uploaded'}), 400
    
    file = request.files['image']
    conf_thres = float(request.form.get('conf_thres', 0.25))
    iou_thres = float(request.form.get('iou_thres', 0.45))
    
    # Read image bytes
    filestr = file.read()
    npimg = np.frombuffer(filestr, np.uint8)
    img0 = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    
    if img0 is None:
        return jsonify({'error': 'Invalid image format'}), 400
        
    # Preprocessing
    img = letterbox(img0, imgsz, stride=stride)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3xHxW
    img = np.ascontiguousarray(img)
    
    # Convert to tensor
    img_tensor = torch.from_numpy(img).to(device)
    img_tensor = img_tensor.half() if half else img_tensor.float()
    img_tensor /= 255.0  # 0 - 255 to 0.0 - 1.0
    if img_tensor.ndimension() == 3:
        img_tensor = img_tensor.unsqueeze(0)
        
    # Inference
    t1 = time_synchronized()
    with torch.no_grad():
        pred = model(img_tensor, augment=False)[0]
    t2 = time_synchronized()
    
    # Apply NMS
    pred = non_max_suppression(pred, conf_thres, iou_thres, classes=None, agnostic=False)
    t3 = time_synchronized()
    
    detections = []
    im0 = img0.copy()
    
    det = pred[0]
    if len(det):
        # Rescale boxes from img_size to im0 size
        det[:, :4] = scale_coords(img_tensor.shape[2:], det[:, :4], im0.shape).round()
        
        # Annotate image
        for *xyxy, conf, cls in reversed(det):
            cls_idx = int(cls)
            label = f'{names[cls_idx]} {conf:.2f}'
            plot_one_box(xyxy, im0, label=label, color=colors[cls_idx], line_thickness=2)
            
            detections.append({
                'class': names[cls_idx],
                'confidence': float(conf),
                'bbox': [int(x) for x in xyxy]
            })
            
    # Class frequency counts
    counts = {}
    for d in detections:
        counts[d['class']] = counts.get(d['class'], 0) + 1
        
    # Encode annotated image to base64
    _, buffer = cv2.imencode('.jpg', im0)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    inference_time = (t2 - t1) * 1000
    nms_time = (t3 - t2) * 1000
    
    return jsonify({
        'image': f'data:image/jpeg;base64,{img_base64}',
        'detections': detections,
        'counts': counts,
        'inference_time_ms': round(inference_time, 1),
        'nms_time_ms': round(nms_time, 1)
    })

if __name__ == '__main__':
    # Start flask application on localhost
    app.run(host='0.0.0.0', port=5000, debug=True)
