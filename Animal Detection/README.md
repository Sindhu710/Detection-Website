# Wildwatch Animal Detection

## Run the app

Use a Python version supported by PyTorch and Ultralytics, then install and start:

```powershell
python -m pip install -r requirements.txt
python app.py
```

Open the local address printed by Flask (usually `http://127.0.0.1:5000`). The app accepts images and videos up to 100 MB. Video results show annotated playback and count detections across all processed frames; they do not track unique animals.

The default model is the neighboring `Car Detection\yolov8n.pt` file when present, otherwise Ultralytics downloads `yolov8n.pt`. This COCO model recognizes only a limited set of animals. For additional species, train a YOLO detector with labeled animal images and point the app to its `best.pt` weights:

```powershell
yolo detect train model=yolov8n.pt data="C:\path\to\animal-data.yaml" epochs=50 imgsz=640
$env:ANIMAL_MODEL = "runs\detect\train\weights\best.pt"
python app.py
```

The app filters detections to known animal class names and marks its configured carnivore classes in red. Custom model class names should use common animal names (for example, `lion`, `tiger`, or `wolf`) to appear in results.
