AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model (VisDrone)
Student ID: F2023376189        Name: Ayesha Ali

1. DATASET
   VisDrone2019-DET, downloaded and converted to YOLO format automatically by Ultralytics
   (VisDrone.yaml). 10 classes: pedestrian, people, bicycle, car, van, truck, tricycle,
   awning-tricycle, bus, motor. The full dataset is used (no subset):
     Train      : 6,471 images
     Validation :   548 images  (monitoring training / selecting best.pt)
     Test       : 1,610 images  (VisDrone2019-DET test-dev; used ONLY for final evaluation)

2. PREPROCESSING
   - VisDrone annotations converted to YOLO format by Ultralytics (class cx cy w h, normalised).
   - Images letterboxed/resized to 640x640 for BOTH models.
   - Fair comparison: the pretrained model has 80 COCO classes, VisDrone has 10. Both models are
     compared on 6 common categories: person (VisDrone pedestrian + people), bicycle, car, truck,
     bus, motorcycle (VisDrone motor). Van, tricycle and awning-tricycle are excluded (no exact
     COCO equivalent). Mapping: COCO {0,1,2,7,5,3} and VisDrone {0+1,2,3,5,8,9} -> 6 categories.

3. EXPERIMENT SETTINGS (same architecture and image size for both models)
   Architecture : YOLOv8n (baseline = pretrained yolov8n.pt; fine-tuned starts from yolov8n.pt)
   Epochs 30 | batch 16 | imgsz 640 | optimizer SGD (momentum 0.937) | lr0 0.01 | lrf 0.01
   patience 10 | seed 42 | deterministic=True | workers 2 | AMP on
   Full config: training_config.json

4. EVALUATION
   Custom evaluator (NOT the official VisDrone protocol; ignore regions are not handled).
   AP: 101-point interpolation; mAP@0.5:0.95 = mean over IoU 0.50:0.05:0.95.
   AP computed with conf=0.001, NMS IoU=0.7, max_det=300. Precision/Recall at conf>=0.25, IoU 0.5.
   Overall values = unweighted mean over the 6 categories.
   Speed = average wall-clock time per image (incl. pre/post-processing) on a Tesla T4.

5. FINAL TEST RESULTS (1,610 test images)
   Metric              Baseline    Fine-Tuned
   Precision            39.26%      52.52%
   Recall                3.65%      29.67%
   mAP@0.5               5.61%      30.15%
   mAP@0.5:0.95          3.07%      17.16%
   Inference time       19.33 ms    17.80 ms
   FPS                  51.73       56.18

6. EXECUTION ENVIRONMENT
   Google Colab, Tesla T4 GPU (CUDA), Python 3.13, PyTorch 2.14.1 (cu130), Ultralytics 8.4.249,
   NumPy 2.4.6, OpenCV 5.1.0.95, Pillow 13.0.0, pandas, matplotlib.
   Random seed: 42.

7. HOW TO REPRODUCE
   a) Open F2023376189_CVA3_A1.ipynb in Google Colab, Runtime > Change runtime type > T4 GPU.
   b) Run all cells top to bottom (dataset + yolov8n.pt download automatically; training ~1.1 h).
   c) Real-time demo (own machine or Colab with a video file):
        pip install -r requirements.txt
        python demo.py --weights best.pt --source 0 --seconds 20          (webcam)
        python demo.py --weights best.pt --source video.mp4 --seconds 20  (video)
      Output: demo_output.mp4 (boxes, class labels, confidence, FPS).

8. FILES
   F2023376189_CVA3_A1.ipynb  - full source code with outputs
   best.pt                    - fine-tuned YOLOv8n weights (best epoch on validation set)
   training_config.json       - training configuration
   final_test_comparison.csv  - final test comparison table
   test_performance_comparison.png, performance_comparison.png, fps_comparison.png - graphs
   loss_curves.png            - training/validation loss curves
   comparison_images/         - baseline vs fine-tuned vs ground-truth samples
   demo.py, demo video        - real-time detection demo
   requirements.txt, README.txt, technical report (Word/PDF)
