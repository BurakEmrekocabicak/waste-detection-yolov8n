"""Train on your own six-class YOLO dataset. Usage: python training/train.py data.yaml"""
import argparse
from ultralytics import YOLO

common=dict(epochs=100,patience=15,batch=8,imgsz=640,device=0,workers=2,optimizer='AdamW',
            lr0=.0005,lrf=.01,cos_lr=True,warmup_epochs=3,weight_decay=.0005,momentum=.937,
            box=7.5,cls=.5,dfl=1.5,freeze=0,amp=True,seed=42,deterministic=True,fliplr=.5,
            degrees=15,scale=.4,translate=.1,hsv_h=.01,hsv_s=.35,hsv_v=.35,mosaic=.5,
            mixup=0.,copy_paste=0.,close_mosaic=10,save=True,save_period=5,plots=True,resume=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", help="Path to the dataset YAML")
    args = parser.parse_args()
    YOLO("yolov8n.pt").train(data=args.data, **common)
