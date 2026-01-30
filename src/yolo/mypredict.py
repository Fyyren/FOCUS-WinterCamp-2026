from ultralytics import YOLO

model = YOLO(r"runs/detect/train3/weights/best.pt")        ## 可更换模型
model.predict(
    source=0,        ## 0表示摄像头，可以更换为图片地址
    save=False,         ## 是否保存
    show=True,          ## 是否显示
)