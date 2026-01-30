import os
import cv2
from tqdm import tqdm  # 进度条库

# 定义视频文件夹和保存图片的文件夹
video_folder = r"C:\Users\lenovo\Desktop\My_Vision_Project\data\yolo\my_dataset\videos"
image_folder = r"C:\Users\lenovo\Desktop\My_Vision_Project\data\yolo\my_dataset\image123"

# 检查并创建保存图片的文件夹（如果不存在的话）
if not os.path.exists(image_folder):
    os.makedirs(image_folder)

# 设置每秒提取的帧数（您可以调整这个参数）
fps_to_extract = 4  # 每秒提取4帧

# 遍历视频文件夹中的所有视频文件
for video_name in os.listdir(video_folder):
    if video_name.endswith(".mp4"):  # 只处理mp4格式的视频
        video_path = os.path.join(video_folder, video_name)
        
        # 使用OpenCV打开视频
        video_capture = cv2.VideoCapture(video_path)
        
        # 获取视频的帧率
        fps = video_capture.get(cv2.CAP_PROP_FPS)
        
        # 计算每帧之间的间隔时间（单位：秒）
        interval = 1 / fps_to_extract  # 每秒提取fps_to_extract帧
        
        # 初始化图片序号
        image_counter = 1
        
        # 获取视频的总帧数
        total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 使用进度条显示处理进度
        for frame_idx in tqdm(range(total_frames), desc=f"Processing {video_name}", unit="frame"):
            ret, frame = video_capture.read()
            
            if not ret:
                break  # 如果读取失败，则跳出
            
            # 判断是否满足提取条件（每隔一定帧提取一张）
            if frame_idx % int(fps / fps_to_extract) == 0:
                # 构造图片文件名
                image_filename = f"{video_name.split('.')[0]}_{image_counter:05d}.jpg"
                image_path = os.path.join(image_folder, image_filename)
                
                # 保存图片
                cv2.imwrite(image_path, frame)
                
                # 更新图片序号
                image_counter += 1
        
        # 释放视频资源
        video_capture.release()

print("所有视频处理完成！")
