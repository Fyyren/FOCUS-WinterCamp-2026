# 项目名称
FOCUS_WINTER_CAMP_2026_VISION


## 项目简介
本项目是 2026 FOCUS 冬令营视觉与云端 AI 赛道的实践成果，围绕本地深度学习环境构建、YOLOv11 模型复现与推理展开。项目旨在从零开始搭建开发环境，掌握深度学习工具链，完成经典视觉任务的复现与迁移学习。
1. **开源启蒙与工具链**
    学习 GitHub 的基本使用，配置开发环境，提交第一个代码片段。
2. **本地深度学习环境构建与基础知识学习**
    搭建本地开发环境，掌握 Python 编程及深度学习基础，训练基础模型。
3. **部署 YOLOv11 进行经典复现与推理**
    使用 YOLOv11 完成目标检测任务，并通过推理过程记录检测结果。
4. **云端并行计算与视觉大模型实战（未完成）**
    实现大规模数据处理与模型训练，探索细粒度图像识别的应用。


## 系统要求
- 操作系统：Windows 10/11
- GPU：NVIDIA RTX 5060（支持 CUDA 12.8）
- 内存：≥ 8GB
- 存储：≥ 20GB 可用空间


## 运行指南（含代码为bash命令）
1. 安装 Anaconda
-    官网：https://www.anaconda.com/products/distribution
2. 创建并激活虚拟环境
-    conda create -n vision_focus python=3.9
-    conda activate vision_focus
3. 安装 PyTorch（适配 CUDA 12.8）
-    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
4. 安装项目依赖
-    pip install -r requirements.txt
5. 运行
- 训练mnist模型
   - python src/mnist/train_cnn_mnist.py --device cuda --epochs 20 --lr 0.001
- 运行手写数字识别
   - python src/mnist/infer_cnn_mnist.py --source data/mnist/my_number --device cuda --ckpt runs/mnist_cnn/best.pt --invert
- 训练 YOLOv11
   - python src/yolo/mytrain.py **可以在mytrain代码中修改训练的模型**
- 使用 YOLOv11 进行推理
   - python src/yolo/mypredict.py   **可在mypredict代码中修改推理的图片来源以及推理模型**

    
## 避坑指南
1. **CUDA 版本不匹配导致 PyTorch 无法调用 GPU**
    解决：通过`nvidia-smi`查看显卡支持的 CUDA 版本，在 PyTorch 官网选择对应命令安装，避免手动指定不兼容版本。
2. **训练时 GPU 显存溢出**
    解决：降低`batch`大小（如从 16 改为 8）、减小`imgsz`（如从 640 改为 480）、或使用更小模型（如 [yolo11n.pt] 替代 [yolo11x.pt]）。
3. **环境配置**
   解决：在搭建深度学习环境时，确保所有必需的库都已正确安装，并且进入到正确的环境。


## 致谢
    感谢 2026 FOCUS 冬令营提供的学习平台与指导，感谢 Ultralytics 提供的 YOLOv11 开源实现。
