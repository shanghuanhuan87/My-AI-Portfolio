#图像内容识别（识别图片中的物体）--本地图片
import logging
from datetime import datetime
import os
# 创建日志文件名（包含时间戳，避免覆盖）
#log_filename = f"model_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
log_filename = "model_log-001.txt"

# 配置日志系统
logging.basicConfig(
    level=logging.INFO,  # 记录INFO级别及以上的日志
    format='%(asctime)s - %(levelname)s - %(message)s',  # 日志格式：时间-级别-内容
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),  # 保存到文件
        logging.StreamHandler()  # 同时显示在控制台
    ]
)

logger = logging.getLogger(__name__)



from transformers import pipeline
from PIL import Image
import requests

print("=" * 50)
print("图像内容识别系统")
print("=" * 50)

# 加载预训练的图像识别模型
classifier = pipeline("image-classification",
                      model="google/vit-base-patch16-224")


# 方式2：使用本地图片（如果有的话）
logger.info("\n" + "=" * 50)
#logger.info("【方式2：识别本地图片】")
#logger.info("-" * 50)
#logger.info("如果你想识别自己的图片，请：")
#logger.info("1. 把图片放到项目文件夹中")
#logger.info("2. 取消下面代码的注释，修改图片路径")
#logger.info("3. 重新运行")

# 如果你有本地图片，取消下面代码的注释
local_image_path = "D:/Label Studio/原始图片/花卉/花卉-002.jpeg"  # 改成你的图片路径
try:
    local_image = Image.open(local_image_path)
    results = classifier(local_image)
    print(f"\n本地图片识别结果：")
    for i, pred in enumerate(results[:3]):
        print(f"  {i+1}. {pred['label']} ({pred['score']:.2%})")
except Exception as e:
    print(f"本地图片识别失败：{e}")

logger.info("=" * 50)
logger.info(f"✅ 运行完成！日志已保存到：{log_filename}")
logger.info("=" * 50)

print(f"\n✅ 日志文件位置：{os.path.abspath(log_filename)}")
#print("\n" + "=" * 50)
#print("AI训练师的任务")
#print("=" * 50)
#print("1. 收集模型识别错误的图片（Bad Case）")
#print("2. 分析错误原因（光线、角度、遮挡等）")
#print("3. 标注正确的边界框和标签")
#print("4. 用标注数据微调模型")