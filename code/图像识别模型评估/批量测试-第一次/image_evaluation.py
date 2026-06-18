#图像内容识别（识别图片中的物体）--本地图片--配置了日志存储--批量测试
import os
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from PIL import Image
from transformers import pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import json

# ============================================
# 1. 配置日志系统
# ============================================

# 创建日志文件名（包含时间戳，避免覆盖）
#log_filename = f"model_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
log_filename = "model_log-004.txt"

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

# 创建结果文件夹
results_folder = "image_eval_results"
if not os.path.exists(results_folder):
    os.makedirs(results_folder)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

logger.info("=" * 60)
logger.info("图像内容识别 - 批量测试与模型评估")
logger.info("=" * 60)

# ============================================
# 2. 定义类别映射
# ============================================

# 中文文件夹名 → 英文标签（模型输出的标签）
category_mapping = {
    "斑马": "zebra",
    "老虎": "tiger",
    "鸡": "chicken",
    "鸭": "duck",
    "鹅": "goose",
    "花卉": "flower",
    "考拉":"koala",
    "豹子":"leopard",
    "狗":"dog",
    "老鼠":"mouse",
    "猫":"cat",
    "熊猫":"panda",
    "长颈鹿":"giraffe"
}

# 反向映射（用于显示）
label_to_chinese = {
    "zebra": "斑马",
    "tiger": "老虎",
    "chicken": "鸡",
    "duck": "鸭",
    "goose": "鹅",
    "flower": "花卉",
    "koala": "考拉",
    "leopard": "豹子",
    "dog": "狗",
    "mouse": "老鼠",
    "cat": "猫",
    "panda": "熊猫",
    "giraffe": "长颈鹿"
}

# ============================================
# 3. 加载模型
# ============================================

logger.info("\n【步骤1】加载图像识别模型...")

classifier = pipeline("image-classification",
                      model="google/vit-base-patch16-224")

logger.info("✅ 模型加载完成！")

# ============================================
# 4. 批量读取图片
# ============================================

logger.info("\n【步骤2】批量读取图片...")


def load_images_from_folder(base_path):
    """从文件夹批量读取图片"""
    images = []

    for category, expected_label in category_mapping.items():
        folder_path = os.path.join(base_path, category)
        if not os.path.exists(folder_path):
            logger.warning(f"文件夹不存在：{folder_path}")
            continue

        # 支持的图片格式
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']

        for file in os.listdir(folder_path):
            ext = os.path.splitext(file)[1].lower()
            if ext in extensions:
                images.append({
                    "path": os.path.join(folder_path, file),
                    "filename": file,
                    "category": category,
                    "expected": expected_label
                })

    logger.info(f"共找到 {len(images)} 张图片")

    # 按类别统计
    for category in category_mapping.keys():
        count = sum(1 for img in images if img["category"] == category)
        logger.info(f"  {category}: {count} 张")

    return images


# 修改为你的图片根目录
base_path = "D:/Label Studio/原始图片"
images = load_images_from_folder(base_path)

# ============================================
# 5. 批量预测
# ============================================

logger.info("\n【步骤3】批量预测...")

results = []

for idx, img in enumerate(images, 1):
    logger.info(f"[{idx}/{len(images)}] 识别：{img['filename']}")

    try:
        # 打开图片
        image = Image.open(img["path"])

        # 模型预测
        predictions = classifier(image)
        top_pred = predictions[0]

        predicted_label = top_pred['label']
        confidence = top_pred['score']

        # 判断是否正确（比较预测标签和期望标签）
        is_correct = (predicted_label == img["expected"])

        # 记录结果
        result = {
            "filename": img["filename"],
            "category": img["category"],
            "expected": img["expected"],
            "predicted": predicted_label,
            "confidence": confidence,
            "is_correct": is_correct,
            "top1_label": predicted_label,
            "top1_confidence": confidence,
            "top2_label": predictions[1]['label'] if len(predictions) > 1 else "",
            "top2_confidence": predictions[1]['score'] if len(predictions) > 1 else 0,
            "top3_label": predictions[2]['label'] if len(predictions) > 2 else "",
            "top3_confidence": predictions[2]['score'] if len(predictions) > 2 else 0
        }
        results.append(result)

        if is_correct:
            logger.info(f"  ✅ 正确：{predicted_label} ({confidence:.2%})")
        else:
            logger.warning(f"  ❌ 错误：预测={predicted_label}，期望={img['expected']} ({confidence:.2%})")

    except Exception as e:
        logger.error(f"  ❌ 处理失败：{e}")
        results.append({
            "filename": img["filename"],
            "category": img["category"],
            "expected": img["expected"],
            "error": str(e),
            "is_correct": False
        })

# ============================================
# 6. 保存详细结果
# ============================================

logger.info("\n【步骤4】保存详细结果...")

df_results = pd.DataFrame(results)
csv_path = os.path.join(results_folder, f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
df_results.to_csv(csv_path, index=False, encoding='utf-8-sig')
logger.info(f"✅ 详细结果已保存：{csv_path}")

# ============================================
# 7. 计算评估指标
# ============================================

logger.info("\n【步骤5】计算评估指标...")

# 只取有效的结果（没有错误的）
valid_results = [r for r in results if "error" not in r]

if len(valid_results) == 0:
    logger.error("没有有效的结果！")
    exit()

# 准备真实标签和预测标签
y_true = [r["expected"] for r in valid_results]
y_pred = [r["predicted"] for r in valid_results]

# 获取所有唯一的标签
all_labels = list(set(y_true + y_pred))
logger.info(f"涉及的标签：{all_labels}")

# 计算整体准确率
accuracy = accuracy_score(y_true, y_pred)
logger.info(f"\n整体准确率：{accuracy:.2%}")

# 详细分类报告
logger.info("\n分类报告：")
report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

# 输出每个类别的指标
logger.info("\n各类别指标：")
logger.info("-" * 60)
logger.info(f"{'类别':<12} {'精确率':<10} {'召回率':<10} {'F1分数':<10} {'支持数':<8}")
logger.info("-" * 60)

class_metrics = {}
for label in all_labels:
    if label in report:
        precision = report[label]['precision']
        recall = report[label]['recall']
        f1 = report[label]['f1-score']
        support = report[label]['support']
        class_metrics[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        chinese_name = label_to_chinese.get(label, label)
        logger.info(f"{chinese_name:<12} {precision:<10.2%} {recall:<10.2%} {f1:<10.3f} {support:<8}")

logger.info("-" * 60)

# 找出表现最差的类别
worst_label = min(class_metrics.items(), key=lambda x: x[1]['f1'])
logger.info(f"\n⚠️ 表现最差的类别：{label_to_chinese.get(worst_label[0], worst_label[0])}")
logger.info(f"   F1分数：{worst_label[1]['f1']:.3f}")
logger.info(f"   精确率：{worst_label[1]['precision']:.2%}")
logger.info(f"   召回率：{worst_label[1]['recall']:.2%}")
logger.info(f"   样本数：{worst_label[1]['support']}")

# ============================================
# 8. 混淆矩阵
# ============================================

logger.info("\n【步骤6】生成混淆矩阵...")

# 创建混淆矩阵
cm = confusion_matrix(y_true, y_pred, labels=all_labels)

# 转换为DataFrame方便查看
cm_df = pd.DataFrame(cm, index=all_labels, columns=all_labels)
logger.info("\n混淆矩阵（数值）：")
logger.info(f"\n{cm_df}")

# 绘制混淆矩阵图
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=[label_to_chinese.get(l, l) for l in all_labels],
            yticklabels=[label_to_chinese.get(l, l) for l in all_labels])
plt.xlabel('预测标签', fontsize=12)
plt.ylabel('真实标签', fontsize=12)
plt.title(f'混淆矩阵（准确率：{accuracy:.2%}）', fontsize=14)
plt.tight_layout()

confusion_path = os.path.join(results_folder, f"confusion_matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
plt.savefig(confusion_path, dpi=150, bbox_inches='tight')
logger.info(f"✅ 混淆矩阵已保存：{confusion_path}")

# ============================================
# 9. Bad Case分析
# ============================================

logger.info("\n【步骤7】Bad Case分析...")

# 找出预测错误的样本
bad_cases = [r for r in valid_results if not r["is_correct"]]

logger.info(f"\n共发现 {len(bad_cases)} 个Bad Case（错误率：{len(bad_cases) / len(valid_results) * 100:.1f}%）")

if bad_cases:
    # 按类别统计错误
    error_by_category = {}
    for bc in bad_cases:
        cat = bc["category"]
        if cat not in error_by_category:
            error_by_category[cat] = []
        error_by_category[cat].append(bc)

    logger.info("\n各类别错误统计：")
    for cat, errors in error_by_category.items():
        total = sum(1 for r in valid_results if r["category"] == cat)
        logger.info(f"  {cat}: {len(errors)}/{total} ({len(errors) / total * 100:.1f}%)")

    # 保存Bad Case
    df_bad = pd.DataFrame(bad_cases)
    bad_path = os.path.join(results_folder, f"bad_cases_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    df_bad.to_csv(bad_path, index=False, encoding='utf-8-sig')
    logger.info(f"\n✅ Bad Case已保存：{bad_path}")

    # 显示前10个Bad Case
    logger.info("\nBad Case示例（前10个）：")
    for i, bc in enumerate(bad_cases[:10], 1):
        logger.info(f"  {i}. [{bc['category']}] {bc['filename']}")
        logger.info(f"     预测：{bc['predicted']}，置信度：{bc['confidence']:.2%}")

# ============================================
# 10. 生成统计报告
# ============================================

logger.info("\n【步骤8】生成统计报告...")

# 按类别统计准确率
category_stats = []
for category in category_mapping.keys():
    cat_results = [r for r in valid_results if r["category"] == category]
    if cat_results:
        correct = sum(1 for r in cat_results if r["is_correct"])
        total = len(cat_results)
        acc = correct / total if total > 0 else 0
        category_stats.append({
            "类别": category,
            "总数量": total,
            "正确数": correct,
            "准确率": f"{acc:.2%}",
            "准确率数值": acc
        })

df_stats = pd.DataFrame(category_stats)
stats_path = os.path.join(results_folder, f"category_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
df_stats.to_csv(stats_path, index=False, encoding='utf-8-sig')
logger.info(f"✅ 类别统计已保存：{stats_path}")

# 输出统计表格
logger.info("\n各类别准确率统计：")
logger.info("-" * 50)
logger.info(f"{'类别':<12} {'总数量':<8} {'正确数':<8} {'准确率':<10}")
logger.info("-" * 50)
for stat in category_stats:
    logger.info(f"{stat['类别']:<12} {stat['总数量']:<8} {stat['正确数']:<8} {stat['准确率']:<10}")
logger.info("-" * 50)

# ============================================
# 11. 总结
# ============================================

logger.info("\n" + "=" * 60)
logger.info("评估完成总结")
logger.info("=" * 60)
logger.info(f"📊 总图片数：{len(valid_results)} 张")
logger.info(f"🎯 整体准确率：{accuracy:.2%}")
logger.info(f"📁 结果文件：{csv_path}")
logger.info(f"📁 混淆矩阵：{confusion_path}")
logger.info(f"📁 Bad Case：{bad_path if bad_cases else '无'}")
logger.info(f"📁 类别统计：{stats_path}")
logger.info(f"📝 日志文件：{log_filename}")
logger.info("=" * 60)

logger.info("\n✅ 图像识别模型评估完成！")