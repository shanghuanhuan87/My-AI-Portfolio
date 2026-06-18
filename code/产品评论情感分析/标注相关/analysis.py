import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import logging
from datetime import datetime

# 创建日志文件名（包含时间戳，避免覆盖）
#log_filename = f"model_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
log_filename = "model_log-002.txt"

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


# 设置中文字体（解决图表中文显示问题）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

logger.info("=" * 60)
logger.info("数据统计分析开始")
logger.info("=" * 60)

# ============================================
# 步骤1：读取JSON文件并提取数据
# ============================================

# 请修改为你实际的JSON文件名
json_file = "project-7-at-2026-06-07-10-42-b3ffc8e1.json"

with open(json_file, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 提取文本和标签
results = []
for item in data:
    text = item['data']['text']
    annotations = item.get('annotations', [])
    if annotations and annotations[0].get('result'):
        label = annotations[0]['result'][0]['value']['choices'][0]
        results.append({'text': text, 'label': label})

# 转换为DataFrame
df = pd.DataFrame(results)
logger.info(f"\n✅ 读取完成，共 {len(df)} 条数据")

# ============================================
# 步骤2：计算文本长度
# ============================================

df['text_length'] = df['text'].apply(len)

logger.info("\n" + "=" * 60)
logger.info("步骤2：文本长度统计")
logger.info("=" * 60)
logger.info(f"总数据量: {len(df)} 条")
logger.info(f"最短文本: {df['text_length'].min()} 字")
logger.info(f"最长文本: {df['text_length'].max()} 字")
logger.info(f"平均长度: {df['text_length'].mean():.1f} 字")
logger.info(f"中位数长度: {df['text_length'].median():.0f} 字")
logger.info(f"标准差: {df['text_length'].std():.1f}")

# ============================================
# 步骤3：各类别分布统计
# ============================================

logger.info("\n" + "=" * 60)
logger.info("步骤3：各类别分布统计")
logger.info("=" * 60)

label_counts = df['label'].value_counts()
logger.info(label_counts)

logger.info("\n各类别占比：")
for label, count in label_counts.items():
    logger.info(f"  {label}: {count} 条 ({count/len(df)*100:.1f}%)")

# ============================================
# 步骤4：各类别文本长度统计
# ============================================

logger.info("\n" + "=" * 60)
logger.info("步骤4：各类别文本长度统计")
logger.info("=" * 60)

for label in df['label'].unique():
    subset = df[df['label'] == label]
    logger.info(f"\n【{label}】({len(subset)}条):")
    logger.info(f"  平均长度: {subset['text_length'].mean():.1f} 字")
    logger.info(f"  最短: {subset['text_length'].min()} 字")
    logger.info(f"  最长: {subset['text_length'].max()} 字")
    logger.info(f"  中位数: {subset['text_length'].median():.0f} 字")

# ============================================
# 步骤5：边界情况分析
# ============================================

logger.info("\n" + "=" * 60)
logger.info("步骤5：边界情况分析")
logger.info("=" * 60)

# 定义边界情况的关键词
boundary_keywords = {
    "正负抵消词（但/不过/虽然）": ["但", "不过", "虽然", "可是", "然而"],
    "中性表达（还行/一般）": ["还行", "一般", "可以", "正常", "中规中矩", "还算"],
    "程度限定（稍微/有点）": ["稍微", "有点", "一点点", "略微"],
    "疑问句": ["？", "吗", "呢", "怎么", "如何"]
}

boundary_stats = {}
for category, keywords in boundary_keywords.items():
    count = 0
    for text in df['text']:
        if any(kw in text for kw in keywords):
            count += 1
    boundary_stats[category] = count
    logger.info(f"  {category}: {count} 条 ({count/len(df)*100:.1f}%)")

# 找出同时包含正负面词的边界样本
def is_boundary_sample(text):
    positive_words = ["好", "棒", "满意", "推荐", "超值", "喜欢", "不错", "可以"]
    negative_words = ["差", "烂", "后悔", "不值", "失望", "慢", "卡", "掉色", "缩水"]
    has_positive = any(word in text for word in positive_words)
    has_negative = any(word in text for word in negative_words)
    return has_positive and has_negative

df['is_boundary'] = df['text'].apply(is_boundary_sample)
boundary_count = df['is_boundary'].sum()
logger.info(f"\n  同时包含正负面词: {boundary_count} 条 ({boundary_count/len(df)*100:.1f}%)")

# ============================================
# 步骤6：绘制图表
# ============================================

logger.info("\n" + "=" * 60)
logger.info("步骤6：正在生成图表...")
logger.info("=" * 60)

# 创建图表窗口
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('电商评论情感分析 - 数据统计分析报告', fontsize=16, fontweight='bold')

# 图1：各类别分布柱状图
ax1 = axes[0, 0]
colors = ['#2ecc71' if x == 'Positive' else '#e74c3c' if x == 'Negative' else '#f39c12'
          for x in label_counts.index]
bars = ax1.bar(label_counts.index, label_counts.values, color=colors, edgecolor='black', linewidth=1.2)
ax1.set_xlabel('情感类别', fontsize=12)
ax1.set_ylabel('数量（条）', fontsize=12)
ax1.set_title('各类别评论数量分布', fontsize=14)
ax1.set_ylim(0, max(label_counts.values) + max(label_counts.values)*0.1)

# 在柱子上方显示数值
for bar, count in zip(bars, label_counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
             f'{count}条', ha='center', va='bottom', fontsize=11, fontweight='bold')

# 图2：各类别占比饼图
ax2 = axes[0, 1]
colors_pie = ['#2ecc71', '#e74c3c', '#f39c12']
ax2.pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%',
        colors=colors_pie, startangle=90, explode=(0.02, 0.02, 0.02))
ax2.set_title('各类别评论占比', fontsize=14)

# 图3：文本长度箱线图
ax3 = axes[1, 0]
# 准备各类别的长度数据
box_data = [df[df['label'] == label]['text_length'].values for label in ['Positive', 'Negative', 'Neutral']]
box_labels = ['Positive\n(好评)', 'Negative\n(差评)', 'Neutral\n(中评)']
bp = ax3.boxplot(box_data, labels=box_labels, patch_artist=True, widths=0.6)

colors_box = ['#2ecc71', '#e74c3c', '#f39c12']
for patch, color in zip(bp['boxes'], colors_box):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax3.set_ylabel('文本长度（字符数）', fontsize=12)
ax3.set_title('各类别文本长度分布（箱线图）', fontsize=14)
ax3.grid(axis='y', linestyle='--', alpha=0.7)

# 添加均值标注
for i, label in enumerate(['Positive', 'Negative', 'Neutral']):
    mean_val = df[df['label'] == label]['text_length'].mean()
    ax3.text(i+1, mean_val + 1, f'均值:{mean_val:.0f}', ha='center', fontsize=9, fontweight='bold')

# 图4：文本长度直方图
ax4 = axes[1, 1]
ax4.hist(df['text_length'], bins=15, color='skyblue', edgecolor='black', alpha=0.7)
ax4.set_xlabel('文本长度（字符数）', fontsize=12)
ax4.set_ylabel('频次（条）', fontsize=12)
ax4.set_title('所有评论文本长度分布（直方图）', fontsize=14)
ax4.axvline(df['text_length'].mean(), color='red', linestyle='--', linewidth=2,
            label=f'均值:{df["text_length"].mean():.0f}')
ax4.axvline(df['text_length'].median(), color='green', linestyle='--', linewidth=2,
            label=f'中位数:{df["text_length"].median():.0f}')
ax4.legend()

plt.tight_layout()
plt.savefig('数据分析图表.png', dpi=150, bbox_inches='tight')
plt.show()

# 获取当前工作目录
current_dir = os.getcwd()
logger.info(f"\n📁 文件保存路径：{current_dir}")
chart_path = os.path.join(current_dir, '数据分析图表.png')

logger.info("\n✅ 图表已保存为：数据分析图表.png")
logger.info(f"📊 图表文件：{chart_path}")

# ============================================
# 步骤7：导出统计报告
# ============================================

# 各类别统计表
stats_df = pd.DataFrame({
    '类别': label_counts.index,
    '数量': label_counts.values,
    '占比': [f"{count/len(df)*100:.1f}%" for count in label_counts.values],
    '平均长度': [f"{df[df['label']==label]['text_length'].mean():.1f}" for label in label_counts.index],
    '中位数长度': [df[df['label']==label]['text_length'].median() for label in label_counts.index],
    '最短': [df[df['label']==label]['text_length'].min() for label in label_counts.index],
    '最长': [df[df['label']==label]['text_length'].max() for label in label_counts.index],
})
stats_df.to_csv('数据统计报告.csv', index=False, encoding='utf-8-sig')

report_path = os.path.join(current_dir, '数据统计报告.csv')
logger.info("✅ 统计报告已保存为：数据统计报告.csv")
logger.info(f"📄 统计报告：{report_path}")

logger.info("\n" + "=" * 60)
logger.info("数据分析完成！")
logger.info("=" * 60)