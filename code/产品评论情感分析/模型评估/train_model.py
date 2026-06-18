
import json
import pandas as pd
import numpy as np
import logging
import os
import joblib
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# 配置日志系统
# ============================================

# 创建日志文件名（包含时间戳，避免覆盖）
#log_filename = f"model_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
log_filename = "model_log-003.txt"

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

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

# ============================================
# 创建结果保存文件夹
# ============================================

# 创建模型保存文件夹
model_folder = "models"
if not os.path.exists(model_folder):
    os.makedirs(model_folder)

# 创建图表保存文件夹
chart_folder = "charts"
if not os.path.exists(chart_folder):
    os.makedirs(chart_folder)

logger.info("=" * 60)
logger.info("情感分类模型训练开始")
logger.info("=" * 60)

# ============================================
# 步骤1：加载数据
# ============================================

logger.info("\n【步骤1】加载标注数据...")

# 尝试从JSON文件加载
json_file = "project-7-at-2026-06-07-10-42-b3ffc8e1.json"

try:
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = []
    for item in data:
        text = item['data']['text']
        annotations = item.get('annotations', [])
        if annotations and annotations[0].get('result'):
            label = annotations[0]['result'][0]['value']['choices'][0]
            results.append({'text': text, 'label': label})
    df = pd.DataFrame(results)
    logger.info(f"✅ 从JSON加载 {len(df)} 条数据")
    logger.info(f"   文件路径：{json_file}")

except FileNotFoundError:
    logger.error(f"❌ 找不到文件：{json_file}")
    logger.info("   请确保JSON文件在项目目录中")
    raise

logger.info(f"\n数据预览（前5条）：")
for i, row in df.head().iterrows():
    logger.info(f"   {i + 1}. [{row['label']}] {row['text'][:50]}...")

# ============================================
# 步骤2：数据预处理
# ============================================

logger.info("\n【步骤2】数据预处理...")

# 查看标签分布
logger.info("\n标签分布：")
label_counts = df['label'].value_counts()
for label, count in label_counts.items():
    logger.info(f"   {label}: {count} 条 ({count / len(df) * 100:.1f}%)")

# 标签编码
label_mapping = {
    'Positive': 2,  # 好评
    'Neutral': 1,  # 中评
    'Negative': 0  # 差评
}
df['label_num'] = df['label'].map(label_mapping)

logger.info(f"\n标签映射：Positive→2, Neutral→1, Negative→0")

# 检查是否有空文本
empty_texts = df['text'].isna().sum()
if empty_texts > 0:
    logger.warning(f"⚠️ 发现 {empty_texts} 条空文本，已删除")
    df = df.dropna(subset=['text'])

# ============================================
# 步骤3：划分训练集和测试集
# ============================================

logger.info("\n【步骤3】划分训练集和测试集...")

X = df['text'].values
y = df['label_num'].values

# 分层采样，保持各类别比例一致
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

logger.info(f"训练集大小：{len(X_train)} 条 ({len(X_train) / len(X) * 100:.1f}%)")
logger.info(f"测试集大小：{len(X_test)} 条 ({len(X_test) / len(X) * 100:.1f}%)")

# 记录训练集的标签分布
logger.info("\n训练集标签分布：")
train_labels = pd.Series(y_train).map({2: 'Positive', 1: 'Neutral', 0: 'Negative'})
for label in ['Positive', 'Neutral', 'Negative']:
    count = (train_labels == label).sum()
    logger.info(f"   {label}: {count} 条 ({count / len(train_labels) * 100:.1f}%)")

# ============================================
# 步骤4：文本向量化
# ============================================

logger.info("\n【步骤4】文本向量化（TF-IDF）...")

vectorizer = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.8
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

logger.info(f"训练集特征矩阵形状：{X_train_vec.shape}")
logger.info(f"测试集特征矩阵形状：{X_test_vec.shape}")

# 提取关键词
feature_names = vectorizer.get_feature_names_out()
logger.info(f"\n提取的特征词数量：{len(feature_names)}")
logger.info("特征词示例（前20个）：")
logger.info(f"   {feature_names[:20].tolist()}")

# ============================================
# 步骤5：训练模型
# ============================================

logger.info("\n【步骤5】训练逻辑回归模型...")

model = LogisticRegression(
    max_iter=1000,
    C=1.0,
    random_state=42
)

model.fit(X_train_vec, y_train)
logger.info("✅ 模型训练完成！")

# 记录模型参数
logger.info(f"\n模型参数：")
logger.info(f"   最大迭代次数：1000")
logger.info(f"   正则化强度C：1.0")

# ============================================
# 步骤6：模型评估
# ============================================

logger.info("\n【步骤6】模型评估...")

y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

logger.info(f"\n模型准确率：{accuracy:.2%} ({accuracy * 100:.1f}%)")

# 详细分类报告
logger.info("\n分类报告：")
target_names = ['Negative (差评)', 'Neutral (中评)', 'Positive (好评)']
report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)

# 逐行输出分类报告
for label in target_names:
    if label in report:
        logger.info(f"   {label}:")
        logger.info(f"      精确率: {report[label]['precision']:.2%}")
        logger.info(f"      召回率: {report[label]['recall']:.2%}")
        logger.info(f"      F1分数: {report[label]['f1-score']:.3f}")

logger.info(f"\n   加权平均:")
logger.info(f"      精确率: {report['weighted avg']['precision']:.2%}")
logger.info(f"      召回率: {report['weighted avg']['recall']:.2%}")
logger.info(f"      F1分数: {report['weighted avg']['f1-score']:.3f}")

# ============================================
# 步骤7：混淆矩阵可视化
# ============================================

logger.info("\n【步骤7】生成混淆矩阵...")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Negative', 'Neutral', 'Positive'],
            yticklabels=['Negative', 'Neutral', 'Positive'])
plt.xlabel('预测标签', fontsize=12)
plt.ylabel('真实标签', fontsize=12)
plt.title(f'混淆矩阵（准确率：{accuracy:.2%}）', fontsize=14)
plt.tight_layout()

chart_path = os.path.join(chart_folder, f'confusion_matrix_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
plt.show()

logger.info(f"✅ 混淆矩阵已保存到：{chart_path}")

# ============================================
# 步骤8：测试模型效果
# ============================================

logger.info("\n【步骤8】测试模型效果...")


def predict_sentiment(text):
    """预测单条评论的情感"""
    text_vec = vectorizer.transform([text])
    pred_num = model.predict(text_vec)[0]
    reverse_mapping = {2: 'Positive', 1: 'Neutral', 0: 'Negative'}
    return reverse_mapping[pred_num]


test_comments = [
    "这个产品质量很好，强烈推荐",
    "物流太慢了，等了5天才到",
    "东西还行，对得起这个价格",
    "穿了一天就开胶了，质量太差",
    "客服态度很好，问题解决了",
    "还行吧，一般般",
]

logger.info("\n模型预测测试：")
logger.info("-" * 50)
for comment in test_comments:
    prediction = predict_sentiment(comment)
    logger.info(f"评论：{comment}")
    logger.info(f"预测：{prediction}")
    logger.info("-" * 30)

# ============================================
# 步骤9：保存模型
# ============================================

logger.info("\n【步骤9】保存模型...")

model_path = os.path.join(model_folder, f'sentiment_model_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl')
vectorizer_path = os.path.join(model_folder, f'tfidf_vectorizer_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pkl')

joblib.dump(model, model_path)
joblib.dump(vectorizer, vectorizer_path)

logger.info(f"✅ 模型已保存到：{model_path}")
logger.info(f"✅ 向量器已保存到：{vectorizer_path}")

# ============================================
# 步骤10：Bad Case分析
# ============================================

logger.info("\n【步骤10】Bad Case分析...")

reverse_mapping = {2: 'Positive', 1: 'Neutral', 0: 'Negative'}

errors = []
for i in range(len(X_test)):
    if y_pred[i] != y_test[i]:
        errors.append({
            'text': X_test[i],
            'true_label': reverse_mapping[y_test[i]],
            'pred_label': reverse_mapping[y_pred[i]]
        })

logger.info(f"\n共发现 {len(errors)} 个预测错误的样本（错误率：{len(errors) / len(X_test) * 100:.1f}%）")

if errors:
    logger.info("\n错误样本示例（前10个）：")
    for i, err in enumerate(errors[:10], 1):
        logger.info(f"\n   {i}. 评论：{err['text']}")
        logger.info(f"      真实标签：{err['true_label']} → 预测标签：{err['pred_label']}")

    # 保存错误样本
    errors_df = pd.DataFrame(errors)
    bad_case_path = os.path.join(model_folder, f'bad_cases_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
    errors_df.to_csv(bad_case_path, index=False, encoding='utf-8-sig')
    logger.info(f"\n✅ Bad Case已保存到：{bad_case_path}")

# ============================================
# 步骤11：特征重要性分析
# ============================================

logger.info("\n【步骤11】特征重要性分析...")

# 获取每个类别的系数
coef = model.coef_
feature_names = vectorizer.get_feature_names_out()

# 对每个类别找出最重要的特征词
for i, label_name in enumerate(['Negative', 'Neutral', 'Positive']):
    # 获取该类别的系数
    coef_i = coef[i]
    # 找出系数最大的10个词（最正面）
    top_positive_idx = np.argsort(coef_i)[-10:][::-1]
    # 找出系数最小的10个词（最负面）
    top_negative_idx = np.argsort(coef_i)[:10]

    logger.info(f"\n   【{label_name}】类别的重要特征词：")
    logger.info(f"      最相关的词：{[feature_names[idx] for idx in top_positive_idx]}")
    logger.info(f"      最不相关的词：{[feature_names[idx] for idx in top_negative_idx]}")

# ============================================
# 总结
# ============================================

logger.info("\n" + "=" * 60)
logger.info("训练完成总结")
logger.info("=" * 60)
logger.info(f"📊 训练数据：{len(df)} 条")
logger.info(f"   Positive: {label_counts.get('Positive', 0)} 条")
logger.info(f"   Neutral: {label_counts.get('Neutral', 0)} 条")
logger.info(f"   Negative: {label_counts.get('Negative', 0)} 条")
logger.info(f"🎯 模型准确率：{accuracy:.2%}")
logger.info(f"📁 模型文件夹：{model_folder}")
logger.info(f"📁 图表文件夹：{chart_folder}")
logger.info(f"📝 日志文件：{log_filename}")
logger.info("=" * 60)

logger.info("\n✅ 情感分类模型训练完成！")