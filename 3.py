import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV,RandomizedSearchCV# 增加了 GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.tree import plot_tree
from scipy.stats import randint
import warnings
warnings.filterwarnings('ignore')
# 设置绘图风格
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['SimHei'] # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False # 用来正常显示负号

#1.加载数据集
data = pd.read_csv("breast_cancer_data.csv")
print(data.head())
data1=data.copy()
target_column = 'target'
X = data1.drop(columns=[target_column])# 特征矩阵 (30个特征)
y = data1[target_column]  # 目标变量 (0: malignant/恶性, 1: benign/良性)
feature_names = X.columns.tolist()
target_names =['malignant', 'benign']
print(f"特征矩阵形状: {X.shape}")
print(f"目标类别名称: {target_names}")
#2.数据预处理
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
#3.模型训练（随机搜索）
rf_base = RandomForestClassifier(random_state=42)#定义基础模型
param_dist = {
    'n_estimators': randint(50, 200),
    'max_depth': randint(3, 10),
    'criterion': ['gini', 'entropy'],
    'min_samples_split': randint(2,5)
}
random_search = RandomizedSearchCV(
    estimator=rf_base,
    param_distributions=param_dist,
    n_iter=10,cv=5,n_jobs=-1,
    random_state=42
)
random_search.fit(X_train, y_train)
# 将最优模型赋予 rf_classifier，接下来的流程将自动使用这个最佳模型
rf_classifier = random_search.best_estimator_
print(f"最优参数组合: {random_search.best_params_}")
bp = rf_classifier.get_params()
model_info = f"n{bp['n_estimators']}_d{bp['max_depth']}_{bp['criterion']}"

#4.模型评估
y_pred = rf_classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"测试集准确率 (Accuracy): {accuracy:.4f}\n")
print("分类报告 (Classification Report):\n")
print(classification_report(y_test, y_pred, target_names=target_names))

#5.可视化结果
#混淆矩阵
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=target_names, yticklabels=target_names, annot_kws={"size": 16})
plt.xlabel('预测类别 (Predicted Label)', fontsize=12)
plt.ylabel('真实类别 (True Label)', fontsize=12)
plt.title('随机森林分类结果 - 混淆矩阵', fontsize=14)
plt.tight_layout()
plt.show()

#ROC曲线
y_score = rf_classifier.predict_proba(X_test)[:, 1]
fpr, tpr, threshold = roc_curve(y_test, y_score, pos_label=1)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC 曲线 (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="随机猜测")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("假阳性率 (False Positive Rate)", fontsize=12)
plt.ylabel("真阳性率 (True Positive Rate)", fontsize=12)
plt.title("随机森林分类结果 - ROC 曲线（正类：benign/良性）", fontsize=14)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"roc_{model_info}.png", dpi=300, bbox_inches='tight')
plt.show()

#特征重要性
importances = rf_classifier.feature_importances_
# 排序
indices = np.argsort(importances)[::-1]#排序特征索引
plt.figure(figsize=(10, 8))
sns.barplot(x=importances[indices], y=[feature_names[i] for i in indices], palette="viridis")#定义条形图的x和y和调色板
plt.title("特征重要性排序 (Feature Importance)", fontsize=14)
plt.xlabel("重要性得分", fontsize=12)
plt.ylabel("特征名称", fontsize=12)
plt.tight_layout()
plt.savefig(f"importance_{model_info}.png", dpi=300, bbox_inches='tight')
plt.show()

#单颗决策树
one_tree = rf_classifier.estimators_[0]#决策树数组
plt.figure(figsize=(20, 12))
plot_tree(one_tree,
          feature_names=feature_names,
          class_names=target_names,
          filled=True, rounded=True,
          max_depth=3, fontsize=10)
plt.title("随机森林中的一棵决策树可视化 (来自最优模型)", fontsize=16)
plt.tight_layout()
plt.savefig(f"tree_{model_info}.png", dpi=300, bbox_inches='tight')
plt.show()
