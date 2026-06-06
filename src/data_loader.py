import numpy as np
import csv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_iris_data(data_path='data/iris.data', test_size=0.2, random_state=42):
    # 使用 csv 模块读取
    features = []
    labels = []
    with open(data_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 5:   # 跳过可能的空行
                continue
            features.append([float(x) for x in row[:4]])
            labels.append(row[4].strip())   # 去除可能的空白符

    X = np.array(features, dtype=np.float64)
    y_str = np.array(labels)
    # 类别字符串映射为整数
    unique_labels = np.unique(y_str)
    label_to_int = {label: idx for idx, label in enumerate(unique_labels)}
    y = np.array([label_to_int[label] for label in y_str], dtype=np.int32)

    # 分层划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    # 标准化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train = np.column_stack([X_train, np.ones(X_train.shape[0])])
    X_test = np.column_stack([X_test, np.ones(X_test.shape[0])])
    return X_train, X_test, y_train, y_test, list(unique_labels)