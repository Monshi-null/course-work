# main.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import warnings
warnings.filterwarnings('ignore')

# Настройка шрифтов для matplotlib
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# === 1. ЗАГРУЗКА ДАННЫХ ===
print("Загрузка данных...")
df = pd.read_csv('data/consolidated_traffic_data.csv', low_memory=False) #Отключает построчный парсинг типов
print(f"Загружено {len(df)} строк, {len(df.columns)} колонок")


# === 2. ПРЕПРОЦЕССИНГ ===
print("Очистка данных...")
# Удаление бесконечностей и пропусков
df = df.replace([np.inf, -np.inf], np.nan).dropna()

# === 3. ПОДГОТОВКА ПРИЗНАКОВ ===
print("Подготовка признаков...")

# Исключение целевого критерия
target_col = 'traffic_type' 
exclude_cols = [target_col] 

# Только числовые колонки (для scikit-learn) (страховка)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
feature_cols = [c for c in numeric_cols if c not in exclude_cols]

print(f"Используется {len(feature_cols)} числовых признаков")

# === 4. ПРОИЗВОДНЫЕ ПРИЗНАКИ ===
print("Производные признаки...")

# io_ratio - асимметрия входящего/исходящего трафика
# "Обратное" время/"прямое"
if 'total_fiat' in df.columns and 'total_biat' in df.columns:
    df['io_ratio'] = (df['total_biat'] + 1e-9) / (df['total_fiat'] + 1e-9)
    feature_cols.append('io_ratio')
    print("Добавлен: io_ratio")

# iat_cv - коэффициент вариации интервалов ("рваность")
# Стд откл инт-в / ср-й инт между пакетами
if 'mean_flowiat' in df.columns and 'std_flowiat' in df.columns:
    df['iat_cv'] = df['std_flowiat'] / (df['mean_flowiat'] + 1e-9)
    feature_cols.append('iat_cv')
    print("Добавлен: iat_cv")

# === 5. ПОДГОТОВКА ЦЕЛЕВОЙ ПЕРЕМЕННОЙ ===
print("Обработка меток...")
# Бинарная классификация: 0 = обычный трафик, 1 = VPN
df[target_col] = df[target_col].astype(str).str.upper()

# BENIGN, BROWSING, VIDEO = 0; VPN, TOR, PROXY = 1
vpn_keywords = ['VPN', 'TOR', 'PROXY', 'TUNNEL', 'OBFUSC']
df['target'] = df[target_col].apply(
    lambda x: 1 if any(kw in x for kw in vpn_keywords) else 0
)

# Статистика по классам
class_counts = df['target'].value_counts()
print(f"Распределение классов: {dict(zip(['BENIGN', 'VPN'], class_counts))}")

# === 6. РАЗДЕЛЕНИЕ НА ОБУЧЕНИЕ/ТЕСТ ===
print("Разделение данных...")
X = df[feature_cols].copy()
y = df['target'].copy()

# Проверка на пустые данные
if X.isnull().any().any():
    print("!Заполнение пропусков средним...")
    X = X.fillna(X.mean())

# Stratify split для сохранения баланса классов
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Масштабирование
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === 7. ОБУЧЕНИЕ МОДЕЛИ ===
print("Обучение Random Forest...")
clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1,
    verbose=0
)
clf.fit(X_train_scaled, y_train)

# === 8. ОЦЕНКА ===
print("\nРезультаты на тестовой выборке:")
y_pred = clf.predict(X_test_scaled)
print(classification_report(y_test, y_pred, target_names=['BENIGN', 'VPN']))
print(f"F1-score (weighted): {f1_score(y_test, y_pred, average='weighted'):.4f}")


# === СРАВНЕНИЕ МЕТОДОВ===
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

print("\nСравнение методов обнаружения...")
models_to_compare = {
    'Random Forest': clf,  # уже обучена
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
}

#+++!!!+++#
comparison_table = []
for name, model in models_to_compare.items():
    if name != 'Random Forest':
        model.fit(X_train_scaled, y_train)
    y_pred_comp = model.predict(X_test_scaled)
    f1 = f1_score(y_test, y_pred_comp, average='weighted')
    comparison_table.append({'Метод': name, 'F1-weighted': f1})
    print(f"  {name}: F1 = {f1:.4f}")

df_comparison = pd.DataFrame(comparison_table).sort_values('F1-weighted', ascending=False)
print("\nИтоговое сравнение:")
print(df_comparison.to_string(index=False))
df_comparison.to_csv('model_comparison.csv', index=False)

# === 9. ГРАФИКИ ===
print("Сохранение графиков...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 9.1 Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['BENIGN', 'VPN'], yticklabels=['BENIGN', 'VPN'], ax=axes[0])
axes[0].set_title('Confusion Matrix')
axes[0].set_ylabel('True label')
axes[0].set_xlabel('Predicted label')

# 9.2 Feature Importance (топ-10)
importances = clf.feature_importances_
top_idx = np.argsort(importances)[-10:][::-1]
axes[1].barh(range(10), importances[top_idx])
axes[1].set_yticks(range(10))
axes[1].set_yticklabels([feature_cols[i] for i in top_idx], fontsize=8)
axes[1].set_title('Top-10 признаков')
axes[1].set_xlabel('Важность (Gini)')
axes[1].invert_yaxis()  # Самый важный сверху

plt.tight_layout()
plt.savefig('results.png', dpi=300, bbox_inches='tight')
print("График сохранён: results.png")

# 9.3 Важность производных признаков
new_feats = [c for c in ['io_ratio', 'iat_cv'] if c in feature_cols]
if new_feats:
    print(f"\nВажность производных признаков:")
    for feat in new_feats:
        idx = feature_cols.index(feat)
        print(f"{feat}: {importances[idx]:.4f} ({'высокая' if importances[idx] > 0.02 else 'средняя' if importances[idx] > 0.005 else 'низкая'} значимость)")

# === 10. СОХРАНЕНИЕ МОДЕЛИ ===
joblib.dump(clf, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(feature_cols, 'features.pkl') 
print("Сохранено: model.pkl, scaler.pkl, features.pkl")

print("\nРабота завершена.")