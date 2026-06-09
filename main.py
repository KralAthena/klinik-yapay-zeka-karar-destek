import pickle
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, roc_auc_score, precision_recall_curve, auc
)

CSV_FILE_PATH = "data/data.csv"
print("Veri okunuyor...")
df = pd.read_csv(CSV_FILE_PATH)

df = df.drop(columns=['id'], errors='ignore')
df = df.dropna(axis=1, how='all')

X = df.drop(columns=['diagnosis'])
y = df['diagnosis']

le = LabelEncoder()
y = le.fit_transform(y)
print("Etiketler sayısallaştırıldı: M -> 1, B -> 0")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Eğitim boyutu: {X_train.shape}, Test boyutu: {X_test.shape}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("StandardScaler kaydedildi: scaler.pkl")

print("\nPCA Analizi yapılıyor (2 Bileşen)...")
pca = PCA(n_components=2)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

with open('pca.pkl', 'wb') as f:
    pickle.dump(pca, f)
print("PCA modeli kaydedildi: pca.pkl")

plt.figure(figsize=(10, 7))
sns.scatterplot(
    x=X_train_pca[:, 0], y=X_train_pca[:, 1], hue=y_train,
    palette={0: '#1f77b4', 1: '#d62728'}, alpha=0.8, style=y_train, markers={0: 'o', 1: 'X'}
)
plt.title('Hücre Özelliklerinin PCA ile 2D İzdüşümü', fontsize=14, fontweight='bold')
plt.xlabel('Birinci Temel Bileşen (PC1)', fontsize=12)
plt.ylabel('İkinci Temel Bileşen (PC2)', fontsize=12)
plt.legend(title='Teşhis', labels=['İyi Huylu (B)', 'Kötü Huylu (M)'])
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('pca_visualization.png', dpi=300)
print("PCA Görselleştirmesi kaydedildi: pca_visualization.png")

print("\nHiperparametre Optimizasyonu başlatılıyor...")
cv_folds = KFold(n_splits=5, shuffle=True, random_state=42)

print("SVM modeli için GridSearch çalıştırılıyor...")
svm_param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.01, 0.1, 1],
    'kernel': ['rbf', 'linear']
}
svm_grid = GridSearchCV(SVC(probability=True, random_state=42), svm_param_grid, cv=cv_folds, scoring='accuracy', n_jobs=1)
svm_grid.fit(X_train_scaled, y_train)
best_svm = svm_grid.best_estimator_
print(f"En iyi SVM Parametreleri: {svm_grid.best_params_}")
print(f"SVM En İyi CV Skoru: {svm_grid.best_score_:.4f}")

print("Random Forest modeli için GridSearch çalıştırılıyor...")
rf_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10, 15],
    'min_samples_split': [2, 5, 10],
    'criterion': ['gini', 'entropy']
}
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), rf_param_grid, cv=cv_folds, scoring='accuracy', n_jobs=1)
rf_grid.fit(X_train_scaled, y_train)
best_rf = rf_grid.best_estimator_
print(f"En iyi Random Forest Parametreleri: {rf_grid.best_params_}")
print(f"Random Forest En İyi CV Skoru: {rf_grid.best_score_:.4f}")

print("Yapay Sinir Ağı (MLP) modeli eğitiliyor...")
mlp = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42, early_stopping=True)
mlp.fit(X_train_scaled, y_train)
print("MLP Yapay Sinir Ağı başarıyla eğitildi.")

print("\nVoting Classifier (Ensemble) modeli oluşturuluyor...")
ensemble_model = VotingClassifier(
    estimators=[
        ('svm', best_svm),
        ('rf', best_rf),
        ('mlp', mlp)
    ],
    voting='soft'
)
ensemble_model.fit(X_train_scaled, y_train)

svm_pred = best_svm.predict(X_test_scaled)
rf_pred = best_rf.predict(X_test_scaled)
mlp_pred = mlp.predict(X_test_scaled)
ensemble_pred = ensemble_model.predict(X_test_scaled)

svm_acc = accuracy_score(y_test, svm_pred)
rf_acc = accuracy_score(y_test, rf_pred)
mlp_acc = accuracy_score(y_test, mlp_pred)
ensemble_acc = accuracy_score(y_test, ensemble_pred)

print(f"\nTest Seti Doğruluk Oranları:")
print(f"Tuned SVM Accuracy: {svm_acc:.4f}")
print(f"Tuned Random Forest Accuracy: {rf_acc:.4f}")
print(f"Neural Network (MLP) Accuracy: {mlp_acc:.4f}")
print(f"Ensemble Model (SVM+RF+MLP) Accuracy: {ensemble_acc:.4f}")

best_model = ensemble_model
best_model_name = "Voting Classifier Ensemble (SVM+RF+MLP)"

with open('model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print(f"\nEn iyi genel model ({best_model_name}) 'model.pkl' olarak kaydedildi.")

print("\nÖzellik önem dereceleri hesaplanıyor...")
importances = best_rf.feature_importances_
indices = np.argsort(importances)[::-1]
features = X.columns

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices[:10]], y=features[indices[:10]], hue=features[indices[:10]], palette="viridis", legend=False)
plt.title('Random Forest - En Önemli 10 Hücre Özelliği', fontsize=14, fontweight='bold')
plt.xlabel('Önem Derecesi', fontsize=12)
plt.ylabel('Hücre Özelliği', fontsize=12)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300)
print("Özellik önem dereceleri grafiği kaydedildi: feature_importance.png")

print("\nROC ve PR Eğrileri hazırlanıyor...")
svm_probs = best_svm.predict_proba(X_test_scaled)[:, 1]
rf_probs = best_rf.predict_proba(X_test_scaled)[:, 1]
mlp_probs = mlp.predict_proba(X_test_scaled)[:, 1]
ensemble_probs = ensemble_model.predict_proba(X_test_scaled)[:, 1]

fpr_svm, tpr_svm, _ = roc_curve(y_test, svm_probs)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
fpr_mlp, tpr_mlp, _ = roc_curve(y_test, mlp_probs)
fpr_ens, tpr_ens, _ = roc_curve(y_test, ensemble_probs)

auc_svm = roc_auc_score(y_test, svm_probs)
auc_rf = roc_auc_score(y_test, rf_probs)
auc_mlp = roc_auc_score(y_test, mlp_probs)
auc_ens = roc_auc_score(y_test, ensemble_probs)

plt.figure(figsize=(8, 6))
plt.plot(fpr_svm, tpr_svm, label=f'Optimize SVM (AUC = {auc_svm:.4f})', color='darkorange', lw=1.2, linestyle='--')
plt.plot(fpr_rf, tpr_rf, label=f'Optimize RF (AUC = {auc_rf:.4f})', color='navy', lw=1.2, linestyle='--')
plt.plot(fpr_mlp, tpr_mlp, label=f'Sinir Ağı - MLP (AUC = {auc_mlp:.4f})', color='green', lw=1.2, linestyle=':')
plt.plot(fpr_ens, tpr_ens, label=f'Ensemble Modeli (AUC = {auc_ens:.4f})', color='red', lw=2.5)
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (Yalancı Pozitif Oranı)')
plt.ylabel('True Positive Rate (Doğru Pozitif Oranı)')
plt.title('Modellerin Karşılaştırmalı ROC Eğrisi')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.savefig('roc_curve_rf.png', dpi=300)
print("Karşılaştırmalı ROC eğrisi kaydedildi: roc_curve_rf.png")

precision_svm, recall_svm, _ = precision_recall_curve(y_test, svm_probs)
precision_rf, recall_rf, _ = precision_recall_curve(y_test, rf_probs)
precision_mlp, recall_mlp, _ = precision_recall_curve(y_test, mlp_probs)
precision_ens, recall_ens, _ = precision_recall_curve(y_test, ensemble_probs)

pr_auc_svm = auc(recall_svm, precision_svm)
pr_auc_rf = auc(recall_rf, precision_rf)
pr_auc_mlp = auc(recall_mlp, precision_mlp)
pr_auc_ens = auc(recall_ens, precision_ens)

plt.figure(figsize=(8, 6))
plt.plot(recall_svm, precision_svm, label=f'Optimize SVM (AUC = {pr_auc_svm:.4f})', color='darkorange', lw=1.2, linestyle='--')
plt.plot(recall_rf, precision_rf, label=f'Optimize RF (AUC = {pr_auc_rf:.4f})', color='navy', lw=1.2, linestyle='--')
plt.plot(recall_mlp, precision_mlp, label=f'Sinir Ağı - MLP (AUC = {pr_auc_mlp:.4f})', color='green', lw=1.2, linestyle=':')
plt.plot(recall_ens, precision_ens, label=f'Ensemble Modeli (AUC = {pr_auc_ens:.4f})', color='red', lw=2.5)
plt.xlabel('Recall (Duyarlılık)')
plt.ylabel('Precision (Kesinlik)')
plt.title('Modellerin Karşılaştırmalı Precision-Recall Eğrisi')
plt.legend(loc="lower left")
plt.grid(True, alpha=0.3)
plt.savefig('pr_curve_gb.png', dpi=300)
print("Karşılaştırmalı PR eğrisi kaydedildi: pr_curve_gb.png")

print("\nModel eğitim, optimizasyon ve analiz işlemleri başarıyla tamamlandı!")
