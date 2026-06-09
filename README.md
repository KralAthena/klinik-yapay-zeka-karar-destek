# 🧬 Klinik Yapay Zeka Karar Destek Platformu

> Kanser teşhisi ve hasta veri analizi için geliştirilmiş, makine öğrenmesi tabanlı interaktif karar destek sistemi.

[![Python Version](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Database](https://img.shields.io/badge/Database-SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML%20Engine-Scikit--Learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

---

## 🌟 Temel Modüller ve Özellikler

### 🎯 1. Canlı Teşhis ve Karar Katkısı (XAI)
* **Gerçek Zamanlı Tahmin:** Hücre parametreleri kaydırıcılarla (sliders) değiştirildiği anda Ensemble model teşhis sonucunu ve güven skorunu anında günceller.
* **Açıklanabilir Yapay Zeka (XAI):** Girdi parametrelerinin veri setindeki iyi huylu ve kötü huylu vakaların ortalamalarına göre sapmasını görselleştirerek karara katkı analizi sunar.

### 📂 2. Toplu Hasta Dosyası Analiz Modülü
* **Çoklu CSV & PDF Yükleme:** Birden fazla CSV dosyasını ya da sistem tarafından üretilmiş resmi PDF raporlarını sisteme yükleyerek toplu teşhis çalıştırabilirsiniz.
* **PDF'den Veri Ayıklama:** Sistemden indirilen PDF raporları, metin madenciliği teknikleriyle okunarak biyopsi parametreleri otomatik olarak veri çerçevesine dönüştürülür.
* **Toplu Rapor Çıktısı:** İşlenen tüm hastaların teşhis sonuçları tek bir tıklama ile birleştirilmiş CSV dosyası olarak indirilebilir.

### 🗄️ 3. Hasta Veri Deposu (SQLite)
* **Yerel Arşivleme:** Canlı arayüzde yapılan teşhisler, doktor notları ve biyopsi değerleriyle birlikte SQLite veritabanına kaydedilir.
* **Arama ve Yönetim:** Kayıtlı hastalar arasında isimle hızlı filtreleme yapılabilir ve eski kayıtlar sistemden silinebilir.

### 📄 4. Resmi Doktor Raporlama Sistemi
* **PDF Rapor Çıktısı:** Teşhis sonucu, AI güven skoru, biyopsi parametre tablosu ve doktorun klinik notlarını içeren profesyonel, imzaya hazır PDF belgeleri üretilir.

---

## 🔬 Teşhiste Kullanılan Temel Hücre Özellikleri

Platform, hücre morfolojisine ait 30 farklı parametreyi işler. Karar vermede en etkili olan **6 birincil klinik belirteç** aşağıda açıklanmıştır:

| Hücre Özelliği | Teknik Karşılığı | Klinik Açıklaması |
| :--- | :--- | :--- |
| **Çevre (En Kötü)** | `perimeter_worst` | Hücre çekirdeğinin en büyük çevre ölçümü. |
| **Alan (En Kötü)** | `area_worst` | Hücre çekirdeğinin en büyük yüzey alanı. |
| **Konkav Noktalar (En Kötü)** | `concave points_worst` | Çekirdek sınırındaki girinti sayısının en yüksek değeri. |
| **Yarıçap (En Kötü)** | `radius_worst` | Çekirdeğin merkezinden dış sınıra olan en uzak mesafe. |
| **Konkav Noktalar (Ortalama)** | `concave points_mean` | Çekirdek çeperindeki girintili bölgelerin ortalama yoğunluğu. |
| **Doku (En Kötü)** | `texture_worst` | Hücre çeperinin en yüksek pürüzlülük/dalgalanma değeri. |

---

## 📈 Yapay Zeka Modeli ve Analiz Metrikleri

Sistem, maksimum doğruluk elde etmek amacıyla üç güçlü algoritmanın birleşiminden oluşan bir **Voting Ensemble (Topluluk)** modeli kullanır:
1. **Destek Vektör Makineleri (SVM):** Hiperparametreleri `GridSearchCV` ile optimize edilmiş sınır belirleyici.
2. **Rastgele Orman (Random Forest):** Aşırı öğrenmeyi engelleyen ağaç tabanlı sınıflandırıcı.
3. **Yapay Sinir Ağı (MLP):** Çok katmanlı algılayıcı mimarisi.

### 1. Hücre Özelliklerinin PCA 2D İzdüşümü
30 boyutlu hücre veri kümesi, 2 boyuta (PC1 ve PC2) indirgenerek tümör yapılarının uzaydaki dağılımı görselleştirilmiştir.

![PCA Görselleştirmesi](pca_visualization.png)

### 2. Random Forest Karar Ağırlıkları
Teşhise etki eden en önemli 10 özelliğin dağılım grafiği:

![Özellik Önem Dereceleri](feature_importance.png)

### 3. Modellerin Performans Eğrileri (ROC & Precision-Recall)

| ROC Eğrisi (Alan Altındaki Değer - AUC) | Precision-Recall Eğrisi (Duyarlılık & Kesinlik) |
| :---: | :---: |
| ![ROC Curve](roc_curve_rf.png) | ![PR Curve](pr_curve_gb.png) |

---

## 🚀 Kurulum ve Çalıştırma

### 1. Kütüphane Bağımlılıkları
Sistemin çalışması için gerekli Python paketlerini yükleyin:
```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn fpdf pypdf
```

### 2. Model Eğitimi & Grafiklerin Üretilmesi
Model eğitim sürecini tetiklemek, hiperparametre optimizasyonunu gerçekleştirmek ve grafik çıktılarını almak için:
```bash
python main.py
```

### 3. Web Arayüzünü Başlatma
Streamlit arayüzünü yerel makinenizde çalıştırmak için:
```bash
streamlit run app.py
```

---

## 📁 Proje Dizin Yapısı

* 📄 `app.py`: Streamlit web arayüzü, SQLite veritabanı entegrasyonu ve PDF okuma/yazma modülleri.
* 📄 `main.py`: Veri seti ön işleme, model eğitimi (SVM, RF, MLP), Ensemble optimizasyonu ve performans analiz grafikleri.
* 🗄️ `patients.db`: Hasta veritabanı kayıt dosyası.
* 📁 `data/data.csv`: Wisconsin Breast Cancer veri kümesi.
* 📂 `.gemini/`: Geliştirici ortam dosyaları.
