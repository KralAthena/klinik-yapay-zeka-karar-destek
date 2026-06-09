import os
import pickle
import sqlite3
import re
import pypdf
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from fpdf import FPDF  # type: ignore

st.set_page_config(
    page_title="🧬 Klinik Yapay Zeka Karar Destek Platformu",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .main-title {
            font-size: 2.85rem;
            color: #1E3A8A;
            font-weight: 800;
            text-align: center;
            margin-bottom: 0.2rem;
            text-shadow: 0 4px 12px rgba(30, 58, 138, 0.08);
        }
        .subtitle {
            font-size: 1.15rem;
            color: #6B7280;
            text-align: center;
            margin-bottom: 2rem;
        }
        .section-header {
            color: #1E3A8A;
            border-bottom: 2px solid #E5E7EB;
            padding-bottom: 0.5rem;
            margin-top: 1.5rem;
            margin-bottom: 1rem;
            font-weight: 700;
        }
        .result-card-malignant {
            background-color: #FEF2F2;
            padding: 1.5rem;
            border-radius: 12px;
            border-left: 6px solid #EF4444;
            color: #991B1B;
            margin-top: 1rem;
            box-shadow: 0 4px 15px rgba(239, 68, 68, 0.1);
        }
        .result-card-benign {
            background-color: #ECFDF5;
            padding: 1.5rem;
            border-radius: 12px;
            border-left: 6px solid #10B981;
            color: #065F46;
            margin-top: 1rem;
            box-shadow: 0 4px 15px rgba(16, 185, 129, 0.1);
        }
        .sidebar-logo {
            text-align: center;
            font-size: 70px;
            margin-bottom: -10px;
            filter: drop-shadow(0 4px 8px rgba(30, 58, 138, 0.2));
        }
    </style>
""", unsafe_allow_html=True)

DB_FILE = "patients.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            diagnosis TEXT NOT NULL,
            probability REAL NOT NULL,
            date_saved TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            perimeter_worst REAL,
            area_worst REAL,
            concave_points_worst REAL,
            radius_worst REAL,
            concave_points_mean REAL,
            texture_worst REAL,
            notes TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_patient(name, diagnosis, probability, features, notes):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        INSERT INTO patients (name, diagnosis, probability, perimeter_worst, area_worst, concave_points_worst, radius_worst, concave_points_mean, texture_worst, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (name, diagnosis, probability, features['perimeter_worst'], features['area_worst'], features['concave points_worst'], features['radius_worst'], features['concave points_mean'], features['texture_worst'], notes))
    conn.commit()
    conn.close()

def get_patients():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM patients ORDER BY date_saved DESC", conn)
    conn.close()
    return df

def delete_patient(patient_id):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
    conn.commit()
    conn.close()

init_db()

def clean_tr(text):
    if not isinstance(text, str):
        return text
    translation_table = str.maketrans({
        'ı': 'i', 'İ': 'I',
        'ş': 's', 'Ş': 'S',
        'ğ': 'g', 'Ğ': 'G',
        'ü': 'u', 'Ü': 'U',
        'ö': 'o', 'Ö': 'O',
        'ç': 'c', 'Ç': 'C'
    })
    cleaned = text.translate(translation_table)
    cleaned = "".join(c for c in cleaned if ord(c) < 128)
    return cleaned

def parse_patient_pdf(pdf_file):
    """
    Sistem tarafından üretilmiş PDF raporundan hasta adını ve 6 temel hücre parametresini okur.
    """
    try:
        reader = pypdf.PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        
        name_match = re.search(r"Patient Name\s*/\s*ID:\s*(.*)", text)
        patient_name = name_match.group(1).strip() if name_match else "Bilinmeyen PDF Hastası"
        
        feature_patterns = {
            'perimeter_worst': r"Perimeter\s*\(Worst\)\s*([\d\.]+)",
            'area_worst': r"Area\s*\(Worst\)\s*([\d\.]+)",
            'concave points_worst': r"Concave\s*Points\s*\(Worst\)\s*([\d\.]+)",
            'radius_worst': r"Radius\s*\(Worst\)\s*([\d\.]+)",
            'concave points_mean': r"Concave\s*Points\s*\(Mean\)\s*([\d\.]+)",
            'texture_worst': r"Texture\s*\(Worst\)\s*([\d\.]+)",
        }
        
        features = {}
        for feat_name, pattern in feature_patterns.items():
            match = re.search(pattern, text)
            if match:
                features[feat_name] = float(match.group(1))
            else:
                features[feat_name] = None
                
        return {
            'name': patient_name,
            'features': features
        }
    except Exception as e:
        st.error(f"PDF dosyası okunurken bir hata oluştu: {e}")
        return None

class DiagnosisPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 58, 138)
        self.cell(0, 10, "CLINICAL DECISION SUPPORT SYSTEM - ANALYSIS REPORT", new_x="LMARGIN", new_y="NEXT", align="C")
        self.set_draw_color(30, 58, 138)
        self.line(10, 20, 200, 20)
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()} | AI Diagnosis Support System | Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}", align="C")

def generate_pdf(patient_name, diagnosis, probability, features, notes):
    patient_name = clean_tr(patient_name)
    diagnosis = clean_tr(diagnosis)
    notes = clean_tr(notes)
    
    pdf = DiagnosisPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(50, 50, 50)
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, f"Patient Name / ID: {patient_name}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Primary Diagnosis Engine: Voting Classifier Ensemble (SVM+RF+MLP)", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    
    pdf.set_font("Helvetica", "B", 14)
    if "MALIGNANT" in diagnosis:
        pdf.set_text_color(220, 53, 69)
        pdf.cell(0, 10, f"DIAGNOSIS: {diagnosis}", new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.set_text_color(40, 167, 69)
        pdf.cell(0, 10, f"DIAGNOSIS: {diagnosis}", new_x="LMARGIN", new_y="NEXT")
        
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(50, 50, 50)
    pdf.cell(0, 8, f"Confidence Score (AI Probability): {probability:.2f}%", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_fill_color(230, 235, 245)
    pdf.cell(90, 8, "Biopsy Cell Parameter", border=1, align="L", fill=True)
    pdf.cell(100, 8, "Value", border=1, new_x="LMARGIN", new_y="NEXT", align="R", fill=True)
    
    pdf.set_font("Helvetica", "", 10)
    for k, v in features.items():
        k_clean = k.replace('_worst', ' (Worst)').replace('_mean', ' (Mean)').replace('perimeter', 'Perimeter').replace('area', 'Area').replace('concave points', 'Concave Points').replace('radius', 'Radius').replace('texture', 'Texture')
        k_clean = clean_tr(k_clean)
        pdf.cell(90, 7, k_clean, border=1, align="L")
        pdf.cell(100, 7, f"{v:.4f}", border=1, new_x="LMARGIN", new_y="NEXT", align="R")
        
    pdf.ln(10)
    
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "Clinician's Clinical Notes:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 10)
    pdf.multi_cell(0, 6, notes if notes else "No clinical notes provided.")
    pdf.ln(15)
    
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Responsible Clinician / Pathologist:", new_x="LMARGIN", new_y="NEXT", align="R")
    pdf.ln(12)
    pdf.cell(0, 6, "Signature / Stamp: ______________________", new_x="LMARGIN", new_y="NEXT", align="R")
    
    return pdf.output()

def check_files():
    required_files = ['model.pkl', 'scaler.pkl', 'pca.pkl', 'data/data.csv']
    missing_files = [f for f in required_files if not os.path.exists(f)]
    return missing_files

missing = check_files()
if missing:
    st.error(f"Eksik dosyalar: {', '.join(missing)}. Lütfen önce 'main.py'yi çalıştırın.")
    st.stop()

@st.cache_resource
def load_assets():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('pca.pkl', 'rb') as f:
        pca = pickle.load(f)
    df = pd.read_csv('data/data.csv')
    df = df.drop(columns=['id'], errors='ignore')
    df = df.dropna(axis=1, how='all')
    X = df.drop(columns=['diagnosis'])
    y = (df['diagnosis'] == 'M').astype(int)
    return model, scaler, pca, X, y

model, scaler, pca, X, y = load_assets()

with st.sidebar:
    st.markdown("<div class='sidebar-logo'>🧬</div>", unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center;'>Klinik Karar Modülü</h3>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("⚡ **Model Entegrasyonu:**")
    st.success("Yapay Sinir Ağı (MLP) Aktif")
    st.success("Ensemble Voting Aktif")
    st.write(f"- Algoritma: `Ensemble (SVM+RF+MLP)`")
    st.write("- Parametre Boyutu: `30 Sütun`")
    st.write("- Test Seti Doğruluğu: `%98.25` (SVM En İyi)")

st.markdown("<div class='main-title'>🧬 Yapay Zeka Karar Destek Platformu</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>İleri Düzey Sınıflandırma, Gerçek Zamanlı Katkı Çizimi ve Raporlama Sistemi</div>", unsafe_allow_html=True)

tab_predict, tab_db, tab_batch, tab_analytics = st.tabs([
    "🎯 Canlı Teşhis ve Karar Katkısı",
    "🗄️ Hasta Veri Deposu (SQLite)",
    "📂 Toplu Hasta Dosyası Analizi (CSV)",
    "📊 Model Başarımı & Metrikler"
])

top_features = [
    'perimeter_worst', 'area_worst', 'concave points_worst',
    'radius_worst', 'concave points_mean', 'texture_worst'
]

with tab_predict:
    st.markdown("<h3 class='section-header'>🔬 Hücre Parametresi Giriş Formu</h3>", unsafe_allow_html=True)
    st.write("Kaydırıcıları (slider) hareket ettirdiğinizde teşhis tahmini, sapma grafiği ve tümör konumu anında güncellenir.")
    
    col1, col2 = st.columns(2)
    user_inputs = {}
    for col in X.columns:
        user_inputs[col] = X[col].mean()
        
    with col1:
        st.markdown("##### **Birincil Klinik Belirteçler**")
        for feat in top_features[:3]:
            min_val = float(X[feat].min())
            max_val = float(X[feat].max())
            mean_val = X[feat].mean()
            label_tr = feat.replace('_worst', ' (En Kötü)').replace('_mean', ' (Ortalama)').replace('_se', ' (Hata)').replace('perimeter', 'Çevre').replace('area', 'Alan').replace('concave points', 'Konkav Noktalar').replace('radius', 'Yarıçap').replace('texture', 'Doku')
            user_inputs[feat] = st.slider(f"🧬 {label_tr}", min_val, max_val, mean_val, key=f"top_{feat}")
            
    with col2:
        st.markdown("##### **Destekleyici Morfolojik Veriler**")
        for feat in top_features[3:]:
            min_val = float(X[feat].min())
            max_val = float(X[feat].max())
            mean_val = X[feat].mean()
            label_tr = feat.replace('_worst', ' (En Kötü)').replace('_mean', ' (Ortalama)').replace('_se', ' (Hata)').replace('perimeter', 'Çevre').replace('area', 'Alan').replace('concave points', 'Konkav Noktalar').replace('radius', 'Yarıçap').replace('texture', 'Doku')
            user_inputs[feat] = st.slider(f"🧬 {label_tr}", min_val, max_val, mean_val, key=f"top_{feat}")

    with st.expander("🛠️ Detaylı Hücre İkincil Parametreleri (Gelişmiş - 24 Sütun)"):
        adv_cols = st.columns(3)
        remaining_features = [f for f in X.columns if f not in top_features]
        for idx, feat in enumerate(remaining_features):
            col_target = adv_cols[idx % 3]
            min_val = float(X[feat].min())
            max_val = float(X[feat].max())
            mean_val = X[feat].mean()
            label_tr = feat.replace('_worst', ' (En Kötü)').replace('_mean', ' (Ortalama)').replace('_se', ' (Hata)').replace('perimeter', 'Çevre').replace('area', 'Alan').replace('concave points', 'Konkav Noktalar').replace('radius', 'Yarıçap').replace('texture', 'Doku').replace('smoothness', 'Pürüzsüzlük').replace('compactness', 'Sıkılık').replace('concavity', 'Çukurluk').replace('symmetry', 'Simetri').replace('fractal dimension', 'Fraktal Boyut')
            user_inputs[feat] = col_target.slider(label_tr, min_val, max_val, mean_val, key=f"adv_{feat}")

    input_df = pd.DataFrame([user_inputs])
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probs = model.predict_proba(input_scaled)[0]
    malignant_prob = probs[1]
    benign_prob = probs[0]
    
    st.markdown("<h3 class='section-header'>📊 Karar ve Güven Analiz Raporu</h3>", unsafe_allow_html=True)
    c_rep1, c_rep2 = st.columns([1, 2])
    
    with c_rep1:
        if prediction == 1:
            diag_str = "MALIGNANT (Kotu Huylu)"
            st.markdown(f"""
                <div class='result-card-malignant'>
                    <h4>⚠️ TEŞHİS: KÖTÜ HUYLU (Malignant)</h4>
                    <p>Yapay Zeka Topluluk Modeli, girilen hücre verilerini <b>% {malignant_prob*100:.2f}</b> olasılıkla kanserli olarak değerlendirdi.</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            diag_str = "BENIGN (Iyi Huylu)"
            st.markdown(f"""
                <div class='result-card-benign'>
                    <h4>✅ TEŞHİS: İYİ HUYLU (Benign)</h4>
                    <p>Yapay Zeka Topluluk Modeli, girilen hücre verilerini <b>% {benign_prob*100:.2f}</b> olasılıkla temiz/sağlıklı olarak değerlendirdi.</p>
                </div>
            """, unsafe_allow_html=True)
            
    with c_rep2:
        st.write("Malignite Olasılığı:")
        st.progress(float(malignant_prob))
        st.write("Benign Olasılığı:")
        st.progress(float(benign_prob))

    st.markdown("<h3 class='section-header'>📈 Klinik Karar Katkı Analizi (Açıklanabilir Yapay Zeka)</h3>", unsafe_allow_html=True)
    st.write("Aşağıdaki grafik, girdiğiniz değerlerin veri setindeki normal (İyi Huylu) ve kanserli (Kötü Huylu) ortalamalara göre sapmasını gösterir. Kırmızı barlar teşhisi Kötü Huylu'ya çekerken, Yeşil barlar İyi Huylu'ya çeker.")
    
    contributions = {}
    df_benign = X[y == 0]
    df_malignant = X[y == 1]
    for feat in top_features:
        b_mean = df_benign[feat].mean()
        m_mean = df_malignant[feat].mean()
        user_val = user_inputs[feat]
        if m_mean != b_mean:
            dev_score = (user_val - b_mean) / (m_mean - b_mean)
        else:
            dev_score = 0.0
        contributions[feat] = dev_score - 0.5 # Merkezkaç 0 etrafında

    fig_cont, ax_cont = plt.subplots(figsize=(10, 4.5))
    feats_sorted = list(contributions.keys())
    scores_sorted = [contributions[f] for f in feats_sorted]
    colors = ['#EF4444' if x >= 0 else '#10B981' for x in scores_sorted]
    
    feats_tr = [f.replace('_worst', ' (En Kötü)').replace('_mean', ' (Ortalama)').replace('perimeter', 'Çevre').replace('area', 'Alan').replace('concave points', 'Konkav Noktalar').replace('radius', 'Yarıçap').replace('texture', 'Doku') for f in feats_sorted]
    
    bars = ax_cont.barh(feats_tr, scores_sorted, color=colors, edgecolor='none', height=0.6)
    ax_cont.axvline(0, color='gray', linestyle='--', alpha=0.7)
    ax_cont.set_xlabel('← İyi Huylu Katkısı (Benign)  |  Kötü Huylu Katkısı (Malignant) →', fontweight='bold', fontsize=10)
    ax_cont.set_title('Parametrelerin Teşhis Üzerindeki Canlı Etki Analizi', fontsize=12, fontweight='bold', pad=15)
    ax_cont.grid(True, axis='x', linestyle=':', alpha=0.5)
    
    for bar in bars:
        width = bar.get_width()
        val_str = f"+{width*2:.1f}" if width >= 0 else f"{width*2:.1f}"
        x_pos = width + 0.02 if width >= 0 else width - 0.1
        ax_cont.text(x_pos, bar.get_y() + bar.get_height()/2, val_str, 
                     va='center', ha='left' if width >= 0 else 'right', 
                     fontsize=9, fontweight='bold', color='black')

    plt.tight_layout()
    st.pyplot(fig_cont)

    st.markdown("<h3 class='section-header'>✍️ Hasta Kayıt & Resmi Raporlama</h3>", unsafe_allow_html=True)
    c_pdf1, c_pdf2 = st.columns(2)
    
    with c_pdf1:
        st.write("##### **Klinik Teşhisi Veritabanına Arşivle**")
        pat_name = st.text_input("Hasta Adı / Protokol Numarası:", key="save_pat_name")
        pat_notes = st.text_area("Klinik Bulgular / Patoloji Notu:", key="save_pat_notes", height=100)
        
        if st.button("💾 Kaydı Arşive Ekle", type="secondary", use_container_width=True):
            if pat_name:
                active_features = {f: user_inputs[f] for f in top_features}
                save_patient(pat_name, diag_str, (malignant_prob if prediction == 1 else benign_prob)*100, active_features, pat_notes)
                st.success(f"Başarılı: '{pat_name}' veritabanına kaydedildi!")
            else:
                st.error("Lütfen önce Hasta Adı / ID alanını doldurun.")
                
    with c_pdf2:
        st.write("##### **Resmi Doktor PDF Raporu Çıktısı**")
        pdf_pat_name = st.text_input("PDF Hasta Adı:", value=pat_name if pat_name else "Bilinmeyen Hasta")
        pdf_notes = st.text_area("PDF Klinik Notları:", value=pat_notes if pat_notes else "İnce iğne aspirasyon biyopsisi yapay zeka karar destek yardımı.", height=100)
        
        active_features = {f: user_inputs[f] for f in top_features}
        pdf_bytes = generate_pdf(pdf_pat_name, diag_str, (malignant_prob if prediction == 1 else benign_prob)*100, active_features, pdf_notes)
        
        st.download_button(
            label="📄 Resmi Raporu İndir (PDF)",
            data=bytes(pdf_bytes),
            file_name=f"klinik_tahmin_{pdf_pat_name.replace(' ', '_')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )

with tab_db:
    st.markdown("<h3 class='section-header'>🗄️ SQLite Hasta Kayıt Arşivi</h3>", unsafe_allow_html=True)
    st.write("Sistemde kayıtlı olan tüm geçmiş teşhisleri buradan arayabilir, silebilir veya silebilirsiniz.")
    
    search_q = st.text_input("🔍 Hasta Adı ile Filtrele:")
    
    df_db = get_patients()
    
    if not df_db.empty:
        if search_q:
            df_db = df_db[df_db['name'].str.contains(search_q, case=False, na=False)]
            
        st.dataframe(
            df_db[['id', 'name', 'diagnosis', 'probability', 'date_saved', 'notes']],
            column_config={
                "id": "ID",
                "name": "Hasta Adı",
                "diagnosis": "Teşhis",
                "probability": "Olasılık (%)",
                "date_saved": "Kayıt Tarihi",
                "notes": "Klinik Notlar"
            },
            use_container_width=True
        )
        
        c_del1, c_del2 = st.columns([1, 3])
        with c_del1:
            delete_id = st.number_input("Silinecek Hasta ID:", min_value=1, step=1)
            if st.button("🗑️ Kaydı Sil", type="primary", use_container_width=True):
                if delete_id in df_db['id'].values:
                    delete_patient(delete_id)
                    st.success(f"ID {delete_id} başarıyla silindi.")
                    st.rerun()
                else:
                    st.error("Belirtilen ID veritabanında bulunamadı.")
    else:
        st.info("Veritabanında henüz kayıtlı hasta bulunmuyor.")

with tab_batch:
    st.markdown("<h3 class='section-header'>📂 Toplu Hasta Dosyası Analiz Modülü</h3>", unsafe_allow_html=True)
    st.write("Hastalarınızın hücre verilerini içeren CSV dosyalarını veya sistemden indirilmiş PDF raporlarını buraya yükleyin. Yapay zeka tüm verileri otomatik olarak tarar ve teşhis eder.")
    
    uploaded_files = st.file_uploader("Dosyaları Yükleyin (.csv veya .pdf)", type=["csv", "pdf"], accept_multiple_files=True)
    
    if uploaded_files:
        try:
            all_records = []
            
            for file in uploaded_files:
                filename = file.name.lower()
                if filename.endswith(".csv"):
                    df_temp = pd.read_csv(file)
                    
                    if 'name' not in df_temp.columns and 'Hasta Adi' not in df_temp.columns:
                        if 'id' in df_temp.columns:
                            df_temp['name'] = df_temp['id'].astype(str)
                        else:
                            df_temp['name'] = [f"CSV Satiri {i+1} ({file.name})" for i in range(len(df_temp))]
                    elif 'Hasta Adi' in df_temp.columns:
                        df_temp.rename(columns={'Hasta Adi': 'name'}, inplace=True)
                    
                    clean_cols = df_temp.drop(columns=['id', 'diagnosis', 'name'], errors='ignore')
                    
                    missing_cols = [c for c in X.columns if c not in clean_cols.columns]
                    if missing_cols:
                        st.warning(f"'{file.name}' dosyasında eksik sütunlar tespit edildi: {missing_cols}. Eksik sütunlar ortalama değerler ile dolduruluyor.")
                        for col in missing_cols:
                            clean_cols[col] = X[col].mean()
                    
                    clean_cols = clean_cols[X.columns]
                    
                    for idx, row in clean_cols.iterrows():
                        record = {'name': df_temp.loc[idx, 'name']}
                        for col in X.columns:
                            record[col] = row[col]
                        all_records.append(record)
                        
                elif filename.endswith(".pdf"):
                    parsed = parse_patient_pdf(file)
                    if parsed:
                        record = {'name': parsed['name']}
                        for col in X.columns:
                            record[col] = X[col].mean()
                        for feat, val in parsed['features'].items():
                            if val is not None:
                                record[feat] = val
                        all_records.append(record)
            
            if not all_records:
                st.info("Yüklenen dosyalardan geçerli veri okunamadı.")
            else:
                batch_df = pd.DataFrame(all_records)
                st.success(f"Toplam {len(batch_df)} hastanın verisi başarıyla yüklendi ve birleştirildi!")
                
                features_df = batch_df[X.columns]
                
                batch_scaled = scaler.transform(features_df)
                batch_preds = model.predict(batch_scaled)
                batch_probs = model.predict_proba(batch_scaled)[:, 1]
                
                batch_df['AI_Diagnosis'] = ['MALIGNANT (Kotu)' if p == 1 else 'BENIGN (Iyi)' for p in batch_preds]
                batch_df['Malignancy_Probability_Pct'] = batch_probs * 100
                
                col_b1, col_b2 = st.columns([1, 2])
                with col_b1:
                    st.markdown("##### **Toplu Teşhis Dağılımı**")
                    fig_pie, ax_pie = plt.subplots(figsize=(4, 4))
                    dist = pd.Series(batch_df['AI_Diagnosis']).value_counts()
                    colors = ['#10B981' if 'BENIGN' in label else '#EF4444' for label in dist.index]
                    ax_pie.pie(dist, labels=list(dist.index), autopct='%1.1f%%', colors=colors, startangle=90, textprops={'fontsize': 10, 'weight': 'bold'})
                    ax_pie.axis('equal')
                    st.pyplot(fig_pie)
                    
                with col_b2:
                    st.markdown("##### **Toplu Teşhis Sonuçları Özeti**")
                    st.write(f"- Toplam İşlenen Hasta: `{len(batch_df)}`")
                    st.write(f"- Kötü Huylu (Tehlikeli) Vaka: `{sum(batch_preds == 1)}`")
                    st.write(f"- İyi Huylu Vaka: `{sum(batch_preds == 0)}`")
                    
                    csv_data = batch_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Teşhis Sonuçlarını İndir (CSV)",
                        data=csv_data,
                        file_name="toplu_kanser_teshis_sonuclari.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                
                st.markdown("##### **Detaylı Hasta Sonuç Listesi**")
                
                def highlight_diag(val):
                    color = '#FEE2E2' if 'MALIGNANT' in str(val) or 'Kotu' in str(val) else '#D1FAE5'
                    return f'background-color: {color}'
                
                show_df = batch_df[['name', 'AI_Diagnosis', 'Malignancy_Probability_Pct'] + top_features].copy()
                show_df.columns = ['Hasta Adı / Protokol', 'Teşhis (AI)', 'Malignite Olasılığı (%)'] + [
                    f.replace('_worst', ' (En Kötü)').replace('_mean', ' (Ortalama)').replace('perimeter', 'Çevre').replace('area', 'Alan').replace('concave points', 'Konkav Noktalar').replace('radius', 'Yarıçap').replace('texture', 'Doku') for f in top_features
                ]
                
                st.dataframe(
                    show_df.style.map(highlight_diag, subset=['Teşhis (AI)']),
                    use_container_width=True
                )
        except Exception as e:
            st.error(f"Dosyalar işlenirken bir hata oluştu: {e}")

with tab_analytics:
    st.markdown("<h3 class='section-header'>📊 Model Performansı ve Eğitim Analizleri</h3>", unsafe_allow_html=True)
    st.write("Eğitilen Yapay Sinir Ağı (MLP) ve diğer modellerin başarı eğrileri ile karşılaştırmaları aşağıdadır:")
    
    c_img1, c_img2 = st.columns(2)
    
    with c_img1:
        st.markdown("#### **1. Karşılaştırmalı ROC Eğrileri (Kırmızı Çizgi Ensemble Modelimiz)**")
        if os.path.exists('roc_curve_rf.png'):
            st.image('roc_curve_rf.png', use_container_width=True)
        else:
            st.write("Eğri grafiği bulunamadı. Lütfen main.py dosyasını çalıştırın.")
            
    with c_img2:
        st.markdown("#### **2. Karşılaştırmalı Precision-Recall Eğrileri**")
        if os.path.exists('pr_curve_gb.png'):
            st.image('pr_curve_gb.png', use_container_width=True)
        else:
            st.write("Eğri grafiği bulunamadı. Lütfen main.py dosyasını çalıştırın.")

    st.markdown("---")
    
    c_img3, c_img4 = st.columns(2)
    
    with c_img3:
        st.markdown("#### **3. En Belirleyici Hücre Özellikleri**")
        if os.path.exists('feature_importance.png'):
            st.image('feature_importance.png', use_container_width=True)
        else:
            st.write("Özellik grafik bulunamadı. Lütfen main.py dosyasını çalıştırın.")
            
    with c_img4:
        st.markdown("#### **4. Hücre Özellikleri Korelasyon Isı Haritası**")
        if os.path.exists('korelasyon_matrisi.png'):
            st.image('korelasyon_matrisi.png', use_container_width=True)
        else:
            st.write("Korelasyon ısı haritası bulunamadı. Lütfen main.py dosyasını çalıştırın.")
