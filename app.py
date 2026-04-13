import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
import warnings
warnings.filterwarnings("ignore")

from PIL import Image
import anthropic

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, f1_score, r2_score, mean_absolute_error,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)
import joblib

st.set_page_config(page_title="Veri Analizi & ML Agent", page_icon="🤖", layout="wide")
st.title("🤖 Veri Analizi & ML Agent")
st.caption("CSV → EDA → AutoML (Pipeline)  |  Görsel → EDA → MobileNetV2 → Claude Analizi")

with st.sidebar:
    st.header("⚙️ Mod Seç")
    mode = st.radio("Çalışma modu", ["📊 CSV / Tablo Verisi", "🖼️ Görsel Analizi"], horizontal=False)
    st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# MOD 2 — GÖRSEL ANALİZİ
# ══════════════════════════════════════════════════════════════════════════════
if mode == "🖼️ Görsel Analizi":
    st.subheader("🖼️ Görsel Analizi")
    st.caption("PNG/JPG yükle → Görsel EDA → MobileNetV2 sınıflandırma → Claude yorumu")

    with st.sidebar:
        img_file = st.file_uploader("Görsel yükle", type=["png", "jpg", "jpeg"])
        anthropic_key = st.text_input("Anthropic API Key", type="password",
                                      help="Claude görsel yorumu için gerekli")
        run_img_btn = st.button("🚀 Analizi Başlat", type="primary", use_container_width=True)

    if img_file is None:
        st.info("👈 Sol panelden bir PNG veya JPG dosyası yükle.")
        st.stop()

    # ── Görseli yükle ────────────────────────────────────────────────────────
    img_pil = Image.open(img_file).convert("RGB")
    img_arr = np.array(img_pil)

    st.image(img_pil, caption=img_file.name, use_container_width=True)

    # ── Görsel EDA ────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("🔍 Görsel EDA")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Genişlik (px)", img_pil.width)
    m2.metric("Yükseklik (px)", img_pil.height)
    m3.metric("Kanal", img_arr.shape[2] if img_arr.ndim == 3 else 1)
    m4.metric("Format", img_file.name.split(".")[-1].upper())

    eda_tab1, eda_tab2, eda_tab3 = st.tabs(["Renk Histogramı", "Kanal Dağılımı", "Piksel İstatistikleri"])

    with eda_tab1:
        fig, ax = plt.subplots(figsize=(9, 3))
        colors = ["#e74c3c", "#27ae60", "#2980b9"]
        labels = ["Kırmızı (R)", "Yeşil (G)", "Mavi (B)"]
        for ch, (col, lbl) in enumerate(zip(colors, labels)):
            ax.hist(img_arr[:, :, ch].ravel(), bins=64, color=col,
                    alpha=0.6, label=lbl, density=True)
        ax.legend(); ax.set_xlabel("Piksel Değeri (0-255)"); ax.set_title("RGB Renk Histogramı")
        st.pyplot(fig); plt.close()

    with eda_tab2:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3))
        for ch, (col, lbl) in enumerate(zip(colors, labels)):
            axes[ch].imshow(img_arr[:, :, ch], cmap="gray")
            axes[ch].set_title(lbl); axes[ch].axis("off")
        st.pyplot(fig); plt.close()

    with eda_tab3:
        stats = {}
        for ch, lbl in enumerate(["R", "G", "B"]):
            c = img_arr[:, :, ch]
            stats[lbl] = {"Ortalama": round(c.mean(), 2), "Std": round(c.std(), 2),
                          "Min": int(c.min()), "Max": int(c.max()),
                          "Medyan": int(np.median(c))}
        st.dataframe(pd.DataFrame(stats).T)

    if not run_img_btn:
        st.stop()

    # ── MobileNetV2 Sınıflandırma ────────────────────────────────────────────
    st.divider()
    st.subheader("🧠 MobileNetV2 — ImageNet Sınıflandırması")

    @st.cache_resource
    def load_mobilenet():
        import tensorflow as tf
        from tensorflow.keras.applications import MobileNetV2
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
        model = MobileNetV2(weights="imagenet", include_top=True)
        return model, preprocess_input, decode_predictions

    with st.spinner("MobileNetV2 yükleniyor (ilk seferinde biraz sürer)..."):
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
        mn_model, preprocess_input, decode_predictions = load_mobilenet()

    # Görseli modele hazırla
    img_resized = img_pil.resize((224, 224))
    img_input   = np.expand_dims(np.array(img_resized), axis=0)
    img_input   = preprocess_input(img_input.astype("float32"))

    with st.spinner("Tahmin yapılıyor..."):
        preds   = mn_model.predict(img_input, verbose=0)
        top5    = decode_predictions(preds, top=5)[0]

    pred_df = pd.DataFrame(
        [(lbl.replace("_", " ").title(), f"{score*100:.2f}%") for _, lbl, score in top5],
        columns=["Sınıf", "Güven (%)"]
    )
    st.dataframe(pred_df, hide_index=True)

    best_label = top5[0][1].replace("_", " ")
    best_conf  = top5[0][2]

    # Güven barı
    fig, ax = plt.subplots(figsize=(8, 2.5))
    bars = ax.barh([r[1].replace("_", " ").title() for r in top5],
                   [r[2] for r in top5], color="#378ADD", edgecolor="white")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1); ax.invert_yaxis()
    ax.set_title("Top-5 Güven Skorları"); ax.set_xlabel("Güven")
    st.pyplot(fig); plt.close()

    st.success(f"🏆 En olası sınıf: **{best_label.title()}** — %{best_conf*100:.1f} güven")

    # ── Claude Görsel Yorumu ─────────────────────────────────────────────────
    st.divider()
    st.subheader("💬 Claude Görsel Yorumu")

    if not anthropic_key:
        st.warning("⚠️ Claude yorumu için sol panele Anthropic API key gir.")
    else:
        img_bytes = io.BytesIO()
        img_pil.save(img_bytes, format="JPEG")
        img_b64 = base64.standard_b64encode(img_bytes.getvalue()).decode("utf-8")

        top5_text = "\n".join(
            [f"{i+1}. {lbl.replace('_',' ').title()} (%{sc*100:.1f})"
             for i, (_, lbl, sc) in enumerate(top5)]
        )
        prompt = (
            f"Bu görseli analiz et. MobileNetV2 modeli şu tahminleri verdi:\n{top5_text}\n\n"
            "Lütfen şunları açıkla:\n"
            "1. Görselde ne görüyorsun? Genel bir tanım yap.\n"
            "2. Model tahminleri makul mu? Neden?\n"
            "3. Görselin kalitesi, aydınlatması ve kompozisyonu hakkında kısa bir yorum yap.\n"
            "Türkçe yanıt ver."
        )

        with st.spinner("Claude analiz ediyor..."):
            try:
                client = anthropic.Anthropic(api_key=anthropic_key)
                response = client.messages.create(
                    model="claude-opus-4-5",
                    max_tokens=1024,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "image",
                             "source": {"type": "base64",
                                        "media_type": "image/jpeg",
                                        "data": img_b64}},
                            {"type": "text", "text": prompt}
                        ]
                    }]
                )
                claude_text = response.content[0].text
                st.markdown(claude_text)
            except Exception as e:
                st.error(f"Claude API hatası: {e}")

    st.stop()  # Görsel modundayken CSV kodunu çalıştırma

# ══════════════════════════════════════════════════════════════════════════════
# MOD 1 — CSV / TABLO VERİSİ (mevcut akış)
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    uploaded = st.file_uploader("CSV dosyası yükle", type=["csv", "xlsx"])
    target_col = st.text_input("Hedef sütun adı (tahmin edilecek)")
    run_btn = st.button("🚀 Analizi Başlat", type="primary", use_container_width=True)

if uploaded is None:
    st.info("👈 Sol panelden bir CSV dosyası yükle ve hedef sütunu belirt.")
    st.stop()

@st.cache_data
def load_data(file):
    if file.name.endswith(".xlsx"):
        return pd.read_excel(file)
    return pd.read_csv(file)

df = load_data(uploaded)

st.subheader("📋 Veri Önizleme")
st.dataframe(df.head(10))

col1, col2, col3, col4 = st.columns(4)
col1.metric("Satır", f"{df.shape[0]:,}")
col2.metric("Sütun", df.shape[1])
col3.metric("Sayısal", len(df.select_dtypes(include=np.number).columns))
col4.metric("Eksik Hücre", int(df.isnull().sum().sum()))

if not run_btn:
    st.stop()

if not target_col or target_col not in df.columns:
    st.error(f"'{target_col}' bulunamadı. Mevcut sütunlar: {df.columns.tolist()}")
    st.stop()

# ── EDA ──────────────────────────────────────────────────────────────────────
st.divider()
st.subheader("🔍 Keşifsel Veri Analizi (EDA)")

num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

tab1, tab2, tab3, tab4 = st.tabs(["Eksik Veri", "İstatistikler", "Dağılımlar", "Korelasyon"])

with tab1:
    miss = df.isnull().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    miss_df = pd.DataFrame({"Eksik Sayı": miss, "Eksik %": miss_pct})
    miss_df = miss_df[miss_df["Eksik Sayı"] > 0].sort_values("Eksik %", ascending=False)
    if miss_df.empty:
        st.success("✔ Eksik veri yok!")
    else:
        st.warning(f"{len(miss_df)} sütunda eksik veri var.")
        st.dataframe(miss_df)

with tab2:
    if num_cols:
        st.dataframe(df[num_cols].describe().T.round(3))

with tab3:
    if num_cols:
        sel = st.selectbox("Sütun seç", num_cols)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.hist(df[sel].dropna(), bins=30, color="#378ADD", edgecolor="white", alpha=0.85)
        ax.set_title(sel)
        st.pyplot(fig)
        plt.close()

with tab4:
    if len(num_cols) > 1:
        corr = df[num_cols].corr()
        fig, ax = plt.subplots(figsize=(8, 6))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    mask=mask, vmin=-1, vmax=1, ax=ax, linewidths=.5)
        ax.set_title("Korelasyon Matrisi")
        st.pyplot(fig)
        plt.close()
    else:
        st.info("Korelasyon için en az 2 sayısal sütun gerekli.")

# ── Görev tipi & hedef encode ─────────────────────────────────────────────────
st.divider()
st.subheader("⚙️ Veri Ön İşleme & Pipeline")

df_work = df.copy()

# Hedef sütunu ayır
y_raw = df_work.pop(target_col)

n_unique = y_raw.nunique()
is_numeric_target = pd.api.types.is_numeric_dtype(y_raw)
IS_CLF = not (is_numeric_target and n_unique > 15)
task = "Sınıflandırma" if IS_CLF else "Regresyon"

le_target = LabelEncoder()
if IS_CLF:
    y = pd.Series(le_target.fit_transform(y_raw.astype(str)), name=target_col)
else:
    y = y_raw.reset_index(drop=True)

X = df_work.reset_index(drop=True)

# Özellik listelerini pipeline'a göre ayır
feat_num = X.select_dtypes(include=np.number).columns.tolist()
feat_cat = X.select_dtypes(exclude=np.number).columns.tolist()

# ── Preprocessor (ColumnTransformer) ─────────────────────────────────────────
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, feat_num),
        ("cat", categorical_transformer, feat_cat),
    ],
    remainder="drop",
)

# ── Train / Test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with st.status("Pipeline oluşturuluyor...", expanded=True) as status:
    st.write(f"Görev tipi: **{task}** ({n_unique} benzersiz hedef değer)")
    st.write(f"Sayısal özellikler ({len(feat_num)}): {feat_num}")
    st.write(f"Kategorik özellikler ({len(feat_cat)}): {feat_cat}")
    st.write(f"Eğitim: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
    status.update(label="✔ Pipeline hazır!", state="complete")

st.success(f"Eğitim: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,} | {X.shape[1]} özellik")

# ── AutoML — Pipeline'lı modeller ─────────────────────────────────────────────
st.divider()
st.subheader("🤖 AutoML — Model Karşılaştırması (Pipeline)")

if IS_CLF:
    base_models = {
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=150, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    }
else:
    base_models = {
        "Random Forest":     RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, random_state=42),
        "Ridge Regression":  Ridge(alpha=1.0),
    }

# Her model için tam bir sklearn Pipeline oluştur
pipelines = {
    name: Pipeline([("preprocessor", preprocessor), ("model", clf)])
    for name, clf in base_models.items()
}

results = []
best_score = 0 if IS_CLF else -1e9
best_name, best_pipeline = None, None

progress = st.progress(0, text="Modeller deneniyor...")
for i, (name, pipe) in enumerate(pipelines.items()):
    progress.progress((i + 1) / len(pipelines), text=f"Deneniyor: {name}")
    try:
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        if IS_CLF:
            acc = round(accuracy_score(y_test, preds) * 100, 2)
            f1  = round(f1_score(y_test, preds, average="weighted") * 100, 2)
            results.append({"Model": name, "Doğruluk (%)": acc, "F1 Skoru (%)": f1})
            if acc > best_score:
                best_score, best_name, best_pipeline = acc, name, pipe
        else:
            r2  = round(r2_score(y_test, preds), 4)
            mae = round(mean_absolute_error(y_test, preds), 4)
            results.append({"Model": name, "R² Skoru": r2, "MAE": mae})
            if r2 > best_score:
                best_score, best_name, best_pipeline = r2, name, pipe
    except Exception as e:
        st.warning(f"{name} hatası: {e}")

progress.empty()

if not results:
    st.error("Hiçbir model çalışmadı. Verinizi kontrol edin.")
    st.stop()

st.dataframe(pd.DataFrame(results), hide_index=True)
st.success(f"🏆 En iyi model: **{best_name}**")

# ── Sonuç Grafikleri ──────────────────────────────────────────────────────────
st.divider()
st.subheader("📊 Sonuç Grafikleri")

preds = best_pipeline.predict(X_test)
col_a, col_b = st.columns(2)

with col_a:
    if IS_CLF:
        cm = confusion_matrix(y_test, preds)
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(cm).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Confusion Matrix — {best_name}")
        st.pyplot(fig); plt.close()
    else:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_test, preds, alpha=0.5, color="#378ADD",
                   edgecolors="white", linewidth=0.5)
        mn = min(float(y_test.min()), float(preds.min()))
        mx = max(float(y_test.max()), float(preds.max()))
        ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5)
        ax.set_xlabel("Gerçek"); ax.set_ylabel("Tahmin")
        ax.set_title(f"Gerçek vs Tahmin — {best_name}")
        st.pyplot(fig); plt.close()

with col_b:
    # Pipeline içinden modeli çek
    inner_model = best_pipeline.named_steps["model"]
    feature_names = feat_num + feat_cat   # ColumnTransformer çıkış sırası
    if hasattr(inner_model, "feature_importances_"):
        imp = pd.Series(inner_model.feature_importances_,
                        index=feature_names[:len(inner_model.feature_importances_)]
                        ).sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(5, 4))
        imp.plot(kind="barh", color="#639922", edgecolor="white", ax=ax)
        ax.invert_yaxis(); ax.set_title("Özellik Önemleri")
        st.pyplot(fig); plt.close()

if IS_CLF:
    st.text(classification_report(y_test, preds))

# ── Model İndir (tam pipeline) ────────────────────────────────────────────────
st.divider()
st.subheader("💾 Pipeline'ı İndir")
st.caption("İndirilen .pkl dosyası preprocessor + model adımlarını birlikte içerir. "
           "Yeni veriye doğrudan `pipeline.predict(X_new)` ile tahmin yapabilirsiniz.")

buf = io.BytesIO()
joblib.dump(best_pipeline, buf)
buf.seek(0)
st.download_button(
    label=f"⬇️ {best_name} pipeline'ını indir (.pkl)",
    data=buf,
    file_name=f"pipeline_{best_name.replace(' ', '_')}.pkl",
    mime="application/octet-stream",
)
