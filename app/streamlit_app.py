"""Karar destek uygulaması: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
import streamlit as st

import config
from app import ui
from app.helpers import is_unusual, load_artifacts, score, validate_upload

st.set_page_config(page_title="Hibrit Kredi Riski ve Fraud Tespiti", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)
st.markdown(ui.header("Hibrit Kredi Riski ve Fraud Tespiti",
                      "Denetimsiz (Isolation Forest, K-Means) ve denetimli modeller, maliyete duyarlı karar eşiği"),
            unsafe_allow_html=True)
st.sidebar.markdown('<div class="side-title">Model ayarları</div>', unsafe_allow_html=True)

WARN = "Önce deneyleri çalıştırın: python -m src.run_experiments"
LABELS = {"RevolvingUtilizationOfUnsecuredLines": "Kredi kartı limit kullanım oranı",
          "age": "Yaş",
          "NumberOfTime30-59DaysPastDueNotWorse": "30-59 gün gecikme sayısı (son 2 yıl)",
          "DebtRatio": "Borç / gelir oranı",
          "MonthlyIncome": "Aylık gelir (boş bırakılabilir)",
          "NumberOfOpenCreditLinesAndLoans": "Açık kredi ve kart sayısı",
          "NumberOfTimes90DaysLate": "90+ gün gecikme sayısı",
          "NumberRealEstateLoansOrLines": "Konut kredisi sayısı",
          "NumberOfTime60-89DaysPastDueNotWorse": "60-89 gün gecikme sayısı",
          "NumberOfDependents": "Bakmakla yükümlü kişi sayısı (boş bırakılabilir)"}


@st.cache_resource
def artifacts(dataset):
    return load_artifacts(dataset)


@st.cache_resource
def model(path):
    return joblib.load(path)


def pick_model(dataset, art, key):
    options = sorted(art["models"])
    default = options.index(art["best"])
    name, variant = st.sidebar.selectbox(f"{'Kredi' if dataset == 'credit' else 'Fraud'} modeli", options, index=default,
                                         format_func=lambda o: f"{o[0]} ({o[1]})", key=key)
    return name, variant, model(art["models"][(name, variant)])


def threshold_slider(m, key):
    thr = st.slider("Karar eşiği", 0.01, 0.99, float(m["thr_cost"]), 0.01, key=key,
                    label_visibility="collapsed")
    st.caption(f"Önerilen eşikler: maliyet {m['thr_cost']:.2f} (varsayılan), F1 {m['thr_f1']:.2f}")
    return thr


tab_credit, tab_fraud, tab_cmp = st.tabs(["Kredi Başvurusu", "İşlem Analizi", "Model Karşılaştırma"])

with tab_credit:
    art = artifacts("credit")
    if art is None:
        st.warning(WARN)
    else:
        name, variant, m = pick_model("credit", art, "m_credit")
        st.markdown(ui.section("Başvuru bilgileri"), unsafe_allow_html=True)
        with st.form("credit_form"):
            c1, c2 = st.columns(2)
            vals = {}
            vals["age"] = c1.number_input(LABELS["age"], 18, 110, 40)
            vals["MonthlyIncome"] = c1.number_input(LABELS["MonthlyIncome"], 0.0, value=None, step=500.0)
            vals["DebtRatio"] = c1.number_input(LABELS["DebtRatio"], 0.0, value=0.35, step=0.05)
            vals["RevolvingUtilizationOfUnsecuredLines"] = c1.number_input(
                LABELS["RevolvingUtilizationOfUnsecuredLines"], 0.0, value=0.3, step=0.05)
            vals["NumberOfDependents"] = c1.number_input(LABELS["NumberOfDependents"], 0, 20, value=None)
            for col in ["NumberOfOpenCreditLinesAndLoans", "NumberRealEstateLoansOrLines",
                        "NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse",
                        "NumberOfTimes90DaysLate"]:
                vals[col] = c2.number_input(LABELS[col], 0, 50, 8 if col == "NumberOfOpenCreditLinesAndLoans" else 0)
            submitted = st.form_submit_button("Değerlendir", type="primary")
        st.markdown(ui.section("Karar eşiği"), unsafe_allow_html=True)
        thr = threshold_slider(m, "thr_credit")
        if submitted:
            X = pd.DataFrame([vals])[config.CREDIT_FEATURES].astype(float)
            s = score(m["pipeline"], X).iloc[0]
            reject = s["proba"] >= thr
            st.markdown(ui.section("Değerlendirme sonucu", f"Model: {name} ({variant})"), unsafe_allow_html=True)
            a, b, c = st.columns(3)
            a.metric("Temerrüt riski", f"%{100 * s['proba']:.1f}")
            b.markdown(ui.decision_card(reject, thr), unsafe_allow_html=True)
            c.metric("Anomali skoru (IF)", "—" if pd.isna(s["if_score"]) else f"{s['if_score']:.3f}",
                     help="Düşük skor = daha sıra dışı")
            if art["anomaly"] is not None and is_unusual(art["anomaly"], X)[0]:
                st.markdown(ui.notice("Olağandışı başvuru.",
                                      f"Bu başvuru eğitimdeki başvuruların %{100 - config.ANOMALY_PERCENTILE}'inden "
                                      "daha sıra dışı. Kredi kararı değişmedi; manuel inceleme önerilir."),
                            unsafe_allow_html=True)

with tab_fraud:
    art = artifacts("fraud")
    if art is None:
        st.warning(WARN)
    else:
        name, variant, m = pick_model("fraud", art, "m_fraud")
        st.markdown(ui.section("Karar eşiği"), unsafe_allow_html=True)
        thr = threshold_slider(m, "thr_fraud")
        st.markdown(ui.section("Veri"), unsafe_allow_html=True)
        src = st.radio("Veri kaynağı", ["Test setinden örnek", "CSV yükle"], horizontal=True)
        X = None
        if src == "CSV yükle":
            up = st.file_uploader("İşlem CSV'si (Time, V1..V28, Amount)", type="csv")
            if up is not None:
                try:
                    X = validate_upload(pd.read_csv(up), config.FRAUD_FEATURES)
                except ValueError as e:
                    st.error(str(e))
        elif art["test_X"] is not None:
            n = st.slider("Örnek sayısı", 100, 5000, 1000, 100)
            only_fraud = st.checkbox("Gerçek fraud işlemleri dahil et (tümü)", value=True)
            tx, tp = art["test_X"], art["test_pred"]
            sample = tx.sample(min(n, len(tx)), random_state=0)
            if only_fraud:
                sample = pd.concat([sample, tx.loc[tp.index[tp["y"] == 1]]]).drop_duplicates()
            X = sample
        if X is not None and len(X):
            s = score(m["pipeline"], X)
            flagged = X.assign(fraud_olasiligi=s["proba"], if_skoru=s["if_score"])[s["proba"] >= thr]
            if art["test_pred"] is not None and src != "CSV yükle":
                flagged = flagged.assign(gercek=art["test_pred"].loc[flagged.index, "y"])
            st.markdown(ui.section("Sonuç", f"Model: {name} ({variant})"), unsafe_allow_html=True)
            a, b, c = st.columns(3)
            a.metric("İncelenen işlem", f"{len(X):,}".replace(",", "."))
            b.metric("İşaretlenen (eşik üstü)", f"{len(flagged):,}".replace(",", "."))
            c.metric("İşaretlenme oranı", f"%{100 * len(flagged) / len(X):.2f}")
            st.dataframe(flagged.sort_values("fraud_olasiligi", ascending=False)
                         [[c for c in ["Amount", "fraud_olasiligi", "if_skoru", "gercek"] if c in flagged]],
                         width="stretch",
                         column_config={
                             "Amount": st.column_config.NumberColumn("Tutar", format="%.2f"),
                             "fraud_olasiligi": st.column_config.ProgressColumn("Fraud olasılığı", format="%.3f",
                                                                                min_value=0.0, max_value=1.0),
                             "if_skoru": st.column_config.NumberColumn("IF skoru", format="%.3f",
                                                                       help="Düşük skor = daha sıra dışı"),
                             "gercek": st.column_config.NumberColumn("Gerçek etiket", help="1 = fraud", format="%d")})

with tab_cmp:
    col_ds, col_thr = st.columns(2)
    ds = col_ds.radio("Veri seti", ["credit", "fraud"], format_func=lambda d: "Kredi" if d == "credit" else "Fraud",
                  horizontal=True)
    art = artifacts(ds)
    if art is None:
        st.warning(WARN)
    else:
        ttype = col_thr.radio("Eşik türü", ["cost", "f1"], format_func=lambda t: "Maliyet eşiği" if t == "cost" else "F1 eşiği",
                         horizontal=True)
        cols = ["model", "variant", "f1", "roc_auc", "pr_auc", "precision", "recall", "error_rate", "total_cost"]
        mt = art["metrics"]
        st.markdown(ui.section("Test seti metrikleri"), unsafe_allow_html=True)
        shown = mt[mt["threshold_type"] == ttype][cols].rename(columns=ui.METRIC_COLUMNS)
        st.dataframe(shown.style.format(precision=3), width="stretch", hide_index=True,
                     height=ui.table_height(len(shown)))
        paper_figs = [(f, cap) for f, cap in ui.PAPER_FIGURES if (ui.PAPER_FIG_DIR / f).exists()]
        if paper_figs:
            st.markdown(ui.section("Makaledeki şekiller"), unsafe_allow_html=True)
            for col, (f, cap) in zip(st.columns(len(paper_figs), gap="large"), paper_figs):
                col.image(str(ui.PAPER_FIG_DIR / f), width="stretch")
                col.caption(cap)

        dfile = config.RESULTS_DIR / f"diff_{ds}.csv"
        if dfile.exists():
            st.markdown(ui.section("Hibrit − baseline farkı (%95 bootstrap GA)"), unsafe_allow_html=True)
            diff = pd.read_csv(dfile).rename(columns=ui.DIFF_COLUMNS)
            st.dataframe(diff.style.format(precision=4), width="stretch", hide_index=True,
                         height=ui.table_height(len(diff)))
        if ds == "credit" and (config.RESULTS_DIR / "anomaly_flag_credit.csv").exists():
            st.markdown(ui.section("Olağandışı başvuru uyarısı: test setinde temerrüt oranı"), unsafe_allow_html=True)
            flag = pd.read_csv(config.RESULTS_DIR / "anomaly_flag_credit.csv")
            flag["group"] = flag["group"].map(ui.ANOMALY_GROUPS).fillna(flag["group"])
            st.dataframe(flag.rename(columns=ui.ANOMALY_COLUMNS).style.format(precision=3), width="stretch",
                         hide_index=True)
        abl_file = config.RESULTS_DIR / f"ablation_{ds}.csv"
        if abl_file.exists():
            st.markdown(ui.section("Tablo V · Denetimsiz öznitelik gruplarının ablasyonu (test PR-AUC)"),
                        unsafe_allow_html=True)
            abl = ui.ablation_table(pd.read_csv(abl_file))
            st.dataframe(abl.style.format(precision=3), width="stretch", hide_index=True)
            st.caption("+IF: yalnızca Isolation Forest skoru; +K-Means: yalnızca merkez uzaklığı ve küme; "
                       "+İkisi: hibrit varyant.")

        figs = [f for f in ["roc", "cost_threshold", "kmeans_k"] if (config.FIGURES_DIR / f"{f}_{ds}.png").exists()]
        if figs:
            with st.expander("Ek tanı grafikleri (makalede yer almaz)"):
                for c, f in zip(st.columns(len(figs)), figs):
                    c.image(str(config.FIGURES_DIR / f"{f}_{ds}.png"), caption=ui.FIGURE_NAMES.get(f, f))
