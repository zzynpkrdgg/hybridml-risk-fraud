# Tasarım: Hibrit Denetimsiz+Denetimli Öğrenme ile Kredi Riski ve Fraud Tespiti

Tarih: 2026-12-07 · Teslim: 2026-12-21 · Durum: Onaylandı (zeynep)

## 1. Amaç ve neden

Makine öğrenmesi dersi projesi: ML algoritmalarıyla bir uygulama geliştirmek ve uygulama hakkında IEEE formatında makale yazmak. Konu onaylı ve değiştirilemez ("Finansal İşlemlerde Makine Öğrenmesi Algoritmaları Kullanılarak Kredi Risk Analizi ve Anomali/Dolandırıcılık Tespiti Uygulaması"). Hoca "daha yeni ve özgün değeri olan bir çalışma" istedi. Bu yüzden başlık ve algoritma listesi korunur, projeye ölçülebilir bir **katkı** eklenir:

> Denetimsiz modellerin (Isolation Forest, K-Means) çıktıları denetimli modellere öznitelik olarak verildiğinde ve karar eşiği finansal maliyete göre seçildiğinde, kredi riski ve fraud tespitinde başarım ve maliyet ne kadar iyileşir?

## 2. Hedefler, kapsam dışı, başarısızlık ölçütleri

**Hedefler**
- İki veri setinde aynı hibrit yöntemin uygulanması ve normal (baseline) modellerle karşılaştırılması.
- Ablasyon ile hangi hibrit bileşenin ne kattığının gösterilmesi.
- Maliyete duyarlı eşik seçimi ve toplam maliyetin raporlanması.
- Streamlit karar destek uygulaması.
- IEEE formatında makale (İngilizce; hoca Türkçe isterse değişir).

**Kapsam dışı**
- Gerçek zamanlı akış sistemi, veritabanı, kullanıcı girişi, canlıya alma.
- Derin öğrenme modelleri (MLP dışında), zamana bağlı kayma analizi, SHAP/karşı-olgusal açıklamalar.

**Başarısızlık sayılır (teknik olarak çalışsa bile)**
- Veri sızıntısı: hibrit öznitelikler veya ölçekleyici test verisiyle öğrenilirse sonuçlar geçersizdir.
- Sadece doğruluk (accuracy) raporlamak: %0,17 fraud oranında anlamsızdır.
- Hibrit katkının tablo/şekil ile net gösterilmemesi.

## 3. Kısıtlar
- 14 gün; kullanıcının token bütçesi sınırlı, kapsam sıkı.
- Python. Kütüphaneler: pandas, numpy, scikit-learn, xgboost, lightgbm, optuna, streamlit, matplotlib, joblib.
- Tüm deney tekrarlanabilir olmalı (sabit `random_state=42`).

## 4. Yaklaşımlar (değerlendirilen)

| Yaklaşım | Artı | Eksi | Karar |
|---|---|---|---|
| **Hibrit model + maliyet eşiği** | Denetimsiz ve denetimli kısımları tek katkıda birleştirir, ölçülebilir | Sızıntıya dikkat gerekir | **Seçildi** |
| Açıklanabilirlik (SHAP, karşı-olgusal) | Güncel, düzenleyici bağlamı var | Ölçülebilir iyileşme göstermek zor | Elendi |
| Zamana bağlı kayma | Akademik olarak güçlü | Zaman damgalı veri gerekir, kredi tarafında yok | Elendi |

Veri seti seçenekleri: (1) Give Me Some Credit + ULB **seçildi**; (2) German Credit + ULB, 1000 satır çok küçük; (3) tek veri seti (IEEE-CIS), kredi tarafı başlıktan düşer.

Mimari: deney kodu ayrı Python modülleri, çıktıları (modeller, tablolar, şekiller) diske yazar; Streamlit bu dosyaları okur. Notebook ya da uygulama içinde eğitim, tekrar çalıştırmayı ve makale tablosu üretmeyi zorlaştırdığı için elendi.

## 5. Veri
- **Kredi:** Give Me Some Credit (Kaggle, `cs-training.csv`), ~150.000 satır, hedef `SeriousDlqin2yrs` (~%6,7 pozitif). 10 öznitelik.
- **Fraud:** Credit Card Fraud Detection, ULB (Kaggle `creditcard.csv`; OpenML id 1597 ayna olarak), 284.807 işlem, hedef `Class` (%0,17 pozitif). Öznitelikler: `Time`, `Amount`, PCA ile anonimleştirilmiş `V1`–`V28`.
- Bölme: tabakalı %60 eğitim / %20 doğrulama / %20 test. Test seti sadece en sonda bir kez kullanılır.

## 6. Yöntem

**Ön işleme (sadece eğitim verisiyle `fit`)**
- Kredi: `MonthlyIncome` ve `NumberOfDependents` eksiklerini medyanla doldur; gecikme sütunlarındaki 96/98 kodlarını ve uç değerleri %99 persentilde kırp; `RevolvingUtilizationOfUnsecuredLines` kırp.
- Fraud: `Amount` için log1p; `Time` saat-of-gün özniteliğine dönüştürülebilir (builder kararı).
- `StandardScaler`.
- Öznitelik seçimi: karşılıklı bilgi (mutual information) ile sıralama; kredi verisinde az öznitelik olduğundan seçim raporlanır ama tümü tutulabilir (builder kararı, makalede belirtilir).

**Hibrit öznitelikler (`HybridFeatureGenerator`, sklearn transformer)**
- Isolation Forest anomali skoru (`score_samples`).
- K-Means: en yakın merkeze uzaklık + küme numarası (one-hot). `k` dirsek yöntemi/siluet skoru ile seçilir (2–10).
- Sadece eğitim verisi ile `fit`, doğrulama/test'e `transform`. Pipeline içinde olduğundan çapraz doğrulamada her katta yeniden öğrenilir.
- Denetimsiz modeller ayrıca tek başına da değerlendirilir (IF skorunu doğrudan sınıflandırıcı gibi kullanıp ROC/PR-AUC).

**Denetimli modeller (8):** Lojistik Regresyon, KNN, SVM, Karar Ağacı, Random Forest, XGBoost, LightGBM, MLP. (Gradient Boosting için hem XGBoost hem LightGBM; toplam 8 sınıflandırıcı.)
- Dengesizlik: `class_weight="balanced"` / `scale_pos_weight`. KNN ve MLP için sınıf ağırlığı desteklenmediğinden eğitim verisinde rastgele alt örnekleme (builder kararı, makalede belirtilir).
- SVM ve KNN büyük veride yavaş: eğitim verisinden tabakalı alt örneklem (ör. 20.000 satır, tüm pozitifler korunur) ile eğitilir.

**Deney matrisi:** 8 model × {baseline, hibrit} × 2 veri seti = 32 koşu.
**Ablasyon (en iyi 2 model üzerinde):** baseline / +IF / +K-Means / +ikisi.

**Hiperparametre optimizasyonu:** Optuna, tabakalı 3 katlı CV, amaç PR-AUC; model başına deneme sayısı sınırlı (ör. 20–30, yavaş modellerde daha az). Zaman sınırı `timeout` ile.

**Eşik seçimi**
- F1'i maksimize eden eşik (doğrulama setinde).
- Maliyet eşiği: maliyet = C_FN·FN + C_FP·FP. Fraud: C_FN = işlem tutarı (veya sabit ortalama), C_FP = sabit inceleme maliyeti (ör. 5 birim). Kredi: C_FN = 5, C_FP = 1 (literatürdeki yaygın oran). Değerler yapılandırmada; makalede gerekçelendirilir.

**Metrikler (test seti):** F1, ROC-AUC, PR-AUC, Kesinlik, Duyarlılık, Hata Oranı, toplam maliyet. Belirsizlik: 1000 tekrarlı bootstrap ile %95 güven aralığı; baseline ve hibrit farkı için eşleştirilmiş bootstrap.

## 7. Çıktılar
- `results/metrics_<dataset>.csv` ve LaTeX tabloları.
- Şekiller: ROC ve PR eğrileri, maliyet-eşik eğrisi, K-Means dirsek/siluet, ablasyon çubuk grafiği.
- `models/<dataset>_<model>_<variant>.joblib` (pipeline'ın tamamı: ön işleme + hibrit + model).

## 8. Uygulama (Streamlit)
Üç sekme:
1. **Kredi Başvurusu:** 10 öznitelik için form → risk olasılığı, ONAY/RET kararı, anomali skoru, eşik kaydırıcısı (F1 eşiği ve maliyet eşiği işaretli). **Olağandışı başvuru uyarısı:** başvurunun anomali skoru, kredi eğitim verisindeki skorların en anormal %2'lik dilimindeyse risk sonucunun yanında "Olağandışı başvuru: diğer başvurulara benzemiyor, manuel inceleme önerilir" uyarısı çıkar. Uyarı ONAY/RET kararını değiştirmez, ek sinyaldir. Skor, seçilen modelden bağımsız olarak ayrı kaydedilmiş bir Isolation Forest'tan (kredi ön işleme + IF, sadece eğitim verisiyle) gelir; böylece baseline model seçiliyken de çalışır. %2 seçimi: %1 kredi verisinde çok az başvuruyu işaretler, %5 uyarıyı sıradanlaştırır (kullanıcı onayıyla eşik Claude'a bırakıldı).
2. **İşlem Analizi:** test setinden işlem seçme veya CSV yükleme → fraud olasılığı, IF skoru, işaretlenen işlemler tablosu.
3. **Model Karşılaştırma:** baseline/hibrit metrik tablosu, ROC/PR eğrileri, maliyet-eşik grafiği (kayıtlı sonuçlardan okunur).
Model seçimi kenar çubuğundan (varsayılan: en iyi hibrit model). Uygulama eğitim yapmaz.

## 9. Makale (IEEE)
Çerçeve: "Fraud tespitinde kullanılan anomali tespiti, kredi riskine ek sinyal olarak taşındı; aynı hibrit yapının iki farklı riskte de işe yaradığı gösterildi." İki problem tek modelde birleştirilmiş gibi yazılmaz. Olağandışı başvuru uyarısı Application bölümünde bu taşımanın somut örneği olarak gösterilir; makalede ayrıca test setinde işaretlenen başvuruların temerrüt oranı, genel orana kıyasla raporlanır.

Bölümler: Abstract, Introduction (katkı listesi), Related Work, Datasets, Methodology (hibrit şema şekli), Experimental Setup, Results (ana tablo, ablasyon, maliyet), Application (ekran görüntüleri), Discussion & Limitations (ULB anonim öznitelikleri, alt örnekleme), Conclusion. Kullanıcı IEEE şablonunu 17 Aralık'a kadar paylaşır.

## 10. Takvim
- 7–9 Ara: veri, ön işleme, hibrit öznitelikler, testler
- 10–13 Ara: eğitim, Optuna, ablasyon, bootstrap, şekiller
- 14–16 Ara: Streamlit
- 17–20 Ara: makale
- 21 Ara: teslim

## 11. Builder'a bırakılanlar
Klasör düzeni, Optuna arama uzayları, K-Means `k` değeri, alt örneklem boyutu, `Time` dönüşümü, görsel stil. Bu kararlar makalenin "Experimental Setup" bölümüne yazılır.
