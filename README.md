#  Muafiyet Analizi Sistemi
NOT: DERSLER klasörü ilk versiyon için sadece buradakiler seçilerek tarama yapılabiliyordu. Ardından yüklenen her belge için sırasıyla üniversite ismi, ders adı, akts analizi ve haftalık program kısımları lineer analizle çekilebilecek şekilde değiştirildi.

> [!Önemli]
> 
>
> Projenin ilk sürümünde analiz işlemi yalnızca **`DERSLER`** klasöründe bulunan Bologna PDF'leri üzerinde gerçekleştiriliyordu.
>
> Daha sonraki geliştirmelerle sistem tamamen dinamik hale getirildi. Artık kullanıcı tarafından yüklenen her PDF için otomatik olarak:
> - Üniversite adı
> - Ders adı
> - AKTS bilgisi
> - Haftalık ders programı
>
> doğrusal analiz yöntemiyle tespit edilmekte ve herhangi bir üniversiteye ait Bologna ders içerikleri karşılaştırılabilmektedir.

---

Akademik ders muafiyet süreçlerini otomatikleştirmek amacıyla geliştirilen bu proje, farklı üniversitelere ait ders içeriklerini OCR ve doğal dil işleme teknikleri kullanarak analiz eder. Sistem, Bologna ders içeriklerini PDF formatından okuyarak hafta bazlı konu benzerliklerini hesaplar ve derslerin denkliği hakkında karar verir.

---

##  Proje Amacı

Üniversiteler arası yatay geçiş, dikey geçiş veya kurumlar arası geçişlerde öğrencilerin daha önce aldığı derslerin yeni üniversitedeki derslerle eşdeğer olup olmadığının belirlenmesi uzun süren manuel bir süreçtir.

Bu proje;

- Bologna PDF dosyalarını otomatik olarak okur.
- OCR ile taranmış PDF'leri metne dönüştürür.
- Ders isimlerinin benzerliğini hesaplar.
- Haftalık ders içeriklerini karşılaştırır.
- Genel içerik benzerlik oranını üretir.
- Belirlenen eşik değere göre muafiyet önerisi sunar.

---

#  Kullanılan Teknolojiler

- Python
- Streamlit
- EasyOCR
- PyMuPDF (fitz)
- RapidFuzz
- Sentence Transformers
- Scikit-Learn
- Pandas
- NumPy

---

#  Sistem Mimarisi

1. Kullanıcı iki farklı üniversiteye ait Bologna PDF dosyalarını yükler.
2. PDF içerisindeki metinler okunur.
3. Metin okunamıyorsa OCR devreye girer.
4. Ders adı benzerliği hesaplanır.
5. Haftalara göre konu başlıkları ayrıştırılır.
6. Her hafta için içerik benzerliği hesaplanır.
7. Haftalık benzerliklerden genel başarı oranı oluşturulur.
8. Ders adı ve içerik benzerliği birlikte değerlendirilir.
9. Sonuç kullanıcıya raporlanır.

---

#  Karar Mekanizması

Sistem yalnızca ders isimlerini karşılaştırmaz.

Karar verirken;

- Ders adı benzerliği
- Haftalık konu benzerlikleri
- Genel içerik benzerliği

birlikte değerlendirilmektedir.

Örneğin;

| Kriter | Değerlendirme |
|---------|---------------|
| Ders Adı Benzerliği | %92 |
| İçerik Benzerliği | %78 |
| Genel Sonuç | Kabul Edilebilir |

---

#  Benzerlik Hesaplama

Her hafta ayrı ayrı analiz edilir.

Örneğin;

| Hafta | Benzerlik |
|--------|-----------|
| 1 | %94 |
| 2 | %89 |
| 3 | %81 |
| ... | ... |
| 14 | %76 |

Ardından tüm haftaların ortalaması alınarak genel ders benzerliği hesaplanır.

---

#  Muafiyet Kararı

Sistem aşağıdaki mantığı kullanır.

- Genel içerik benzerliği **%70 ve üzerindeyse**
- Ders adı benzerliği de yeterli seviyedeyse

 Ders **Muafiyet İçin Uygun** olarak işaretlenir.

Aksi durumda ders **Muafiyet İçin Uygun Değil** olarak değerlendirilir.

> Eşik değeri (%70) sistem üzerinden değiştirilebilir.

---

#  Arayüz

## Ana Ekran

![Ana Sayfa](images/karsilastirma.png)

---

## Benzerlik Analizi

![Benzerlik](images/benzerlik_red.png)

---

## Sonuç Ekranı

![Sonuç](images/sonuc.png)

---

#  Proje Yapısı

```text
Muafiyet-Analizi/
│
├── app.py
├── requirements.txt
├── README.md
│
├── images/
│   ├── benzerlik_red.png
│   ├── karsilastirma.png
│   └── sonuc.png
│
├── utils/
├── models/
├── data/
└── pdf/
```

---

#  Kurulum

```bash
git clone https://github.com/mustafaemirata/Muafiyet-Analizi.git

cd Muafiyet-Analizi

pip install -r requirements.txt

streamlit run app.py
```

---

#  Özellikler

-  PDF Bologna içeriklerini okuma
-  OCR desteği (Taranmış PDF)
-  Haftalık konu ayrıştırma
-  İçerik benzerliği analizi
-  Ders adı benzerliği hesaplama
-  Genel benzerlik puanı oluşturma
-  Muafiyet önerisi üretme
-  Streamlit tabanlı kullanıcı arayüzü

---

#  Gelecek Çalışmalar

- Yapay zekâ destekli içerik özetleme
- LLM tabanlı anlamsal karşılaştırma
- Üniversite Bologna veri tabanına doğrudan bağlanma
- Çoklu PDF karşılaştırma desteği
- Excel/PDF raporu oluşturma
- Yönetici paneli

---

#  Geliştirici

**Mustafa Emir Ata**
---
