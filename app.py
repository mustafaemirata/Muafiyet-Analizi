"""Ders Muafiyet Karşılaştırma - Streamlit uygulaması.

Kullanıcı iki PDF yükler: kendi kurumundaki (Çankırı Karatekin Üniversitesi)
dersin bilgi formu ve karşı kurumun bilgi formu. Sistemde önceden hazır
dosya bulunmaz; her karşılaştırma tamamen yüklenen dosyalar üzerinden yapılır.

İki aşamalı, buton tetiklemeli bir akış var (metin kutusuna Enter basma
gerekliliği yok — herhangi bir butona tıklamak zaten alanı otomatik onaylar):

1. "Başla" butonu: dosyalar + karşı kurum adı girildikten sonra tıklanır;
   PDF'ler okunur (gerekirse OCR ile) ve ders adı + AKTS çıkarılıp gösterilir
   (çıkarılamazsa elle girilebilir).
2. "Analize Başla" butonu: ders adı + AKTS bilgisi hazır olunca görünür;
   tıklanınca sırayla ders adı benzerliği, AKTS uygunluk kontrolü (uygun
   değilse haftalık analiz hiç çalıştırılmadan reddedilir), haftalık içerik
   ve hafta sırasından bağımsız genel kapsam benzerliği hesaplanır. Bu
   adımlar çalışırken st.status ile ilerleme kullanıcıya gösterilir.
"""
import pandas as pd
import altair as alt
import streamlit as st

from course_parser import extract_ects, extract_course_name, extract_weekly_block, extract_weekly_content
from institutions import HOME_INSTITUTION
from pdf_utils import extract_text
from table_parser import extract_course_name_from_table, extract_weekly_table
from similarity import (
    NAME_WARNING_THRESHOLD,
    compare_blocks,
    compare_names,
    compare_weeks,
    overall_scope_similarity,
)

THRESHOLD = 70.0

MUTED_COLOR = "#898781"

#başlık
st.set_page_config(page_title="Ders Muafiyet Karşılaştırma", page_icon="🎓", layout="wide")
st.title(" Ders Muafiyet Karşılaştırma")


@st.cache_data(show_spinner=False)
def cached_extract_text(pdf_bytes: bytes):
    return extract_text(pdf_bytes)


@st.cache_data(show_spinner=False)
def cached_weekly_table(pdf_bytes: bytes):
    return extract_weekly_table(pdf_bytes)


@st.cache_data(show_spinner=False)
def cached_course_name_table(pdf_bytes: bytes):
    return extract_course_name_from_table(pdf_bytes)


@st.cache_data(show_spinner=False)
def cached_compare_weeks(weeks_a: dict, weeks_b: dict):
    return compare_weeks(weeks_a, weeks_b)


@st.cache_data(show_spinner=False)
def cached_overall_scope(texts_a: tuple, texts_b: tuple):
    return overall_scope_similarity(list(texts_a), list(texts_b))


@st.cache_data(show_spinner=False)
def cached_compare_blocks(block_a: tuple, block_b: tuple):
    return compare_blocks(list(block_a), list(block_b))


#dashboard
def render_score_dashboard(df: pd.DataFrame, x_field: str, x_title: str) -> None:
    """Skor dağılımı için istatistik kutuları + eşik çizgili çubuk grafik."""
    scores = df["Benzerlik (%)"]

    stat_cols = st.columns(4)
    stat_cols[0].metric("Ortalama", f"%{scores.mean():.1f}")
    stat_cols[1].metric("En Yüksek", f"%{scores.max():.1f}")
    stat_cols[2].metric("En Düşük", f"%{scores.min():.1f}")
    stat_cols[3].metric(
        f"Eşik Üstü (≥%{THRESHOLD:.0f})", f"{int((scores >= THRESHOLD).sum())} / {len(scores)}"
    )

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(f"{x_field}:O", title=x_title, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Benzerlik (%):Q", title="Benzerlik (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color(
                "Benzerlik (%):Q",
                title="Benzerlik (%)",
                scale=alt.Scale(scheme="redyellowgreen", domain=[0, 100]),
                legend=alt.Legend(
                    title=None, orient="right", gradientLength=120, gradientThickness=10
                ),
            ),
            tooltip=[alt.Tooltip(f"{x_field}:O", title=x_title), alt.Tooltip("Benzerlik (%):Q", title="Benzerlik (%)", format=".1f")],
        )
    )
    threshold_rule = (
        alt.Chart(pd.DataFrame({"y": [THRESHOLD]}))
        .mark_rule(strokeDash=[4, 4], color=MUTED_COLOR)
        .encode(y="y:Q")
    )
    st.altair_chart((bars + threshold_rule).properties(height=280), use_container_width=True)


#içerik ekranı
with st.form("stage1_form", border=False):
    ders_adi = st.text_input("Ders Adı (opsiyonel, sadece başlıklarda görünür)")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Kurumunuzdaki Ders")
        st.markdown(f"### {HOME_INSTITUTION}")
        home_file = st.file_uploader(
            "Kurumunuzdaki dersin bilgi formu (PDF)", type="pdf", key="home_pdf"
        )
    with col2:
        st.subheader("Karşı Kurumdan Alınacak Ders")
        other_name = st.text_input("Karşı Kurumun Adı", key="other_name_manual")
        other_file = st.file_uploader(
            "Karşı kurumun ders bilgi formu (PDF)", type="pdf", key="other_pdf"
        )

    begin_clicked = st.form_submit_button("Başla", type="primary")

if begin_clicked:
    if not (home_file and other_file and other_name):
        st.warning("Devam etmek için her iki dersin bilgi formunu (PDF) yükleyip karşı kurumun adını girmelisiniz.")
        st.stop()
    st.session_state["stage1_inputs"] = {
        "home_bytes": home_file.getvalue(),
        "other_bytes": other_file.getvalue(),
        "other_name": other_name,
        "ders_adi": ders_adi,
    }
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("analysis_fingerprint", None)

stage1 = st.session_state.get("stage1_inputs")
if stage1 is None:
    st.info("Bilgileri doldurup **Başla** butonuna tıklayın.")
    st.stop()

home_bytes = stage1["home_bytes"]
other_bytes = stage1["other_bytes"]
other_name = stage1["other_name"]
ders_adi = stage1["ders_adi"]

st.divider()

with st.spinner("PDF'ler okunuyor (gerekirse OCR ile)..."):
    text_a, method_a = cached_extract_text(home_bytes)
    text_b, method_b = cached_extract_text(other_bytes)

for name, method in ((HOME_INSTITUTION, method_a), (other_name, method_b)):
    if method == "ocr":
        st.info(f"'{name}' dersi için metin katmanı güvenilmez bulundu, OCR kullanıldı.")
    elif method == "repaired":
        st.info(f"'{name}' dersinin PDF'inde bozuk font kodlaması tespit edildi ve onarıldı.")


course_name_a = cached_course_name_table(home_bytes) or extract_course_name(text_a)
course_name_b = cached_course_name_table(other_bytes) or extract_course_name(text_b)

st.subheader("Ders Adı")
name_col1, name_col2 = st.columns(2)
with name_col1:
    if not course_name_a:
        course_name_a = st.text_input(
            f"{HOME_INSTITUTION} - ders adı bulunamadı, elle girin", key="name_a_manual"
        )
    else:
        st.metric(HOME_INSTITUTION, course_name_a)
with name_col2:
    if not course_name_b:
        course_name_b = st.text_input(
            f"{other_name} - ders adı bulunamadı, elle girin", key="name_b_manual"
        )
    else:
        st.metric(other_name, course_name_b)

#akts uygunluğu

ects_a = extract_ects(text_a)
ects_b = extract_ects(text_b)

st.subheader("AKTS")
ects_col1, ects_col2 = st.columns(2)
with ects_col1:
    if ects_a is None:
        st.warning(f"{HOME_INSTITUTION} dersinin AKTS'i PDF'ten çıkarılamadı.")
        ects_a = st.number_input(
            "AKTS'yi elle girin", min_value=0.0, step=0.5, key="ects_a_manual"
        )
    else:
        st.metric(f"{HOME_INSTITUTION} (AKTS)", ects_a)
with ects_col2:
    if ects_b is None:
        st.warning(f"{other_name} dersinin AKTS'i PDF'ten çıkarılamadı.")
        ects_b = st.number_input(
            "AKTS'yi elle girin", min_value=0.0, step=0.5, key="ects_b_manual"
        )
    else:
        st.metric(f"{other_name} (AKTS)", ects_b)

st.divider()

ready = bool(course_name_a and course_name_b)

fingerprint = (
    len(home_bytes), len(other_bytes), other_name,
    course_name_a, course_name_b, ects_a, ects_b,
)

#buton

start_clicked = st.button(
    "Analize Başla",
    type="primary",
    disabled=not ready,
    help=None if ready else "Her iki ders adının da belirlenmiş olması gerekiyor (gerekiyorsa elle girin).",
)

# analiz
if start_clicked:
    result: dict = {}
    with st.status("Analiz yapılıyor...", expanded=True) as status:
        status.write(" Ders adı karşılaştırılıyor...")
        result["name_similarity"] = compare_names(course_name_a, course_name_b)

        status.write(" AKTS uygunluğu kontrol ediliyor...")
        akts_rejected = ects_a is not None and ects_b is not None and ects_a > ects_b
        result["akts_rejected"] = akts_rejected
        result["ects_a"], result["ects_b"] = ects_a, ects_b

        if akts_rejected:
            status.update(label="AKTS uyuşmazlığı nedeniyle reddedildi", state="error")
        else:
            status.write(" Haftalık içerik analiz ediliyor...")
         
            weeks_a = cached_weekly_table(home_bytes) or extract_weekly_content(text_a)
            weeks_b = cached_weekly_table(other_bytes) or extract_weekly_content(text_b)
            result["weeks_a"], result["weeks_b"] = weeks_a, weeks_b

            if weeks_a and weeks_b:
                per_week, _sequential_overall = cached_compare_weeks(weeks_a, weeks_b)
                result["mode"] = "weekly"
                result["per_week"] = per_week

                status.write(" Genel sonuç (hafta sırasından bağımsız) hesaplanıyor...")
                result["overall"] = cached_overall_scope(
                    tuple(weeks_a.values()), tuple(weeks_b.values())
                )
            else:
                status.write("📄 Haftalık tablo net değil, satır satır detaylı eşleştirme yapılıyor...")
                block_a = list(weeks_a.values()) if weeks_a else extract_weekly_block(text_a)
                block_b = list(weeks_b.values()) if weeks_b else extract_weekly_block(text_b)
                result["mode"] = "blocks"
                result["block_a"], result["block_b"] = block_a, block_b

                if block_a and block_b:
                    status.write(" Genel sonuç hesaplanıyor...")
                    matches_a, matches_b, overall = cached_compare_blocks(
                        tuple(block_a), tuple(block_b)
                    )
                    result["matches_a"], result["matches_b"] = matches_a, matches_b
                    result["overall"] = overall
                else:
                    result["overall"] = None

            status.update(label="Analiz tamamlandı", state="complete")

    st.session_state["analysis_result"] = result
    st.session_state["analysis_fingerprint"] = fingerprint

result = st.session_state.get("analysis_result")
if st.session_state.get("analysis_fingerprint") != fingerprint:
    result = None

if result is None:
    st.info("Yukarıdaki bilgileri tamamlayıp **Analize Başla** butonuna tıklayın.")
    st.stop()


# ders adına göre benzerlik
name_similarity = result["name_similarity"]
st.subheader("Ders Adı Karşılaştırması")
st.metric("Ders Adı Benzerliği", f"%{name_similarity}")
if name_similarity < NAME_WARNING_THRESHOLD:
    st.warning(
        f"⚠️ Ders adları çok farklı görünüyor (%{name_similarity}) — yanlış dosya yüklemiş "
        "olabilirsiniz. Bu tek başına reddetme sebebi değildir (aynı ders farklı kurumlarda "
        "çok farklı adlandırılabilir); analiz içerik üzerinden devam edecektir, ancak sonucu "
        "değerlendirirken bu uyarıyı da göz önünde bulundurun."
    )


#sonuç
if result["akts_rejected"]:
    st.error(
        f" AKTS bilgileri uyuşmuyor: kurumunuzdaki dersin AKTS'i ({result['ects_a']}) "
        f"karşı kurumun dersinden ({result['ects_b']}) yüksek. Karşı kurumdan alınan ders, "
        "gerektirdiğiniz krediyi karşılamıyor; haftalık içerik analizi yapılmadan "
        "muafiyet reddedildi."
    )
    st.stop()

# içerik
if result["mode"] == "weekly":
    per_week = result["per_week"]
    weeks_a, weeks_b = result["weeks_a"], result["weeks_b"]

    df_weeks = pd.DataFrame(
        {
            "Hafta": list(per_week.keys()),
            HOME_INSTITUTION: [weeks_a[w] for w in per_week],
            other_name: [m["match_text"] for m in per_week.values()],
            "Benzerlik (%)": [m["score"] for m in per_week.values()],
        }
    )

    st.subheader("Haftalık İçerik Benzerliği")
    st.caption(
        "Haftalar SIRAYLA (hafta i ↔ hafta i) karşılaştırılır; bu tablo iki "
        "kurumun müfredat TAKVİMİNİ karşılaştırır. Bir konu karşı kurumda "
        "farklı bir haftada işleniyorsa (ör. sizde 3., karşı tarafta 10. "
        "haftada) o hafta burada düşük çıkabilir — bu normaldir, aşağıdaki "
        "'Genel Sonuç' hafta sırasından bağımsız hesaplanır."
    )
    render_score_dashboard(df_weeks, x_field="Hafta", x_title="Hafta")
    st.dataframe(df_weeks, use_container_width=True, hide_index=True)
else:
    st.warning(
        "14 haftalık tablo net biçimde numaralandırılmış olarak tespit edilemedi "
        "(özellikle OCR ile okunan PDF'lerde hafta numaraları bozulabiliyor). "
        "Bunun yerine haftalık içerik bölümündeki satırlar tek tek karşılıklı "
        "eşleştirilerek detaylı bir karşılaştırma yapılıyor."
    )
    block_a, block_b = result["block_a"], result["block_b"]
    if not block_a or not block_b:
        st.error(
            "Haftalık ders içeriği bölümü hiç tespit edilemedi. "
            "PDF'lerin 'Hafta'/'İçerik' bölümü beklenen formatta olmayabilir."
        )
    else:
        matches_a, matches_b = result["matches_a"], result["matches_b"]

        st.subheader("Haftalık İçerik Benzerliği (Detaylı Eşleştirme)")

        tab_a, tab_b = st.tabs([
            f"{HOME_INSTITUTION} → {other_name}",
            f"{other_name} → {HOME_INSTITUTION}",
        ])

        with tab_a:
            df_a = pd.DataFrame(
                {
                    "Sıra": list(range(1, len(matches_a) + 1)),
                    HOME_INSTITUTION: [m["text"] for m in matches_a],
                    f"En Yakın Eşleşme ({other_name})": [m["match"] for m in matches_a],
                    "Benzerlik (%)": [m["score"] for m in matches_a],
                }
            )
            render_score_dashboard(df_a, x_field="Sıra", x_title="Sıra")
            st.dataframe(df_a, use_container_width=True, hide_index=True)

        with tab_b:
            df_b = pd.DataFrame(
                {
                    "Sıra": list(range(1, len(matches_b) + 1)),
                    other_name: [m["text"] for m in matches_b],
                    f"En Yakın Eşleşme ({HOME_INSTITUTION})": [m["match"] for m in matches_b],
                    "Benzerlik (%)": [m["score"] for m in matches_b],
                }
            )
            render_score_dashboard(df_b, x_field="Sıra", x_title="Sıra")
            st.dataframe(df_b, use_container_width=True, hide_index=True)

overall = result.get("overall")
if overall is not None:
    st.subheader("Genel Sonuç")
    st.metric("Genel Benzerlik Oranı", f"%{overall}")
    st.caption(
        "Genel oran hafta sırasından bağımsız hesaplanır: her içerik karşı "
        "dokümandaki TÜM haftalar arasında en yakın karşılığıyla kıyaslanır "
        "(iki yönün ortalaması alınır). Böylece bir konunun kurumlar arasında "
        "farklı bir haftada işlenmesi genel sonucu haksız yere düşürmez; asıl "
        "soru 'içerik gerçekten kapsandı mı?'dır."
    )

    if overall > THRESHOLD:
        st.success(f" Genel benzerlik %{overall}, eşik değeri %{THRESHOLD}'in üzerinde. Bu dersi alabilirsiniz.")
    else:
        st.error(f" Genel benzerlik %{overall}, eşik değeri %{THRESHOLD}'in altında. Muafiyet için uygun görünmüyor.")
