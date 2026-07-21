
# BENZERLİK İÇİN KURULAN TEMİZLİK VE REGEX KURALLARI DOSYASO


"""Haftalık içerikler arasında çok katmanlı (n-gram + tf-idf + BERT) benzerlik.

Dört ayrı sinyal hesaplanıp ağırlıklı ortalaması alınır:

1. Sözcüksel (lexical) — karakter 3-gram Dice katsayısı + kelime kapsama
   oranının yükseği. Kelime kelime aynı olan başlıklar %100 alır; küçük ek
   farkları ("İki Boyutta Hareket-I" vs "İki Boyutta Hareket" gibi) 3-gram'ları
   büyük oranda paylaştığı için yüksek skor alır. Yüzeysel/harf düzeyinde
   örtüşmeyi yakalar.
2. TF-IDF n-gram — karşılaştırılan haftaların TÜMÜ tek bir korpus sayılıp
   (1-2 kelimelik n-gram'larla) TF-IDF vektörleri çıkarılır, kosinüs benzerliği
   alınır. Böylece "Bölüm", "konu" gibi her haftada geçen sıradan kelimeler
   düşük ağırlık, o haftaya özgü nadir/teknik terimler yüksek ağırlık alır.
3. Cümle gömme (BERT) — tüm hafta metninin transformer gömme vektörü
   (paraphrase-multilingual-MiniLM), eş anlamlıları yakalar ("Kanunları" ↔
   "Yasaları").
4. Ağırlıklı kelime gömme (SIF/CBOW tarzı) — cümleyi tek vektöre indirgeyen
   3'ün aksine, metindeki HER kelime kendi gömme vektörüyle temsil edilir ve
   bu vektörler o kelimenin tf-idf (nadirlik) ağırlığıyla ortalanır — CBOW'da
   bir kelimenin çevresindeki bağlamın ağırlıklı ortalamasından temsil
   çıkarılması gibi, burada da "sıradan" kelimeler (Bölüm, konu, giriş...)
   ortalamaya az, o haftaya özgü kelimeler çok katkı yapar. 3'teki tek cümle
   gömmesinin sulandırdığı ayrım gücünü kelime bazında geri kazandırır.

Embedding tabanlı skorlarda (3 ve 4) aynı dil + aynı alan (hepsi
matematik/mühendislik konusu) metin çiftleri, içerik alakasız olsa bile
~0.5-0.65 kosinüs verir; bu taban etkisi ayıklanmazsa alakasız konular %58
gibi yanıltıcı skorlar alır. 0.5 altı benzerlik 0 kabul edilir, 0.5-1.0
aralığı 0-1'e gerilir.

Normalizasyonda Çankırı formatındaki kaynak referansları ("K2-Bölüm-3",
"YK1-Bölüm-7") ve konu bölme numaraları ("-I", "-II") temizlenir; bunlar
ders içeriği değildir ve skoru suni biçimde düşürüyordu.

Hafta hizalama: önceki sürüm her hafta için karşı dokümanda EN İYİ eşleşen
haftayı arıyordu (arasınav kayması gibi durumlar için); ama pratikte
akademisyenler için "3. hafta ↔ 1. hafta" gibi sıra dışı eşleşmeler kafa
karıştırıyordu. Müfredatlar normalde aynı sırada işlendiği için artık
haftalar SIRAYLA (week i ↔ week i) karşılaştırılır; sadece hafta hizalaması
gerekmeyen serbest satır karşılaştırması (compare_blocks) en-yakın-eşleşme
mantığını korur.
"""
import re
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


_MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"


_REF_CODE = re.compile(
    r"\b[A-ZÇĞİÖŞÜ]{1,4}\d*\s*[.\-–]?\s*Bölüm\s*[-–]?"
    r"(?:\s*[A-ZÇĞİÖŞÜ]?\.?\d+(?:\.\d+)*[.,;]?)*",
    re.IGNORECASE,
)
_PAGE_REF = re.compile(
    r"(?:\[\d+\]\s*)?\b(?:sayfa|syf|s\.)\s*[\d\s,.\-–]+|\[\d+\]", re.IGNORECASE
)

NAME_WARNING_THRESHOLD = 15.0

_SEMANTIC_FLOOR = 0.5
_ROMAN_SPLIT = re.compile(r"\s*[-–]\s*(?:I{1,3}|IV|V)\b")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


_WEIGHT_LEXICAL = 0.20
_WEIGHT_TFIDF = 0.30
_WEIGHT_SEMANTIC = 0.25
_WEIGHT_WEIGHTED_EMBEDDING = 0.25


@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    return SentenceTransformer(_MODEL_NAME)


def _tr_lower(text: str) -> str:
    """Türkçe'ye uygun küçük harf: İ→i, I→ı (str.lower 'I'yı 'i' yapar)."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def normalize_topic(text: str) -> str:
    text = _REF_CODE.sub(" ", text)
    text = _PAGE_REF.sub(" ", text)
    text = _ROMAN_SPLIT.sub(" ", text)
    text = text.replace("’", "").replace("'", "")
    text = _PUNCT.sub(" ", _tr_lower(text))
    return _WS.sub(" ", text).strip()


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    padded = f" {text} "
    if len(padded) < n:
        return {padded}
    return {padded[i:i + n] for i in range(len(padded) - n + 1)}


def lexical_score(a: str, b: str) -> float:
    """Normalize edilmiş iki metin için 0-1 arası sözcüksel (karakter n-gram) benzerlik."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    ngrams_a, ngrams_b = _char_ngrams(a), _char_ngrams(b)
    dice = 2 * len(ngrams_a & ngrams_b) / (len(ngrams_a) + len(ngrams_b))
    tokens_a, tokens_b = set(a.split()), set(b.split())
    containment = (
        len(tokens_a & tokens_b) / min(len(tokens_a), len(tokens_b))
        if tokens_a and tokens_b
        else 0.0
    )
    return max(dice, containment)


def _tfidf_matrix(norm_a: list[str], norm_b: list[str]) -> np.ndarray:
    """İki metin kümesinin tf-idf kosinüs benzerlik matrisi (0-1).

    Vectorizer sadece bu karşılaştırmadaki metinler üzerinde (a+b) fit edilir;
    büyük genel bir korpus yok, amaç bu iki dokümana özgü nadir/ortak terimleri
    ayırt etmek. min_df=1 ile tek haftada geçen terimler de dahil edilir.
    """
    corpus = norm_a + norm_b
    if not any(corpus):
        return np.zeros((len(norm_a), len(norm_b)))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    try:
        tfidf = vectorizer.fit_transform(corpus)
    except ValueError:
        return np.zeros((len(norm_a), len(norm_b)))
    tfidf_a, tfidf_b = tfidf[:len(norm_a)], tfidf[len(norm_a):]
    return cosine_similarity(tfidf_a, tfidf_b)


def _idf_weights(norm_a: list[str], norm_b: list[str]) -> dict[str, float]:
    """Her kelime için idf (nadirlik) ağırlığı; sıradan kelimeler düşük, o
    haftaya özgü terimler yüksek ağırlık alır (ağırlıklı gömme ortalaması için)."""
    corpus = norm_a + norm_b
    if not any(corpus):
        return {}
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=1)
    try:
        vectorizer.fit(corpus)
    except ValueError:
        return {}
    return dict(zip(vectorizer.get_feature_names_out(), vectorizer.idf_))


def _weighted_word_embeddings(texts: list[str], idf: dict[str, float], model) -> np.ndarray:
    """Her metin için, içindeki kelimelerin idf-ağırlıklı gömme ortalaması (SIF tarzı).

    Cümlenin tamamını tek vektöre indiren sentence-embedding'in aksine, burada
    her kelime kendi vektörüyle temsil edilip idf ağırlığıyla ortalanır — bir
    haftada geçen "Bölüm", "konu" gibi sıradan kelimeler ortalamaya az katkı
    yapar, o haftaya özgü teknik terimler ortalamayı domine eder.
    """
    all_words = sorted({w for t in texts for w in t.split()})
    dim = model.get_embedding_dimension()
    if not all_words:
        return np.zeros((len(texts), dim))

    word_vecs = model.encode(all_words, convert_to_tensor=False, normalize_embeddings=True)
    vec_by_word = dict(zip(all_words, word_vecs))

    out = np.zeros((len(texts), dim))
    for i, text in enumerate(texts):
        words = text.split()
        if not words:
            continue
        weights = np.array([idf.get(w, 1.0) for w in words], dtype=float)
        if weights.sum() <= 0:
            weights = np.ones(len(words))
        weights = weights / weights.sum()
        vectors = np.array([vec_by_word[w] for w in words])
        combined = (vectors * weights[:, None]).sum(axis=0)
        norm = np.linalg.norm(combined)
        out[i] = combined / norm if norm > 0 else combined
    return out


def _floor_adjust(cosine: np.ndarray) -> np.ndarray:
    """Aynı-alan taban etkisini ayıklar: 0.5 altı 0, 0.5-1.0 aralığı 0-1'e gerilir."""
    clipped = np.clip(cosine, 0.0, 1.0)
    return np.clip(clipped - _SEMANTIC_FLOOR, 0.0, None) / (1.0 - _SEMANTIC_FLOOR)


def _similarity_matrix(texts_a: list[str], texts_b: list[str]) -> np.ndarray:
    """Dört sinyalin ağırlıklı ortalaması olan benzerlik matrisi (0-1)."""
    norm_a = [normalize_topic(t) for t in texts_a]
    norm_b = [normalize_topic(t) for t in texts_b]

    model = _get_model()

    tfidf_matrix = _tfidf_matrix(norm_a, norm_b)

    emb_a = model.encode(norm_a, convert_to_tensor=True, normalize_embeddings=True)
    emb_b = model.encode(norm_b, convert_to_tensor=True, normalize_embeddings=True)
    semantic_raw = cosine_similarity(emb_a.cpu().numpy(), emb_b.cpu().numpy())
    semantic_matrix = _floor_adjust(semantic_raw)

    idf = _idf_weights(norm_a, norm_b)
    weighted_a = _weighted_word_embeddings(norm_a, idf, model)
    weighted_b = _weighted_word_embeddings(norm_b, idf, model)
    weighted_raw = cosine_similarity(weighted_a, weighted_b)
    weighted_matrix = _floor_adjust(weighted_raw)

    matrix = np.zeros((len(texts_a), len(texts_b)))
    for i in range(len(texts_a)):
        for j in range(len(texts_b)):
            lexical = lexical_score(norm_a[i], norm_b[j])
            matrix[i][j] = (
                _WEIGHT_LEXICAL * lexical
                + _WEIGHT_TFIDF * tfidf_matrix[i][j]
                + _WEIGHT_SEMANTIC * semantic_matrix[i][j]
                + _WEIGHT_WEIGHTED_EMBEDDING * weighted_matrix[i][j]
            )
    return matrix


def compare_weeks(
    weeks_a: dict[int, str], weeks_b: dict[int, str]
) -> tuple[dict[int, dict], float]:
    """Haftaları SIRAYLA (week i ↔ week i) karşılaştırır.

    Yalnızca HER İKİ tarafta da bulunan hafta numaraları karşılaştırılır (biri
    12, öteki 14 hafta çıkarmış olabilir). Returns (per_week, overall):
    - per_week: {hafta: {"score": 0-100, "match_week": hafta (=week), "match_text": str}}
    - overall: haftalık skorların ortalaması (0-100)
    """
    if not weeks_a or not weeks_b:
        return {}, 0.0

    common_weeks = sorted(set(weeks_a) & set(weeks_b))
    if not common_weeks:
        return {}, 0.0

    texts_a = [weeks_a[w] for w in common_weeks]
    texts_b = [weeks_b[w] for w in common_weeks]
    matrix = _similarity_matrix(texts_a, texts_b)

    per_week: dict[int, dict] = {}
    for i, week in enumerate(common_weeks):
        per_week[week] = {
            "score": round(float(matrix[i][i]) * 100, 1),
            "match_week": week,
            "match_text": weeks_b[week],
        }

    overall = round(sum(m["score"] for m in per_week.values()) / len(per_week), 1)
    return per_week, overall


def compare_names(name_a: str, name_b: str) -> float:
    """İki ders adının 0-100 benzerlik skoru (haftalık içerikle aynı 4 katmanlı motor).

    Sadece bilgilendirme/uyarı amaçlıdır (bkz. NAME_WARNING_THRESHOLD); karar
    verici bir eşik değildir.
    """
    if not name_a or not name_b:
        return 0.0
    return round(float(_similarity_matrix([name_a], [name_b])[0][0]) * 100, 1)


def overall_scope_similarity(texts_a: list[str], texts_b: list[str]) -> float:
    """İçeriklerin haftaya bakılmaksızın genel kapsam benzerliği (0-100).

    compare_weeks haftaları SIRAYLA (week i ↔ week i) karşılaştırır — bu
    haftalık tabloyu okunur/yorumlanır kılar ama bir kurum bir konuyu 3.
    haftada, diğeri aynı konuyu 10. haftada işliyorsa (müfredat sıralaması
    farklıysa) o haftanın skorunu haksız yere düşürür. Burada her içerik
    karşı taraftaki TÜM haftalar içinde EN YAKIN eşleşmeyle karşılaştırılır
    (sıra/numara önemsiz); iki yönün ortalaması alınır. "Genel Sonuç" bu
    skora dayanır — asıl soru "içerik gerçekten kapsandı mı?", "hangi hafta
    işlendi?" değil.
    """
    if not texts_a or not texts_b:
        return 0.0
    matrix = _similarity_matrix(texts_a, texts_b)
    mean_ab = matrix.max(axis=1).mean()
    mean_ba = matrix.max(axis=0).mean()
    return round(float((mean_ab + mean_ba) / 2) * 100, 1)


def compare_blocks(
    lines_a: list[str], lines_b: list[str]
) -> tuple[list[dict], list[dict], float]:
    """Hafta numarasıyla hizalanamayan iki satır kümesi arasında yumuşak
    hizalama: her satır için karşı taraftaki en yakın satır ve skoru (0-100).
    """
    if not lines_a or not lines_b:
        return [], [], 0.0

    matrix = _similarity_matrix(lines_a, lines_b)

    def _best_matches(source, target, get_score):
        results = []
        for i, text in enumerate(source):
            j = max(range(len(target)), key=lambda col: get_score(i, col))
            results.append(
                {
                    "text": text,
                    "match": target[j],
                    "score": round(get_score(i, j) * 100, 1),
                }
            )
        return results

    matches_a = _best_matches(lines_a, lines_b, lambda i, j: matrix[i][j])
    matches_b = _best_matches(lines_b, lines_a, lambda i, j: matrix[j][i])

    mean_a = sum(m["score"] for m in matches_a) / len(matches_a)
    mean_b = sum(m["score"] for m in matches_b) / len(matches_b)
    overall = round((mean_a + mean_b) / 2, 1)
    return matches_a, matches_b, overall
