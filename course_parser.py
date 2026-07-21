"""Ders PDF metninden ders adı, AKTS kredisi ve 14 haftalık içerik çıkarımı."""
import re
from collections import Counter

# müfredat
MIN_WEEK = 1
MAX_WEEK = 14

# düzeltme
_COURSE_NAME_LINE = re.compile(r"Ders(?:in)?\s*Ad[ıi]\s*:\s*([^\n]{2,80})", re.IGNORECASE)


def extract_course_name(text: str) -> str | None:
    """Düz metinden 'Ders Adı: X' / 'Dersin Adı: X' kalıbıyla ders adını bulur."""
    match = _COURSE_NAME_LINE.search(text)
    if not match:
        return None
    name = match.group(1).strip()
    return name or None


def extract_ects(text: str) -> float | None:
    """Ders AKTS kredisini bulur.

    Önce en spesifik ve güvenilir kalıp olan 'AKTS Kredisi: X.XX' aranır
    (İş Yükü tablosundaki toplam saat gibi alakasız sayılarla karışmaz).
    Kurum varyasyonları: 'Dersin AKTS Kredisi: 6.00' (Uludağ),
    'AKTS Kredisi: 5,00' (Çankırı/Düzce), 'Dersin AKTS (ECTS) Kredisi 4'
    (Tekirdağ — ondalıksız ve araya '(ECTS)' giriyor). Bulunamazsa,
    'AKTS'/'ECTS' etiketinden sonraki ilk ondalık sayıya düşülür
    (ör. tablo başlığı olarak geçen kurumlarda; burada tam sayıya izin
    verilmez, çünkü ders kodu gibi alakasız rakamlar yakalanabilir).
    """
    specific_match = re.search(
        r"AKTS\s*(?:\(\s*ECTS\s*\)\s*)?Kredisi\D{0,20}?(\d{1,2}(?:[.,]\d{1,2})?)",
        text,
        flags=re.IGNORECASE,
    )
    if specific_match:
        return float(specific_match.group(1).replace(",", "."))

    label_match = re.search(r"AKTS|ECTS", text, flags=re.IGNORECASE)
    if not label_match:
        return None
    window = text[label_match.end():label_match.end() + 300]
    number_match = re.search(r"\d{1,2}[.,]\d{1,2}", window)
    if not number_match:
        return None
    return float(number_match.group().replace(",", "."))


# filtre
def _hafta_anchors(lines: list[str]) -> list[int]:
    """'Hafta' ile başlayan KISA satırları döner (gerçek tablo başlığı).

    Uzun cümleler ('Haftalık ders içerikleri bölümünde yer alan...' gibi
    açıklama metinleri) elenir; onlar tablo başlığı değil düz yazı.
    """
    return [
        i
        for i, ln in enumerate(lines)
        if (ln.startswith("Hafta") or ln.startswith("HAFTA")) and len(ln) <= 40
    ]


# hafta sayımı
def extract_weekly_content(text: str) -> dict[int, str]:
    """Metin içinde '1'..'14' olarak tek başına duran satırları hafta numarası
    kabul edip aralarındaki metni o haftanın içeriği sayar.

    Sayfa düzeni kuruma göre değişse de (Çankırı: Konu/Uygulama/Kaynak
    sütunları, Uludağ: Teorik/Uygulama sütunları), her iki formatta da
    haftalık tablo bir "Hafta" başlık satırından hemen sonra, sırayla artan
    1..14 tek satırlık numaralarla başlıyor. Aramayı "Hafta" ile başlayan
    satırların yakınına çıpalamak, dokümandaki diğer 1'den başlayan sayısal
    listelerden (öğrenme çıktıları, değerlendirme vb.) ayırt etmenin en
    güvenilir yolu. 14. hafta doğal bir sınırla bitmediği (tablodan sonra
    başka sayısal tablolar geliyor) için, önceki haftanın satır sayısı
    kadarıyla sınırlanır.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    anchor_indices = _hafta_anchors(lines)

    def find_sequence_start(anchor: int) -> int | None:
        window_end = min(len(lines), anchor + 30)
        for i in range(anchor, window_end):
            if lines[i] == "1":
                return i
        return None

    for anchor in anchor_indices:
        start = find_sequence_start(anchor)
        if start is None:
            continue

        week_lines: dict[int, list[str]] = {1: []}
        current_week = 1
        i = start + 1
        while i < len(lines) and current_week < MAX_WEEK:
            line = lines[i]
            if line == str(current_week + 1):
                current_week += 1
                week_lines[current_week] = []
            elif line:
                week_lines[current_week].append(line)
            i += 1

        if current_week != MAX_WEEK:
            continue

 
        next_nonempty = next((ln for ln in lines[i:i + 5] if ln), None)
        if next_nonempty == "15":
            continue

        expected = len(week_lines.get(MAX_WEEK - 1, [])) or 3
        tail = []
        while i < len(lines) and len(tail) < expected:
            if lines[i]:
                tail.append(lines[i])
            i += 1
        week_lines[MAX_WEEK] = tail

        if len(week_lines) == MAX_WEEK and all(week_lines.values()):
            return {k: " ".join(v).strip() for k, v in week_lines.items()}

    return {}

#haftalık planda geçen kelime

_SECTION_END_KEYWORDS = (
    "Kaynak", "Ders Kitabı", "Değerlendirme", "Referans", "AKTS / İŞ",
    "İş Yükü", "Program Çıktıları", "Program Yeterlilikleri", "PROGRAM",
)

_NOISE_LINE = re.compile(r"^[\W\d_]*$")
_ADMIN_LABEL_LINE = re.compile(r"^Ders(in)?\b.*:", flags=re.IGNORECASE)


def extract_weekly_block(text: str) -> list[str]:
    """Temiz 1..14 numaralandırması bulunamadığında (örn. gürültülü OCR
    çıktısı) kullanılan yedek yöntem: 'Hafta'/'İçerik' başlığından, bir
    sonraki bölüm başlığına kadar olan metni anlamlı satırlara böler.
    Hafta numaralarına güvenilmediği için sıra korunur ama tek tek hafta
    numarasıyla eşleştirilmez; genel benzerlik bu satır kümesi üzerinden
    hesaplanır.
    """
    lines = [ln.strip() for ln in text.splitlines()]

    anchors = _hafta_anchors(lines)
    if anchors:
        start = anchors[0]
    else:
        start = next(
            (i for i, ln in enumerate(lines) if "İçerik" in ln or "içerik" in ln),
            None,
        )
    if start is None:
        return []

    end = len(lines)
    for i in range(start + 1, len(lines)):
        if any(kw in lines[i] for kw in _SECTION_END_KEYWORDS):
            end = i
            break

    candidate_lines = lines[start:end]
    kept = [
        ln for ln in candidate_lines
        if len(ln) >= 8 and not _NOISE_LINE.match(ln) and not _ADMIN_LABEL_LINE.match(ln)
    ]

 
    #Tekrarları çıkar
    counts = Counter(kept)
    return [ln for ln in kept if counts[ln] < 3]
