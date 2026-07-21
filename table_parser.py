"""PDF'in gerçek tablo yapısından haftalık ders planı çıkarımı.

Bazı kurumların (ör. Düzce) ders bilgi paketi PDF'lerinde haftalık plan
"Hafta | Konular/Uygulamalar | Yöntem" gibi çok sütunlu bir tablo olarak
duruyor. Düz metin katmanı bu tabloyu sütun sütun veriyor (önce tüm
"1. Hafta ... 6. Hafta" etiketleri, sonra konular, sonra yöntem kalıpları);
bu yüzden metin-tabanlı course_parser haftaları hizalayamıyor ve satır
satır yedek karşılaştırma, her haftada tekrar eden "Ön Hazırlık,
Pekiştirme Çalışmaları..." kalıplarıyla doluyordu.

Burada pdfplumber ile hücreler tablo çizgilerinden/koordinatlardan okunur:
'14. Hafta' biçiminde bir hücre hafta numarası kabul edilir, aynı satırdaki
diğer hücreler o haftanın içeriğidir. Açıkça "N. Hafta" yazması şart
koşulur; böylece dokümandaki diğer numaralı tablolara (öğrenme çıktıları,
program yeterlilikleri vb.) bulaşılmaz. Çankırı/Uludağ gibi bu tablo
düzenini kullanmayan PDF'lerde boş sözlük döner ve mevcut metin-tabanlı
çıkarım devreye girer.
"""
import io
import re
from collections import Counter

import pdfplumber


# tablodan haftalık bilgi aktarımı

MIN_WEEK = 1
MAX_WEEK = 14

_WEEK_CELL = re.compile(r"^\s*(\d{1,2})\s*\.?\s*Hafta\s*$", re.IGNORECASE)
_BARE_NUMBER = re.compile(r"^\d{1,2}$")


# regex tanımlama
_COURSE_NAME_HEADER = re.compile(r"^ders(in)?\s*ad[ıi]\s*:?$", re.IGNORECASE)


_CID_REPAIRS = {"(cid:213)": "ı", "(cid:248)": "İ"}


_BOILERPLATE_OVERLAP = 0.8


def repair_cids(text: str) -> str:
    for cid, char in _CID_REPAIRS.items():
        text = text.replace(cid, char)
    return text


def _norm(cell: str | None) -> str:
    return re.sub(r"\s+", " ", repair_cids(cell or "")).strip()


def _is_boilerplate(cell: str, frequent_cells: set[str]) -> bool:
    words = set(cell.lower().split())
    if not words:
        return True
    for frequent in frequent_cells:
        overlap = words & set(frequent.lower().split())
        if len(overlap) / len(words) >= _BOILERPLATE_OVERLAP:
            return True
    return False

# üniversite şablonlarına göre analiz Burada örnek olarak Düzce üniveristesininkini aldım.
def _rows_by_week_label(all_rows: list[list[str]]) -> list[tuple[int, list[str]]]:
    """Strateji 1 (Düzce tipi): hücrede açıkça 'N. Hafta' yazan satırlar."""
    rows = []
    for row in all_rows:
        for col_idx, cell in enumerate(row):
            match = _WEEK_CELL.match(cell)
            if not match:
                continue
            week = int(match.group(1))
            if not MIN_WEEK <= week <= MAX_WEEK:
                continue
            content = [c for j, c in enumerate(row) if j != col_idx and c]
            rows.append((week, content))
            break
    return rows


def _rows_by_sequence(all_rows: list[list[str]]) -> list[tuple[int, list[str]]]:
    """Strateji 2 (Uludağ tipi): 'Hafta' başlık satırından sonra ilk hücresi
    yalın rakam olan satırlar, SIRAYLA 1..14 beklenerek toplanır.

    Sayfadaki diğer numaralı tablolara (bilgi tablosu, öğrenme kazanımları)
    bulaşmamak için iki koruma var: sayaç ancak 'Hafta' hücresi görülünce
    kurulur ve her satırın numarası tam olarak beklenen sıradaki numara
    olmak zorundadır. Devam sayfalarında başlık tekrar etmese de sayaç
    kaldığı yerden sürer.
    """
    rows: list[tuple[int, list[str]]] = []
    expected = None
    for row in all_rows:
        cells = [c for c in row if c]
        if not cells:
            continue
        if expected is None:
            if any(c == "Hafta" for c in cells):
                expected = MIN_WEEK
            continue
        if _BARE_NUMBER.match(cells[0]) and int(cells[0]) == expected:
            rows.append((expected, cells[1:]))
            expected += 1
            if expected > MAX_WEEK:
                break
    return rows if len(rows) >= MAX_WEEK - 2 else []


def extract_weekly_table(pdf_path_or_bytes) -> dict[int, str]:
    """Tablo hücrelerinden {hafta: içerik} döner; tablo düzeni yoksa {}.

    Önce açık 'N. Hafta' etiketi aranır; yoksa 'Hafta' başlığından sonra
    sıralı 1..14 numaralı satırlar toplanır. Her haftada (>= max(3, hafta
    sayısı/2) kez) aynen tekrar eden hücreler ve onlarla büyük oranda aynı
    kelimeleri içeren hücreler "yöntem kalıbı" sayılıp içerikten çıkarılır;
    benzerlik skoru konuları yansıtsın diye.
    """
    if isinstance(pdf_path_or_bytes, (bytes, bytearray)):
        source = io.BytesIO(pdf_path_or_bytes)
    else:
        source = pdf_path_or_bytes

    all_rows: list[list[str]] = []
    with pdfplumber.open(source) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                for row in table:
                    all_rows.append([_norm(c) for c in row])

    rows = _rows_by_week_label(all_rows) or _rows_by_sequence(all_rows)
    if not rows:
        return {}

    cell_counts = Counter(cell for _, cells in rows for cell in cells)
    n_weeks = len({week for week, _ in rows})
    threshold = max(3, n_weeks // 2)
    frequent_cells = {cell for cell, count in cell_counts.items() if count >= threshold}

    weeks: dict[int, list[str]] = {}
    for week, cells in rows:
        kept = [c for c in cells if not _is_boilerplate(c, frequent_cells)]
        weeks.setdefault(week, []).extend(kept)

    result = {w: " ".join(parts).strip() for w, parts in sorted(weeks.items())}
    return {w: text for w, text in result.items() if text}

#tablo kısmı
def extract_course_name_from_table(pdf_path_or_bytes) -> str | None:
    """Ders bilgi formu tablosundaki 'Ders Adı' hücresinin karşılığını okur.

    İki farklı tablo düzeni var:
    - Sütun başlığı (ÇAKÜ/Düzce/Tekirdağ): hücre çıplak "Ders Adı" (iki nokta
      yok), bir HEADER satırının parçasıdır; değer aynı sütunda bir ALT
      satırdadır (ör. "...| Ders Adı" başlık satırı, "...| MATEMATİK I" değer
      satırı).
    - Etiket:değer hücresi (Uludağ): hücre "Ders Adi:" (iki nokta ile), tek
      bir satır içinde etiket + değer yan yana durur ("1 | Ders Adi: |
      MATEMATİK I | None"); değer AYNI satırda etiketten sonraki ilk dolu
      hücredir.

    İki nokta varlığı bu iki düzeni ayırt etmenin güvenilir yolu: sütun
    başlıklarında (birden çok başlık aynı satırda yan yana durur) iki nokta
    olmaz, etiket:değer hücrelerinde her zaman olur.
    """
    if isinstance(pdf_path_or_bytes, (bytes, bytearray)):
        source = io.BytesIO(pdf_path_or_bytes)
    else:
        source = pdf_path_or_bytes

    with pdfplumber.open(source) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                rows = [[_norm(c) for c in row] for row in table]
                for row_idx, row in enumerate(rows):
                    for col_idx, cell in enumerate(row):
                        if not _COURSE_NAME_HEADER.match(cell):
                            continue
                        if cell.rstrip().endswith(":"):
                            value = next((c for c in row[col_idx + 1:] if c), None)
                        else:
                            value = None
                            if row_idx + 1 < len(rows):
                                value_row = rows[row_idx + 1]
                                if col_idx < len(value_row):
                                    value = value_row[col_idx]
                        if value:
                            return value
    return None
