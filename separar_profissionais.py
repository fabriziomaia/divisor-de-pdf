import re
from pathlib import Path
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import unicodedata

# =========================================================
# CONFIG
# =========================================================
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

SECTION_MARKERS = [
    "Pessoa Física Beneficiária dos Rendimentos",
    "Pessoa Fisica Beneficiaria dos Rendimentos",
]

# CPF tolerante (11 dígitos, mesmo com pontos/hífen/espaços)
CPF_FUZZY = re.compile(r"(?<!\d)(?:\d[\s\.\-]*){11}(?!\d)")
CPF_FORMATTED = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")

# =========================================================
# UTIL
# =========================================================
def normalize_digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")

def is_valid_cpf(cpf11: str) -> bool:
    if not cpf11 or len(cpf11) != 11:
        return False
    if cpf11 == cpf11[0] * 11:
        return False

    def calc_digit(base: str) -> str:
        total = 0
        weight = len(base) + 1
        for ch in base:
            total += int(ch) * weight
            weight -= 1
        d = (total * 10) % 11
        return "0" if d == 10 else str(d)

    d1 = calc_digit(cpf11[:9])
    d2 = calc_digit(cpf11[:9] + d1)
    return cpf11[-2:] == d1 + d2

def sanitize_filename(s: str, max_len: int = 120) -> str:
    if not s:
        return "SEM_NOME"

    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))

    s = s.strip()
    s = re.sub(r"[\\/:*?\"<>|]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return (s[:max_len].strip() or "SEM_NOME")

def slice_text_after_section(text: str) -> str | None:
    if not text:
        return None
    for marker in SECTION_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            return text[idx + len(marker):]
    return None

def extract_cpf_from_beneficiary_section(text: str) -> str | None:
    if not text:
        return None

    t = re.sub(r"\s+", " ", text)
    section = slice_text_after_section(t)
    if not section:
        return None

    for m in CPF_FUZZY.finditer(section):
        candidate = normalize_digits(m.group(0))
        if len(candidate) == 11 and is_valid_cpf(candidate):
            return candidate
    return None

def _iter_spans(page: fitz.Page):
    """Itera por spans (texto + bbox) com coordenadas."""
    d = page.get_text("dict")
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = (span.get("text") or "").strip()
                if not txt:
                    continue
                bbox = span.get("bbox", (0, 0, 0, 0))
                yield txt, bbox

def _contains_letters(s: str) -> bool:
    return len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]", s)) >= 3

def _looks_like_cpf(s: str) -> bool:
    if CPF_FORMATTED.search(s):
        return True
    return len(normalize_digits(s)) == 11

def extract_name_by_cpf_anchor(page: fitz.Page, cpf11: str) -> str | None:
    """
    Extrai o nome da PESSOA usando o CPF do beneficiário como âncora.

    Passos:
    1) encontra o span cujo texto possui os mesmos 11 dígitos do CPF
    2) procura o texto mais provável À DIREITA do CPF, na mesma linha (mesmo Y)
    """
    if not cpf11:
        return None

    spans = list(_iter_spans(page))
    if not spans:
        return None

    # 1) achar bbox do CPF (beneficiário)
    cpf_bbox = None
    for txt, (x0, y0, x1, y1) in spans:
        if normalize_digits(txt) == cpf11:
            cpf_bbox = (x0, y0, x1, y1)
            break

    if not cpf_bbox:
        return None

    cx0, cy0, cx1, cy1 = cpf_bbox
    cpf_y_center = (cy0 + cy1) / 2

    # 2) procurar candidato à direita do CPF, na mesma linha
    candidates = []
    for txt, (x0, y0, x1, y1) in spans:
        norm = re.sub(r"\s+", " ", txt).strip()
        low = norm.lower()

        # ignorar labels
        if low in {"cpf", "nome", "nome completo", "cnpj", "cnpj / cpf"}:
            continue

        # ignorar cpfs e coisas numéricas
        if _looks_like_cpf(norm):
            continue

        # precisa ter letras (nome)
        if not _contains_letters(norm):
            continue

        # estar à direita do CPF
        if x0 < cx1 - 3:
            continue

        # estar na mesma faixa de Y (linha)
        y_center = (y0 + y1) / 2
        if abs(y_center - cpf_y_center) > 12:
            continue

        # pontuação: mais perto horizontalmente é melhor; textos maiores tendem a ser nome
        score = 0.0
        score += max(0.0, 20.0 - (x0 - cx1) / 10.0)
        score += min(len(norm), 40) / 10.0

        # penaliza caso pareça ser a empresa (LTDA, S/A, EIRELI etc.)
        if re.search(r"\b(LTDA|S\/A|SA|EIRELI|ME|EPP)\b", norm, re.IGNORECASE):
            score -= 5.0

        candidates.append((score, norm))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    return sanitize_filename(candidates[0][1])

def ocr_page_text(page: fitz.Page, dpi: int = 300) -> str:
    pix = page.get_pixmap(dpi=dpi)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    config = "--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789.-/ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz: "
    return pytesseract.image_to_string(img, lang="eng", config=config)

# =========================================================
# MAIN SPLIT
# =========================================================
def split_pdf_by_cpf_name_hybrid(input_pdf: str, output_dir: str, ocr_dpi: int = 300):
    input_pdf = Path(input_pdf)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(input_pdf))
    total = doc.page_count

    current_out = None
    current_cpf = None
    current_name = None
    file_index = 0

    found_cpfs = set()
    pages_ocr_used = 0
    pages_no_cpf = 0
    pages_text_used = 0

    def flush():
        nonlocal current_out, current_cpf, current_name, file_index
        if current_out is None:
            return
        file_index += 1

        cpf_part = f"IR {current_cpf}" if current_cpf else "IR SEM_CPF"
        name_part = current_name or "SEM_NOME"

        out_name = f"{file_index:03d} - {cpf_part} - {name_part}.pdf"
        out_path = output_dir / out_name

        current_out.save(str(out_path))
        current_out.close()
        current_out = None
        current_cpf = None
        current_name = None

    for i in range(total):
        page = doc.load_page(i)

        # 1) TEXTO (CPF do beneficiário)
        text = page.get_text("text") or ""
        cpf = extract_cpf_from_beneficiary_section(text)
        used_ocr = False

        if cpf:
            pages_text_used += 1

        # 2) OCR fallback (se não achou CPF no texto)
        if not cpf:
            ocr_txt = ocr_page_text(page, dpi=ocr_dpi)
            cpf = extract_cpf_from_beneficiary_section(ocr_txt)
            if cpf:
                pages_ocr_used += 1
                used_ocr = True

        # 3) NOME por âncora no CPF (somente se tiver CPF)
        name = extract_name_by_cpf_anchor(page, cpf) if cpf else None

        if cpf:
            found_cpfs.add(cpf)
            origem = "OCR" if used_ocr else "TEXTO"
            print(f"Página {i+1}/{total} | CPF: {cpf} | Nome: {name or 'SEM_NOME'} | origem: {origem}")
        else:
            pages_no_cpf += 1
            print(f"Página {i+1}/{total} | CPF: NÃO DETECTADO | Nome: {name or 'SEM_NOME'}")

        # corta quando CPF muda (CPF é a chave)
        if cpf and current_out is not None and cpf != current_cpf:
            flush()

        # inicia arquivo se necessário
        if current_out is None:
            current_out = fitz.open()
            current_cpf = cpf or None
            current_name = name or None

        # se começou sem nome e depois encontrou, atualiza
        if current_name is None and name:
            current_name = name

        # se começou sem CPF e depois encontrou, atualiza
        if current_cpf is None and cpf:
            current_cpf = cpf

        current_out.insert_pdf(doc, from_page=i, to_page=i)

    flush()
    doc.close()

    print("\n================= RESUMO =================")
    print(f"Arquivo: {input_pdf.name}")
    print(f"Páginas: {total}")
    print(f"Arquivos gerados: {file_index}")
    print(f"CPFs distintos: {len(found_cpfs)}")
    print(f"Páginas sem CPF detectado: {pages_no_cpf}")
    print(f"Páginas com CPF via TEXTO: {pages_text_used}")
    print(f"Páginas com CPF via OCR (fallback): {pages_ocr_used}")
    print(f"Saída: {output_dir.resolve()}")
    print("=========================================\n")

if __name__ == "__main__":
    split_pdf_by_cpf_name_hybrid("Informe de Rendimentos.pdf", "profissionais", ocr_dpi=300)