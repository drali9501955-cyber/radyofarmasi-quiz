import io
import json
import os
import re
import tempfile
import time
from typing import List

import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader, PdfWriter


MAX_FILE_SIZE_MB = 100.0
MAX_FILE_SIZE_BYTES = int(MAX_FILE_SIZE_MB * 1024 * 1024)


# =========================
# 1. Schemas & Helpers
# =========================
class MCQItem(BaseModel):
    question: str = Field(..., description="Türkçe çoktan seçmeli soru metni")
    options: List[str] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Tam olarak 4 adet şık metni (A, B, C, D sırasıyla)",
    )
    answer_index: int = Field(..., ge=0, le=3, description="Doğru şıkkın indeksi (0-3)")
    explanation: str = Field("", description="Kısa açıklama")
    topic: str = Field("Radyofarmasi", description="Konu başlığı")
    difficulty: str = Field("Orta", description="Zorluk seviyesi")


class QuizBatch(BaseModel):
    questions: List[MCQItem]


DEFAULT_TRUSTED_DOMAINS = [
    "iaea.org",
    "snmmi.org",
    "eanm.org",
    "ema.europa.eu",
    "fda.gov",
    "ncbi.nlm.nih.gov",
    "pubchem.ncbi.nlm.nih.gov",
]


def extract_pdf_text(pdf_bytes: bytes, start_page: int, end_page: int, label: str = "") -> str:
    """Seçilen sayfa aralığından metin çıkarır (scanned PDF'lerde boş dönebilir)."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    total_pages = len(reader.pages)
    start_idx = max(0, start_page - 1)
    end_idx = min(total_pages, end_page)

    chunks = []
    for p in range(start_idx, end_idx):
        text = reader.pages[p].extract_text() or ""
        if text.strip():
            prefix = f"[{label}] " if label else ""
            chunks.append(f"--- {prefix}Sayfa {p + 1} ---\n{text.strip()}")
    return "\n\n".join(chunks)


def slice_pdf_bytes(pdf_bytes: bytes, start_page: int, end_page: int) -> bytes:
    """Seçilen sayfa aralığını yeni bir PDF byte dizisine böler (Files API için)."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    writer = PdfWriter()
    total_pages = len(reader.pages)
    start_idx = max(0, start_page - 1)
    end_idx = min(total_pages, end_page)

    for p in range(start_idx, end_idx):
        writer.add_page(reader.pages[p])

    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def upload_pdf_to_files_api(client: genai.Client, pdf_slice_bytes: bytes):
    """PDF parçasını geçici dosyaya yazıp Gemini Files API'ye yükler."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_slice_bytes)
        tmp_path = tmp.name

    try:
        return client.files.upload(file=tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def normalize_questions(raw_questions) -> list[dict]:
    """Modelden gelen soruları normalize eder; bozuk veya eksik 'options' içerenleri ayıklar."""
    if not isinstance(raw_questions, list):
        return []

    cleaned = []
    for item in raw_questions:
        if not isinstance(item, dict):
            continue

        question_text = str(
            item.get("question")
            or item.get("soru")
            or item.get("text")
            or ""
        ).strip()

        raw_opts = (
            item.get("options")
            or item.get("choices")
            or item.get("secenekler")
            or item.get("şıkları")
            or item.get("siklar")
            or []
        )

        if isinstance(raw_opts, dict):
            opts = [
                str(v).strip()
                for _, v in sorted(raw_opts.items(), key=lambda kv: str(kv[0]))
                if str(v).strip()
            ]
        elif isinstance(raw_opts, list):
            opts = [str(o).strip() for o in raw_opts if str(o).strip()]
        else:
            opts = []

        opts = [re.sub(r"^[A-Da-d]\s*[\)\.\:\-]\s*", "", o).strip() for o in opts]
        opts = [o for o in opts if o]

        if not question_text or len(opts) < 2:
            continue

        if len(opts) > 4:
            opts = opts[:4]
        while len(opts) < 4:
            opts.append(f"Diğer seçenek {len(opts) + 1}")

        ans_idx = item.get("answer_index", 0)
        try:
            ans_idx = int(ans_idx)
        except (TypeError, ValueError):
            ans_idx = 0
        ans_idx = max(0, min(len(opts) - 1, ans_idx))

        cleaned.append(
            {
                "question": question_text,
                "options": opts,
                "answer_index": ans_idx,
                "explanation": str(item.get("explanation") or "").strip(),
                "topic": str(item.get("topic") or "Radyofarmasi").strip(),
                "difficulty": str(item.get("difficulty") or "Orta").strip(),
            }
        )

    return cleaned


def parse_questions_from_text(raw_text: str) -> list[dict]:
    """JSON veya Pydantic çıktısını güvenli şekilde parse eder."""
    if not raw_text:
        return []

    text = raw_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []

    if isinstance(data, dict):
        raw_qs = data.get("questions") or data.get("items") or []
    elif isinstance(data, list):
        raw_qs = data
    else:
        return []

    return normalize_questions(raw_qs)


def build_trusted_sources_instruction(domains: list[str]) -> str:
    clean_domains = [
        d.strip().lower().removeprefix("https://").removeprefix("http://").rstrip("/")
        for d in domains
        if d.strip()
    ]
    if not clean_domains:
        return ""
    site_hints = " OR ".join(f"site:{d}" for d in clean_domains)
    return (
        "Google Search kullanırken YALNIZCA şu güvenilir Radyofarmasi kaynak alan adlarına öncelik ver ve "
        "bunların dışındaki rastgele blog/forum sitelerini kullanma: "
        + ", ".join(clean_domains)
        + f". Arama sorgularında şu mantığı uygula: ({site_hints}). "
        "Açıklamada kullandığın kaynağın alan adını belirt."
    )


def generate_batch_questions(
    client: genai.Client,
    model_name: str,
    context_text: str,
    uploaded_file_refs: list,
    count: int,
    difficulty: str,
    use_search: bool,
    trusted_domains: list[str],
    max_retries: int = 3,
) -> list[dict]:
    """Metin veya Files API PDF referansları üzerinden MCQ üretir."""
    source_rule = build_trusted_sources_instruction(trusted_domains) if use_search else ""

    prompt_parts = [
        f"Radyofarmasi ders kaynaklarına dayanarak TAM {count} adet Türkçe çoktan seçmeli (MCQ) sınav sorusu üret.",
        f"Zorluk seviyesi: {difficulty}",
        "Zorunlu kurallar:",
        '1. Her soruda mutlaka "question" alanı olsun.',
        '2. Her soruda mutlaka "options" anahtarı altında TAM 4 adet metin şıkkı olsun.',
        '3. "options" alanını asla boş bırakma ve farklı bir isimle yazma.',
        '4. "answer_index" 0 ile 3 arasında bir tam sayı olsun.',
        '5. "explanation", "topic" ve "difficulty" alanlarını doldur.',
    ]
    if source_rule:
        prompt_parts.append(source_rule)

    if context_text.strip():
        prompt_parts.append(f"Ders Notları (Metin):\n{context_text[:55000]}")
    if uploaded_file_refs:
        prompt_parts.append(
            "Not: Ekli PDF dosyalarının sayfalarını doğrudan okuyarak tüm dosyalardan dengeli soru üret."
        )

    contents = ["\n".join(prompt_parts)]
    for ref in uploaded_file_refs:
        contents.append(ref)

    tools = [types.Tool(google_search=types.GoogleSearch())] if use_search else None

    for attempt in range(max_retries):
        try:
            config = types.GenerateContentConfig(
                temperature=0.35,
                response_mime_type="application/json",
                response_schema=QuizBatch,
                tools=tools,
            )
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )

            questions: list[dict] = []
            if response.parsed is not None:
                parsed_dict = response.parsed.model_dump()
                questions = normalize_questions(parsed_dict.get("questions", []))

            if not questions and response.text:
                questions = parse_questions_from_text(response.text)

            if questions:
                return questions[:count]

        except Exception as exc:
            err_str = str(exc)
            if "429" in err_str or "503" in err_str:
                time.sleep(5 * (attempt + 1))
            elif attempt == max_retries - 1:
                raise
            else:
                time.sleep(2)

    return []


# =========================
# 2. Streamlit UI
# =========================
st.set_page_config(page_title="Radyofarmasi Test Simülatörü", layout="wide")
st.title("Radyofarmasi Test Simülatörü")

for key, default in [
    ("questions", []),
    ("pdf_items", []),
    ("pdf_text", ""),
    ("pdf_file_refs", []),
    ("target_total", 0),
]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Ayarlar")

    env_key = os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input("Gemini API Key", value=env_key, type="password")

    model_name = st.selectbox(
        "Model",
        options=[
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-3.5-flash-lite",
        ],
        index=2,
    )

    difficulty = st.selectbox("Zorluk Seçimi", options=["Kolay", "Orta", "Zor"], index=1)
    total_questions = st.slider("Soru Sayısı (En Fazla 50)", min_value=5, max_value=50, value=20, step=5)
    batch_size = st.selectbox("Paket Boyutu", options=[5, 10, 15], index=1)
    pause_seconds = st.slider("Paketler Arası Bekleme (sn)", min_value=0, max_value=30, value=10)

    use_search = st.checkbox("Google Search Kullan", value=False)
    selected_domains = st.multiselect(
        "Güvenilir Radyofarmasi Kaynakları",
        options=DEFAULT_TRUSTED_DOMAINS,
        default=["iaea.org", "snmmi.org", "ema.europa.eu", "fda.gov"],
        disabled=not use_search,
    )
    extra_domains_raw = st.text_input(
        "Ek Kaynak Alan Adları (virgülle ayırın)",
        placeholder="ör. eczaci.org.tr, who.int",
        disabled=not use_search,
    )

    st.subheader("Büyük PDF Sayfa Aralığı")
    start_page = st.number_input("Başlangıç Sayfası", min_value=1, value=1, step=1)
    end_page = st.number_input("Bitiş Sayfası", min_value=1, value=30, step=1)

trusted_domains = list(selected_domains)
if extra_domains_raw.strip():
    trusted_domains.extend([x.strip() for x in extra_domains_raw.split(",") if x.strip()])

uploaded_pdfs = st.file_uploader(
    f"Radyofarmasi PDF Yükle (Çoklu seçim — Dosya başı en fazla {MAX_FILE_SIZE_MB:.0f} MB)",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_pdfs:
    accepted_items = []
    rejected_msgs = []

    for f in uploaded_pdfs:
        raw = f.getvalue()
        size_mb = len(raw) / (1024 * 1024)
        if len(raw) <= MAX_FILE_SIZE_BYTES:
            accepted_items.append({"name": f.name, "bytes": raw, "size_mb": size_mb})
        else:
            rejected_msgs.append(f"{f.name} ({size_mb:.2f} MB > {MAX_FILE_SIZE_MB:.0f} MB)")

    st.session_state.pdf_items = accepted_items

    if rejected_msgs:
        st.error(
            f"Aşağıdaki dosyalar {MAX_FILE_SIZE_MB:.0f} MB sınırını aştığı için alınmadı: "
            + ", ".join(rejected_msgs)
        )

    if accepted_items:
        st.caption(
            "Kabul edilen dosyalar: "
            + ", ".join(f"{x['name']} ({x['size_mb']:.2f} MB)" for x in accepted_items)
        )

if st.session_state.pdf_items:
    if st.button("PDF Metinlerini Çıkar / Hazırla"):
        if not api_key.strip():
            st.error("Önce Gemini API Key girin.")
        else:
            client = genai.Client(api_key=api_key.strip())
            text_parts = []
            file_refs = []

            with st.spinner("PDF dosyaları hazırlanıyor..."):
                for item in st.session_state.pdf_items:
                    txt = extract_pdf_text(
                        item["bytes"],
                        int(start_page),
                        int(end_page),
                        label=item["name"],
                    )
                    if len(txt.strip()) >= 100:
                        text_parts.append(txt)
                    else:
                        pdf_slice = slice_pdf_bytes(item["bytes"], int(start_page), int(end_page))
                        ref = upload_pdf_to_files_api(client, pdf_slice)
                        file_refs.append(ref)

            st.session_state.pdf_text = "\n\n".join(text_parts)
            st.session_state.pdf_file_refs = file_refs

            st.success(
                f"Hazırlandı: {len(st.session_state.pdf_items)} dosya | "
                f"Metin: {len(st.session_state.pdf_text)} karakter | "
                f"Görsel/Files API PDF: {len(file_refs)} parça."
            )

col_gen, col_cont, col_clear = st.columns([2, 2, 1])
with col_gen:
    start_gen = st.button("Sınav Üret", type="primary", use_container_width=True)
with col_cont:
    continue_gen = st.button("Kalan Soruları Tamamla", use_container_width=True)
with col_clear:
    if st.button("Temizle", use_container_width=True):
        st.session_state.questions = []
        st.session_state.target_total = 0
        st.rerun()

if not api_key.strip():
    st.info("Devam etmek için sol menüye Gemini API Key girin.")
    st.stop()

client = genai.Client(api_key=api_key.strip())

if start_gen:
    has_source = bool(st.session_state.pdf_text.strip()) or bool(st.session_state.pdf_file_refs)
    if not has_source:
        st.error(
            f"Önce {MAX_FILE_SIZE_MB:.0f} MB altı PDF(ler) yükleyin ve "
            "'PDF Metinlerini Çıkar / Hazırla' butonuna basın."
        )
    else:
        st.session_state.questions = []
        st.session_state.target_total = total_questions
        continue_gen = True

if continue_gen:
    target = st.session_state.target_total or total_questions
    current_qs = normalize_questions(st.session_state.questions)
    remaining = max(0, target - len(current_qs))
    has_source = bool(st.session_state.pdf_text.strip()) or bool(st.session_state.pdf_file_refs)

    if remaining == 0:
        st.success("Hedeflenen soru sayısına ulaşıldı.")
    elif not has_source:
        st.error("PDF kaynağı bulunamadı.")
    else:
        progress = st.progress(min(1.0, len(current_qs) / max(1, target)))
        status = st.empty()

        while len(current_qs) < target:
            need = min(batch_size, target - len(current_qs))
            status.info(f"Paket üretiliyor... ({len(current_qs)}/{target})")

            try:
                batch = generate_batch_questions(
                    client=client,
                    model_name=model_name,
                    context_text=st.session_state.pdf_text,
                    uploaded_file_refs=st.session_state.pdf_file_refs,
                    count=need,
                    difficulty=difficulty,
                    use_search=use_search,
                    trusted_domains=trusted_domains,
                )
            except Exception as exc:
                st.error(f"Üretim sırasında hata: {exc}")
                break

            if not batch:
                st.warning("Bu paketten geçerli şıklı soru gelmedi; devam etmek için tekrar deneyin.")
                break

            current_qs.extend(batch)
            current_qs = normalize_questions(current_qs)[:target]
            st.session_state.questions = current_qs
            progress.progress(min(1.0, len(current_qs) / max(1, target)))

            if len(current_qs) < target and pause_seconds > 0:
                time.sleep(pause_seconds)

        status.success(f"Tamamlanan soru sayısı: {len(st.session_state.questions)}/{target}")


# =========================
# 3. Render Questions Safely
# =========================
raw_state_qs = st.session_state.get("questions", [])
questions = normalize_questions(raw_state_qs)
skipped_count = len(raw_state_qs) - len(questions)

if skipped_count > 0:
    st.warning(
        f"{skipped_count} soru eksik/bozuk 'options' alanı nedeniyle atlandı. "
        "'Kalan Soruları Tamamla' ile tekrar üretebilirsiniz."
    )

if questions:
    st.divider()
    score = 0
    answered = 0

    for idx, q in enumerate(questions):
        opts = q.get("options") or []
        if len(opts) < 2:
            continue

        st.markdown(f"**S{idx + 1}. {q['question']}**")
        st.caption(f"Konu: {q.get('topic', 'Genel')} | Zorluk: {q.get('difficulty', 'Orta')}")

        selected_idx = st.radio(
            "Şık seçin:",
            options=list(range(len(opts))),
            format_func=lambda i, o=opts: f"{chr(65 + i)}) {o[i]}" if 0 <= i < len(o) else "",
            key=f"q_radio_{idx}",
            index=None,
        )

        if selected_idx is not None:
            answered += 1
            correct_idx = q.get("answer_index", 0)
            if selected_idx == correct_idx:
                score += 1
                st.success(f"Doğru! ({chr(65 + correct_idx)})")
            else:
                correct_text = opts[correct_idx] if 0 <= correct_idx < len(opts) else ""
                st.error(f"Yanlış. Doğru şık: {chr(65 + correct_idx)}) {correct_text}")

            if q.get("explanation"):
                st.caption(f"Açıklama: {q['explanation']}")

        st.write("---")

    if answered > 0:
        st.subheader(f"Sonuç: {score} / {answered} doğru")