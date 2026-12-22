"""Advanced RAG Document Intelligence System - FastAPI backend.

Upload multiple PDFs, then ask questions. Retrieval is hybrid:
semantic search (embeddings + ChromaDB when available) combined with
keyword search (TF-IDF), followed by reranking and a hallucination
check that verifies the answer is grounded in the retrieved passages.
Answers come from a selectable LLM: GPT, Claude, or Gemini.
"""
import os
import re
import tempfile

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
app = FastAPI(title="Advanced RAG Document Intelligence System")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CHUNKS = []
LAST_CHECK = {"text": "", "issues": [], "ai_review": ""}          # {"source", "page", "text"}
VECTORIZER = None
TFIDF_MATRIX = None
CHROMA = None        # optional semantic index


def chunk_text(text, size=900, overlap=150):
    out, start = [], 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            out.append(piece)
        start += size - overlap
    return out


def rebuild_indexes():
    global VECTORIZER, TFIDF_MATRIX, CHROMA
    texts = [c["text"] for c in CHUNKS]
    VECTORIZER = TfidfVectorizer(stop_words="english")
    TFIDF_MATRIX = VECTORIZER.fit_transform(texts)
    try:
        import chromadb
        client = chromadb.Client()
        try:
            client.delete_collection("docs")
        except Exception:
            pass
        CHROMA = client.create_collection("docs")
        CHROMA.add(documents=texts, ids=[str(i) for i in range(len(texts))])
    except Exception:
        CHROMA = None  # semantic search falls back to TF-IDF only


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    added = 0
    for f in files:
        reader = PdfReader(f.file)
        for page_no, page in enumerate(reader.pages, start=1):
            for piece in chunk_text(page.extract_text() or ""):
                CHUNKS.append({"source": f.filename, "page": page_no, "text": piece})
                added += 1
    if CHUNKS:
        rebuild_indexes()
    return {"documents": len(files), "chunks_added": added,
            "total_chunks": len(CHUNKS), "semantic_search": CHROMA is not None}


def hybrid_search(question, top_k=8):
    """Combine keyword (TF-IDF) and semantic (Chroma) scores."""
    scores = {}
    q_vec = VECTORIZER.transform([question])
    kw = cosine_similarity(q_vec, TFIDF_MATRIX).flatten()
    for i, s in enumerate(kw):
        scores[i] = scores.get(i, 0) + 0.5 * float(s)
    if CHROMA is not None:
        result = CHROMA.query(query_texts=[question], n_results=min(top_k, len(CHUNKS)))
        for idx, dist in zip(result["ids"][0], result["distances"][0]):
            scores[int(idx)] = scores.get(int(idx), 0) + 0.5 * (1 - dist)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return [(CHUNKS[i], s) for i, s in ranked if s > 0]


def rerank(question, results, top_k=4):
    """Rerank by exact keyword overlap on top of the hybrid score."""
    words = set(re.findall(r"[a-z0-9]+", question.lower()))
    def boost(item):
        chunk, score = item
        overlap = len(words & set(re.findall(r"[a-z0-9]+", chunk["text"].lower())))
        return score + 0.05 * overlap
    return sorted(results, key=boost, reverse=True)[:top_k]


def hallucination_check(answer, context):
    """Flag answer sentences whose key words do not appear in the context."""
    context_words = set(re.findall(r"[a-z0-9]+", context.lower()))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 25]
    unsupported = []
    for s in sentences:
        words = [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3]
        if words and sum(w in context_words for w in words) / len(words) < 0.45:
            unsupported.append(s)
    return {"grounded": not unsupported, "unsupported_sentences": unsupported}


def ask_llm(provider, question, context):
    prompt = ("Answer using ONLY the context. Cite sources like [file.pdf, page 3]. "
              "If the answer is not in the context, say so.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    if provider == "gemini":
        import google.generativeai as genai
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        return genai.GenerativeModel("gemini-2.5-flash").generate_content(prompt).text
    if provider == "gpt":
        from openai import OpenAI
        r = OpenAI(api_key=os.environ["OPENAI_API_KEY"]).chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content
    if provider == "claude":
        import anthropic
        r = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"]).messages.create(
            model="claude-3-5-haiku-latest", max_tokens=1024,
            messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
    raise ValueError(provider)


KEYS = {"gemini": "GEMINI_API_KEY", "gpt": "OPENAI_API_KEY", "claude": "ANTHROPIC_API_KEY"}


class AskRequest(BaseModel):
    question: str
    provider: str = "gemini"


@app.post("/ask")
def ask(req: AskRequest):
    if not CHUNKS:
        return {"error": "Upload documents first."}
    results = rerank(req.question, hybrid_search(req.question))
    if not results:
        return {"answer": "No relevant passage found.", "sources": []}
    context = "\n\n".join(f"[{c['source']}, page {c['page']}] {c['text']}" for c, _ in results)
    sources = [{"source": c["source"], "page": c["page"], "score": round(s, 3),
                "text": c["text"][:300]} for c, s in results]
    if not os.getenv(KEYS.get(req.provider, "")):
        return {"answer": None, "note": f"{KEYS.get(req.provider)} not set — showing passages only.",
                "sources": sources}
    answer = ask_llm(req.provider, req.question, context)
    return {"answer": answer, "sources": sources,
            "hallucination_check": hallucination_check(answer, context)}


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(CHUNKS), "semantic_search": CHROMA is not None}


@app.get("/")
def home():
    return FileResponse(os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html"))


# ---------- Requirement Checker ----------
VAGUE_WORDS = ["fast", "user-friendly", "user friendly", "easy", "good", "nice",
               "modern", "efficient", "quickly", "soon", "etc", "and so on",
               "as needed", "if possible", "proper", "best"]


def rule_based_checks(text):
    """Find common requirement mistakes without an LLM."""
    issues = []
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) > 15]
    for line in lines:
        low = line.lower()
        vague = [w for w in VAGUE_WORDS if w in low]
        if vague:
            issues.append({"type": "Unclear wording", "line": line[:160],
                           "detail": f"Words like {', '.join(vague)} are not measurable. "
                                     "Say exactly what is needed (how fast, how many, by when)."})
        if any(w in low for w in ["login", "sign in", "account"]) and \
           not any(w in low for w in ["password", "otp", "email", "google", "social"]):
            issues.append({"type": "Missing detail", "line": line[:160],
                           "detail": "Login is mentioned but the method is not clear "
                                     "(email/password, OTP, or social login?)."})
        if any(w in low for w in ["payment", "pay", "checkout"]) and \
           not any(w in low for w in ["card", "cash", "bank", "wallet", "gateway"]):
            issues.append({"type": "Missing detail", "line": line[:160],
                           "detail": "Payment is mentioned but the method is not clear "
                                     "(card, cash on delivery, bank, wallet?)."})
    low_all = text.lower()
    for topic, words in [("User roles", ["admin", "role", "permission"]),
                         ("Error handling", ["error", "invalid", "fail"]),
                         ("Notifications", ["notification", "email", "sms", "alert"]),
                         ("Deadline / timeline", ["deadline", "week", "month", "date"])]:
        if not any(w in low_all for w in words):
            issues.append({"type": "Missing section", "line": topic,
                           "detail": f"The document does not mention {topic.lower()}. "
                                     "The design team will ask about this later."})
    return issues


class RequirementRequest(BaseModel):
    text: str = ""
    provider: str = "gemini"


@app.post("/check-requirements")
def check_requirements(req: RequirementRequest):
    text = req.text.strip()
    if not text and CHUNKS:
        text = "\n".join(c["text"] for c in CHUNKS)
    if not text:
        return {"error": "Upload a requirement document first, or paste the requirements."}
    issues = rule_based_checks(text)
    LAST_CHECK["text"] = text
    LAST_CHECK["issues"] = issues
    LAST_CHECK["ai_review"] = ""
    result = {"issues": issues, "ready": len(issues) == 0,
              "summary": f"{len(issues)} issue(s) found." if issues
                         else "No common mistakes found. Document looks ready for design."}
    if os.getenv(KEYS.get(req.provider, "")):
        prompt = (
            "You are a senior software analyst. Review these stakeholder requirements.\n"
            "1) List mistakes: unclear, missing, or conflicting points that will cause "
            "problems in design.\n"
            "2) Then write a clean, ready-for-design version of the requirements.\n\n"
            f"Requirements:\n{text[:12000]}"
        )
        try:
            result["ai_review"] = ask_llm(req.provider, "Review the requirements.", prompt)
            LAST_CHECK["ai_review"] = result["ai_review"]
        except Exception as e:
            result["ai_review"] = f"AI review failed: {e}"
    else:
        result["note"] = "Add an API key for a full AI review and a ready-for-design document."
    return result


# ---------- Download clean document ----------

def clean_document_text():
    text = LAST_CHECK["text"]
    issues = LAST_CHECK["issues"]
    lines = ["ReqLens - Requirement Review", "=" * 40, "",
             f"Issues found: {len(issues)}", ""]
    for i, issue in enumerate(issues, 1):
        lines += [f"{i}. [{issue['type']}] {issue['line']}",
                  f"   Fix: {issue['detail']}", ""]
    if LAST_CHECK["ai_review"]:
        lines += ["AI Review and Ready-for-Design Document", "-" * 40,
                  LAST_CHECK["ai_review"], ""]
    lines += ["Original Requirements", "-" * 40, text]
    return "\n".join(lines)


@app.get("/download-report")
def download_report(format: str = "pdf"):
    if not LAST_CHECK["text"]:
        return {"error": "Run Check Requirements first."}
    content = clean_document_text()
    if format == "docx":
        from docx import Document
        doc = Document()
        doc.add_heading("ReqLens - Requirement Review", level=1)
        for line in content.splitlines()[2:]:
            doc.add_paragraph(line)
        path = os.path.join(tempfile.gettempdir(), "reqlens-report.docx")
        doc.save(path)
        return FileResponse(path, filename="ReqLens-Requirement-Report.docx")
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in content.splitlines():
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 6, line.encode("latin-1", "replace").decode("latin-1") or " ")
    path = os.path.join(tempfile.gettempdir(), "reqlens-report.pdf")
    pdf.output(path)
    return FileResponse(path, filename="ReqLens-Requirement-Report.pdf")