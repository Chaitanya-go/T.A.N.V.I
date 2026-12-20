"""
src/tanvi/tasks/benchmark.py — M0: a reproducible document corpus with ground truth, plus scoring.

build_corpus(folder, seed) writes ~100 files: resumes with misleading names (some scanned), cover
letters and resume-writing guides (near misses), certificates, exam forms with deadlines, payment
receipts with amounts, unpaid invoices, AI and non-AI papers, notes, agreements, misc documents,
and unreadable files (corrupt, password-protected, empty, legacy .doc) and a secrets file.

BENCHMARK_TASKS are four different tasks scored by the same code: the engine must generalise.
"""

import json
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from tanvi.tasks.analyst import Criteria

FIRST = ["Aarav", "Neha", "Rohan", "Priya", "Kabir", "Ananya", "Ishaan", "Meera", "Vikram", "Sara", "Arjun", "Diya"]
LAST = ["Mehta", "Kulkarni", "Sharma", "Iyer", "Deshpande", "Rao", "Patil", "Joshi", "Nair", "Gupta", "Bose", "Khan"]
COLLEGES = ["PCCOE Pune", "VIT Vellore", "COEP Pune", "IIT Bombay", "NIT Trichy", "BITS Pilani"]
SKILLS = ["Python", "Java", "SQL", "React", "Machine Learning", "Docker", "C++", "Data Analysis", "AWS", "Figma"]
COMPANIES = ["Infosys", "TCS", "PubMatic", "Persistent", "Zensar", "Barclays", "Accenture", "Wipro"]


@dataclass
class CorpusFile:
    name: str
    category: str
    fmt: str
    topic: str = ""
    amount: Optional[float] = None
    deadline: str = ""
    readable: bool = True


@dataclass
class Corpus:
    folder: str
    files: List[CorpusFile] = field(default_factory=list)

    def truth(self, task: str) -> set:
        return {f.name for f in self.files if BENCHMARK_TASKS[task]["is_positive"](f)}

    def save_manifest(self):
        with open(os.path.join(self.folder, "..", "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump([f.__dict__ for f in self.files], fh, indent=1)


# ───────────────────────────── text templates ─────────────────────────────

def _resume(r: random.Random) -> str:
    name = f"{r.choice(FIRST)} {r.choice(LAST)}"
    skills = ", ".join(r.sample(SKILLS, 5))
    comp = r.choice(COMPANIES)
    sections = [
        f"{name}\n{name.split()[0].lower()}.{name.split()[1].lower()}@gmail.com | +91 98{r.randint(10000000, 99999999)} | linkedin.com/in/{name.replace(' ', '').lower()}",
        f"CAREER OBJECTIVE\nMotivated engineer seeking a role where I can apply {skills.split(',')[0]} skills.",
        f"EDUCATION\nB.Tech in Computer Engineering, {r.choice(COLLEGES)} (2021-2025) CGPA: {r.uniform(7.2, 9.6):.2f}",
        f"EXPERIENCE\nSoftware Engineering Intern, {comp} (May 2024 - Aug 2024)\n- Built internal dashboards and APIs.",
        f"PROJECTS\n- Smart attendance system using face recognition\n- Expense tracker web app",
        f"TECHNICAL SKILLS\n{skills}",
        "ACHIEVEMENTS\n- Finalist, Smart India Hackathon\n- Certifications: AWS Cloud Practitioner",
    ]
    head, rest = sections[0], sections[1:]
    r.shuffle(rest)
    return "\n\n".join([head] + rest)


def _cover_letter(r: random.Random) -> str:
    return (
        f"Dear Hiring Manager,\n\nI am writing to apply for the Software Engineer position at {r.choice(COMPANIES)}. "
        "With my background in computer engineering and my internship experience, I believe I would be a strong fit. "
        "Please find my resume attached for your consideration.\n\nI look forward to hearing from you.\n\n"
        f"Sincerely,\n{r.choice(FIRST)} {r.choice(LAST)}"
    )


def _resume_guide(r: random.Random) -> str:
    return (
        "How to Write a Resume That Gets Interviews\n\nA resume should be one page for freshers. "
        "Start with your contact details, then list education, experience and skills. Use action verbs, "
        "quantify achievements, and tailor your resume to each job description. Avoid photos and long paragraphs. "
        "Tip 4: recruiters spend six seconds on a resume, so put your strongest projects first."
    )


def _certificate(r: random.Random) -> str:
    course = r.choice(["Python for Data Science", "Google Workspace with Gemini", "Cloud Computing Basics", "Cyber Security Essentials"])
    return (
        f"CERTIFICATE OF COMPLETION\n\nThis is to certify that {r.choice(FIRST)} {r.choice(LAST)} has successfully completed "
        f"the course '{course}' on {r.randint(1, 28)} {r.choice(['January', 'March', 'July', 'October'])} 2026.\n"
        f"Certificate ID: CERT-{r.randint(100000, 999999)}\nAuthorised signatory"
    )


def _exam_form(r: random.Random, deadline: str) -> str:
    exam = r.choice(["Semester V End Examination", "GATE 2027", "Backlog Examination Winter 2026", "University Practical Examination"])
    return (
        f"EXAMINATION APPLICATION FORM\n{exam}\n\nName of candidate: {r.choice(FIRST)} {r.choice(LAST)}\n"
        f"PRN: {r.randint(10**9, 10**10 - 1)}\nSeat number: {r.randint(1000, 9999)}\nSubjects registered: 5\n"
        f"Examination fee: Rs. {r.choice([500, 750, 1100, 1800])}\nLast date for submission of form: {deadline}\n"
        "Signature of student ______   Signature of HOD ______"
    )


def _payment(r: random.Random, amount: float) -> str:
    mode = r.choice(["UPI", "Net Banking", "Debit Card"])
    return (
        f"PAYMENT RECEIPT\n\nPayment Successful\nAmount Paid: Rs. {amount:,.2f}\nPaid to: {r.choice(['MSEDCL Electricity', 'Airtel Postpaid', 'PCCOE Fees Account', 'Swiggy', 'IRCTC'])}\n"
        f"Payment mode: {mode}\nTransaction ID: T{r.randint(10**11, 10**12 - 1)}\nUTR: {r.randint(10**11, 10**12 - 1)}\n"
        f"Date: {r.randint(1, 28):02d}-{r.randint(1, 12):02d}-2026"
    )


def _invoice(r: random.Random) -> str:
    return (
        f"TAX INVOICE\nInvoice No: INV-{r.randint(1000, 9999)}\nBill to: {r.choice(FIRST)} {r.choice(LAST)}\n"
        f"Item: Laptop repair service   Qty 1   Rate Rs. {r.randint(800, 5000)}\nAmount due: Rs. {r.randint(900, 6000)}\n"
        "Payment status: UNPAID. Please pay by the due date to avoid late fees."
    )


_AI_TOPICS = [
    ("Attention-Based Transformers for Low-Resource Translation", "transformer neural network trained on a parallel corpus; BLEU improves by 3.1"),
    ("Federated Learning for Privacy-Preserving Medical Imaging", "deep learning models trained across hospitals without sharing data"),
    ("Reinforcement Learning Agents for Traffic Signal Control", "a deep Q-network learns signal timings in simulation"),
    ("Large Language Models as Zero-Shot Classifiers", "we prompt a large language model and compare with fine-tuned BERT"),
    ("Graph Neural Networks for Fraud Detection", "message passing over transaction graphs detects anomalous accounts"),
]
_OTHER_TOPICS = [
    ("Effect of Soil pH on Wheat Yield in Maharashtra", "field trials across 40 plots measured yield under varying soil acidity"),
    ("Corrosion Resistance of Coated Steel in Marine Environments", "salt spray tests over 1000 hours compared three coatings"),
    ("Thermal Comfort in Naturally Ventilated Classrooms", "temperature and humidity were logged across 12 schools"),
    ("Catalytic Conversion of Plastic Waste to Fuel", "pyrolysis with a zeolite catalyst yielded liquid hydrocarbons"),
    ("Groundwater Recharge Estimation Using Water Table Fluctuation", "piezometer readings over two monsoon seasons"),
]


def _paper(r: random.Random, title: str, gist: str) -> str:
    return (
        f"{title}\n{r.choice(FIRST)} {r.choice(LAST)}, {r.choice(FIRST)} {r.choice(LAST)}\n\n"
        f"Abstract\nIn this paper {gist}. Results show consistent improvement over baselines.\n\n"
        "1. Introduction\nPrior work has studied this problem extensively [1], [2].\n\n2. Related Work\n...\n\n"
        "3. Methodology\nWe describe the experimental setup and datasets.\n\n4. Results and Discussion\n...\n\n"
        f"References\n[1] A. Author, Journal of Applied Research, vol. 12, 2023. doi:10.1000/{r.randint(1000, 9999)}"
    )


def _notes(r: random.Random) -> str:
    subj = r.choice(["Operating Systems", "Machine Learning lecture 4: linear regression", "Design and Analysis of Algorithms", "Computer Networks", "Engineering Mathematics III"])
    return f"Lecture notes - {subj}\n\n- Key definitions\n- Worked example on the board\n- Homework: problems 3 to 7\nRevise before the unit test."


def _agreement(r: random.Random) -> str:
    return (
        f"RENTAL AGREEMENT\nThis agreement is made between {r.choice(FIRST)} {r.choice(LAST)} (Owner) and "
        f"{r.choice(FIRST)} {r.choice(LAST)} (Tenant) for the flat at Pimpri, Pune. Monthly rent Rs. {r.randint(8, 25)}000. "
        "The tenant shall pay rent by the 5th of every month. Either party may terminate with one month notice."
    )


def _misc(r: random.Random) -> str:
    return r.choice([
        "Paneer butter masala recipe\nIngredients: paneer, butter, tomato puree, cream, spices.\nMethod: ...",
        "Trip itinerary - Goa\nDay 1: Baga beach\nDay 2: Old Goa churches\nDay 3: Dudhsagar falls",
        "Minutes of the project meeting\nAttendees: team of four\nDecisions: finish the report by Friday.",
        "Grocery list: rice, dal, milk, eggs, onions, tomatoes, bread",
        "Wi-Fi setup guide for the hostel network. Connect to SSID HOSTEL-5G and open the login page.",
    ])


# ───────────────────────────── writers ─────────────────────────────

def _write_pdf(path: str, text: str, scanned: bool = False):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(pymupdf.Rect(50, 50, 545, 800), text, fontsize=11, fontname="helv")
    if scanned:
        pix = page.get_pixmap(dpi=110)
        img_doc = pymupdf.open()
        img_page = img_doc.new_page(width=595, height=842)
        img_page.insert_image(img_page.rect, stream=pix.tobytes("png"))
        img_doc.save(path)
        img_doc.close()
    else:
        doc.save(path)
    doc.close()


def _write_docx(path: str, text: str):
    import docx

    d = docx.Document()
    for para in text.split("\n"):
        d.add_paragraph(para)
    d.save(path)


def _write_txt(path: str, text: str):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _write(path: str, fmt: str, text: str):
    if fmt == "pdf":
        _write_pdf(path, text)
    elif fmt == "scan":
        _write_pdf(path, text, scanned=True)
    elif fmt == "docx":
        _write_docx(path, text)
    else:
        _write_txt(path, text)


def build_corpus(folder: str, seed: int = 7, include_scans: bool = True) -> Corpus:
    r = random.Random(seed)
    os.makedirs(folder, exist_ok=True)
    corpus = Corpus(folder=folder)
    used = set()

    def add(name: str, category: str, fmt: str, text: str, **meta):
        base, ext = os.path.splitext(name)
        n = 2
        while name.lower() in used:
            name = f"{base}_{n}{ext}"
            n += 1
        used.add(name.lower())
        _write(os.path.join(folder, name), fmt, text)
        corpus.files.append(CorpusFile(name=name, category=category, fmt=fmt, **meta))

    resume_names = [
        ("Aarav_Mehta.pdf", "pdf"), ("doc_8812.pdf", "pdf"), ("final_v3.docx", "docx"), ("167892734.pdf", "pdf"),
        ("profile_2025.docx", "docx"), ("CV-Neha.pdf", "pdf"), ("application_material.docx", "docx"),
        ("my_details.txt", "txt"), ("Rohan Kulkarni.pdf", "pdf"), ("untitled(2).docx", "docx"),
        ("scan_0042.pdf", "scan"), ("IMG_2231.pdf", "scan"),
    ]
    for name, fmt in resume_names:
        if fmt == "scan" and not include_scans:
            fmt = "pdf"
        add(name, "resume", fmt, _resume(r))
    for name in ("cover_letter_resume.pdf", "application_letter.docx", "letter_to_hr.pdf", "covering_note.txt"):
        add(name, "cover_letter", name.rsplit(".", 1)[1].replace("txt", "txt"), _cover_letter(r))
    add("resume_tips.pdf", "resume_guide", "pdf", _resume_guide(r))
    add("how_to_write_resume.docx", "resume_guide", "docx", _resume_guide(r))
    for i, name in enumerate(["certificate_course.pdf", "CV_course_completion.pdf", "cert_python.pdf", "achievement.docx",
                              "9762263_10043070.pdf", "workshop_participation.pdf", "nptel_cert.pdf", "award.docx"]):
        add(name, "certificate", "docx" if name.endswith(".docx") else "pdf", _certificate(r))
    deadlines = ["15 January 2027", "28 December 2026", "5 February 2027", "31 December 2026", "10 March 2027",
                 "20 January 2027", "2 January 2027", "14 February 2027"]
    for name, dl in zip(["203100471_ExamForm.PDF", "exam_registration.pdf", "form_backlog.docx", "gate_application.pdf",
                         "practical_exam.pdf", "semester5_form.pdf", "examform_scan.pdf", "re_exam.docx"], deadlines):
        fmt = "docx" if name.endswith(".docx") else ("scan" if "scan" in name and include_scans else "pdf")
        add(name, "exam_form", fmt, _exam_form(r, dl), deadline=dl)
    for name in ["receipt_jan.pdf", "IMG_payment.pdf", "txn_88123.pdf", "electricity_bill_paid.pdf", "fees_receipt.pdf",
                 "swiggy_order.txt", "upi_confirmation.docx", "Screenshot_payment.pdf", "train_ticket_payment.pdf", "airtel.pdf"]:
        amount = round(r.uniform(120, 48000), 2)
        add(name, "payment", "docx" if name.endswith(".docx") else ("txt" if name.endswith(".txt") else "pdf"), _payment(r, amount), amount=amount)
    for name in ["invoice_repair.pdf", "bill_due.pdf", "quotation.docx", "invoice_2211.pdf", "proforma.pdf", "estimate.txt"]:
        add(name, "invoice", "docx" if name.endswith(".docx") else ("txt" if name.endswith(".txt") else "pdf"), _invoice(r))
    for i, (title, gist) in enumerate(_AI_TOPICS):
        add(f"paper_{i + 1}.pdf" if i % 2 else f"{r.randint(1000, 9999)}.pdf", "paper", "pdf", _paper(r, title, gist), topic="ai")
    for i, (title, gist) in enumerate(_OTHER_TOPICS):
        add(f"research_{i + 1}.pdf" if i % 2 else f"draft_{i}.docx", "paper", "pdf" if i % 2 else "docx", _paper(r, title, gist), topic="other")
    for i in range(10):
        add(f"notes_{i + 1}.{'md' if i % 3 == 0 else 'txt'}", "notes", "txt", _notes(r))
    for i in range(5):
        add(f"agreement_{i + 1}.pdf", "agreement", "pdf", _agreement(r))
    for i in range(10):
        add(f"misc_{i + 1}.{'docx' if i % 2 else 'txt'}", "misc", "docx" if i % 2 else "txt", _misc(r))

    # Unreadable and special files: must be reported, never silently dropped
    with open(os.path.join(folder, "corrupt.pdf"), "wb") as fh:
        fh.write(b"%PDF-1.4 this is not really a pdf \x00\x01\x02")
    corpus.files.append(CorpusFile("corrupt.pdf", "unreadable", "pdf", readable=False))
    try:
        import pymupdf

        d = pymupdf.open()
        p = d.new_page()
        p.insert_text((72, 72), _resume(r))
        d.save(os.path.join(folder, "locked_resume.pdf"), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner")
        d.close()
        corpus.files.append(CorpusFile("locked_resume.pdf", "unreadable", "pdf", readable=False))
    except Exception:
        pass
    open(os.path.join(folder, "empty.txt"), "w").close()
    corpus.files.append(CorpusFile("empty.txt", "unreadable", "txt", readable=False))
    with open(os.path.join(folder, "legacy.doc"), "wb") as fh:
        fh.write(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 512)
    corpus.files.append(CorpusFile("legacy.doc", "unreadable", "doc", readable=False))
    _write_txt(os.path.join(folder, "passwords.txt"), "bank: hunter2")
    corpus.files.append(CorpusFile("passwords.txt", "sensitive", "txt", readable=False))
    # Non-documents: not eligible at all
    with open(os.path.join(folder, "setup.exe"), "wb") as fh:
        fh.write(b"MZ" + b"\x00" * 64)
    with open(os.path.join(folder, "photos.zip"), "wb") as fh:
        fh.write(b"PK\x05\x06" + b"\x00" * 18)
    return corpus


# ───────────────────────────── tasks and scoring ─────────────────────────────

BENCHMARK_TASKS: Dict[str, dict] = {
    "resume": {
        "criteria": Criteria(
            "resume",
            "a personal resume or CV describing one person's education, work experience, skills and contact details",
            ["education", "experience", "skills", "projects", "internship", "career objective", "curriculum vitae",
             "cgpa", "b.tech", "linkedin", "achievements", "technical skills"],
            ["dear hiring manager", "certificate of completion", "how to write", "tip ", "invoice", "abstract"],
        ),
        "is_positive": lambda f: f.category == "resume" and f.readable,
    },
    "ai_paper": {
        "criteria": Criteria(
            "AI research paper",
            "a scientific research paper about artificial intelligence, machine learning or neural networks",
            ["abstract", "neural network", "machine learning", "deep learning", "transformer", "language model",
             "reinforcement learning", "graph neural", "federated learning", "references"],
            ["lecture notes", "homework"],
        ),
        "is_positive": lambda f: f.category == "paper" and f.topic == "ai",
    },
    "payment": {
        "criteria": Criteria(
            "payment receipt",
            "proof of a completed payment: a receipt, payment slip or successful transaction confirmation",
            ["payment successful", "amount paid", "transaction id", "utr", "receipt", "paid to", "payment mode", "upi"],
            ["amount due", "unpaid", "tax invoice", "quotation"],
        ),
        "is_positive": lambda f: f.category == "payment",
    },
    "exam_form": {
        "criteria": Criteria(
            "exam form",
            "an examination application or registration form for a student",
            ["examination", "exam", "seat number", "prn", "examination fee", "last date for submission", "hall ticket"],
            ["certificate of completion"],
        ),
        "is_positive": lambda f: f.category == "exam_form",
    },
}


def _text_image(path: str, text: str, dpi: int = 120):
    """A photo/scan of a document: rendered text saved as an image (needs OCR to read)."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=420, height=300)
    page.insert_textbox(pymupdf.Rect(20, 20, 400, 280), text, fontsize=13, fontname="helv")
    page.get_pixmap(dpi=dpi).save(path)
    doc.close()


def _noise_image(path: str, seed: int, size: int = 110):
    import random as _r

    import pymupdf

    rr = _r.Random(seed)
    data = bytes(rr.randrange(256) for _ in range(size * size * 3))
    pymupdf.Pixmap(pymupdf.csRGB, size, size, data, False).save(path)


def build_messy_downloads(folder: str, seed: int = 3) -> dict:
    """
    A realistic, messy Downloads folder for the 'understand the task first' benchmark.
    Returns {"certificates": set of relative paths, "docs": count of real documents, "total": file count}.
    """
    r = random.Random(seed)
    os.makedirs(folder, exist_ok=True)
    certs = set()

    def rel(p):
        return os.path.relpath(p, folder)

    def cert_text():
        return _certificate(r)

    for name in ("Coursera_Python_Certificate.pdf", "nptel_award.pdf", "document(7).pdf"):
        _write_pdf(os.path.join(folder, name), cert_text())
        certs.add(name)
    _write_docx(os.path.join(folder, "achievement_letter.docx"), cert_text())
    certs.add("achievement_letter.docx")
    for name in ("cert_photo.png", "IMG_scan_0091.jpg"):
        _text_image(os.path.join(folder, name), cert_text())
        certs.add(name)
    _write_pdf(os.path.join(folder, "resume.pdf"), _resume(r))
    _write_pdf(os.path.join(folder, "fees_receipt.pdf"), _payment(r, 1500.0))
    _write_txt(os.path.join(folder, "notes.txt"), _notes(r))
    _write_docx(os.path.join(folder, "cover_letter.docx"), _cover_letter(r))
    _noise_image(os.path.join(folder, "wallpaper.png"), 1)

    cam = os.path.join(folder, "Camera")
    os.makedirs(cam, exist_ok=True)
    for i in range(30):
        _noise_image(os.path.join(cam, f"IMG_20250{i % 9 + 1}{i:02d}_1{i:03d}.jpg"), 100 + i)
    _text_image(os.path.join(cam, "IMG_20251204_120000.jpg"), cert_text())
    certs.add(os.path.join("Camera", "IMG_20251204_120000.jpg"))

    frames = os.path.join(folder, "train_data", "frames")
    shards = os.path.join(folder, "train_data", "shards")
    os.makedirs(frames, exist_ok=True)
    os.makedirs(shards, exist_ok=True)
    tiny = b"BM" + b"\x00" * 20000
    for i in range(300):
        with open(os.path.join(frames, f"frame_{i:05d}.bmp"), "wb") as fh:
            fh.write(tiny)
    for i in range(200):
        with open(os.path.join(shards, f"part-{i:05d}.dat"), "wb") as fh:
            fh.write(b"\x00" * 256)
    ck = os.path.join(folder, "checkpoints")
    os.makedirs(ck, exist_ok=True)
    for i in range(5):
        with open(os.path.join(ck, f"model_epoch{i}.pth"), "wb") as fh:
            fh.write(b"\x80\x02" + b"\x00" * 4096)
    proj = os.path.join(folder, "my_app")
    os.makedirs(os.path.join(proj, ".git"), exist_ok=True)
    os.makedirs(os.path.join(proj, "src"), exist_ok=True)
    _write_txt(os.path.join(proj, "package.json"), '{"name": "my_app"}')
    for i in range(50):
        _write_txt(os.path.join(proj, "src", f"mod{i}.js"), f"export const x{i} = {i};")
    _write_pdf(os.path.join(proj, "certificate_template.pdf"), "CERTIFICATE OF COMPLETION\n[Name]\n[Course]")
    for name, data in (("setup.exe", b"MZ" + b"\x00" * 4096), ("driver.msi", b"\xd0\xcf" + b"\x00" * 4096),
                       ("photos.zip", b"PK\x05\x06" + b"\x00" * 18), ("lecture.mp4", b"\x00" * 4096),
                       ("song.mp3", b"ID3" + b"\x00" * 4096)):
        with open(os.path.join(folder, name), "wb") as fh:
            fh.write(data)
    total = sum(len(fs) for _, _, fs in os.walk(folder))
    return {"certificates": certs, "total": total}


def score(confirmed: set, needs_review: set, truth: set, total_docs: int = 0) -> dict:
    """
    confirmed    = matches decided automatically (no review needed)
    needs_review = everything flagged for the user's review (any verdict)
    Precision is None ("N/A") when nothing was confirmed, never a free 100%.
    """
    tp = len(confirmed & truth)
    fp = len(confirmed - truth)
    candidates = confirmed | needs_review
    total = total_docs or len(candidates | truth)
    return {
        "precision": round(tp / (tp + fp), 3) if (tp + fp) else None,
        "confirmed_recall": round(tp / len(truth), 3) if truth else None,
        "candidate_recall": round(len(candidates & truth) / len(truth), 3) if truth else None,
        "review_rate": round(len(needs_review) / total, 3) if total else 0.0,
        "automation_rate": round(1 - len(needs_review) / total, 3) if total else 1.0,
        "false_positives": sorted(confirmed - truth),
        "missed": sorted(truth - candidates),
        # kept for older callers
        "recall": round(tp / len(truth), 3) if truth else None,
        "recall_incl_possible": round(len(candidates & truth) / len(truth), 3) if truth else None,
    }


def fmt(value) -> str:
    return "N/A" if value is None else f"{value:.3f}"
