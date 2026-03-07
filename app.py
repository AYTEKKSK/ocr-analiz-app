# -*- coding: utf-8 -*-
import sys
import os
import base64
import uuid

os.chdir(os.path.dirname(os.path.abspath(__file__)))

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# Tesseract binary yolu
try:
    import pytesseract
    TESSERACT_CMD = os.environ.get('TESSERACT_CMD', '/usr/bin/tesseract')
    if os.path.exists(TESSERACT_CMD):
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
except ImportError:
    pass

# Tessdata dizini
TESSDATA_DIR = os.environ.get('TESSDATA_DIR', '/usr/share/tesseract-ocr/4.00/tessdata')
TESSERACT_CONFIG = f'--tessdata-dir "{TESSDATA_DIR}"'


def _get_ocr_lang():
    """Kurulu dil paketlerine göre en uygun lang string döndür."""
    try:
        if os.path.exists(os.path.join(TESSDATA_DIR, 'tur.traineddata')):
            return 'tur+eng'
        return 'eng'
    except Exception:
        return 'eng'

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'ocr-analiz-secret-key-2024')
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {
    'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp', 'mpo', 'heic',
    'pdf', 'docx', 'txt'
}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():
    """Save uploaded file, return filename and optional preview."""
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'Dosya bulunamadı'})

    file = request.files['file']
    if not file or file.filename == '':
        return jsonify({'success': False, 'error': 'Dosya seçilmedi'})

    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': 'Desteklenmeyen dosya türü'})

    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex[:16]}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_name)
    file.save(filepath)

    preview = None
    file_type = ext

    # Generate preview
    image_exts = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp', 'mpo'}
    if ext in image_exts:
        try:
            from PIL import Image
            img = Image.open(filepath)
            # Thumbnail for preview
            img.thumbnail((600, 600))
            import io
            buf = io.BytesIO()
            fmt = 'PNG' if ext not in ('jpg', 'jpeg') else 'JPEG'
            img.save(buf, format=fmt)
            preview = f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()
        except Exception:
            preview = None
    elif ext == 'txt':
        try:
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                preview = f.read(500)
        except Exception:
            preview = None

    return jsonify({
        'success': True,
        'filename': unique_name,
        'filepath': filepath,
        'file_type': file_type,
        'preview': preview
    })


@app.route('/analyze', methods=['POST'])
def analyze():
    """Run OCR and/or AI analysis on the uploaded file."""
    data = request.get_json() or {}
    filename = data.get('filename', '')

    if not filename:
        return jsonify({'success': False, 'error': 'Dosya adı gerekli'})

    # Sanitize - only allow safe filenames within uploads folder
    safe_name = os.path.basename(filename)
    filepath = os.path.join(UPLOAD_FOLDER, safe_name)

    if not os.path.exists(filepath):
        return jsonify({'success': False, 'error': 'Dosya bulunamadı'})

    ext = safe_name.rsplit('.', 1)[1].lower() if '.' in safe_name else ''
    image_exts = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp', 'mpo', 'heic'}

    result = {'success': True}

    # --- TEXT FILES ---
    if ext == 'txt':
        try:
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                text = f.read()
            result['text'] = text
            result['analysis_mode'] = 'metin'
            result['analysis_decision'] = '📄 Metin dosyası - içerik okundu'
            # OCR result node kept for UI compatibility
            result['ocr'] = {'text': text, 'confidence': 100.0}
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})

    # --- PDF ---
    elif ext == 'pdf':
        text = ''
        try:
            import pdfplumber
            with pdfplumber.open(filepath) as pdf:
                text = '\n'.join(p.extract_text() or '' for p in pdf.pages)
        except ImportError:
            try:
                import PyPDF2
                with open(filepath, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    text = '\n'.join(p.extract_text() or '' for p in reader.pages)
            except Exception as e2:
                text = f'PDF okunamadı: {e2}'
        except Exception as e:
            text = f'PDF okunamadı: {e}'

        result['text'] = text
        result['analysis_mode'] = 'metin'
        result['analysis_decision'] = '📋 PDF dosyası - metin çıkarıldı'
        result['ocr'] = {'text': text, 'confidence': 90.0}

    # --- DOCX ---
    elif ext == 'docx':
        try:
            import docx
            doc = docx.Document(filepath)
            text = '\n'.join(p.text for p in doc.paragraphs)
            result['text'] = text
            result['analysis_mode'] = 'metin'
            result['analysis_decision'] = '📝 DOCX dosyası - metin çıkarıldı'
            result['ocr'] = {'text': text, 'confidence': 100.0}
        except ImportError:
            return jsonify({'success': False, 'error': 'DOCX desteği için python-docx gerekli'})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})

    # --- IMAGES ---
    elif ext in image_exts:
        try:
            import pytesseract
            from PIL import Image
            img = Image.open(filepath)
            ocr_lang = _get_ocr_lang()

            # OCR - try Turkish and English
            try:
                ocr_data = pytesseract.image_to_data(img, lang=ocr_lang, config=TESSERACT_CONFIG, output_type=pytesseract.Output.DICT)
                texts = [t for t, c in zip(ocr_data['text'], ocr_data['conf'])
                         if t.strip() and int(c) > 30]
                confidences = [int(c) for t, c in zip(ocr_data['text'], ocr_data['conf'])
                               if t.strip() and int(c) > 30]
                ocr_text = ' '.join(texts)
                avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
            except Exception:
                try:
                    ocr_text = pytesseract.image_to_string(img, lang=ocr_lang, config=TESSERACT_CONFIG)
                except Exception:
                    ocr_text = pytesseract.image_to_string(img, lang='eng')
                avg_conf = 70.0

            has_text = bool(ocr_text.strip())
            result['analysis_mode'] = 'metin' if has_text else 'gorsel'
            result['analysis_decision'] = (
                f'📝 Resimde metin tespit edildi (OCR güven: {avg_conf:.1f}%)'
                if has_text else
                '🖼️ Resimde metin bulunamadı - görsel analiz modu'
            )
            result['ocr'] = {'text': ocr_text, 'confidence': avg_conf}

            # AI visual analysis via Ollama (best effort)
            if not has_text:
                try:
                    import requests as _req
                    ollama_url = 'http://127.0.0.1:11434/api/tags'
                    resp = _req.get(ollama_url, timeout=3)
                    if resp.ok:
                        models = [m['name'] for m in resp.json().get('models', [])]
                        vision_models = [m for m in models
                                         if any(k in m.lower() for k in ['llava', 'vision', 'clip'])]
                        if vision_models:
                            model = vision_models[0]
                            with open(filepath, 'rb') as f:
                                img_b64 = base64.b64encode(f.read()).decode()
                            payload = {
                                'model': model,
                                'prompt': 'Describe this image in detail.',
                                'images': [img_b64],
                                'stream': False
                            }
                            ai_resp = _req.post(
                                'http://127.0.0.1:11434/api/generate',
                                json=payload, timeout=30
                            )
                            if ai_resp.ok:
                                analysis_en = ai_resp.json().get('response', '').strip()
                                result['ai'] = {
                                    'analysis': analysis_en,
                                    'analysis_tr': '',
                                    'model': model
                                }
                except Exception:
                    pass

        except ImportError:
            return jsonify({'success': False, 'error': 'OCR için pytesseract ve Pillow gerekli'})
        except Exception as e:
            return jsonify({'success': False, 'error': f'Analiz hatası: {str(e)}'})

    else:
        return jsonify({'success': False, 'error': f'Desteklenmeyen dosya türü: {ext}'})

    return jsonify(result)



# ── PWA ──────────────────────────────────────────
@app.route('/manifest.json')
def pwa_manifest():
    return send_from_directory(app.static_folder, 'manifest.json',
                               mimetype='application/manifest+json')

@app.route('/sw.js')
def pwa_sw():
    resp = send_from_directory(app.static_folder, 'sw.js',
                               mimetype='application/javascript')
    resp.headers['Service-Worker-Allowed'] = '/'
    return resp
# ─────────────────────────────────────────────────


# --- Groq API key ---
_GROQ_KEY_O = os.environ.get('GROQ_API_KEY', '')

@app.route('/api/groq-explain', methods=['POST'])
def groq_explain():
    import requests as _req
    data = request.get_json() or {}
    ocr_text = (data.get('text') or '').strip()
    question = (data.get('question') or 'Bu metni Turkce olarak acikla ve ozetle.').strip()
    if not ocr_text:
        return jsonify({'success': False, 'error': 'Metin bos'})
    if not _GROQ_KEY_O:
        return jsonify({'success': False, 'error': 'Groq API key bulunamadi'})
    try:
        r = _req.post('https://api.groq.com/openai/v1/chat/completions',
            headers={'Authorization': f'Bearer {_GROQ_KEY_O}', 'Content-Type': 'application/json'},
            json={'model': 'llama-3.3-70b-versatile', 'messages': [
                {'role': 'system', 'content': 'Sen bir belge analiz uzmanissin. OCR ile taranmis metinleri analiz edersin. Turkce cevap ver.'},
                {'role': 'user', 'content': f'{question}\n\nMETIN:\n{ocr_text[:8000]}'}
            ], 'max_tokens': 1024, 'temperature': 0.4},
            timeout=20)
        if r.ok:
            answer = r.json()['choices'][0]['message']['content'].strip()
            return jsonify({'success': True, 'explanation': answer, 'model': 'groq:llama-3.3-70b'})
        return jsonify({'success': False, 'error': f'Groq hata: {r.status_code}'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    print('OCR Analiz Uygulaması başlatılıyor: http://localhost:5059')
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5059)), debug=False, use_reloader=False)
