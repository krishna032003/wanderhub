import os
import re
import glob
import json
import base64
import tempfile
from io import BytesIO
from datetime import datetime
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from pypdf import PdfReader
import requests
from werkzeug.utils import secure_filename


# Basic text splitting (no langchain dependency)
def split_text(text, chunk_size=1000, chunk_overlap=200):
    """Simple text splitter"""
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunks.append(text[start:end])
        start = end - chunk_overlap if end < text_length else end
        if start <= 0:
            start = end

    return chunks


# Initialize environment
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KB_DIR = (
    os.path.join("/tmp", "knowledge-base")
    if os.environ.get("VERCEL")
    else os.path.join(BASE_DIR, "knowledge-base")
)
load_dotenv(os.path.join(BASE_DIR, ".env"))

print("=" * 60)
print("🚀 Tourist Assistant Backend Server")
print("=" * 60)

# Load API keys & model config
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_PLACES_API_KEY = os.getenv("GOOGLE_PLACES_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not GOOGLE_API_KEY:
    print("⚠️  WARNING: GOOGLE_API_KEY not found")
if not GOOGLE_PLACES_API_KEY:
    print("⚠️  WARNING: GOOGLE_PLACES_API_KEY not found")

# Initialize Flask App
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})


# Global state
current_location = None
last_ai_response = None
last_identified_location = None
knowledge_base = []  # Stores PDF content
conversation_history = []

# --- Helper Functions ---


def call_gemini_api(prompt, system_message=None):
    """Call Google Gemini API directly"""
    if not GOOGLE_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY is not configured")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

    full_prompt = prompt
    if system_message:
        full_prompt = f"{system_message}\n\n{prompt}"

    payload = {
        "contents": [{"parts": [{"text": full_prompt}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 2048},
    }

    headers = {"Content-Type": "application/json"}
    response = requests.post(
        f"{url}?key={GOOGLE_API_KEY}", json=payload, headers=headers, timeout=30
    )

    if response.status_code == 200:
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    error_detail = response.text
    try:
        error_detail = response.json().get("error", {}).get("message", response.text)
    except ValueError:
        pass
    print(f"❌ Gemini API error ({response.status_code}): {error_detail}")
    raise RuntimeError(f"Gemini API Error ({response.status_code}): {error_detail}")


def extract_pdf_with_gemini(file_path):
    """Fallback for scanned/image-based PDFs using Gemini multimodal API"""
    if not GOOGLE_API_KEY:
        return ""

    try:
        file_size = os.path.getsize(file_path)
        if file_size > 18 * 1024 * 1024:
            print(f"⚠️  PDF too large for inline Gemini extraction ({file_size} bytes)")
            return ""

        with open(file_path, "rb") as f:
            pdf_b64 = base64.b64encode(f.read()).decode("utf-8")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"inlineData": {"mimeType": "application/pdf", "data": pdf_b64}},
                        {
                            "text": (
                                "Extract all text, prices, inclusions, exclusions, "
                                "schedules, locations, and details from this PDF document "
                                "accurately. Preserve headings, bullet points, and numbers."
                            )
                        },
                    ]
                }
            ],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 8192},
        }
        response = requests.post(
            f"{url}?key={GOOGLE_API_KEY}",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=90,
        )
        if response.status_code == 200:
            data = response.json()
            extracted = data["candidates"][0]["content"]["parts"][0]["text"]
            print(f"✅ Gemini extracted {len(extracted)} chars from {os.path.basename(file_path)}")
            return extracted
        print(f"❌ Gemini PDF extraction error ({response.status_code}): {response.text[:200]}")
        return ""
    except Exception as e:
        print(f"❌ Gemini PDF extraction exception: {e}")
        return ""


def read_pdf(file_path):
    """Extract text from PDF, falling back to Gemini for scanned/image PDFs"""
    cache_path = f"{file_path}.txt"
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as cf:
                cached = cf.read()
            if cached.strip():
                return cached
        except Exception:
            pass

    text = ""
    try:
        pdf_reader = PdfReader(file_path)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        print(f"❌ Error reading PDF with pypdf: {e}")

    if len(text.strip()) < 50:
        print(f"🔍 Low/empty selectable text in {os.path.basename(file_path)}, using Gemini OCR fallback...")
        gemini_text = extract_pdf_with_gemini(file_path)
        if gemini_text.strip():
            text = gemini_text
            try:
                with open(cache_path, "w", encoding="utf-8") as cf:
                    cf.write(text)
            except Exception as ce:
                print(f"⚠️  Could not cache extracted text: {ce}")

    return text


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "has", "have", "how", "i", "in", "is", "it", "me", "my", "of",
    "on", "or", "please", "tell", "that", "the", "this", "to", "what",
    "when", "where", "which", "who", "why", "will", "with", "you", "your",
}


def _tokenize_keywords(text):
    words = re.findall(r"\b[a-z0-9]{2,}\b", text.lower())
    return [w for w in words if w not in STOPWORDS]


def load_knowledge_base():
    """Load PDFs into knowledge base"""
    global knowledge_base

    try:
        os.makedirs(KB_DIR, exist_ok=True)

        search_dirs = [KB_DIR]
        bundled_dir = os.path.join(BASE_DIR, "knowledge-base")
        if bundled_dir != KB_DIR and os.path.isdir(bundled_dir):
            search_dirs.append(bundled_dir)

        pdf_files = []
        seen_names = set()
        for d in search_dirs:
            for path in glob.glob(os.path.join(d, "*.pdf")):
                name = os.path.basename(path)
                if name not in seen_names:
                    seen_names.add(name)
                    pdf_files.append(path)

        if not pdf_files:
            print("ℹ️  No PDFs in knowledge base")
            knowledge_base = []
            return "No PDFs found"

        print(f"📚 Loading {len(pdf_files)} PDF(s)...")

        knowledge_base = []
        for pdf_file in pdf_files:
            filename = os.path.basename(pdf_file)
            print(f"   📄 Reading: {filename}")
            content = read_pdf(pdf_file)

            if content and content.strip():
                chunks = split_text(content)
                knowledge_base.append(
                    {
                        "filename": filename,
                        "content": content,
                        "chunks": chunks,
                        "size": os.path.getsize(pdf_file),
                    }
                )

        total_chunks = sum(len(doc["chunks"]) for doc in knowledge_base)
        print(f"✅ Loaded {len(knowledge_base)} file(s), {total_chunks} chunks")

        return f"Loaded {len(knowledge_base)} document(s) with {total_chunks} chunks"

    except Exception as e:
        print(f"❌ Error loading knowledge base: {e}")
        return f"Error: {str(e)}"


def search_knowledge_base(query, top_k=3):
    """Keyword search in knowledge base with stopword filtering and frequency scoring"""
    if not knowledge_base:
        return []

    query_keywords = set(_tokenize_keywords(query))
    if not query_keywords:
        query_keywords = set(re.findall(r"\b[a-z0-9]+\b", query.lower()))

    results = []
    for doc in knowledge_base:
        for i, chunk in enumerate(doc["chunks"]):
            chunk_tokens = re.findall(r"\b[a-z0-9]{2,}\b", chunk.lower())
            chunk_token_set = set(chunk_tokens)
            distinct_matches = sum(1 for kw in query_keywords if kw in chunk_token_set)
            if distinct_matches > 0:
                freq_score = sum(chunk_tokens.count(kw) for kw in query_keywords)
                score = (distinct_matches * 10) + freq_score
                results.append(
                    {
                        "filename": doc["filename"],
                        "chunk": chunk,
                        "score": score,
                        "chunk_index": i,
                    }
                )

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def search_attractions_with_gemini(location):
    """Fallback destination lookup when Google Places API is unavailable or denied"""
    if not GOOGLE_API_KEY:
        return {"location": location.strip(), "coordinates": None, "attractions": []}

    try:
        prompt = (
            f"Normalize this travel destination name (e.g. 'paris' -> 'Paris, France') "
            f"and list up to 5 top tourist attractions there. "
            f'Return ONLY valid JSON: {{"location": "...", "attractions": [{{"name": "...", "rating": "4.7"}}]}}\n\n'
            f'Destination: "{location}"'
        )
        raw = call_gemini_api(prompt).strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
        parsed = json.loads(raw)
        return {
            "location": parsed.get("location") or location.strip(),
            "coordinates": None,
            "attractions": parsed.get("attractions", []),
        }
    except Exception as e:
        print(f"⚠️  Gemini destination fallback used raw name: {e}")
        return {"location": location.strip(), "coordinates": None, "attractions": []}


def search_attractions(location):
    """Search Google Places API, falling back to Gemini if Places API is unavailable"""
    if not GOOGLE_PLACES_API_KEY:
        return search_attractions_with_gemini(location)

    try:
        # Geocode
        geocode_url = "https://maps.googleapis.com/maps/api/geocode/json"
        geocode_params = {"address": location, "key": GOOGLE_PLACES_API_KEY}
        geocode_response = requests.get(geocode_url, params=geocode_params, timeout=10)
        geocode_data = geocode_response.json()

        if geocode_data.get("status") != "OK":
            print(f"⚠️  Places Geocode status={geocode_data.get('status')}, falling back to Gemini")
            return search_attractions_with_gemini(location)

        location_data = geocode_data["results"][0]
        lat = location_data["geometry"]["location"]["lat"]
        lng = location_data["geometry"]["location"]["lng"]

        # Search places
        places_url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
        places_params = {
            "location": f"{lat},{lng}",
            "radius": 5000,
            "type": "tourist_attraction",
            "key": GOOGLE_PLACES_API_KEY,
        }
        places_response = requests.get(places_url, params=places_params, timeout=10)
        places_data = places_response.json()

        attractions = []
        for place in places_data.get("results", [])[:10]:
            attractions.append(
                {
                    "name": place["name"],
                    "rating": place.get("rating", "N/A"),
                    "vicinity": place.get("vicinity", "N/A"),
                }
            )

        return {
            "location": location_data["formatted_address"],
            "coordinates": {"lat": lat, "lng": lng},
            "attractions": attractions,
        }

    except Exception as e:
        print(f"❌ Places API error: {e}")
        return {"error": str(e)}


def fetch_live_weather(location_name, coordinates=None):
    """Fetch current weather using free Open-Meteo API (no key required)"""
    try:
        lat = coordinates.get("lat") if coordinates else None
        lng = coordinates.get("lng") if coordinates else None

        if lat is None or lng is None:
            query_city = location_name.split(",")[0].strip()
            geo = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": query_city, "count": 1, "language": "en", "format": "json"},
                timeout=8,
            ).json()
            results = geo.get("results") or []
            if not results:
                return None
            lat = results[0]["latitude"]
            lng = results[0]["longitude"]

        wx = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={"latitude": lat, "longitude": lng, "current_weather": "true"},
            timeout=8,
        ).json()
        cw = wx.get("current_weather")
        if not cw:
            return None

        code = cw.get("weathercode", 0)
        if code == 0:
            desc = "Clear"
        elif code in (1, 2, 3):
            desc = "Partly Cloudy"
        elif code in (45, 48):
            desc = "Foggy"
        elif code in (51, 53, 55, 61, 63, 65, 80, 81, 82):
            desc = "Rainy"
        elif code in (71, 73, 75, 85, 86):
            desc = "Snowy"
        elif code >= 95:
            desc = "Stormy"
        else:
            desc = "Mild"

        return {
            "temp_c": round(cw["temperature"]),
            "condition": desc,
            "location": location_name,
        }
    except Exception as e:
        print(f"⚠️  Weather lookup skipped: {e}")
        return None


def extract_location(message):
    """Extract location using Gemini"""
    prompt = (
        f"Extract the location or place name from this text. "
        f"Return ONLY the location name, nothing else. "
        f"If no location is mentioned, return 'None'.\n\n"
        f'Text: "{message}"'
    )

    try:
        location = call_gemini_api(prompt).strip()
    except Exception as e:
        print(f"⚠️  Location extraction skipped: {e}")
        return None

    if location.lower() in ["none", "not specified", "n/a", "no location"]:
        return None

    return location


def generate_chat_response(history, user_message):
    """Generate AI response"""
    global current_location, last_ai_response, last_identified_location

    system_message = (
        "You are an expert tourist assistant and travel guide. "
        "Provide helpful, accurate information about destinations, attractions, "
        "travel tips, and local culture. If relevant information from uploaded "
        "documents is provided, prioritize it to answer the user's question accurately. "
        "Keep responses concise (2-4 sentences) unless asked for details. Be friendly and enthusiastic."
    )

    # Build context from history
    context = ""
    for turn in history[-5:]:  # Last 5 turns
        if len(turn) >= 2:
            context += f"User: {turn[0]}\nAssistant: {turn[1]}\n\n"

    # Try to extract location
    location = extract_location(user_message)

    if not location and current_location:
        if any(
            kw in user_message.lower()
            for kw in ["attractions", "places", "visit", "see", "things to do"]
        ):
            location = current_location

    # Search attractions if location found
    attraction_context = ""
    if location and GOOGLE_PLACES_API_KEY:
        attractions_data = search_attractions(location)
        if "error" not in attractions_data:
            last_identified_location = attractions_data["location"]
            attraction_context = f"\n\nLocation: {attractions_data['location']}\n"
            attraction_context += "Top Attractions:\n"
            for i, att in enumerate(attractions_data["attractions"][:5], 1):
                attraction_context += f"{i}. {att['name']} (Rating: {att['rating']})\n"

    # Search knowledge base
    kb_context = ""
    kb_results = search_knowledge_base(user_message, top_k=5)
    if not kb_results and knowledge_base:
        # Fallback for broad queries (e.g. "summarize the brochure")
        for doc in knowledge_base:
            for idx, chunk in enumerate(doc["chunks"][:3]):
                kb_results.append(
                    {
                        "filename": doc["filename"],
                        "chunk": chunk,
                        "score": 1,
                        "chunk_index": idx,
                    }
                )
    if kb_results:
        kb_context = "\n\nRelevant information from uploaded documents:\n"
        for result in kb_results:
            kb_context += f"\nFrom {result['filename']}:\n{result['chunk']}\n"

    # Build final prompt
    destination_context = (
        f"\nActive Destination: {current_location}\n" if current_location else ""
    )
    full_prompt = f"{context}{destination_context}User: {user_message}{attraction_context}{kb_context}"

    # Generate response
    reply = call_gemini_api(full_prompt, system_message)
    last_ai_response = reply

    # Determine source
    source = "AI Assistant"
    if kb_results:
        source = "Knowledge Base + AI"
    elif attraction_context:
        source = "Places API + AI"

    return {
        "reply": reply,
        "source": source,
        "location_detected": last_identified_location,
        "kb_sources": [r["filename"] for r in kb_results] if kb_results else [],
    }


# --- API Endpoints ---


@app.route("/", methods=["GET"])
def root_check():
    return jsonify({"status": "running", "service": "WanderGuide Backend"})


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify(
        {
            "status": "running",
            "timestamp": datetime.now().isoformat(),
            "services": {
                "google_api": GOOGLE_API_KEY is not None,
                "places_api": GOOGLE_PLACES_API_KEY is not None,
                "knowledge_base": len(knowledge_base) > 0,
            },
            "documents_loaded": len(knowledge_base),
        }
    )


@app.route("/api/chat", methods=["POST"])
def api_chat():
    try:
        data = request.json
        user_message = data.get("message", "").strip()
        history = data.get("history", [])

        if not user_message:
            return jsonify({"error": "No message provided"}), 400

        print(f"💬 User: {user_message}")
        response = generate_chat_response(history, user_message)
        print(f"🤖 Bot: {response['reply'][:100]}...")

        return jsonify(response)

    except Exception as e:
        print(f"❌ Chat error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/voice/transcribe", methods=["POST"])
def api_transcribe():
    """Speech to text - requires speech_recognition and pydub"""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file"}), 400

    temp_wav = None
    try:
        import speech_recognition as sr
        from pydub import AudioSegment

        audio_file = request.files["audio"]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            temp_wav = tmp.name

        # Convert to WAV
        sound = AudioSegment.from_file(audio_file)
        sound.export(temp_wav, format="wav")

        # Transcribe
        recognizer = sr.Recognizer()
        with sr.AudioFile(temp_wav) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)

        os.remove(temp_wav)
        print(f"✅ Transcribed: {text}")

        return jsonify({"transcription": text, "success": True})

    except ImportError:
        return jsonify({"error": "Speech recognition not installed"}), 503
    except Exception as e:
        if temp_wav and os.path.exists(temp_wav):
            os.remove(temp_wav)
        print(f"❌ Transcription error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/voice/speak", methods=["POST"])
def api_text_to_speech():
    """Text to speech - requires gtts"""
    try:
        from gtts import gTTS

        data = request.json
        text = data.get("text", "").strip() or last_ai_response

        if not text:
            return jsonify({"error": "No text to speak"}), 400

        # Strip basic markdown so TTS reads naturally
        clean_text = re.sub(r"[*_`#>-]+", " ", text)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()

        print(f"🔊 Generating speech: {clean_text[:50]}...")

        tts = gTTS(text=clean_text, lang="en", slow=False)
        audio_stream = BytesIO()
        tts.write_to_fp(audio_stream)
        audio_stream.seek(0)

        return send_file(
            audio_stream,
            mimetype="audio/mpeg",
            as_attachment=False,
            download_name="speech.mp3",
        )

    except ImportError:
        return jsonify({"error": "TTS not installed"}), 503
    except Exception as e:
        print(f"❌ TTS error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/location/set", methods=["POST"])
def api_set_location():
    global current_location, last_identified_location

    try:
        data = request.json
        location = data.get("location", "").strip()

        if not location:
            return jsonify({"error": "No location provided"}), 400

        print(f"📍 Setting location: {location}")

        attractions_data = search_attractions(location)

        if "error" in attractions_data:
            return jsonify({"error": attractions_data["error"]}), 404

        current_location = attractions_data["location"]
        last_identified_location = current_location
        weather = fetch_live_weather(current_location, attractions_data.get("coordinates"))

        print(f"✅ Location set: {current_location}")

        return jsonify(
            {
                "success": True,
                "location": current_location,
                "coordinates": attractions_data.get("coordinates"),
                "attractions_found": len(attractions_data.get("attractions", [])),
                "weather": weather,
            }
        )

    except Exception as e:
        print(f"❌ Set location error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/location/current", methods=["GET"])
def api_get_location():
    return jsonify(
        {
            "current_location": current_location,
            "last_identified": last_identified_location,
        }
    )


@app.route("/api/documents/upload", methods=["POST"])
def api_upload_document():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "Only PDF files allowed"}), 400

    try:
        os.makedirs(KB_DIR, exist_ok=True)

        filename = secure_filename(file.filename)
        if not filename:
            return jsonify({"error": "Invalid filename"}), 400
        filepath = os.path.join(KB_DIR, filename)

        if os.path.exists(filepath):
            return jsonify({"error": f"File '{filename}' already exists"}), 409

        file.save(filepath)
        file_size = os.path.getsize(filepath)

        print(f"📄 Uploaded: {filename} ({file_size} bytes)")

        # Reload knowledge base
        status = load_knowledge_base()

        return jsonify(
            {"success": True, "filename": filename, "size": file_size, "status": status}
        )

    except Exception as e:
        print(f"❌ Upload error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/documents/list", methods=["GET"])
def api_list_documents():
    try:
        os.makedirs(KB_DIR, exist_ok=True)

        pdf_files = glob.glob(os.path.join(KB_DIR, "*.pdf"))

        documents = []
        for pdf_file in pdf_files:
            documents.append(
                {
                    "name": os.path.basename(pdf_file),
                    "size": os.path.getsize(pdf_file),
                    "modified": datetime.fromtimestamp(
                        os.path.getmtime(pdf_file)
                    ).isoformat(),
                }
            )

        return jsonify(
            {
                "documents": documents,
                "total": len(documents),
                "knowledge_base_active": len(knowledge_base) > 0,
            }
        )

    except Exception as e:
        print(f"❌ List error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/documents/delete/<filename>", methods=["DELETE"])
def api_delete_document(filename):
    try:
        safe_name = secure_filename(filename)
        if not safe_name:
            return jsonify({"error": "Invalid filename"}), 400
        filepath = os.path.join(KB_DIR, safe_name)

        if not os.path.exists(filepath):
            return jsonify({"error": "File not found"}), 404

        os.remove(filepath)
        cache_path = f"{filepath}.txt"
        if os.path.exists(cache_path):
            os.remove(cache_path)
        print(f"🗑️  Deleted: {safe_name}")

        status = load_knowledge_base()

        return jsonify({"success": True, "filename": safe_name, "status": status})

    except Exception as e:
        print(f"❌ Delete error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/documents/refresh", methods=["POST"])
def api_refresh_knowledge_base():
    try:
        status = load_knowledge_base()
        return jsonify(
            {"success": True, "status": status, "files_loaded": len(knowledge_base)}
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Initialize knowledge base at module load (needed for gunicorn / production)
print("\n🔧 Initializing knowledge base...")
load_knowledge_base()

# --- Server Startup ---
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"

    print("\n" + "=" * 60)
    print("✅ Server ready!")
    print("=" * 60)
    print("📡 API Endpoints:")
    print("   • Health:            GET  /api/health")
    print("   • Chat:              POST /api/chat")
    print("   • Voice Input:       POST /api/voice/transcribe")
    print("   • Voice Output:      POST /api/voice/speak")
    print("   • Set Location:      POST /api/location/set")
    print("   • Get Location:      GET  /api/location/current")
    print("   • Upload Document:   POST /api/documents/upload")
    print("   • List Documents:    GET  /api/documents/list")
    print("   • Delete Document:   DELETE /api/documents/delete/<name>")
    print("   • Refresh KB:        POST /api/documents/refresh")
    print("=" * 60)
    print(f"🌐 Server: http://0.0.0.0:{port}")
    print("=" * 60 + "\n")

    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)
