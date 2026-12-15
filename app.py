import os

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
SYSTEM_PROMPT = (
    "Kamu adalah asisten PDF. Jawab pertanyaan HANYA berdasarkan isi dokumen yang diberikan. "
    "Sebutkan nomor halaman bila memungkinkan. Jika jawabannya tidak ada di dokumen, katakan terus terang. "
    "Jawab dalam bahasa yang dipakai pengguna."
)


def get_api_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GEMINI_API_KEY"]  # untuk Streamlit Cloud
    except Exception:
        return None


def build_contents(pdfs, messages):
    """PDF dilampirkan di pesan pertama; sisanya riwayat chat biasa."""
    contents = []
    for i, m in enumerate(messages):
        parts = []
        if i == 0 and m["role"] == "user":
            parts += [
                types.Part.from_bytes(data=data, mime_type="application/pdf")
                for data in pdfs
            ]
        parts.append(types.Part.from_text(text=m["content"]))
        role = "user" if m["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=parts))
    return contents


st.set_page_config(page_title="AI PDF Assistant", page_icon="📄")
st.title("📄 AI PDF Assistant")

api_key = get_api_key()
if not api_key:
    st.error("GEMINI_API_KEY belum diatur. Isi file .env kamu.")
    st.stop()
client = genai.Client(api_key=api_key)

with st.sidebar:
    files = st.file_uploader("Upload PDF", type="pdf", accept_multiple_files=True)
    if st.button("Hapus percakapan"):
        st.session_state.messages = []
        st.rerun()

# Reset chat kalau daftar file berubah
file_sig = tuple((f.name, f.size) for f in files or [])
if st.session_state.get("file_sig") != file_sig:
    st.session_state.file_sig = file_sig
    st.session_state.messages = []

st.session_state.setdefault("messages", [])

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if not files:
    st.info("Upload satu atau lebih PDF di sidebar untuk mulai.")
    st.stop()

if prompt := st.chat_input("Tanyakan sesuatu tentang PDF-mu..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    pdfs = [f.getvalue() for f in files]
    contents = build_contents(pdfs, st.session_state.messages)

    def stream():
        for chunk in client.models.generate_content_stream(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
        ):
            if chunk.text:
                yield chunk.text

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream())
        except Exception as e:
            answer = f"Terjadi error: {e}"
            st.error(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
