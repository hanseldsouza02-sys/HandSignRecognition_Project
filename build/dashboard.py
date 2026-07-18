"""
dashboard.py

Shareable Streamlit dashboard for the live sign-language sentence builder.

This is the browser-facing version of predict_sentence.py. Instead of grabbing a
local webcam with OpenCV (which only works on the machine running the script),
it uses streamlit-webrtc so the VIEWER's browser camera is streamed to the app.
That means the same recognition + gloss->English translation pipeline works
behind a shared link (LAN, an ngrok tunnel, or Streamlit Community Cloud).

Run locally:
    streamlit run build/dashboard.py

Share it:
    * Same WiFi:  share the "Network URL" Streamlit prints (http://<LAN-ip>:8501).
    * Anywhere:   run `ngrok http 8501` and share the https link (keeps Ollama).
    * Permanent:  push to GitHub -> deploy on share.streamlit.io. NOTE: Ollama is
                  local-only, so on the cloud the translator falls back to raw
                  gloss unless you point OLLAMA_HOST at a reachable LLM (or swap
                  in a hosted API in gloss_to_text.py).

The recognition logic (the IDLE/ACTIVE state machine) is a direct port of
predict_sentence.py -- see that file for the full rationale on each parameter.
"""

import html
import os
import sys
import time
from collections import deque
import av
import numpy as np
import streamlit as st
import torch

# Make sibling modules importable no matter where streamlit is launched from.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from landmark_extractor import LandmarkExtractor
from train import SignLSTM

try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, VideoProcessorBase
    import cv2
except Exception as e:  # pragma: no cover - import guard for a clearer message
    st.error(f"Missing dependency: {e}\n\nRun: pip install streamlit-webrtc av opencv-python")
    st.stop()

HAND_START = 132  # first index of the (left+right) hand block; used for motion.


# --------------------------------------------------------------------------- #
# Model + translator loading (cached so it happens once per server, not per run)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the sign-recognition model...")
def load_model():
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )
    path = f"{config.MODEL_DIR}/sign_lstm.pt"
    bundle = torch.load(path, map_location=device)
    hp = bundle["hparams"]
    model = SignLSTM(
        input_size=hp["input_size"],
        hidden_size=hp["hidden_size"],
        num_classes=len(bundle["labels"]),
        num_layers=hp["num_layers"],
        dropout=hp["dropout"],
    ).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model, bundle["labels"], device, bundle.get("test_accuracy")


@st.cache_resource(show_spinner=False)
def load_translator():
    """Returns (translator, message). translator is None if unavailable."""
    try:
        from gloss_to_text import GlossTranslator
        return GlossTranslator(), "Translation ready (Groq API)."
    except Exception as e:
        return None, f"Translation disabled: {e}"


@st.cache_data(show_spinner=False)
def text_to_speech(text, lang):
    """Return MP3 bytes for `text` spoken in `lang` ('en'/'hi'), or None.

    Cached on (text, lang) so repeated plays don't re-hit Google TTS. Any
    failure (no internet, empty text) returns None and the caller hides audio.
    """
    text = (text or "").strip()
    if not text:
        return None
    try:
        from gtts import gTTS
        import io
        buf = io.BytesIO()
        gTTS(text=text, lang=lang).write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


@torch.no_grad()
def classify(model, window, device):
    x = torch.from_numpy(np.stack(window).astype(np.float32)).unsqueeze(0).to(device)
    return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def hand_motion(prev_vec, curr_vec):
    if prev_vec is None:
        return 0.0
    return float(np.mean(np.abs(curr_vec[HAND_START:] - prev_vec[HAND_START:])))


def hands_present(vec):
    return bool(np.any(vec[HAND_START:] != 0.0))


# --------------------------------------------------------------------------- #
# Video processor: one lives per active webrtc connection. recv() is called on
# a worker thread for every incoming camera frame.
# --------------------------------------------------------------------------- #
class SignProcessor(VideoProcessorBase):
    def __init__(self):
        self.model, self.labels, self.device, _ = load_model()
        # Each processor needs its own MediaPipe graph (not thread-safe to share).
        self.extractor = LandmarkExtractor(model_complexity=0)

        # Tunables (mirrored from predict_sentence.py CLI defaults). These are
        # replaced live from the sidebar via update_params().
        self.threshold = 0.7
        self.smooth = 8
        self.motion_thresh = 0.006
        self.rest_frames = 6
        # A jitter blip at rest lasts ~7 frames (1 moving + 6 still before the
        # gesture ends); a real sign (raise + hold) lasts ~11+. 10 sits between
        # the two, so rest noise is dropped but quick pointing signs commit.
        self.min_active = 10
        self.arm_frames = 10

        self.window = deque(maxlen=config.SEQUENCE_LENGTH)
        self.prob_hist = deque(maxlen=self.smooth)

        # Sentence state machine ------------------------------------------- #
        self.sentence = []
        self.state = "IDLE"
        self.active_frames = 0
        self.rest_run = 0
        self.prob_sum = np.zeros(len(self.labels), dtype=np.float64)
        self.armed = True
        self.idle_run = 0
        self.prev_vec = None
        self.status = "starting..."

        # Live input diagnostics: what resolution/fps MediaPipe actually gets.
        # If the browser downscales the stream (blurry video), landmarks turn
        # to mush and pointing signs misclassify — this makes that visible.
        self._times = deque(maxlen=30)

    def update_params(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        if self.prob_hist.maxlen != self.smooth:
            self.prob_hist = deque(self.prob_hist, maxlen=self.smooth)

    # Clear/undo mutate the sentence directly (list ops are atomic under the
    # GIL) so the page rerun that handled the click can immediately render the
    # updated sentence. The old queue-until-next-frame approach meant the page
    # showed a stale gloss until some later rerun happened to refresh it.
    def clear(self):
        self.sentence = []

    def undo(self):
        if self.sentence:
            self.sentence.pop()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)

        results, feature_vector = self.extractor.process_frame(img)
        self.window.append(feature_vector)

        motion = hand_motion(self.prev_vec, feature_vector)
        present = hands_present(feature_vector)
        self.prev_vec = feature_vector

        cur_label, cur_conf = "", 0.0
        if len(self.window) == config.SEQUENCE_LENGTH:
            self.prob_hist.append(classify(self.model, self.window, self.device))
            avg = np.mean(self.prob_hist, axis=0)
            order = np.argsort(avg)[::-1]
            cur_label, cur_conf = self.labels[int(order[0])], float(avg[order[0]])
            active_now = present and (motion >= self.motion_thresh)

            if self.state == "IDLE":
                if cur_label == "REST" or not present:
                    self.idle_run += 1
                else:
                    self.idle_run = 0
                if not self.armed and self.idle_run >= self.arm_frames:
                    self.armed = True
                if active_now and self.armed:
                    self.state = "ACTIVE"
                    self.prob_sum = avg.copy()
                    self.active_frames = 1
                    self.rest_run = 0
                    self.idle_run = 0
            else:  # ACTIVE
                # Count every hand-visible frame toward the gesture, not just
                # moving ones. Pointing signs (I, YOU, HERE...) raise the hand
                # then HOLD it still — those still frames are where the model
                # is most confident, and excluding them left such signs below
                # min_active so they were silently dropped. Motion now only
                # decides when the gesture has ENDED (rest_run below).
                if present:
                    self.prob_sum += avg
                    self.active_frames += 1
                if active_now:
                    self.rest_run = 0
                else:
                    self.rest_run += 1

                if self.rest_run >= self.rest_frames or not present:
                    mean = self.prob_sum / max(self.active_frames, 1)
                    widx = int(np.argmax(mean))
                    wconf = float(mean[widx])
                    word = self.labels[widx]
                    if (word != "REST" and self.active_frames >= self.min_active
                            and wconf >= self.threshold):
                        self.sentence.append(word)
                        self.armed = False
                    self.state = "IDLE"
                    self.prob_hist.clear()

            self.status = f"{cur_label} ({cur_conf:.2f})"

        # ---- Overlay -------------------------------------------------------- #
        display = self.extractor.draw_landmarks(img, results)
        if len(self.window) < config.SEQUENCE_LENGTH:
            head = f"buffering {len(self.window)}/{config.SEQUENCE_LENGTH}"
            head_color = (0, 200, 255)
        else:
            head = f"[{self.state}]  {self.status}"
            head_color = (0, 255, 0) if self.state == "ACTIVE" else (200, 200, 200)
        cv2.putText(display, head, (25, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, head_color, 2)

        sent_text = " ".join(self.sentence) if self.sentence else "(sign to begin)"
        cv2.putText(display, sent_text, (25, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        # Input diagnostics (bottom-left): incoming resolution + effective fps.
        self._times.append(time.time())
        fps = 0.0
        if len(self._times) >= 2:
            span = self._times[-1] - self._times[0]
            fps = (len(self._times) - 1) / span if span > 0 else 0.0
        diag = f"{img.shape[1]}x{img.shape[0]} @ {fps:.0f}fps"
        cv2.putText(display, diag, (25, display.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)

        return av.VideoFrame.from_ndarray(display, format="bgr24")


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Hand Sign Translator", page_icon="✌️",
                   layout="wide", initial_sidebar_state="collapsed")

# Widen the content area (bigger camera) and give the gloss/English their own
# single-line boxes so a long sentence never wraps onto a second line.
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1300px;}
      .oneline {
          white-space: nowrap; overflow-x: auto; overflow-y: hidden;
          padding: 0.5rem 0.9rem; border-radius: 0.6rem;
          background: #0e1117; border: 1px solid #2b2f3a;
          font-weight: 700; line-height: 1.5;
      }
      .oneline.gloss   {font-size: 1.9rem; color: #ffd24d;}
      .oneline.english {font-size: 2.3rem; color: #37e08b;}
      .oneline.hindi   {font-size: 2.3rem; color: #6cb6ff;}
      .oneline-label {font-size: 0.85rem; letter-spacing: .05em;
                      color: #9aa0aa; margin: 0.8rem 0 0.25rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Hand Sign Translator")

translator, tr_msg = load_translator()
st.caption(tr_msg)

st.markdown("Allow camera access, then **sign a word, pause, sign the next** — "
            "the gloss builds live on the video.")

# Camera spans the full content width (no side column) so it renders large.
ctx = webrtc_streamer(
    key="sign",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=SignProcessor,
    media_stream_constraints={
        # `min` stops the browser from adaptively downscaling the stream when
        # it thinks CPU/bandwidth is tight — a blurry feed wrecks MediaPipe's
        # hand landmarks (pointing signs like I/YOU misclassify first).
        "video": {
            "width": {"min": 640, "ideal": 1280},
            "height": {"min": 480, "ideal": 720},
            "frameRate": {"ideal": 30},
        },
        "audio": False,
    },
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    async_processing=True,
    media_toggle_controls=False,  # hide the device-select / mute buttons
)

# ---- Gloss (single line) ------------------------------------------------- #
# The gloss box is a placeholder filled AFTER the buttons are handled: a
# Streamlit rerun executes top-to-bottom, so rendering the gloss first showed
# the pre-Clear/Undo sentence until some later rerun refreshed it.
st.markdown('<div class="oneline-label">GLOSS (RECOGNIZED SIGNS)</div>',
            unsafe_allow_html=True)
gloss_box = st.empty()

b1, b2, b3 = st.columns(3)
if b1.button("Clear", use_container_width=True) and ctx.video_processor:
    ctx.video_processor.clear()
if b2.button("Undo", use_container_width=True) and ctx.video_processor:
    ctx.video_processor.undo()
translate_clicked = b3.button("Translate", type="primary",
                              use_container_width=True,
                              disabled=translator is None)

gloss = " ".join(ctx.video_processor.sentence) if ctx.video_processor else ""
gloss_box.markdown(
    f'<div class="oneline gloss">{html.escape(gloss) or "(sign to begin)"}</div>',
    unsafe_allow_html=True,
)

# ---- English + Hindi (single line each) ----------------------------------- #
if "english" not in st.session_state:
    st.session_state.english = ""
if "hindi" not in st.session_state:
    st.session_state.hindi = ""
if translate_clicked and ctx.video_processor and translator is not None:
    words = list(ctx.video_processor.sentence)
    if words:
        with st.spinner("Translating..."):
            # One call interprets the gloss once and renders BOTH languages
            # from that same meaning (two separate calls could each read an
            # ambiguous gloss differently, giving mismatched translations).
            both = translator.translate_multi(words, ("English", "Hindi"))
            st.session_state.english = both["English"]
            st.session_state.hindi = both["Hindi"]

st.markdown('<div class="oneline-label">ENGLISH</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="oneline english">{html.escape(st.session_state.english) or "(press Translate)"}</div>',
    unsafe_allow_html=True,
)
if st.session_state.english:
    en_audio = text_to_speech(st.session_state.english, "en")
    if en_audio:
        st.audio(en_audio, format="audio/mp3")
    else:
        st.caption("🔇 Audio unavailable (needs internet).")

st.markdown('<div class="oneline-label">HINDI</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="oneline hindi">{html.escape(st.session_state.hindi) or "(press Translate)"}</div>',
    unsafe_allow_html=True,
)
if st.session_state.hindi:
    hi_audio = text_to_speech(st.session_state.hindi, "hi")
    if hi_audio:
        st.audio(hi_audio, format="audio/mp3")
    else:
        st.caption("🔇 Audio unavailable (needs internet).")

if translator is None:
    st.info("LLM translation is off — set a **GROQ_API_KEY** to enable it. "
            "Get a free key at https://console.groq.com/keys and add it to "
            "`.streamlit/secrets.toml` (or the app's Secrets on Streamlit Cloud).")
