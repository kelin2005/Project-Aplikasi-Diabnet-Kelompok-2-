"""DIABNET - Sistem Klasifikasi Risiko Diabetes menggunakan Artificial Neural Network (ANN).

Jalankan:  streamlit run app.py
"""
import base64
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

BASE = Path(__file__).parent
MODEL_DIR = BASE / "model"
ASSET_DIR = BASE / "assets"
THRESHOLD = 0.5  # ambang klasifikasi (sama dengan evaluasi di notebook)

st.set_page_config(page_title="DIABNET", page_icon="🩺", layout="wide",
                   initial_sidebar_state="collapsed")

# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    from tensorflow import keras
    model = keras.models.load_model(MODEL_DIR / "model_ann_diabetes.keras")
    scaler = joblib.load(MODEL_DIR / "scaler_diabetes.pkl")
    features = joblib.load(MODEL_DIR / "feature_names.pkl")
    return model, scaler, features


def predict(p: dict) -> float:
    """Mengembalikan probabilitas diabetes (0-1)."""
    model, scaler, features = load_artifacts()
    row = dict.fromkeys(features, 0.0)
    row["age"] = p["age"]
    row["hypertension"] = p["hypertension"]
    row["heart_disease"] = p["heart_disease"]
    row["bmi"] = p["bmi"]
    row["HbA1c_level"] = p["hba1c"]
    row["blood_glucose_level"] = p["glucose"]
    row["gender_" + p["gender"]] = 1.0
    row["smoking_history_" + p["smoking"]] = 1.0
    x = np.array([[row[f] for f in features]], dtype="float64")
    return float(model.predict(scaler.transform(x), verbose=0)[0][0])


# ----------------------------------------------------------------------------
# Data tampilan
# ----------------------------------------------------------------------------
GENDER = {"Laki-Laki": "Male", "Perempuan": "Female", "Lainnya": "Other"}
YESNO = {"Ya": 1, "Tidak": 0}
SMOKING = {
    "Tidak Pernah Merokok": "never",
    "Perokok Aktif": "current",
    "Mantan Perokok": "former",
    "Pernah Merokok": "ever",
    "Tidak Merokok Saat Ini": "not current",
    "Tidak Ada Informasi": "No Info",
}

# rentang data latih (di luar rentang ini prediksi kurang andal)
TRAIN_RANGE = {"age": (0.08, 80), "bmi": (10.01, 95.69), "hba1c": (3.5, 9.0),
               "glucose": (80, 300)}


@lru_cache(maxsize=None)
def b64(name: str) -> str:
    f = ASSET_DIR / name
    return base64.b64encode(f.read_bytes()).decode() if f.exists() else ""


def go(page: str):
    st.session_state["page"] = page
    st.query_params["page"] = page
    st.rerun()


# ----------------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@200;300;400;500;700&display=swap');
:root{--blue:#0d47a1;--blue2:#1975d1;--green:#00bf62;--red:#ff1a1a;--teal:#00a9c0;
      --shadow:0 1px 2px rgba(0,0,0,.3),0 2px 6px 2px rgba(0,0,0,.15);}
html,body,[class*="css"],.stApp{font-family:'Roboto',sans-serif!important;}
.stApp{background:#fff;}
header[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"],
footer,#MainMenu{display:none!important;}
.block-container{max-width:1280px!important;padding:0 2rem 3rem 2rem!important;}

/* navbar */
.nav{display:flex;align-items:center;justify-content:space-between;padding:28px 10px 10px 10px;}
.nav{position:relative;z-index:5;}
.nav img{height:67px;}
.nav .links{display:flex;gap:60px;margin-right:30px;}
.nav a{color:#000;font-weight:500;font-size:20px;text-decoration:underline;}
.nav.home{justify-content:flex-start;gap:63px;}
.nav.home .links{margin-right:0;gap:63px;}
.nav.home a{color:var(--blue);text-decoration:none;}
.nav a:hover{opacity:.7}

/* hero */
.st-key-hero{position:relative;min-height:520px;overflow:visible;}
.st-key-hero::before{content:"";position:absolute;right:-12vw;top:-190px;width:min(56vw,760px);
  height:min(56vw,760px);border-radius:50%;background:var(--teal);z-index:0;
  box-shadow:0 4px 4px rgba(0,0,0,.25);}
.st-key-hero > div{position:relative;z-index:1;}
.hero-title{font-size:54px;font-weight:500;line-height:1.1;color:#000;margin:150px 0 14px 0;
  text-shadow:0 4px 4px rgba(0,0,0,.25);}
.hero-sub{font-size:20px;color:var(--blue);margin-bottom:18px;}
.hero-p{font-size:20px;font-weight:300;color:var(--blue);text-align:justify;max-width:575px;
  line-height:23px;margin-bottom:26px;}

/* tombol */
.stButton>button{border-radius:10px;border:none;font-family:'Roboto',sans-serif;
  box-shadow:0 1px 1px rgba(0,0,0,.3),0 2px 3px rgba(0,0,0,.15);transition:.15s;}
.stButton>button:hover{filter:brightness(1.1);}
.stButton>button p{font-size:22px;font-weight:500;}
.st-key-btn_start button,.st-key-btn_predict button,.st-key-btn_home button{
  background:var(--blue);color:#fff;height:68px;width:100%;}
.st-key-btn_start button{width:251px;}
.st-key-btn_start button p,.st-key-btn_predict button p,.st-key-btn_home button p{color:#fff;}
.st-key-btn_again button,.st-key-btn_again button:hover,.st-key-btn_again button:focus{
  background:#fff!important;color:var(--blue);height:68px;width:100%;box-shadow:var(--shadow);}
.st-key-btn_predict{margin-top:22px;}
.st-key-btn_again button p{color:var(--blue);font-weight:400;}
.st-key-btn_start button:hover,.st-key-btn_predict button:hover,.st-key-btn_home button:hover{
  background:#0b3d8a;color:#fff;}

/* judul seksi */
.sec-title{text-align:center;font-size:48px;font-weight:400;color:#000;margin:90px 0 6px 0;}
.sec-sub{text-align:center;font-size:24px;font-weight:300;color:var(--blue);margin-bottom:50px;}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:28px;max-width:1137px;margin:0 auto;}
.card3{background:#5ec6d6;border-radius:30px;box-shadow:0 4px 4px rgba(0,0,0,.25);color:#fff;
  text-align:center;padding:36px 22px 30px 22px;min-height:230px;font-size:20px;line-height:1.35;}
.card3 svg{height:100px;margin-bottom:26px;}
.steps{display:grid;grid-template-columns:repeat(3,1fr);gap:40px;max-width:1000px;margin:60px auto 0 auto;
  text-align:center;}
.circle{width:201px;height:201px;border-radius:50%;background:#5ec6d6;margin:0 auto 20px auto;
  box-shadow:0 4px 4px rgba(0,0,0,.25);display:flex;align-items:center;justify-content:center;}
.circle svg{width:120px;height:120px;}
.step-t{font-size:32px;font-weight:300;color:var(--blue);margin-bottom:8px;}
.step-d{font-size:20px;font-weight:200;color:var(--blue);line-height:1.3;}
.closing{display:flex;align-items:center;justify-content:center;gap:70px;margin:110px 0 30px 0;
  flex-wrap:wrap;}
.closing img{width:395px;max-width:90%;}
.closing h2{font-size:54px;font-weight:500;color:#000;line-height:1.15;margin:0 0 20px 0;}
.closing p{font-size:20px;font-weight:500;color:var(--blue);max-width:449px;}

/* kartu utama (form + hasil) */
.st-key-card{background:#fff;border-radius:50px;box-shadow:var(--shadow);max-width:1000px;
  margin:20px auto 0 auto;padding:36px 50px 40px 50px;}
.f-top{text-align:center;font-size:20px;font-weight:500;color:#000;}
.f-desc{text-align:center;font-size:16px;color:var(--blue);line-height:1.35;margin:8px auto 40px auto;
  max-width:650px;}
.f-h1{text-align:center;font-size:32px;font-weight:700;color:#000;margin:0;}
.f-h2{text-align:center;font-size:22px;color:var(--blue);margin:6px 0 34px 0;}
.f-label{font-size:20px;color:var(--blue);padding-top:10px;}

/* input */
.st-key-card [data-testid="stNumberInputContainer"],
.st-key-card [data-testid="stSelectbox"] div:has(> input){background:#fff!important;
  border:1px solid #8a8a8a!important;border-radius:6px!important;
  box-shadow:0 2px 3px rgba(0,0,0,.3);min-height:46px;}
.st-key-card input{font-size:15px;color:#111!important;}
.st-key-card input::placeholder{color:#9a9a9a!important;font-size:13px;}
.st-key-card [data-testid="stNumberInput"] button{display:none;}
.fld{position:relative;}
.unit{position:absolute;right:14px;top:8px;font-size:12px;color:#444;z-index:5;pointer-events:none;}

/* hasil */
.res{border-radius:10px;box-shadow:0 4px 4px rgba(0,0,0,.25);padding:26px 30px;display:flex;
  align-items:center;gap:36px;margin-bottom:26px;}
.res.ok{background:rgba(203,248,218,.55);color:var(--green);}
.res.bad{background:var(--red);color:#fff;}
.res .ic{width:98px;height:98px;border-radius:50%;flex:none;display:flex;align-items:center;
  justify-content:center;}
.res.ok .ic{background:var(--green);}
.res.bad .ic{background:#fff;}
.res .t1{font-size:20px;font-weight:500;}
.res .t2{font-size:32px;font-weight:700;line-height:1.2;margin:2px 0 8px 0;}
.res .t3{font-size:16px;line-height:1.35;}
.res .t4{font-size:13px;margin-top:6px;opacity:.9;}
.detail{border-radius:10px;box-shadow:var(--shadow);padding:22px 28px 14px 28px;margin-bottom:14px;}
.detail h3{font-size:24px;font-weight:700;color:#000;margin:0 0 12px 0;}
.drow{display:grid;grid-template-columns:1fr 1fr;padding:7px 0;font-size:20px;}
.drow .k{color:var(--blue);}
.drow .v{color:#000;font-size:16px;font-weight:500;align-self:center;}
.note{background:rgba(77,209,226,.44);border-radius:10px;box-shadow:0 4px 4px rgba(0,0,0,.25);
  padding:18px 28px;display:flex;gap:22px;align-items:flex-start;color:var(--blue2);margin-bottom:26px;}
.note .i{flex:none;width:44px;height:44px;border:2px solid var(--blue);border-radius:50%;color:var(--blue);
  font-weight:700;font-size:20px;display:flex;align-items:center;justify-content:center;}
.note b{font-size:22px;display:block;margin-bottom:2px;}
.note span{font-size:20px;line-height:1.3;}

@media (max-width:900px){
  .hero-title{font-size:38px;margin-top:60px}.cards,.steps{grid-template-columns:1fr}
  .closing h2{font-size:36px}.sec-title{font-size:34px}.nav .links{gap:20px}
  .st-key-card{padding:24px 18px;border-radius:30px}
}
</style>
"""
# ----------------------------------------------------------------------------
# Animasi & efek visual (lapisan di atas desain Figma; warna dan layout tetap)
# ----------------------------------------------------------------------------
CSS_FX = """
<style>
@property --n{syntax:'<integer>';initial-value:0;inherits:false;}
:root{--ease:cubic-bezier(.22,1,.36,1);}

/* keyframes */
@keyframes fadeUp{from{opacity:0;transform:translateY(28px)}to{opacity:1;transform:none}}
@keyframes fadeDown{from{opacity:0;transform:translateY(-18px)}to{opacity:1;transform:none}}
@keyframes revealUp{from{opacity:0;transform:translateY(44px) scale(.97)}to{opacity:1;transform:none}}
@keyframes float{0%,100%{transform:translateY(0)}50%{transform:translateY(-12px)}}
@keyframes floatSlow{0%,100%{transform:translateY(0)}50%{transform:translateY(-9px)}}
@keyframes breathe{0%,100%{transform:scale(1)}50%{transform:scale(1.025)}}
@keyframes breatheC{from{transform:scale(1)}to{transform:scale(1.035)}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes pulseRing{0%{transform:scale(1);opacity:.7}100%{transform:scale(1.5);opacity:0}}
@keyframes pulseRing2{0%{transform:scale(.96);opacity:.9}100%{transform:scale(1.22);opacity:0}}
@keyframes shine{0%,55%{left:-60%}100%{left:130%}}
@keyframes ecg{0%{stroke-dashoffset:1}55%{stroke-dashoffset:0}100%{stroke-dashoffset:-1}}
@keyframes beat{0%,100%{transform:scale(1)}15%{transform:scale(1.22)}30%{transform:scale(1)}45%{transform:scale(1.14)}}
@keyframes bars{0%,100%{transform:scaleY(.35)}50%{transform:scaleY(1)}}
@keyframes marquee{to{transform:translateX(-50%)}}
@keyframes dashMove{to{background-position:22px 0}}
@keyframes drift{to{transform:translate3d(0,-26px,0) scale(1.05)}}
@keyframes gradMove{to{background-position:200% 0}}
@keyframes cardIn{from{opacity:0;transform:translateY(34px) scale(.985)}to{opacity:1;transform:none}}
@keyframes pop{0%{opacity:0;transform:scale(.9) translateY(14px)}60%{opacity:1;transform:scale(1.02)}100%{transform:none}}
@keyframes ringOut{0%{box-shadow:0 0 0 0 var(--pc)}100%{box-shadow:0 0 0 26px transparent}}
@keyframes drawIn{from{stroke-dashoffset:1}}
@keyframes wiggle{0%,100%{transform:rotate(0)}20%{transform:rotate(-9deg)}40%{transform:rotate(8deg)}60%{transform:rotate(-5deg)}80%{transform:rotate(3deg)}}
@keyframes gaugeIn{from{stroke-dashoffset:326.7}}
@keyframes countUp{from{--n:0}}
@keyframes slideIn{from{opacity:0;transform:translateX(-26px)}to{opacity:1;transform:none}}

/* latar halaman */
.stApp,[data-testid="stMain"]{overflow-x:hidden;}
.stApp{isolation:isolate;}
.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:-1;
  background:radial-gradient(620px 430px at 6% 80%,rgba(0,169,192,.11),transparent 70%),
             radial-gradient(520px 380px at 94% 94%,rgba(13,71,161,.07),transparent 70%);
  animation:drift 16s ease-in-out infinite alternate;}

/* navbar */
.nav{animation:fadeDown .8s var(--ease) both;}
.nav img{transition:transform .4s var(--ease);}
.nav img:hover{transform:scale(1.06) rotate(-1.5deg);}
.nav a{position:relative;transition:color .2s,opacity .2s;}
.nav a:hover{opacity:1;}
.nav.home a::after{content:"";position:absolute;left:0;right:0;bottom:-7px;height:3px;border-radius:3px;
  background:var(--teal);transform:scaleX(0);transform-origin:left;transition:transform .35s var(--ease);}
.nav.home a:hover::after,.nav.home a.on::after{transform:scaleX(1);}
.nav:not(.home) a:hover,.nav a.on{color:var(--blue2);}

/* hero */
.st-key-hero::before{background:radial-gradient(circle at 30% 26%,#22c6dc 0%,#00a9c0 46%,#0093aa 100%);
  animation:breatheC 9s ease-in-out infinite alternate;}
.hero-title{animation:fadeUp .95s var(--ease) .10s both;}
.hero-sub{animation:fadeUp .95s var(--ease) .26s both;}
.hero-p{animation:fadeUp .95s var(--ease) .42s both;}
.st-key-btn_start{animation:fadeUp .95s var(--ease) .58s both;}
.st-key-hero > div:has(.hero-visual){position:static!important;}
.hero-visual{position:absolute;right:-12vw;top:-190px;width:min(56vw,760px);height:min(56vw,760px);
  z-index:1;pointer-events:none;}
.hero-visual .orbit{position:absolute;left:12%;top:12%;width:76%;height:76%;border-radius:50%;
  border:2px dashed rgba(255,255,255,.55);animation:spin 46s linear infinite;}
.hero-visual .orbit::after{content:"";position:absolute;top:-7px;left:50%;width:14px;height:14px;
  margin-left:-7px;border-radius:50%;background:#fff;box-shadow:0 0 16px 3px rgba(255,255,255,.9);}
.hero-visual .ring{position:absolute;left:21%;top:21%;width:58%;height:58%;border-radius:50%;
  border:2px solid rgba(255,255,255,.6);animation:pulseRing 4.2s ease-out infinite;}
.hero-visual .ring.r2{animation-delay:2.1s;}
.hero-visual .disc-w{position:absolute;inset:0;display:grid;place-items:center;
  animation:floatSlow 6.5s ease-in-out infinite;}
.hero-visual .disc{width:58%;aspect-ratio:1;border-radius:50%;overflow:hidden;display:flex;
  align-items:flex-end;justify-content:center;
  background:radial-gradient(circle at 50% 30%,#fff 0%,#e8f8fb 62%,#cdeff5 100%);
  box-shadow:0 26px 56px rgba(0,58,84,.30),inset 0 0 0 9px rgba(255,255,255,.65);}
.hero-visual .disc img{width:76%;height:auto;margin-bottom:5%;mix-blend-mode:multiply;
  transform-origin:50% 100%;animation:breathe 5.5s ease-in-out infinite;}
.hero-visual .chip{position:absolute;display:flex;align-items:center;gap:11px;padding:10px 18px 10px 10px;
  border-radius:18px;background:rgba(255,255,255,.93);backdrop-filter:blur(8px);
  box-shadow:0 14px 30px rgba(0,50,80,.24);animation:float 5.2s ease-in-out infinite;}
.hero-visual .chip b{display:block;font-size:15px;font-weight:700;color:#0d2c5c;line-height:1.2;}
.hero-visual .chip small{display:block;font-size:12px;color:#5b7a99;margin-top:1px;}
.hero-visual .ci{width:42px;height:42px;border-radius:13px;display:grid;place-items:center;flex:none;}
.hero-visual .c1{left:50%;top:15%;}
.hero-visual .c2{left:1%;top:51%;animation-delay:-1.8s;}
.hero-visual .c3{left:49%;top:79%;animation-delay:-3.2s;}
.hero-visual .c1 .ci{background:linear-gradient(135deg,#ff6b6b,#e53935);}
.hero-visual .c2 .ci{background:linear-gradient(135deg,#1975d1,#0d47a1);}
.hero-visual .c3 .ci{background:#ffeaea;}
.hero-visual .c3 .heart{animation:beat 1.4s ease-in-out infinite;}
.hero-visual .bars{display:flex;align-items:flex-end;gap:3px;height:20px;}
.hero-visual .bars i{display:block;width:5px;height:100%;border-radius:2px;background:#fff;
  transform-origin:50% 100%;animation:bars 1.3s ease-in-out infinite;}
.hero-visual .bars i:nth-child(2){animation-delay:.2s}.hero-visual .bars i:nth-child(3){animation-delay:.4s}
.hero-visual .ecg{display:block;width:96px;height:28px;margin-top:2px;}
.hero-visual .ecg path{fill:none;stroke:#00a9c0;stroke-width:3;stroke-linecap:round;stroke-linejoin:round;
  stroke-dasharray:1;animation:ecg 2.6s linear infinite;}
.hero-visual .plus{position:absolute;opacity:.8;animation:float 6s ease-in-out infinite;}
.hero-visual .p1{left:13%;top:20%;width:26px;}
.hero-visual .p2{left:78%;top:62%;width:20px;animation-delay:-2s;}
.hero-visual .p3{left:31%;top:84%;width:16px;animation-delay:-4s;}
.hero-visual .dot{position:absolute;border-radius:50%;background:rgba(255,255,255,.55);animation:float 7s ease-in-out infinite;}
.hero-visual .d1{left:70%;top:9%;width:14px;height:14px;}
.hero-visual .d2{left:9%;top:72%;width:10px;height:10px;animation-delay:-3s;}

/* tombol */
.stButton>button{position:relative;overflow:hidden;
  transition:transform .25s var(--ease),box-shadow .25s,filter .15s,background .2s;}
.stButton>button:hover{transform:translateY(-3px);box-shadow:0 10px 22px rgba(13,71,161,.30);}
.stButton>button:active{transform:translateY(0) scale(.98);}
.st-key-btn_start button::after,.st-key-btn_predict button::after{content:"";position:absolute;top:0;
  left:-60%;width:38%;height:100%;transform:skewX(-20deg);pointer-events:none;
  background:linear-gradient(100deg,transparent,rgba(255,255,255,.38),transparent);
  animation:shine 3.8s ease-in-out infinite;}
.st-key-btn_start button p::after{content:"\\00a0\\2192";display:inline-block;transition:transform .3s var(--ease);}
.st-key-btn_start button:hover p::after{transform:translateX(6px);}

/* penanda faktor (marquee) */
.factors{max-width:1100px;margin:70px auto 0 auto;text-align:center;}
.factors .lbl{font-size:14px;font-weight:500;letter-spacing:.16em;text-transform:uppercase;color:#5b7a99;
  margin-bottom:18px;}
.marq{overflow:hidden;-webkit-mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent);
  mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent);}
.marq .track{display:flex;width:max-content;animation:marquee 34s linear infinite;}
.marq:hover .track{animation-play-state:paused;}
.pill{display:flex;align-items:center;gap:9px;padding:11px 22px;margin-right:14px;border-radius:999px;
  background:#eaf8fb;color:var(--blue);font-size:17px;font-weight:500;white-space:nowrap;
  box-shadow:inset 0 0 0 1px rgba(0,169,192,.28);transition:background .2s,transform .2s;}
.pill:hover{background:#d6f1f6;transform:translateY(-2px);}
.pill i{width:9px;height:9px;border-radius:50%;background:var(--teal);}

/* muncul saat di-scroll (kelas .rv ditambahkan oleh skrip kecil di halaman) */
.rv{opacity:0;transform:translateY(44px) scale(.97);}
.rv.in{opacity:1;transform:none;animation:revealUp .85s var(--ease) var(--d,0s) backwards;}

/* kartu fitur */
.card3{position:relative;overflow:hidden;
  background:linear-gradient(160deg,#6ccfde 0%,#5ec6d6 55%,#4fb9cc 100%);
  transition:transform .4s var(--ease),box-shadow .4s var(--ease);}
.card3:hover{transform:translateY(-10px);box-shadow:0 18px 32px rgba(0,110,140,.32);}
.card3::after{content:"";position:absolute;top:0;left:-80%;width:50%;height:100%;transform:skewX(-20deg);
  background:linear-gradient(100deg,transparent,rgba(255,255,255,.28),transparent);transition:left .8s var(--ease);}
.card3:hover::after{left:130%;}
.card3 svg{animation:floatSlow 5s ease-in-out infinite;}
.cards .card3:nth-child(2) svg{animation-delay:-1.6s}.cards .card3:nth-child(3) svg{animation-delay:-3.2s}

/* langkah */
.steps{counter-reset:s;}
.steps > div{position:relative;counter-increment:s;}
.circle{position:relative;transition:transform .4s var(--ease);}
.circle::after{content:"";position:absolute;inset:-6px;border-radius:50%;border:2px solid rgba(94,198,214,.75);
  animation:pulseRing2 3.2s ease-out infinite;}
.circle::before{content:counter(s);position:absolute;top:2px;right:4px;width:46px;height:46px;border-radius:50%;
  background:var(--blue);color:#fff;font-size:22px;font-weight:700;display:grid;place-items:center;
  box-shadow:0 4px 10px rgba(13,71,161,.35);z-index:2;}
.steps > div:nth-child(2) .circle::after{animation-delay:-1s}.steps > div:nth-child(3) .circle::after{animation-delay:-2s}
.steps > div:hover .circle{transform:scale(1.07);}
.circle svg{transition:transform .4s var(--ease);}
.steps > div:hover .circle svg{transform:scale(1.08) rotate(-3deg);}
.steps > div:not(:last-child)::after{content:"";position:absolute;top:99px;left:calc(50% + 122px);
  width:calc(100% - 244px + 40px);height:3px;opacity:.85;
  background:repeating-linear-gradient(90deg,#5ec6d6 0 12px,transparent 12px 22px);background-size:22px 3px;
  animation:dashMove 1s linear infinite;}

/* penutup */
.closing .imgw{position:relative;}
.closing .imgw::before{content:"";position:absolute;inset:6% 2% 0 2%;border-radius:50%;
  background:radial-gradient(circle,#cdeff5 0%,#e9f9fc 62%,transparent 72%);animation:breathe 6s ease-in-out infinite;}
.closing img{position:relative;mix-blend-mode:multiply;animation:floatSlow 6s ease-in-out infinite;}

/* kartu form + hasil */
.st-key-card{position:relative;animation:cardIn .9s var(--ease) both;}
.st-key-card::before{content:"";position:absolute;top:0;left:50px;right:50px;height:6px;border-radius:0 0 8px 8px;
  background:linear-gradient(90deg,#0d47a1,#1975d1,#00a9c0,#1975d1,#0d47a1);background-size:200% 100%;
  animation:gradMove 7s linear infinite;}
.st-key-card > div{animation:fadeUp .65s var(--ease) both;}
.prog{height:8px;border-radius:8px;background:#e3eef7;overflow:hidden;max-width:420px;margin:-12px auto 8px auto;}
.prog > i{display:block;height:100%;border-radius:8px;background:linear-gradient(90deg,#1975d1,#00bf62);
  transition:width .7s var(--ease);}
.prog-t{text-align:center;font-size:14px;color:#5b7a99;margin-bottom:30px;}
.f-label{transition:color .25s,transform .25s var(--ease);}
.st-key-card [data-testid="stHorizontalBlock"]:focus-within .f-label{color:var(--blue2);transform:translateX(6px);}
.st-key-card [data-testid="stNumberInputContainer"],
.st-key-card [data-testid="stSelectbox"] div:has(> input){transition:box-shadow .25s,border-color .25s;}
.st-key-card [data-testid="stNumberInputContainer"]:hover,
.st-key-card [data-testid="stSelectbox"] div:has(> input):hover{border-color:var(--teal)!important;}
.st-key-card [data-testid="stNumberInputContainer"]:focus-within,
.st-key-card [data-testid="stSelectbox"] div:has(> input):focus-within{border-color:var(--blue2)!important;
  box-shadow:0 0 0 4px rgba(25,117,209,.20),0 2px 3px rgba(0,0,0,.2)!important;}

/* halaman hasil */
.res{position:relative;animation:pop .8s var(--ease) both;}
.res.ok{--pc:rgba(0,191,98,.55);}
.res.bad{--pc:rgba(255,255,255,.65);}
.res .ic{animation:ringOut 2.4s ease-out infinite;}
.res .ic svg{animation:drawPop .6s var(--ease) .2s backwards;}
@keyframes drawPop{from{transform:scale(.4);opacity:0}}
.res.bad .ic svg{animation:wiggle 1.1s ease-in-out .9s 2;}
.res .draw{stroke-dasharray:1;stroke-dashoffset:0;animation:drawIn .75s ease-out .45s backwards;}
.res .txt{flex:1;}
.gauge{position:relative;width:132px;height:132px;flex:none;margin-left:auto;}
.gauge svg{width:100%;height:100%;transform:rotate(-90deg);}
.gauge .bg{fill:none;stroke:currentColor;stroke-width:11;opacity:.22;}
.gauge .fg{fill:none;stroke:currentColor;stroke-width:11;stroke-linecap:round;stroke-dasharray:326.7;
  stroke-dashoffset:calc(326.7 * (1 - var(--p) / 100));animation:gaugeIn 1.7s var(--ease) .4s backwards;}
.gauge .num{position:absolute;inset:0;display:grid;place-items:center;font-size:30px;font-weight:700;
  --n:var(--pv);counter-reset:n var(--n);animation:countUp 1.7s var(--ease) .4s backwards;}
.gauge .num::after{content:counter(n) "%";}
.detail{animation:fadeUp .7s var(--ease) .25s both;}
.detail .drow{animation:fadeUp .5s var(--ease) both;border-radius:8px;transition:background .2s;}
.detail .drow:hover{background:rgba(0,169,192,.08);}
.note{animation:slideIn .8s var(--ease) .9s both;}
.note .i{animation:breathe 2.6s ease-in-out infinite;}

@media (max-width:900px){
  .hero-visual{display:none;}
  .st-key-hero::before{width:62vw;height:62vw;top:-48vw;right:-26vw;}
  .nav{flex-wrap:wrap;row-gap:8px;padding:18px 4px 6px 4px;}
  .nav img{height:50px;}
  .nav a{font-size:16px;}
  .nav .links,.nav.home .links{gap:16px;margin-right:0;}
  .nav.home{gap:20px;}
  .hero-title{margin-top:70px;}
  .steps > div:not(:last-child)::after{display:none;}
  .res{flex-wrap:wrap;gap:20px;}.gauge{margin:0 auto;}
  .drow{font-size:17px;gap:12px;}
}
@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;
    animation-delay:0s!important;transition-duration:.01ms!important;}
}
</style>
"""
_stag = "".join(f".st-key-card > div:nth-child({i}){{animation-delay:{i * 0.05:.2f}s}}" for i in range(1, 18))
_drow = "".join(f".detail .drow:nth-child({i}){{animation-delay:{0.35 + i * 0.07:.2f}s}}" for i in range(2, 11))
st.markdown(CSS + CSS_FX + f"<style>{_stag}{_drow}</style>", unsafe_allow_html=True)

# Skrip kecil: elemen muncul halus saat di-scroll (disuntik sekali ke dokumen utama)
REVEAL_JS = """
<script>
(function(){
  try{
    var P = window.parent, d = P.document;
    if(P.__diabnetReveal){ P.__diabnetReveal(); return; }
    var code = '(' + function(){
      var SEL = '.sec-title,.sec-sub,.card3,.steps > div,.closing > div,.factors';
      var io = new IntersectionObserver(function(es){
        es.forEach(function(e){ if(e.isIntersecting){ e.target.classList.add('in'); io.unobserve(e.target); } });
      }, {threshold:.12});
      function scan(){
        document.querySelectorAll(SEL).forEach(function(el){
          if(el.dataset.rv) return;
          el.dataset.rv = '1'; el.classList.add('rv');
          var i = Array.prototype.indexOf.call(el.parentElement.children, el);
          el.style.setProperty('--d', (i % 4 * 0.12) + 's');
          io.observe(el);
        });
      }
      window.__diabnetReveal = scan; scan();
      var t; new MutationObserver(function(){ clearTimeout(t); t = setTimeout(scan, 80); })
        .observe(document.body, {childList:true, subtree:true});
    }.toString() + ')();';
    var s = d.createElement('script'); s.textContent = code; d.head.appendChild(s);
  }catch(e){}
})();
</script>
"""

# ----------------------------------------------------------------------------
# Komponen
# ----------------------------------------------------------------------------
def navbar(home=False, active=None):
    logo = b64("logo.png")
    img = f'<img src="data:image/png;base64,{logo}" alt="DIABNET">' if logo else "<b>DIABNET</b>"

    def a(page, text):
        return f'<a href="?page={page}" target="_self"{' class="on"' if active == page else ""}>{text}</a>'

    st.markdown(
        f'<div class="nav {"home" if home else ""}">{img}<div class="links">'
        + a("home", "Home") + a("form", "Prediksi") + a("about", "Tentang") + '</div></div>',
        unsafe_allow_html=True)


def hero_visual() -> str:
    """Ilustrasi hero: dokter di dalam lingkaran, kartu faktor melayang, garis detak jantung."""
    doc = b64("doctor.png")
    img = f'<img src="data:image/png;base64,{doc}" alt="">' if doc else ""
    plus = ('<svg class="plus {c}" viewBox="0 0 26 26"><path d="M9 0h8v9h9v8h-9v9H9v-9H0V9h9z" '
            'fill="#fff"/></svg>')
    return (
        '<div class="hero-visual" aria-hidden="true">'
        '<span class="orbit"></span><span class="ring r1"></span><span class="ring r2"></span>'
        f'<div class="disc-w"><div class="disc">{img}</div></div>'
        '<div class="chip c1"><span class="ci"><svg viewBox="0 0 24 24" width="22" height="22">'
        '<path d="M12 2.5S5 10 5 14.5a7 7 0 0 0 14 0C19 10 12 2.5 12 2.5z" fill="#fff"/></svg></span>'
        '<div><b>Glukosa Darah</b><small>Kadar gula dianalisis</small></div></div>'
        '<div class="chip c2"><span class="ci"><span class="bars"><i></i><i></i><i></i></span></span>'
        '<div><b>HbA1c &amp; BMI</b><small>Faktor risiko utama</small></div></div>'
        '<div class="chip c3"><span class="ci"><svg class="heart" viewBox="0 0 24 24" width="24" height="24">'
        '<path d="M12 21s-8-5.2-8-11a4.6 4.6 0 0 1 8-3 4.6 4.6 0 0 1 8 3c0 5.8-8 11-8 11z" fill="#ff1a1a"/>'
        '</svg></span><div><b>Analisis ANN</b><svg class="ecg" viewBox="0 0 100 40"><path pathLength="1" '
        'd="M0 22H26L32 22L38 6L46 36L52 16L57 22H100"/></svg></div></div>'
        + plus.format(c="p1") + plus.format(c="p2") + plus.format(c="p3")
        + '<span class="dot d1"></span><span class="dot d2"></span></div>')


SVG_CARE = ('<svg viewBox="0 0 120 100"><circle cx="50" cy="50" r="42" fill="none" stroke="#2a7f96" '
            'stroke-width="1.5"/><path d="M40 22h20v20h20v20H60v20H40V62H20V42h20z" fill="#e53935"/>'
            '<path d="M58 62l14 14 30-34" fill="none" stroke="#1f8ea6" stroke-width="10" '
            'stroke-linecap="round" stroke-linejoin="round"/></svg>')
SVG_TIMER = ('<svg viewBox="0 0 120 100"><circle cx="62" cy="54" r="34" fill="#fff" stroke="#e53935" '
             'stroke-width="6"/><rect x="52" y="8" width="20" height="8" rx="2" fill="#e53935"/>'
             '<path d="M62 54V32M62 54l14 9" stroke="#1f8ea6" stroke-width="5" stroke-linecap="round"/>'
             '<path d="M8 40h16M4 54h14M8 68h16" stroke="#e53935" stroke-width="4" stroke-linecap="round"/></svg>')
SVG_REPORT = ('<svg viewBox="0 0 120 100"><rect x="8" y="14" width="86" height="58" rx="5" fill="#eee" '
              'stroke="#444" stroke-width="3"/><rect x="16" y="22" width="70" height="42" fill="#fff"/>'
              '<rect x="20" y="46" width="8" height="14" fill="#4caf50"/><rect x="32" y="38" width="8" '
              'height="22" fill="#ffb300"/><rect x="44" y="30" width="8" height="30" fill="#2196f3"/>'
              '<circle cx="70" cy="42" r="12" fill="#ff7043"/><rect x="82" y="30" width="30" height="52" '
              'rx="4" fill="#fafafa" stroke="#444" stroke-width="3"/><path d="M4 78h90" stroke="#444" '
              'stroke-width="4"/></svg>')
SVG_CLIP = ('<svg viewBox="0 0 120 120"><rect x="26" y="16" width="68" height="92" rx="6" fill="#fff" '
            'stroke="#1f6f86" stroke-width="3"/><rect x="46" y="8" width="28" height="14" rx="4" '
            'fill="#1f6f86"/><path d="M54 44v14M47 51h14" stroke="#e53935" stroke-width="5"/>'
            '<path d="M36 74l5 5 9-10M36 94l5 5 9-10" fill="none" stroke="#1f8ea6" stroke-width="3"/>'
            '<path d="M58 74h28M58 94h28" stroke="#9bb" stroke-width="4"/></svg>')
SVG_PIE = ('<svg viewBox="0 0 120 120"><circle cx="54" cy="62" r="40" fill="#5b8def"/>'
           '<path d="M54 62V22a40 40 0 0 1 38 28z" fill="#2ecc71"/><path d="M54 62L24 90A40 40 0 0 1 14 52z" '
           'fill="#a35cf0"/><path d="M92 40h20M92 56h20M92 72h20" stroke="#6fb" stroke-width="4"/></svg>')
SVG_DOC = ('<svg viewBox="0 0 120 120"><rect x="34" y="12" width="56" height="74" rx="5" fill="#fff" '
           'stroke="#1f6f86" stroke-width="3"/><path d="M46 36l6 6 12-14M46 60l6 6 12-14" fill="none" '
           'stroke="#1f8ea6" stroke-width="3.5"/><path d="M72 36h10M72 60h10" stroke="#9bb" stroke-width="4"/>'
           '<path d="M16 100q0-24 32-24t32 24z" fill="#cfeff5" stroke="#1f6f86" stroke-width="3"/></svg>')
SVG_CHECK = ('<svg viewBox="0 0 64 64" width="64" height="64"><path class="draw" pathLength="1" '
             'd="M14 33l13 13 24-28" fill="none" '
             'stroke="#fff" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/></svg>')
SVG_WARN = ('<svg viewBox="0 0 64 64" width="64" height="64"><path d="M32 8L58 54H6z" fill="#ff1a1a" '
            'stroke="#ff1a1a" stroke-width="4" stroke-linejoin="round"/><path d="M32 24v16" stroke="#fff" '
            'stroke-width="6" stroke-linecap="round"/><circle cx="32" cy="48" r="3.5" fill="#fff"/></svg>')


# ----------------------------------------------------------------------------
# Halaman
# ----------------------------------------------------------------------------
FACTORS = ["Usia", "Jenis Kelamin", "BMI", "Hipertensi", "Riwayat Penyakit Jantung", "HbA1c",
           "Kadar Glukosa Darah", "Riwayat Merokok"]


def factors_strip() -> str:
    pills = "".join(f'<div class="pill"><i></i>{f}</div>' for f in FACTORS)
    return ('<div class="factors"><div class="lbl">Faktor kesehatan yang dianalisis</div>'
            f'<div class="marq"><div class="track">{pills}{pills}</div></div></div>')


def page_home(scroll_about=False):
    navbar(home=True, active="about" if scroll_about else "home")
    with st.container(key="hero"):
        st.markdown(hero_visual(), unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-title">Kenali Risiko Diabetes<br>Anda Lebih Awal</div>'
            '<div class="hero-sub">Deteksi pola risiko diabetes dengan bantuan artificial neural network</div>'
            '<div class="hero-p">Ketahui Tingkat Risiko Diabetes Berdasasarkan Faktor Kesehatan Melalui '
            'Teknologi Kecerdasan Buatan. Cukup Masukkan Data Yang Diperlukan, dan Sistem Akan Membantu '
            'Memberikan Hasil Klasifikasi Risiko Secara Cepat dan Mudah.</div>', unsafe_allow_html=True)
        if st.button("Mulai Prediksi", key="btn_start"):
            go("form")

    st.markdown(factors_strip(), unsafe_allow_html=True)
    st.markdown(
        '<div id="tentang" class="sec-title">Tentang DIABNET</div>'
        '<div class="sec-sub">DiabNet hadir untuk Diabetesi dan keluarga dengan berbagai fitur unggulan.</div>'
        f'<div class="cards"><div class="card3">{SVG_CARE}<div>Selalu pantau kesehatan<br>Anda dengan mudah.</div></div>'
        f'<div class="card3">{SVG_TIMER}<div>Pengguna dapat memperoleh<br>hasil klasifikasi dengan proses<br>yang sederhana.</div></div>'
        f'<div class="card3">{SVG_REPORT}<div>Membantu pengguna mendapatkan<br>gambaran awal mengenai<br>risiko diabetes.</div></div></div>'
        '<div class="sec-title" style="margin-top:120px">Bagaimana Cara Kerjanya</div>'
        '<div class="steps">'
        f'<div><div class="circle">{SVG_CLIP}</div><div class="step-t">Masukan Data</div>'
        '<div class="step-d">Isi informasi kesehatan yang<br>diperlukan pada formulir.</div></div>'
        f'<div><div class="circle">{SVG_PIE}</div><div class="step-t">Proses Data</div>'
        '<div class="step-d">Sistem memproses data<br>menggunakan model ANN.</div></div>'
        f'<div><div class="circle">{SVG_DOC}</div><div class="step-t">Lihat Hasil</div>'
        '<div class="step-d">Sistem menampilkan hasil<br>klasifikasi risiko diabetes.</div></div></div>',
        unsafe_allow_html=True)

    doc = b64("doctor.png")
    img = f'<div class="imgw"><img src="data:image/png;base64,{doc}" alt=""></div>' if doc else ""
    st.markdown(
        f'<div class="closing">{img}<div><h2>Pastikan Selalu Kontrol<br>Kadar Gula Darah<br>Dengan DIABNET.</h2>'
        '<p>Jaga kesehatan dengan lebih peduli terhadap kondisi tubuh dan kenali risiko diabetes sejak dini.</p>'
        '</div></div>', unsafe_allow_html=True)

    components.html(REVEAL_JS, height=0)
    if scroll_about:
        components.html("<script>const e=window.parent.document.getElementById('tentang');"
                        "if(e){e.scrollIntoView({behavior:'smooth'});}</script>", height=0)


def field(label, key, widget, unit=None):
    c1, c2 = st.columns([1, 1], vertical_alignment="center")
    c1.markdown(f'<div class="f-label">{label}</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="fld">' + (f'<span class="unit">{unit}</span>' if unit else "") + "</div>",
                    unsafe_allow_html=True)
        return widget()


FORM_KEYS = ["in_age", "in_gender", "in_bmi", "in_hyp", "in_heart", "in_hba1c", "in_glu", "in_smoke"]


def page_form():
    navbar(active="form")
    filled = sum(st.session_state.get(k) is not None for k in FORM_KEYS)
    with st.container(key="card"):
        st.markdown(
            '<div class="f-top">Risiko Diabetes</div>'
            '<div class="f-desc">Diabetes ditandai dengan tingginya kadar gula darah tubuh. Jika tidak '
            'dikontrol, dapat terjadi serangan jantung, Stroke, atau kerusakan ginjal. Menghitung risikonya '
            'dapat membantu mencegah kemungkinan komplikasi penyakit tersebut.</div>'
            '<div class="f-h1">Masukkan Data Kesehatan Anda</div>'
            '<div class="f-h2">Isi data berikut untuk mendapatkan hasil prediksi diabetes.</div>'
            f'<div class="prog"><i style="width:{filled / len(FORM_KEYS) * 100:.0f}%"></i></div>'
            f'<div class="prog-t">{filled} dari {len(FORM_KEYS)} data terisi</div>',
            unsafe_allow_html=True)

        age = field("Usia", "age", lambda: st.number_input(
            "Usia", min_value=1.0, max_value=120.0, value=None, step=1.0, format="%g",
            placeholder="Contoh: 45", label_visibility="collapsed", key="in_age"), "Tahun")
        gender = field("Jenis Kelamin", "gender", lambda: st.selectbox(
            "Jenis Kelamin", list(GENDER), index=None, placeholder="Pilih Jenis Kelamin",
            label_visibility="collapsed", key="in_gender"))
        bmi = field("BMI", "bmi", lambda: st.number_input(
            "BMI", min_value=10.0, max_value=100.0, value=None, step=0.1, format="%g",
            placeholder="Contoh: 27.5", label_visibility="collapsed", key="in_bmi"))
        hyp = field("Hipertensi", "hyp", lambda: st.selectbox(
            "Hipertensi", list(YESNO), index=None, placeholder="Pilih Jawaban",
            label_visibility="collapsed", key="in_hyp"))
        heart = field("Riwayat Penyakit Jantung", "heart", lambda: st.selectbox(
            "Riwayat Penyakit Jantung", list(YESNO), index=None, placeholder="Pilih Jawaban",
            label_visibility="collapsed", key="in_heart"))
        hba1c = field("HbA1c", "hba1c", lambda: st.number_input(
            "HbA1c", min_value=3.0, max_value=15.0, value=None, step=0.1, format="%g",
            placeholder="Contoh: 6.2", label_visibility="collapsed", key="in_hba1c"), "%")
        glu = field("Kadar Glukosa Darah", "glu", lambda: st.number_input(
            "Kadar Glukosa Darah", min_value=40.0, max_value=600.0, value=None, step=1.0, format="%g",
            placeholder="Contoh: 150", label_visibility="collapsed", key="in_glu"), "mg/dL")
        smoke = field("Riwayat Merokok", "smoke", lambda: st.selectbox(
            "Riwayat Merokok", list(SMOKING), index=None, placeholder="Pilih Jawaban",
            label_visibility="collapsed", key="in_smoke"))

        _, mid, _ = st.columns([1, 3, 1])
        with mid:
            clicked = st.button("Prediksi Risiko Diabetes", key="btn_predict",
                                use_container_width=True)

        if clicked:
            vals = [age, gender, bmi, hyp, heart, hba1c, glu, smoke]
            if any(v is None for v in vals):
                st.error("Mohon lengkapi semua data terlebih dahulu.")
                return
            warn = []
            for name, v, key in [("Usia", age, "age"), ("BMI", bmi, "bmi"),
                                 ("HbA1c", hba1c, "hba1c"), ("Glukosa darah", glu, "glucose")]:
                lo, hi = TRAIN_RANGE[key]
                if not lo <= v <= hi:
                    warn.append(f"{name} ({v:g}) di luar rentang data latih model ({lo:g}–{hi:g}); "
                                "hasil prediksi kurang andal.")
            payload = {"age": age, "gender": GENDER[gender], "bmi": bmi, "hypertension": YESNO[hyp],
                       "heart_disease": YESNO[heart], "hba1c": hba1c, "glucose": glu,
                       "smoking": SMOKING[smoke]}
            with st.spinner("Memproses data..."):
                prob = predict(payload)
            st.session_state["result"] = {
                "prob": prob, "warn": warn,
                "show": {"Usia": f"{age:g} Tahun", "Jenis Kelamin": gender, "BMI": f"{bmi:g}",
                         "Hipertensi": hyp, "Penyakit Jantung": heart, "HbA1c": f"{hba1c:g} %",
                         "Kadar Glukosa Darah": f"{glu:g} mg/dL", "Riwayat Merokok": smoke}}
            go("result")


def page_result():
    res = st.session_state.get("result")
    if not res:
        go("form")
        return
    navbar(active="form")
    prob, risky = res["prob"], res["prob"] >= THRESHOLD
    pct = int(round(prob * 100))
    gauge = (f'<div class="gauge" style="--p:{pct};--pv:{pct}"><svg viewBox="0 0 120 120">'
             '<circle class="bg" cx="60" cy="60" r="52"/><circle class="fg" cx="60" cy="60" r="52"/></svg>'
             '<div class="num"></div></div>')
    with st.container(key="card"):
        if risky:
            banner = (f'<div class="res bad"><div class="ic">{SVG_WARN}</div><div class="txt">'
                      '<div class="t1">Hasil Prediksi</div><div class="t2">Berisiko Diabetes</div>'
                      '<div class="t3">Berdasarkan data yang Anda masukkan, model memprediksi<br>'
                      'bahwa Anda berisiko terkena diabetes.</div>'
                      f'<div class="t4">Probabilitas model: {prob*100:.1f}%</div></div>{gauge}</div>')
        else:
            banner = (f'<div class="res ok"><div class="ic">{SVG_CHECK}</div><div class="txt">'
                      '<div class="t1">Hasil Prediksi</div><div class="t2">Tidak Berisiko Diabetes</div>'
                      '<div class="t3">Berdasarkan data yang Anda masukkan, model memprediksi<br>'
                      'bahwa Anda tidak berisiko terkena diabetes.</div>'
                      f'<div class="t4">Probabilitas model: {prob*100:.1f}%</div></div>{gauge}</div>')
        rows = "".join(f'<div class="drow"><div class="k">{k}</div><div class="v">{v}</div></div>'
                       for k, v in res["show"].items())
        st.markdown(
            banner + f'<div class="detail"><h3>Detail Input Data</h3>{rows}</div>'
            '<div class="note"><div class="i">i</div><div><b>Catatan</b><span>Hasil prediksi ini bukan '
            'diagnosis medis. Untuk kepastian lebih lanjut, sebaiknya konsultasikan dengan tenaga '
            'kesehatan profesional.</span></div></div>', unsafe_allow_html=True)
        for w in res["warn"]:
            st.warning(w)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Prediksi Lagi", key="btn_again", use_container_width=True):
                go("form")
        with c2:
            if st.button("Kembali ke Beranda", key="btn_home", use_container_width=True):
                go("home")


# ----------------------------------------------------------------------------
# Router
# ----------------------------------------------------------------------------
page = st.query_params.get("page", st.session_state.get("page", "home"))
st.session_state["page"] = page
if page == "form":
    page_form()
elif page == "result":
    page_result()
elif page == "about":
    page_home(scroll_about=True)
else:
    page_home()
