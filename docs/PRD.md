# MHBAP — Product Requirements Document (PRD)

**Project:** MHBAP — Multimodal Human Behaviour Analysis Platform
**Version:** 1.0
**Date:** 2026-12-17
**Status:** Draft — user approval pending
**Branch:** stable-production

---

## 1. Idea

Computer ke saamne baithe insaan ka behaviour live samajhna.
Camera se chehra, nazar aur sharir ki harkat; microphone se awaaz;
keyboard/mouse se typing aur interaction ka andaaz. In paanchon signal
ko jodkar ek model live bataye:

- **Emotion:** neutral / happy / sad / angry
- **Behaviour indices:** stress, engagement, attention, fatigue

Result dashboard par live badalta dikhe, bina atke, bina error ke.

## 2. Production grade ka matlab

User ke shabdon mein: **project sahi se kaam kare aur live result de.**
Backend aur frontend dono deploy honge, live link par chalenge.
Camera/mic user ke browser se aayega.

## 3. User kaun hai

- Pehla user: khud project owner (demo, portfolio, research dikhane ke liye)
- Baad mein: koi bhi jo link khole, camera/mic ki permission de, apna
  live behaviour analysis dekhe

## 4. Kya-kya hoga (Features)

### 4.1 Live analysis (core)
- Browser camera + mic permission ke saath session shuru ho
- Paanch modality: Face, Gaze, Pose, Voice, HCI (keyboard/mouse)
- Kul 57 feature, TCMT Transformer se fusion
- Live prediction: emotion (4-class) + stress/engagement/attention/fatigue
- Dashboard par live gauge, emotion bar, badalta result (WebSocket)

### 4.2 Account aur session
- Register / login (bcrypt + JWT)
- Session shuru / band, session history
- Prediction history, CSV export

### 4.3 Analytics
- Per-session statistics
- Purane session ke result dekhna

### 4.4 Explainability (XAI)
- Kis modality ka kitna yogdaan raha, dashboard par dikhe

### 4.5 Evaluation
- Model ki asal accuracy report, imaandari ke saath
- Ablation: konsi modality kitni zaroori hai

## 5. Model aur dataset

- **Behaviour ke liye:** DAiSEE dataset (9,068 clip, boredom/confusion/
  engagement/frustration)
- **Emotion ke liye:** CREMA-D dataset (7,442 clip, chehra + awaaz, 6 emotion)
- Model train hoga tab tak jab tak result expect ke qareeb na aaye
- **Accuracy lakshya:** user ko 0.9 se upar chahiye. Imaandari wali shart:
  asal number (naye insaan par test) report hoga, jhootha number nahi.
  Research mein in dataset par naye insaan par 48-64% aata hai; jitna
  upar asal tareeke se ja sakta hai, le jaya jayega aur har baar asal
  number bataya jayega.
- Model weights repo/deploy mein pakke intezaam ke saath rahenge

## 6. Technical dhancha

- **Frontend:** React + TypeScript + Tailwind (Vite), Vercel par deploy
- **Backend:** FastAPI (Python), Render jaisi jagah deploy jahan poora
  server chale (bhaari ML dependencies ki wajah se Vercel nahi)
- **Database:** PostgreSQL
- **Streaming:** WebSocket + Redis
- **Camera/mic:** browser se (getUserMedia), feature browser ya backend
  par — final faisla implementation ke samay, report ke saath

## 7. Backend cleanup (pehle kadam)

1. docker-compose se seedha likha database password hatana
2. mediapipe version takraav theek karna (ek pakka version)
3. Bina istemal ke bhaari package hatana (shap, grad-cam, opensmile,
   transformers wagera — check karke)
4. Gayab dependency `greenlet` jodna
5. Python 3.9 se naye version par laana; Stream test ke 8 error theek karna
6. Camera/mic capture backend se browser mein laana
7. Purana samaan alag karna: colab, results, purane docs

## 8. Safalta kaise naapenge

- Live link khule, login ho, session shuru ho
- Camera/mic permission ke baad 5 second ke andar live prediction aaye
- Prediction bina atke lagatar update ho
- Backend tests pass hon (abhi: 225 passed, 18 skipped, 8 error)
- Model ki asal accuracy report mein saaf likhi ho
- Koi jhootha number, koi aadhi jaankari nahi

## 9. Kaam ke rules

- Ek project ek samay par, production grade tak
- Pehle research/report, fir kaam; kaam sirf user approval se
- Alag branch `stable-production`; main mein merge sirf approval se
- Har kaam do baar verify; result khud dekhkar dena
- Poora report: number, saboot, kamiyan imaandari se
- Report tab jab user bole, report plan tab jab user bole

## 10. Order of work

1. PRD pakka (ye dastavej)
2. Backend cleanup + tests pakke
3. Model training (DAiSEE + CREMA-D), asal accuracy report
4. Camera/mic browser mein laana
5. Frontend jodna, dashboard live
6. Backend deploy, frontend deploy
7. Live link par khud test, final report
