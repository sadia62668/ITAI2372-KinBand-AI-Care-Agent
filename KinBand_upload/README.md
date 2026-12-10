# 🫶 KinBand: AI Care Agent for Aging Parents

**Course:** ITAI 2372 – Artificial Intelligence Applications · **Final Project**  
**Student:** Sadia Saeed

**KinBand** is an AI prototype that helps adult children look after their aging parents who live alone.
It watches a (simulated) health bracelet for vitals, falls and voice messages, and an **AI agent** decides on its own
when the family needs to know, who to call, and what to tell them.

> ⚠️ **Prototype on simulated data. Not a medical device.** Thresholds and readings are example values, not medical advice.

![KinBand fall detection](images/fall_vs_bump.png)

---

## 📌 Project Overview

**Problem:** Many older adults live alone, far from their children. Existing devices either *measure* (smartwatches) or *talk* (voice assistants), and most simply raise an alarm whenever a number crosses a line, which creates false alarms that families learn to ignore.

**Solution:** KinBand combines **sensing, understanding and deciding** in one system:
- Two safety layers check vitals: fixed rules **plus** a machine-learning model that learns what is normal *for this parent*.
- A fall detector watches the motion sensor.
- The parent can **speak naturally** to the band (English, Urdu, Hindi or mixed).
- A **Gemini-powered AI agent** looks at everything together, asks the parent if they are okay, and only then decides whether to do nothing, send an info note, or call family members in order.

**Why this project:** Families want peace of mind, but constant false alarms cause "alarm fatigue." KinBand's agent asks first and explains *why* it alerts, so the family can trust its messages.

---

## ✨ Features

| Feature | What it does | AI used |
|---|---|---|
| 🩺 **Vitals safety layers** | Layer 1: fixed threshold rules (🟢 normal, 🟡 watch, 🔴 danger). Layer 2: flags readings unusual *for this parent* | Isolation Forest (unsupervised ML, trained in this project) |
| 💥 **Fall detection** | Detects a fall as an impact spike (> 2.5g) followed by stillness (< 0.1g for 20 seconds); ignores simple bumps | Rule-based signal analysis |
| 🎤 **Voice check-in & SOS** | The parent speaks; speech is turned into text | Whisper (`openai/whisper-small`, pre-trained) |
| 🧠 **Speech understanding** | Classifies urgency (emergency / needs attention / normal), mood, and translates to English | Gemini (LLM, JSON output) |
| 🤖 **Care Agent** | Chooses its own tools: check vitals, check for a fall, ask the parent, call contacts in order, send alerts | Gemini **function calling** (AI agent) |
| 📱 **Family alerts** | Notification cards (🔵 info, 🟡 warning, 🔴 emergency) with time, contact and the reason | — |
| ⚙️ **Editable family contacts** | Family can add or reorder contacts (name, relation, phone); the agent uses the new list immediately | — |
| 📋 **Daily family summary** | A short, warm daily report built from the day's readings and events | Gemini (LLM) |
| 🖥️ **Demo app** | Gradio app with "Mom's Band" (simulated sensors) and "Family Phone" (what the family receives) | — |

### 📸 Screenshots

| Emergency: fall, no reply | Info: fall, "I'm okay" |
|---|---|
| ![Emergency alert in the KinBand app](images/app_emergency_alert.png) | ![Info alert in the KinBand app](images/app_info_alert.png) |

### How the agent decides
```
Band event (fall / vitals / voice)
        ↓
🧠 Care Agent (Gemini + function calling)
   1. get_vitals()   → rules + Isolation Forest
   2. check_fall()   → spike + stillness
   3. ask_parent()   → Whisper + Gemini understand the reply
   4. Decide: normal → no alert · watch → ask first · emergency → call family
   5. call_contact() in order until someone answers
   6. send_alert()   → info / warning / emergency card to the family
```

---

## 📊 Results

**Vitals safety layers** (tested on synthetic data: 1 unseen normal day of 288 readings + 40 problem readings):

| Layer | Recall (problems caught) | False alarm rate |
|---|---|---|
| Layer 1: Rules | 75% | 2.1% |
| Layer 2: Isolation Forest | 75% | 2.4% |
| **KinBand (both layers)** | **100%** | 4.2% |

- Each layer caught what the other missed: the rules caught very high heart rates; the Isolation Forest caught "restless night" readings that look normal to fixed rules.
- The 4.2% false alarm rate is **before** the agent. In testing, the agent prevented a false alarm by asking the parent first (high heart rate → "I just came back from a walk" → **no alert sent**).

**Care Agent scenarios tested:**

| Situation | Agent's decision |
|---|---|
| Fall, parent does not reply, nobody answers | Called every contact, then sent 🔴 emergency alerts to all |
| Fall, parent does not reply, first contact answers | Called contact 1 → 🔴 emergency alert to them |
| Fall, parent says "I slipped but I'm okay" | 🔵 Info alert to contact 1, no phone call |
| High heart rate after a walk | Asked the parent → normal reason → **no alert** |
| Voice SOS in Urdu: chest pain | Understood and translated it → called family → 🔴 emergency alert |

> All results are on **synthetic (simulated) data**. Real-world accuracy would need real sensor data.

---

## 🎬 Video: From App to Bracelet

**[▶️ Watch the future-vision video (KinBand_Future_Vision.mp4)](video/KinBand_Future_Vision.mp4)** (1 min 35 s)

The video shows how today's software prototype would become a real bracelet:

| Part of the bracelet | What it does |
|---|---|
| Heart-rate sensor (optical PPG) | Heart rate all day |
| Motion sensor (accelerometer) | Detects falls |
| Microphone | Voice SOS and check-ins |
| GPS | Location for help |
| SIM / eSIM (LTE-M) | Its own mobile connection |

- **Connectivity (hybrid):** Wi-Fi at home, its own low-power mobile signal (LTE-M) outside, so the parent doesn't need a smartphone.
- **Works for every family:** an Apple Watch needs an iPhone to set up, but many families use Android (about 46% of U.S. smartphones sold in Q3 2026, Counterpoint Research). The KinBand family app is planned for **both Android and iPhone**.
- **Where the AI runs:** fall detection and safety limits on the band (works even without signal); the Care Agent, Whisper and summaries in the cloud.

---

## 🛠️ Technologies Used

- **Python** in **Google Colab**
- **NumPy, Pandas**: simulated band data
- **scikit-learn**: Isolation Forest (unsupervised anomaly detection)
- **Matplotlib**: fall vs. bump chart
- **Hugging Face Transformers + PyTorch**: Whisper speech-to-text (`openai/whisper-small`)
- **Google Gemini API** (`google-genai`): speech understanding, the Care Agent (function calling), daily summaries. Model: `gemini-2.5-flash`
- **Gradio**: the demo app
- **Google Drive + joblib**: saving and loading the trained model

---

## 📁 Repository Structure

```
ITAI2372-KinBand-AI-Care-Agent/
├── notebooks/
│   ├── 01_data_and_vitals_model_Kinband.ipynb   # simulated data, threshold rules, Isolation Forest, evaluation, save model
│   └── 02_kinband_agent_app.ipynb               # fall detection, Whisper, Gemini, Care Agent, daily summary, Gradio app
├── presentation/                                # 3-slide final presentation
├── video/
│   └── KinBand_Future_Vision.mp4                # future vision: from app to bracelet
├── images/
│   ├── fall_vs_bump.png                         # fall detection chart
│   ├── app_emergency_alert.png                  # app screenshot: emergency alert
│   └── app_info_alert.png                       # app screenshot: info alert
├── results/
│   └── evaluation_results.csv                   # safety-layer results from Notebook 1
└── README.md
```

---

## 🚀 Setup Instructions

1. **Get a Gemini API key** from [Google AI Studio](https://aistudio.google.com/app/apikey).
2. **Open the notebooks in Google Colab.**
3. In Colab, click the **🔑 Secrets** icon → add a secret named `GEMINI_API_KEY` with your key → turn on **Notebook access**.
4. **Run Notebook 1** (`notebooks/01_data_and_vitals_model_Kinband.ipynb`) from top to bottom.
   It trains the Isolation Forest and saves `vitals_model.pkl` and `evaluation_results.csv` to `MyDrive/KinBand` in your Google Drive (allow Drive access when asked).
5. **Run Notebook 2** (`notebooks/02_kinband_agent_app.ipynb`) from top to bottom.
   - The first cell installs `gradio` and `google-genai`; Colab already has the other libraries.
   - Whisper downloads the first time (about 1 minute).
   - The 3 agent test situations (Step 6c) use many Gemini requests; on the free tier you can skip that cell.
6. The last cell starts the app and prints a link like `https://xxxx.gradio.live`. **Open it in a new tab** (the microphone works best there).
7. In the app: pick who answers the phone, click a situation (for example **💥 Fall (no reply)**), and watch the agent decide.

**Notes**
- The free Gemini tier has a small daily request limit. If you see "quota exceeded (429)", wait or switch the `MODEL` line in Notebook 2.
- The Gradio share link is temporary; re-run the last cell for a new one.

---

## 🧭 Lessons Learned

- **Two layers beat one:** rules and the ML model each had blind spots; together they caught every test problem.
- **Isolation Forest can't judge values far outside its training range**, which is why fixed safety rules are still needed.
- **An agent reduces false alarms** by checking context (asking the parent) before alerting the family.
- **LLMs need clear rules and safety nets:** Gemini sometimes added its own wording or small typos, invented a tool name once, and the free API can be busy. Fixes: strict prompts, exact tool names, retries for busy errors, and fixed fields (time, name, phone) that the LLM doesn't write.
- **Speech:** Whisper writes Urdu in Hindi script and can "hallucinate" text during long silences; short, clean recordings work best.

---

## 🔮 Future Improvements

- **Real bracelet hardware:** accelerometer (fall), optical PPG sensor (heart rate), GPS, microphone and a cellular module.
- **Blood pressure:** wrist devices only *estimate* BP and need cuff calibration; a first version could sync with a home BP cuff.
- **Real calls and SMS** through a calling service (for example Twilio).
- **Train and test on real sensor data** (for example public datasets such as PhysioNet).
- A mobile app for the family, more languages, and medication reminders.

---

## 👩‍💻 Author

**Sadia Saeed**, Artificial Intelligence student  
ITAI 2372 – Artificial Intelligence Applications · Final Project
GitHub: [sadia62668](https://github.com/sadia62668)
