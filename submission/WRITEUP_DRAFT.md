# PawLeague — Kaggle Write-up Draft (Target: <= 1,500 words)

**Live Demo:** https://cotanget.github.io/petfinder-ai-fur-good/
**Code Repository:** https://github.com/cotanget/petfinder-ai-fur-good
**Target Awards:** Main Track · Community Engagement Award · Budget Deployment Award

---

## 1. The Problem
Animal shelters and independent rescuers on PetFinder.my face a daily fundraising gap. In our analysis of the **14,993 rescued pet listings** in the starter dataset:
- **28.0% (4,197 pets)** remain unadopted after **100 days**, driving long-term shelter food and care costs.
- **48.2% (7,227)** are not vaccinated, **32.1% (4,815)** are not dewormed, **67.2% (10,077)** are not sterilized, and **515** have injuries.
- Rescuer load is heavily concentrated: just **10 rescuers handle 1,907 pets (12.7% of all listings)**, with one rescuer managing 459 pets.
- Smaller states face steeper adoption barriers — e.g., **Melaka (58.4% unadopted >100d)** and **Negeri Sembilan (42.7%)** versus **Selangor (24.7%)**.

Traditional *"Donate Now"* buttons rarely motivate everyday visitors, and shelters lack both time and budget to run paid AI tools.

---

## 2. Our Solution: PawLeague
**PawLeague** turns individual charity into **friendly community competition** — without hidden tracking cookies or expensive servers.

1. **Pick or Create a Friendly Team:** Visitors join a Malaysian State team (Selangor, KL, Penang, Johor, Perak, Negeri Sembilan, Melaka, Kedah), a Pet Team (Cat Team vs. Dog Team), or start a custom group for their university, office, or club.
2. **Live Community Leaderboard + Fair Score:** Donations move the user's team up the live ranking. A **Fair Score** mode applies a smoothed fairness multiplier (`1.0x–1.85x`) based on real state listing volume and slow-adoption rates so smaller high-need states can compete fairly.
3. **Close-Rival Nudge & Micro-Goals:** Instead of asking for an open-ended donation, PawLeague shows the exact gap to the rival team right above them (e.g., *"Only RM 35 behind #2!"*) and links it to a concrete shelter care need (**RM 15 food**, **RM 35 deworming**, **RM 60 vaccination**, **RM 120 spay/neuter**).
4. **Shareable Team Card:** Every pledge generates a downloadable PNG card and WhatsApp invite text to bring friends into the team.
5. **Live New-Pet Tester:** Any shelter rescuer or judge can enter a brand-new pet and score its urgency directly inside the browser.

---

## 3. Data Science & Machine Learning Pipeline
All modeling is reproducible in our public Kaggle Notebook (`notebooks/pawleague_pipeline.ipynb`).

### A. Adoption Urgency Predictor (`AdoptionSpeed == 4`)
To avoid leakage between training and validation folds when the same rescuer lists multiple pets, we used **5-Fold StratifiedGroupKFold grouped by `RescuerID`** (5,595 unique rescuers). Every feature is also available live in the web form (age, species, care gaps, injury status, photo count, fee, description length/urgency keywords, state).

| Model | ROC-AUC | PR-AUC | Brier Score | Top-20% Lift |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.7171 | 0.4842 | 0.1779 | 1.86x |
| Random Forest | 0.7251 | 0.4934 | 0.1767 | 1.91x |
| **Compact LightGBM (Deployed)** | **0.7416** | **0.5125** | **0.1723** | **1.97x** |

- **Exact Browser Export:** The 90-tree LightGBM model exports to a **60.0 KB** JSON file that runs client-side in pure JavaScript (`<1 ms` latency, max probability difference vs. Python = `1.72e-06`).

### B. Community Trust & Abuse Shield
Community leaderboards attract spam and bot clicks. We built a lightweight behavioral anomaly detector (`IsolationForest`) evaluated on 1,200 normal vs. 180 simulated bot sessions (click velocity, dwell time, unique pet ratio, interval regularity, pledge verification ratio):
- **Precision:** 82.2% · **Recall:** 82.2% · **False Positive Rate:** 2.7%
- *(Clearly labeled as synthetic validation since raw clickstream logs are not included in the starter CSV.)*

---

## 4. Unit Economics (Per 1,000 Visitors)
Because the entire app is static HTML/CSS/JS (GitHub Pages / Cloudflare Pages) with client-side LightGBM inference, **AI inference cost is \$0.00** and static bandwidth is **~\$0.02 per 1,000 visitors** (`1 USD ≈ RM 4.40`, assuming ~2.5% local FPX/card payment fee):

| Scenario | Conversion | Avg Pledge | Infra Cost / 1k | Net to Shelters / 1k | % Reaching Shelters |
|---|---:|---:|---:|---:|---:|
| Conservative | 1.5% (15 donors) | RM 25 | \$0.02 | RM 365 (\$83) | 97.5% |
| **Base** | **3.0% (30 donors)** | **RM 35** | **\$0.02** | **RM 1,024 (\$233)** | **97.5%** |
| Optimistic | 5.0% (50 donors) | RM 45 | \$0.02 | RM 2,194 (\$499) | 97.5% |

---

## 5. Planned Upgrades Before Final Submission (Feb 28, 2027)
- *(To be updated as we add pet image quality scoring, richer NLP text features, real-world shelter UX feedback, and the final 3-minute YouTube walkthrough video.)*
