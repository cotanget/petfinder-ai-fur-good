# PawLeague — PetFinder.my AI Fur Good

**Community-ranked digital fundraising for Malaysian animal shelters and rescuers.**

Built for the [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) Kaggle Hackathon.

## The Idea
People often ignore a plain *"Donate Now"* button — but they love helping their **community team** win.
PawLeague lets supporters join friendly groups (Malaysian States, Cat Team vs. Dog Team, or custom college/office clubs), fund clear micro-goals (food, deworming, vaccination, sterilization) for urgent shelter pets, and push their team up a live leaderboard.

## Key Features
- **In-Browser LightGBM Urgency Model (`60 KB`):** Trained on 14,993 PetFinder.my listings using 5-fold `StratifiedGroupKFold` grouped by `RescuerID` (`ROC-AUC 0.7416`, `1.97x` Top-20% Lift). Runs directly in the browser with **\$0.00 AI server cost**.
- **Fair Community Leaderboard:** Toggle between **Total RM** and **Fair Score** so smaller high-need states (like Melaka and Negeri Sembilan) can compete fairly against larger states.
- **Community Trust & Abuse Shield:** Detects rapid bot/spam clicks to keep rankings honest.
- **Live New-Pet Tester:** Shelters and judges can enter any new pet and get an instant urgency score and fundraising goal.
- **Unit Economics:** ~\$0.02 hosting + \$0.00 AI inference per 1,000 visitors; ~97.5% of funds raised reach shelters.

## Project Structure
- `app/` — Static web app (`index.html`, `styles.css`, `app.js`, `data_bundle.js`)
- `train_models.py` — Reproducible end-to-end training, CV validation, abuse detector, and browser model export
- `eda_summary.py` — Dataset overview script
- `artifacts/` — Exported model JSON, validation metrics, and curated urgent pet samples

## Run Locally
Open `app/index.html` directly in your browser, or run:
```bash
python -m http.server 8765 --directory app
```
Then open `http://localhost:8765`.
