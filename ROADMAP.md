# PawLeague — 2-Month Improvement Roadmap (Dec 2026 – Feb 2027)

**Competition Deadline:** February 28, 2027 (23:59 UTC)
**Live App:** https://cotanget.github.io/petfinder-ai-fur-good/
**Repo:** https://github.com/cotanget/petfinder-ai-fur-good

---

## Phase 1: Foundation (Done — Dec 2026)
- [x] Starter data EDA on 14,993 real PetFinder.my pets
- [x] 5-fold `RescuerID`-grouped Urgency Model (`LightGBM`, `ROC-AUC 0.7416`, `1.97x` Top-20% lift)
- [x] Exact 60 KB in-browser model export (`$0.00` AI server cost)
- [x] Working PawLeague website live on GitHub Pages
- [x] Basic Kaggle Notebook + Write-up draft

## Phase 2: Stronger AI & Real Pet Signals (Jan 2027)
- [ ] Add **text features** from `Description` (TF-IDF / lightweight word weights exported to browser) to lift Urgency `ROC-AUC` from `0.742` toward `0.78+`
- [ ] Download a small sample of real pet photos (`train_images`) + Google Vision metadata (`train_metadata`) to add **Photo Quality Score** (brightness, framing, pet-face check)
- [ ] Add **Rescuer Overload Score** so overwhelmed shelters get higher priority automatically
- [ ] Improve **Calibration & Explainability** (show exact top-3 AI reasons per pet, e.g., *"Age +14%, No Vaccine +9%"*)

## Phase 3: Better Community & Product Experience (Late Jan – Mid Feb 2027)
- [ ] Add **Weekly League Challenges** (e.g., *"Melaka Vaccine Week"*, *"Cat vs. Dog Weekend Sprint"*)
- [ ] Add **Custom Group Invite Links** (`?team=UM-Students`) so sharing a link auto-joins friends into the same team
- [ ] Add **Mobile-first UI polish** + real pet thumbnail cards
- [ ] Test with 5–10 real friends/pet lovers and log simple usability feedback for the write-up

## Phase 4: Final Submission Polish (Mid – Late Feb 2027)
- [ ] Push and run the final **Public Kaggle Notebook** on Kaggle
- [ ] Finalize the **<= 1,500-word Kaggle Write-up** with updated metrics & screenshots
- [ ] Record and upload the **<= 3-minute YouTube walkthrough video**
- [ ] Final judge check: test live URL on fresh inputs, submit before Feb 28, 2027
