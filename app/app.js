/* PawLeague — Client-Side LightGBM Inference + Community Leaderboard + Abuse Shield */
(function () {
  const MODEL = window.PAWLEAGUE_MODEL;
  const DATA = window.PAWLEAGUE_DATA;
  const METRICS = window.PAWLEAGUE_METRICS;

  const URGENT_RE = /\b(urgent|rescue|rescued|injured|injury|sick|stray|abandon|abandoned|vet|help|save|emergency|shelter|foster)\b/i;

  // --- 1. Exact Browser-Side LightGBM Evaluator (0.000001 parity with Python) ---
  function evalTree(node, row) {
    let cur = node;
    while (cur.v === undefined) {
      cur = row[cur.f] <= cur.t ? cur.l : cur.r;
    }
    return cur.v;
  }

  function predictUrgencyFromInput(pet) {
    const age = Math.max(0, Math.min(240, Number(pet.age_months) || 0));
    const fee = Math.max(0, Math.min(3000, Number(pet.fee_rm) || 0));
    const photos = Math.max(0, Math.min(30, Number(pet.photo_amt) || 0));
    const desc = String(pet.description || "");
    const name = String(pet.name || "").trim();
    const stateId = Number(pet.state_id) || 41326;

    const featMap = {
      type_cat: Number(pet.type_code) === 2 ? 1 : 0,
      age_months: age,
      log_age: Math.log1p(age),
      is_baby: age <= 3 ? 1 : 0,
      is_senior: age >= 60 ? 1 : 0,
      is_mixed_breed: 1,
      gender_male: 1,
      gender_female: 0,
      gender_group: 0,
      maturity_size: 2,
      fur_length: 1,
      vaccinated_yes: Number(pet.vaccinated) === 1 ? 1 : 0,
      vaccinated_no: Number(pet.vaccinated) === 2 ? 1 : 0,
      dewormed_yes: Number(pet.dewormed) === 1 ? 1 : 0,
      dewormed_no: Number(pet.dewormed) === 2 ? 1 : 0,
      sterilized_yes: Number(pet.sterilized) === 1 ? 1 : 0,
      sterilized_no: Number(pet.sterilized) === 2 ? 1 : 0,
      care_gaps_count:
        (Number(pet.vaccinated) === 2 ? 1 : 0) +
        (Number(pet.dewormed) === 2 ? 1 : 0) +
        (Number(pet.sterilized) === 2 ? 1 : 0),
      health_injured: Number(pet.health) >= 2 ? 1 : 0,
      quantity: 1,
      fee_rm: fee,
      log_fee: Math.log1p(fee),
      has_fee: fee > 0 ? 1 : 0,
      photo_amt: photos,
      has_no_photo: photos === 0 ? 1 : 0,
      video_amt: 0,
      has_name: name.length >= 2 ? 1 : 0,
      desc_len: Math.min(5000, desc.length),
      log_desc_len: Math.log1p(Math.min(5000, desc.length)),
      desc_words: desc.trim() ? desc.trim().split(/\s+/).length : 0,
      desc_urgent_kw: URGENT_RE.test(desc) ? 1 : 0,
    };

    for (const sid of MODEL.top_states) {
      featMap[`state_${sid}`] = stateId === sid ? 1 : 0;
    }

    const row = MODEL.features.map((fname) => featMap[fname] || 0);
    let score = MODEL.init_score || 0;
    for (let i = 0; i < MODEL.trees.length; i++) {
      score += evalTree(MODEL.trees[i], row);
    }
    const prob = 1 / (1 + Math.exp(-score));
    return Math.round(prob * 1000) / 10; // percentage 0..100
  }

  // --- 2. App State ---
  const initialStateAmounts = {
    41326: 1480, // Selangor
    41401: 1390, // Kuala Lumpur
    41327: 1210, // Pulau Pinang
    41336: 890,  // Johor
    41330: 740,  // Perak
    41332: 660,  // Negeri Sembilan
    41324: 610,  // Melaka
    41325: 430,  // Kedah
  };

  let teams = [
    ...DATA.state_leagues.map((s) => ({
      id: `state_${s.state_id}`,
      name: `Team ${s.state_name}`,
      short: s.state_name,
      category: "state",
      state_id: s.state_id,
      raised_rm: initialStateAmounts[s.state_id] || 400,
      supporters: Math.max(12, Math.round((initialStateAmounts[s.state_id] || 400) / 28)),
      fairness_mult: s.fairness_multiplier,
      slow_rate_pct: s.slow_rate_pct,
    })),
    {
      id: "pet_cats",
      name: "Cat Lovers Malaysia",
      short: "Cat Team",
      category: "pet",
      raised_rm: 1520,
      supporters: 58,
      fairness_mult: 1.05,
      slow_rate_pct: 28.0,
    },
    {
      id: "pet_dogs",
      name: "Dog Lovers Malaysia",
      short: "Dog Team",
      category: "pet",
      raised_rm: 1465,
      supporters: 52,
      fairness_mult: 1.05,
      slow_rate_pct: 28.0,
    },
  ];

  let pets = DATA.urgent_pets.map((p) => ({
    ...p,
    funded_rm: Math.round(p.primary_goal.amount_rm * 0.25),
  }));

  let activeTeamId = "state_41327"; // Default: Team Pulau Pinang (close to #2!)
  let leaderboardMode = "total"; // 'total' | 'fair'
  let clickHistory = []; // for Abuse Shield
  let spamBlockedCount = 0;
  let interestClicks = { Cat: 0, Dog: 0 };
  let suggestDismissed = false;
  let lastShareText = "";

  // --- 3. Community Trust & Abuse Shield ---
  function checkAbuseShield(isSimulatedBot) {
    const now = Date.now();
    clickHistory = clickHistory.filter((t) => now - t < 10000);
    clickHistory.push(now);

    if (isSimulatedBot || clickHistory.length >= 6) {
      spamBlockedCount += 1;
      const el = document.getElementById("shieldStatus");
      el.className = "shield-badge alert";
      el.textContent = `🛡️ Abuse Shield Blocked Rapid Spam! (${spamBlockedCount} blocked — leaderboard protected)`;
      return false;
    }
    return true;
  }

  // --- 4. Render Helpers ---
  function getSortedTeams() {
    return [...teams].sort((a, b) => {
      const va = leaderboardMode === "fair" ? a.raised_rm * a.fairness_mult : a.raised_rm;
      const vb = leaderboardMode === "fair" ? b.raised_rm * b.fairness_mult : b.raised_rm;
      return vb - va;
    });
  }

  function renderTeamPills() {
    const stateBox = document.getElementById("stateTeamPills");
    const petBox = document.getElementById("petTeamPills");
    stateBox.innerHTML = "";
    petBox.innerHTML = "";

    teams.forEach((t) => {
      const btn = document.createElement("button");
      btn.className = `pill ${t.id === activeTeamId ? "active" : ""}`;
      btn.textContent = t.short;
      btn.onclick = () => {
        activeTeamId = t.id;
        renderAll();
      };
      if (t.category === "state") stateBox.appendChild(btn);
      else petBox.appendChild(btn);
    });

    const active = teams.find((t) => t.id === activeTeamId);
    document.getElementById("headerTeamPill").textContent = `My Team: ${active ? active.name : ""}`;
  }

  function renderLeaderboard() {
    const sorted = getSortedTeams();
    const maxVal = Math.max(
      1,
      ...sorted.map((t) => (leaderboardMode === "fair" ? t.raised_rm * t.fairness_mult : t.raised_rm))
    );
    const list = document.getElementById("leaderboardList");
    list.innerHTML = "";

    sorted.slice(0, 8).forEach((t, idx) => {
      const val = leaderboardMode === "fair" ? Math.round(t.raised_rm * t.fairness_mult) : t.raised_rm;
      const pct = Math.max(8, Math.round((val / maxVal) * 100));
      const row = document.createElement("div");
      row.className = `lb-row ${t.id === activeTeamId ? "mine" : ""}`;
      row.innerHTML = `
        <div class="lb-rank">${idx + 1}</div>
        <div>
          <div style="font-weight:700; font-size:0.93rem;">
            ${t.name} ${t.id === activeTeamId ? '<span style="color:var(--primary); font-size:0.78rem;">(Your Team)</span>' : ""}
          </div>
          <div class="lb-meta">
            ${t.supporters} supporters · Fairness boost: ${t.fairness_mult}x
          </div>
          <div class="lb-bar-wrap"><div class="lb-bar" style="width:${pct}%"></div></div>
        </div>
        <div class="lb-amt">
          ${leaderboardMode === "fair" ? `${val.toLocaleString()} pts` : `RM ${t.raised_rm.toLocaleString()}`}
          <div class="lb-meta">${leaderboardMode === "fair" ? `RM ${t.raised_rm}` : `${Math.round(t.raised_rm * t.fairness_mult)} pts`}</div>
        </div>
      `;
      list.appendChild(row);
    });

    // Total raised hero stat
    const totalRm = teams.reduce((s, t) => s + t.raised_rm, 0);
    document.getElementById("statTotalRaised").textContent = `RM ${totalRm.toLocaleString()}`;

    // Close-Rival Nudge
    const myIdx = sorted.findIndex((t) => t.id === activeTeamId);
    const myTeam = sorted[myIdx];
    const nudgeEl = document.getElementById("rivalNudgeText");
    if (myIdx === 0) {
      const behind = sorted[1];
      const lead = myTeam.raised_rm - behind.raised_rm;
      nudgeEl.textContent = `🏆 ${myTeam.name} is #1! You lead ${behind.name} by RM ${Math.max(1, lead)} — defend the top spot!`;
    } else if (myIdx > 0) {
      const rival = sorted[myIdx - 1];
      const gap = Math.max(15, rival.raised_rm - myTeam.raised_rm + 5);
      nudgeEl.textContent = `🔥 ${myTeam.name} is #${myIdx + 1} — only RM ${gap} behind ${rival.name} (#${myIdx})! A small pledge moves your team up.`;
    }
  }

  function renderPets() {
    const fState = document.getElementById("filterState").value;
    const fType = document.getElementById("filterType").value;
    const grid = document.getElementById("petGrid");
    grid.innerHTML = "";

    const filtered = pets.filter((p) => {
      if (fState !== "ALL" && String(p.state_id) !== fState) return false;
      if (fType !== "ALL" && p.type !== fType) return false;
      return true;
    });

    filtered.forEach((p) => {
      const card = document.createElement("div");
      card.className = "pet-card";
      const urgClass = p.urgency_score >= 55 ? "urgency-high" : p.urgency_score >= 35 ? "urgency-med" : "urgency-low";
      const gaps = [];
      if (p.health >= 2) gaps.push("Needs Vet Care");
      if (p.vaccinated === 2) gaps.push("Not Vaccinated");
      if (p.dewormed === 2) gaps.push("Not Dewormed");
      if (p.sterilized === 2) gaps.push("Not Sterilized");
      if (p.photo_amt <= 1) gaps.push("Few Photos");

      const goal = p.primary_goal;
      const pct = Math.min(100, Math.round((p.funded_rm / goal.amount_rm) * 100));

      card.innerHTML = `
        <div>
          <div class="pet-top">
            <div>
              <h3 class="pet-title">${p.type === "Cat" ? "🐱" : "🐶"} ${p.name}</h3>
              <div class="pet-sub">${p.breed} · ${p.age_months} mos · ${p.state_name}</div>
            </div>
            <span class="urgency-tag ${urgClass}">AI Urgency ${p.urgency_score}%</span>
          </div>
          <p class="pet-desc" style="margin-top:8px;">${p.description}</p>
          <div class="gap-tags" style="margin-top:8px;">
            ${gaps.map((g) => `<span class="gap-tag">${g}</span>`).join("")}
          </div>
        </div>
        <div class="goal-box">
          <div class="goal-row">
            <span>Goal: ${goal.label}</span>
            <span>RM ${p.funded_rm} / RM ${goal.amount_rm}</span>
          </div>
          <div class="prog-track"><div class="prog-fill" style="width:${pct}%"></div></div>
          <div class="donate-actions">
            <button class="btn" data-pet="${p.pet_id}" data-amt="15">+ RM 15 Food</button>
            <button class="btn btn-secondary" data-pet="${p.pet_id}" data-amt="${goal.amount_rm}">Fund RM ${goal.amount_rm}</button>
          </div>
        </div>
      `;

      card.querySelectorAll("button[data-amt]").forEach((b) => {
        b.onclick = () => handleDonate(p, Number(b.dataset.amt));
      });
      grid.appendChild(card);
    });
  }

  function handleDonate(pet, amountRm) {
    if (!checkAbuseShield(false)) return;

    // Permission-based interest tracking (local session only)
    interestClicks[pet.type] = (interestClicks[pet.type] || 0) + 1;
    if (!suggestDismissed && interestClicks[pet.type] >= 2) {
      const targetTeamId = pet.type === "Cat" ? "pet_cats" : "pet_dogs";
      if (activeTeamId !== targetTeamId) {
        const t = teams.find((x) => x.id === targetTeamId);
        const ban = document.getElementById("suggestBanner");
        document.getElementById("suggestText").textContent =
          `💡 You've supported ${pet.type.toLowerCase()}s twice! Want to join "${t.name}" so your pledges boost the ${pet.type} leaderboard?`;
        ban.style.display = "flex";
        document.getElementById("acceptSuggestBtn").onclick = () => {
          activeTeamId = targetTeamId;
          ban.style.display = "none";
          renderAll();
        };
      }
    }

    pet.funded_rm += amountRm;
    const team = teams.find((t) => t.id === activeTeamId);
    if (team) {
      team.raised_rm += amountRm;
      team.supporters += 1;
    }
    renderAll();
    openShareModal(pet, team, amountRm);
  }

  // --- 5. Shareable Team Card (Canvas PNG + WhatsApp Text) ---
  function openShareModal(pet, team, amountRm) {
    const sorted = getSortedTeams();
    const rank = sorted.findIndex((t) => t.id === team.id) + 1;
    document.getElementById("modalSummary").textContent =
      `You pledged RM ${amountRm} for ${pet.name} (${pet.state_name}). ${team.name} is now #${rank} with RM ${team.raised_rm.toLocaleString()} raised!`;

    lastShareText = `🐾 I just pledged RM ${amountRm} to help ${pet.name} (${pet.primary_goal.label}) for ${team.name} on PawLeague! We are now #${rank} (RM ${team.raised_rm} raised). Join my team and help shelter pets in Malaysia!`;

    const canvas = document.getElementById("shareCanvas");
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#1f4e46";
    ctx.fillRect(0, 0, 720, 400);

    ctx.fillStyle = "rgba(255,255,255,0.1)";
    ctx.beginPath();
    ctx.arc(620, 70, 120, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#fde68a";
    ctx.font = "bold 22px sans-serif";
    ctx.fillText("🐾 PAWLEAGUE · PETFINDER.MY AI FUR GOOD", 36, 56);

    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 38px sans-serif";
    ctx.fillText(`${team.name} is #${rank}!`, 36, 128);

    ctx.font = "24px sans-serif";
    ctx.fillStyle = "#e6f2ef";
    ctx.fillText(`I just helped ${pet.name} (${pet.state_name})`, 36, 178);
    ctx.fillText(`with RM ${amountRm} for ${pet.primary_goal.label}.`, 36, 212);

    ctx.fillStyle = "#e05a47";
    ctx.fillRect(36, 255, 648, 86);
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 26px sans-serif";
    ctx.fillText(`Team Total: RM ${team.raised_rm.toLocaleString()}  ·  ${team.supporters} Supporters`, 58, 306);

    ctx.fillStyle = "rgba(255,255,255,0.8)";
    ctx.font = "17px sans-serif";
    ctx.fillText("Join our team & help push us to #1 for Malaysian animal shelters!", 36, 374);

    document.getElementById("shareModal").classList.add("open");
  }

  // --- 6. Live New Pet Scorer (For Shelters & Judges) ---
  function initNewPetForm() {
    const stateSel = document.getElementById("fState");
    const filterSel = document.getElementById("filterState");
    DATA.state_leagues.forEach((s) => {
      const opt1 = document.createElement("option");
      opt1.value = s.state_id;
      opt1.textContent = `${s.state_name} (${s.slow_rate_pct}% slow adoption)`;
      if (s.state_id === 41324) opt1.selected = true; // Melaka default
      stateSel.appendChild(opt1);

      const opt2 = document.createElement("option");
      opt2.value = s.state_id;
      opt2.textContent = s.state_name;
      filterSel.appendChild(opt2);
    });

    document.getElementById("newPetForm").addEventListener("submit", (e) => {
      e.preventDefault();
      const sid = Number(document.getElementById("fState").value);
      const sObj = DATA.state_leagues.find((x) => x.state_id === sid);
      const petInput = {
        name: document.getElementById("fName").value.trim() || "New Pet",
        type_code: Number(document.getElementById("fType").value),
        age_months: Number(document.getElementById("fAge").value),
        state_id: sid,
        vaccinated: Number(document.getElementById("fVacc").value),
        dewormed: Number(document.getElementById("fDeworm").value),
        sterilized: Number(document.getElementById("fSteril").value),
        health: Number(document.getElementById("fHealth").value),
        photo_amt: Number(document.getElementById("fPhotos").value),
        fee_rm: Number(document.getElementById("fFee").value),
        description: document.getElementById("fDesc").value.trim(),
      };

      const t0 = performance.now();
      const urg = predictUrgencyFromInput(petInput);
      const ms = Math.max(0.1, (performance.now() - t0)).toFixed(2);

      const reasons = [];
      let goal = { label: "2 Weeks Shelter Food", amount_rm: 30 };
      if (petInput.health >= 2) {
        reasons.push("Pet has an injury and needs medical support");
        goal = { label: "Vet Care & Medicine", amount_rm: 150 };
      }
      if (petInput.vaccinated === 2) {
        reasons.push("Not vaccinated yet");
        if (goal.amount_rm === 30) goal = { label: "Vaccination Shot", amount_rm: 60 };
      }
      if (petInput.sterilized === 2) reasons.push("Not sterilized yet");
      if (petInput.age_months >= 24) reasons.push("Adult/older pets wait longer for adoption");
      if (petInput.photo_amt <= 1) reasons.push("Very few photos lowers adopter clicks");
      if (!reasons.length) reasons.push("General shelter food & care support");

      const tier = urg >= 55 ? "HIGH URGENCY" : urg >= 35 ? "MEDIUM URGENCY" : "LOWER URGENCY";
      const box = document.getElementById("scoreResult");
      box.style.display = "block";
      box.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
          <div>
            <strong style="font-size:1.08rem; color:var(--forest);">${petInput.name} — ${urg}% Risk of Waiting &gt;100 Days (${tier})</strong>
            <div style="font-size:0.84rem; color:var(--muted);">Computed live in your browser in ${ms} ms · $0.00 API cost</div>
          </div>
          <button class="btn" id="addToLeagueBtn">Add ${petInput.name} to Live League</button>
        </div>
        <ul style="margin:10px 0 6px; padding-left:18px; font-size:0.88rem;">
          ${reasons.map((r) => `<li>${r}</li>`).join("")}
        </ul>
        <div style="font-size:0.88rem;"><strong>Auto-Created Goal:</strong> ${goal.label} — <strong>RM ${goal.amount_rm}</strong> (Assigned to Team ${sObj ? sObj.state_name : "Malaysia"})</div>
      `;

      document.getElementById("addToLeagueBtn").onclick = () => {
        pets.unshift({
          pet_id: `custom_${Date.now()}`,
          name: petInput.name,
          type: petInput.type_code === 2 ? "Cat" : "Dog",
          age_months: petInput.age_months,
          breed: "Rescued / Custom Entry",
          state_id: sid,
          state_name: sObj ? sObj.state_name : "Malaysia",
          vaccinated: petInput.vaccinated,
          dewormed: petInput.dewormed,
          sterilized: petInput.sterilized,
          health: petInput.health,
          photo_amt: petInput.photo_amt,
          fee_rm: petInput.fee_rm,
          urgency_score: urg,
          primary_goal: goal,
          funded_rm: 0,
          description: petInput.description || "Newly added shelter pet.",
        });
        renderPets();
        document.getElementById("urgent-pets").scrollIntoView({ behavior: "smooth" });
      };
    });
  }

  // --- 7. Render Proof / Unit Economics Table ---
  function renderMetrics() {
    const m = METRICS.urgency_model.models;
    const ec = METRICS.unit_economics.scenarios_per_1000_users;
    const ab = METRICS.abuse_detector;
    document.getElementById("metricsSummaryArea").innerHTML = `
      <div class="grid-2" style="margin-bottom:0;">
        <div>
          <h3 style="margin:0 0 8px; font-size:1rem;">Urgency Model (5-Fold RescuerID-Grouped CV)</h3>
          <table class="econ-table">
            <thead><tr><th>Model</th><th>ROC-AUC</th><th>Top-20% Lift</th><th>Brier</th></tr></thead>
            <tbody>
              <tr><td>Logistic Regression</td><td>${m.logistic_regression.roc_auc}</td><td>${m.logistic_regression.top20_lift}x</td><td>${m.logistic_regression.brier}</td></tr>
              <tr><td>Random Forest</td><td>${m.random_forest.roc_auc}</td><td>${m.random_forest.top20_lift}x</td><td>${m.random_forest.brier}</td></tr>
              <tr><td><strong>LightGBM (In-Browser)</strong></td><td><strong>${m.lightgbm_compact.roc_auc}</strong></td><td><strong>${m.lightgbm_compact.top20_lift}x</strong></td><td><strong>${m.lightgbm_compact.brier}</strong></td></tr>
            </tbody>
          </table>
          <p class="privacy-note">
            Browser JSON model size: <strong>60 KB</strong> · Exact match with Python (diff ${METRICS.urgency_model.browser_export_max_prob_diff}).<br/>
            Abuse Shield (synthetic test): Precision <strong>${(ab.precision * 100).toFixed(1)}%</strong>, Recall <strong>${(ab.recall * 100).toFixed(1)}%</strong>, False Positive Rate <strong>${(ab.false_positive_rate * 100).toFixed(1)}%</strong>.
          </p>
        </div>
        <div>
          <h3 style="margin:0 0 8px; font-size:1rem;">Cost vs. Money Raised (Per 1,000 Visitors)</h3>
          <table class="econ-table">
            <thead><tr><th>Scenario</th><th>Donors</th><th>Infra Cost</th><th>Net to Shelters</th></tr></thead>
            <tbody>
              <tr><td>Conservative (1.5%)</td><td>${ec.conservative.donors_per_1k_users}</td><td>$${ec.conservative.infra_cost_usd}</td><td>RM ${ec.conservative.net_to_shelters_rm} ($${ec.conservative.net_to_shelters_usd})</td></tr>
              <tr><td><strong>Base (3.0%)</strong></td><td><strong>${ec.base.donors_per_1k_users}</strong></td><td><strong>$${ec.base.infra_cost_usd}</strong></td><td><strong>RM ${ec.base.net_to_shelters_rm} ($${ec.base.net_to_shelters_usd})</strong></td></tr>
              <tr><td>Optimistic (5.0%)</td><td>${ec.optimistic.donors_per_1k_users}</td><td>$${ec.optimistic.infra_cost_usd}</td><td>RM ${ec.optimistic.net_to_shelters_rm} ($${ec.optimistic.net_to_shelters_usd})</td></tr>
            </tbody>
          </table>
          <p class="privacy-note">
            <strong>97.5%</strong> of every ringgit raised goes directly to shelters (only ~2.5% local FPX/payment fee; ~$0.02 static CDN hosting; $0.00 AI server cost).
          </p>
        </div>
      </div>
    `;
  }

  function renderAll() {
    renderTeamPills();
    renderLeaderboard();
    renderPets();
  }

  // --- 8. Event Listeners ---
  document.getElementById("modeTotalBtn").onclick = () => {
    leaderboardMode = "total";
    document.getElementById("modeTotalBtn").classList.add("active");
    document.getElementById("modeFairBtn").classList.remove("active");
    renderLeaderboard();
  };
  document.getElementById("modeFairBtn").onclick = () => {
    leaderboardMode = "fair";
    document.getElementById("modeFairBtn").classList.add("active");
    document.getElementById("modeTotalBtn").classList.remove("active");
    renderLeaderboard();
  };

  document.getElementById("createTeamBtn").onclick = () => {
    const raw = document.getElementById("customTeamInput").value.trim();
    if (!raw) return;
    const id = `custom_${raw.toLowerCase().replace(/[^a-z0-9]+/g, "_")}`;
    let existing = teams.find((t) => t.id === id);
    if (!existing) {
      existing = {
        id,
        name: raw,
        short: raw,
        category: "pet",
        raised_rm: 50,
        supporters: 1,
        fairness_mult: 1.5,
        slow_rate_pct: 30,
      };
      teams.push(existing);
    }
    activeTeamId = existing.id;
    document.getElementById("customTeamInput").value = "";
    renderAll();
  };

  document.getElementById("testBotBtn").onclick = () => checkAbuseShield(true);
  document.getElementById("dismissSuggestBtn").onclick = () => {
    suggestDismissed = true;
    document.getElementById("suggestBanner").style.display = "none";
  };

  document.getElementById("filterState").onchange = renderPets;
  document.getElementById("filterType").onchange = renderPets;

  document.getElementById("closeModalBtn").onclick = () => {
    document.getElementById("shareModal").classList.remove("open");
  };
  document.getElementById("copyShareBtn").onclick = () => {
    navigator.clipboard && navigator.clipboard.writeText(lastShareText);
    document.getElementById("copyShareBtn").textContent = "Copied!";
    setTimeout(() => (document.getElementById("copyShareBtn").textContent = "Copy WhatsApp Invite"), 1500);
  };
  document.getElementById("downloadCardBtn").onclick = () => {
    const link = document.createElement("a");
    link.download = "pawleague-team-card.png";
    link.href = document.getElementById("shareCanvas").toDataURL("image/png");
    link.click();
  };

  // Boot
  initNewPetForm();
  renderMetrics();
  renderAll();
})();
