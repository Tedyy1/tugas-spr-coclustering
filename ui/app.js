/* ==========================================================================
   SPR·Rec Frontend Controller — RoALT Dynamic Island + Master-Detail UI
   ========================================================================== */

const CLUSTER_COLORS = [
  "#a3e635", // Cl 1 - lime
  "#60a5fa", // Cl 2 - sky
  "#34d399", // Cl 3 - emerald
  "#fb923c", // Cl 4 - orange
  "#c084fc", // Cl 5 - purple
  "#f472b6", // Cl 6 - pink
  "#38bdf8", // Cl 7 - cyan
  "#fbbf24", // Cl 8 - amber
];

const GENRE_DOT_COLORS = {
  Drama: "#60a5fa",
  Comedy: "#a3e635",
  Action: "#fb923c",
  Thriller: "#f87171",
  Crime: "#c084fc",
  "Sci-Fi": "#38bdf8",
  Adventure: "#34d399",
  Romance: "#f472b6",
  War: "#fbbf24",
};

const QUICK_GENRES = ["All", "Drama", "Comedy", "Action", "Thriller", "Crime", "Sci-Fi", "Adventure", "Romance"];
const QUICK_USERS = [1, 42, 100, 274, 414, 599];

const state = {
  view: "recommend",
  bootstrap: null,
  activeUserId: 1,
  topN: 10,
  minRatings: 10,
  genre: "All",
  movieSearch: "",
  density: "detailed",
  inspTab: "overview",
  recData: null,
  selectedMovieId: null,

  // Users view state
  usersData: null,
  userSearch: "",
  userClusterFilter: "",
  userSort: "id_asc",
  selectedPreviewUserId: 1,

  // Clusters view state
  selectedCell: { u: 4, i: 6 }, // 0-indexed (User Cl. 5 x Item Cl. 7 -> strong affinity!)
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showToast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove("show"), 2200);
}

/* ==========================================================================
   DYNAMIC ISLAND SLIDING PILL ANIMATION
   ========================================================================== */
function positionIslandDrop() {
  const activeBtn = $(`.island-item[data-view="${state.view}"]`);
  const drop = $("#islandDrop");
  const row = $("#islandRow");
  if (!activeBtn || !drop || !row) return;
  const rRow = row.getBoundingClientRect();
  const rBtn = activeBtn.getBoundingClientRect();
  const left = rBtn.left - rRow.left;
  drop.style.width = `${rBtn.width}px`;
  drop.style.transform = `translateX(${left}px)`;
}

function switchView(viewName) {
  state.view = viewName;
  $$(".island-item").forEach((btn) => {
    if (btn.dataset.view === viewName) {
      btn.setAttribute("aria-current", "page");
    } else {
      btn.removeAttribute("aria-current");
    }
  });
  $$(".view").forEach((v) => v.classList.toggle("hidden", v.id !== `view-${viewName}`));
  requestAnimationFrame(positionIslandDrop);

  if (viewName === "users" && !state.usersData) {
    loadUsers();
  }
  if (viewName === "evaluation") {
    renderEvaluationView();
  }
  if (viewName === "clusters") {
    renderClustersView();
  }
}

/* ==========================================================================
   DATA LOADING
   ========================================================================== */
async function initApp() {
  // Parse optional URL query params (?uid=414&view=recommend) for bookmarking/screenshots
  const params = new URLSearchParams(window.location.search);
  const qUid = parseInt(params.get("uid") || "", 10);
  if (!isNaN(qUid) && qUid >= 1 && qUid <= 610) {
    state.activeUserId = qUid;
    state.selectedPreviewUserId = qUid;
    $("#inputUserId").value = qUid;
  }
  const qTheme = params.get("theme");
  if (qTheme === "light" || qTheme === "dark") {
    setTheme(qTheme);
  }

  const res = await fetch("/api/bootstrap");
  state.bootstrap = await res.json();

  hydrateHeaderMetrics();
  renderGenreChips();
  bindEvents();
  await loadRecommendations();

  const qView = params.get("view");
  if (qView && ["recommend", "users", "evaluation", "clusters"].includes(qView)) {
    switchView(qView);
  } else {
    positionIslandDrop();
  }
}

function hydrateHeaderMetrics() {
  const b = state.bootstrap;
  const bs = b.summary.best_model.cv.summary;
  const info = b.model_info;

  $("#islandUserCount").textContent = info.n_users;
  $("#liveUsersCount").textContent = info.n_users;
  $("#capsuleModelLabel").textContent = `${info.n_cltr_u}×${info.n_cltr_i}`;
  $("#capsuleModelDetail").textContent = `Soft Co-Clust · RMSE ${bs.rmse_mean.toFixed(4)}`;

  $("#teleRmse").textContent = bs.rmse_mean.toFixed(4);
  $("#teleMae").textContent = bs.mae_mean.toFixed(4);
  $("#teleP10").textContent = `${(bs.precision_at_10_mean * 100).toFixed(1)}%`;
  $("#teleNdcg").textContent = bs.ndcg_at_10_mean.toFixed(4);
  $("#datasetSparsityTag").textContent = `Sparsity ${b.summary.dataset_stats.sparsity_rated_pct.toFixed(2)}%`;
}

async function loadRecommendations() {
  const uid = state.activeUserId;
  const qs = new URLSearchParams({
    top_n: String(state.topN),
    min_ratings: String(state.minRatings),
    genre: state.genre,
    search: state.movieSearch,
  });
  const res = await fetch(`/api/recommend/${uid}?${qs.toString()}`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: "Gagal memuat rekomendasi." }));
    showToast(err.error || "User ID tidak valid.");
    return;
  }
  state.recData = await res.json();
  if (state.recData.recommendations.length > 0) {
    state.selectedMovieId = state.recData.recommendations[0].movieId;
  } else {
    state.selectedMovieId = null;
  }
  renderRecommendView();
}

async function loadUsers() {
  const qs = new URLSearchParams({
    q: state.userSearch,
    cluster: state.userClusterFilter,
    sort: state.userSort,
  });
  const res = await fetch(`/api/users?${qs.toString()}`);
  state.usersData = await res.json();
  renderUsersView();
}

/* ==========================================================================
   VIEW 1: RECOMMEND RENDERING
   ========================================================================== */
function renderGenreChips() {
  const bar = $("#genreChipsBar");
  bar.innerHTML = QUICK_GENRES.map((g) => {
    const pressed = state.genre === g ? "true" : "false";
    const dot = g === "All"
      ? ""
      : `<span class="chip-dot" style="background:${GENRE_DOT_COLORS[g] || "#94a3b8"}"></span>`;
    return `<button class="chip" data-genre="${esc(g)}" aria-pressed="${pressed}" type="button">${dot}<span>${esc(g)}</span></button>`;
  }).join("");

  bar.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.genre = btn.dataset.genre;
      renderGenreChips();
      loadRecommendations();
    });
  });
}

function renderRecommendView() {
  const data = state.recData;
  if (!data) return;
  const u = data.user;
  const recs = data.recommendations;
  const clColor = CLUSTER_COLORS[(u.user_cluster - 1) % CLUSTER_COLORS.length];

  const genreLabel = state.genre === "All" ? "" : ` · Genre: ${state.genre}`;
  $("#recSubtitle").textContent = `Active User #${u.userId} (User Cluster ${u.user_cluster}, ${u.cluster_prob}%) · Probabilistic Soft Co-Clustering (k=8, l=8, β=0.6)${genreLabel}`;
  $("#recListTitle").textContent = `Top-${recs.length} Recommended Movies for User #${u.userId}`;
  $("#recCountTag").textContent = `${recs.length} items`;

  // List items
  const container = $("#recListContainer");
  container.className = `rec-list ${state.density === "compact" ? "compact" : ""}`;

  if (recs.length === 0) {
    container.innerHTML = `<div style="padding:36px; text-align:center; color:var(--fg-3);">Tidak ada film rekomendasi yang cocok dengan filter saat ini.</div>`;
    $("#formulaBreakdown").innerHTML = "";
  } else {
    container.innerHTML = recs
      .map((r) => {
        const isSel = r.movieId === state.selectedMovieId;
        const topCls = r.rank <= 3 ? "top3" : "";
        const delta = r.cocluster_interaction;
        const deltaStr = `${delta >= 0 ? "+" : ""}${delta.toFixed(2)}`;
        const deltaTone = delta >= 0.05 ? "ok" : "";
        const pct = Math.min(100, Math.max(0, (r.predicted_rating / 5.0) * 100));
        const gTags = r.genres
          .slice(0, 4)
          .map((g) => `<span class="tag">${esc(g)}</span>`)
          .join("");

        return `
          <div class="rec-row" data-mid="${r.movieId}" data-selected="${isSel}">
            <div class="rank-pill ${topCls}">#${r.rank}</div>
            <div class="rec-main">
              <div class="rec-title-line">
                <span class="rec-title" title="${esc(r.title)}">${esc(r.title)}</span>
              </div>
              <div class="rec-genres">${gTags}</div>
            </div>
            <div class="rec-meta-pills">
              <span class="tag info mono">Item Cl. ${r.item_cluster}</span>
              <span class="tag ${deltaTone} mono">Δ ${deltaStr}</span>
            </div>
            <div class="rec-score-col">
              <div class="rec-score-top">
                <span class="rec-votes mono">${r.item_rating_count} votes</span>
                <span class="rec-rating mono">★ ${r.predicted_rating.toFixed(2)}</span>
              </div>
              <span class="meter rec-meter" data-tone="${r.predicted_rating >= 4.2 ? "ok" : ""}"><span class="meter-fill" style="--pct:${pct.toFixed(1)}%;"></span></span>
            </div>
          </div>
        `;
      })
      .join("");

    container.querySelectorAll(".rec-row").forEach((row) => {
      row.addEventListener("click", () => {
        state.selectedMovieId = Number(row.dataset.mid);
        renderRecommendView();
      });
    });

    const selectedRec = recs.find((x) => x.movieId === state.selectedMovieId) || recs[0];
    renderFormulaBreakdown(selectedRec, u);
  }

  // Right Inspector header
  const av = $("#inspAvatar");
  av.textContent = `U${u.userId}`;
  av.style.background = clColor;
  $("#inspName").textContent = `User #${u.userId}`;
  $("#inspClusterTag").textContent = `CL ${u.user_cluster} · ${u.cluster_prob}%`;
  $("#inspMeta").textContent = `${u.n_ratings} ratings · Avg ★ ${u.avg_rating.toFixed(2)}`;

  renderInspectorTab(u);
}

function renderFormulaBreakdown(rec, user) {
  const c = rec.components;
  const fmtSigned = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;
  $("#formulaBreakdown").innerHTML = `
    <div class="fb-head">
      <span class="fb-title">Prediksi Rating Breakdown — <strong style="color:var(--fg);">${esc(rec.title)}</strong></span>
      <span class="tag mono">User Cl. ${user.user_cluster} × Item Cl. ${rec.item_cluster}</span>
    </div>
    <div class="fb-parts">
      <div class="fb-cell">
        <div class="fb-lbl">Global Mean (μ)</div>
        <div class="fb-val mono">${c.global_mean.toFixed(3)}</div>
      </div>
      <div class="fb-cell">
        <div class="fb-lbl">User Bias (b_u)</div>
        <div class="fb-val mono">${fmtSigned(c.user_bias)}</div>
      </div>
      <div class="fb-cell">
        <div class="fb-lbl">Item Bias (b_i)</div>
        <div class="fb-val mono">${fmtSigned(c.item_bias)}</div>
      </div>
      <div class="fb-cell">
        <div class="fb-lbl">Soft Co-Cluster (Δ)</div>
        <div class="fb-val mono" style="color:${c.cocluster_delta >= 0 ? "var(--ok)" : "var(--err)"};">${fmtSigned(c.cocluster_delta)}</div>
      </div>
      <div class="fb-cell final">
        <div class="fb-lbl">Predicted r̂(u, i)</div>
        <div class="fb-val mono" style="color:var(--ok);">★ ${rec.predicted_rating.toFixed(3)}</div>
      </div>
    </div>
  `;
}

function renderInspectorTab(u) {
  const body = $("#inspBody");
  if (state.inspTab === "overview") {
    const quickBtns = QUICK_USERS.map(
      (id) => `<button class="quick-u-btn ${id === u.userId ? "active" : ""}" data-quid="${id}" type="button">#${id}</button>`
    ).join("");

    const genreMeters = u.top_genres
      .slice(0, 4)
      .map(
        (g) => `
        <div class="meter-row">
          <div class="meter-row-head">
            <span>${esc(g.genre)}</span>
            <span class="mono meta">${g.count} films (${g.pct}%)</span>
          </div>
          <span class="meter"><span class="meter-fill" style="--pct:${Math.min(100, g.pct)}%;"></span></span>
        </div>
      `
      )
      .join("");

    const topHist = u.history
      .slice(0, 5)
      .map(
        (h) => `
        <div class="hist-item">
          <div style="min-width:0;">
            <div class="hist-title" title="${esc(h.title)}">${esc(h.title)}</div>
            <div class="hist-sub">${esc(h.genres.join(" · "))}</div>
          </div>
          <span class="hist-rate">★ ${h.rating.toFixed(1)}</span>
        </div>
      `
      )
      .join("");

    body.innerHTML = `
      <div class="insp-section">
        <div class="insp-kv-row">
          <span class="status-pill tone-ok"><span class="status-mark"></span><span>Active User · Cluster ${u.user_cluster}</span></span>
          <span class="mono meta">b_u ${u.user_bias >= 0 ? "+" : ""}${u.user_bias.toFixed(3)}</span>
        </div>
      </div>

      <div class="insp-section">
        <div class="insp-sec-title">Quick Switch Active User</div>
        <div class="quick-users-grid">${quickBtns}</div>
      </div>

      <div class="insp-section">
        <div class="insp-sec-title">Genre Favorit (Rating ≥ 4.0)</div>
        ${genreMeters || '<span class="meta">Belum ada data genre</span>'}
      </div>

      <div class="insp-section">
        <div class="insp-sec-title">Film Favorit Teratas User #${u.userId}</div>
        ${topHist}
      </div>
    `;

    body.querySelectorAll(".quick-u-btn").forEach((btn) => {
      btn.addEventListener("click", () => selectActiveUser(Number(btn.dataset.quid)));
    });
  } else if (state.inspTab === "history") {
    body.innerHTML = `
      <div class="insp-section">
        <div class="insp-sec-title">Riwayat Film Dinilai Tertinggi (Top ${u.history.length})</div>
        ${u.history
          .map(
            (h) => `
            <div class="hist-item">
              <div style="min-width:0;">
                <div class="hist-title" title="${esc(h.title)}">${esc(h.title)}</div>
                <div class="hist-sub">${esc(h.genres.join(" · "))} · ${esc(h.date)}</div>
              </div>
              <span class="hist-rate">★ ${h.rating.toFixed(1)}</span>
            </div>
          `
          )
          .join("")}
      </div>
    `;
  } else {
    body.innerHTML = `
      <div class="insp-section">
        <div class="insp-sec-title">Probabilitas Keanggotaan Klaster P(c_u | u)</div>
        <p class="meta" style="margin:0 0 12px;">Distribusi probabilistik Soft Co-Clustering pada 8 klaster pengguna:</p>
        ${u.cluster_probs
          .map((p, idx) => {
            const isDom = idx + 1 === u.user_cluster;
            return `
              <div class="meter-row">
                <div class="meter-row-head">
                  <span style="display:inline-flex;align-items:center;gap:6px;font-weight:${isDom ? 700 : 400};">
                    <span class="chip-dot" style="background:${CLUSTER_COLORS[idx]};"></span>
                    User Cluster ${idx + 1}${isDom ? " (Primary)" : ""}
                  </span>
                  <span class="mono" style="font-weight:${isDom ? 700 : 500};">${p.toFixed(1)}%</span>
                </div>
                <span class="meter" data-tone="${isDom ? "ok" : ""}"><span class="meter-fill" style="--pct:${p.toFixed(1)}%;"></span></span>
              </div>
            `;
          })
          .join("")}
      </div>
    `;
  }
}

/* ==========================================================================
   VIEW 2: ACTIVE USERS DIRECTORY (RoALT accounts.webp)
   ========================================================================== */
function renderUsersView() {
  const data = state.usersData;
  if (!data) return;

  $("#usersTotalSub").textContent = `${data.total} total`;
  $("#usersMatchedLabel").textContent = `Showing ${data.matched} of ${data.total} users`;

  // Cluster filter chips
  const chipsBar = $("#userClusterChips");
  let chipsHtml = `<button class="chip" data-cl="" aria-pressed="${state.userClusterFilter === ""}" type="button">All</button>`;
  for (let c = 1; c <= 8; c++) {
    const cnt = data.cluster_counts[String(c)] || 0;
    const pressed = state.userClusterFilter === String(c);
    chipsHtml += `
      <button class="chip" data-cl="${c}" aria-pressed="${pressed}" type="button">
        <span class="chip-dot" style="background:${CLUSTER_COLORS[c - 1]};"></span>
        <span>Cl. ${c}</span>
        <span class="chip-cnt">${cnt}</span>
      </button>
    `;
  }
  chipsBar.innerHTML = chipsHtml;
  chipsBar.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.userClusterFilter = btn.dataset.cl;
      loadUsers();
    });
  });

  // Table rows (render top 150 for silky-smooth DOM speed, all 610 searchable)
  const tbody = $("#usersTableBody");
  const slice = data.users.slice(0, 150);
  tbody.innerHTML = slice
    .map((u) => {
      const col = CLUSTER_COLORS[(u.user_cluster - 1) % CLUSTER_COLORS.length];
      const isSel = u.userId === state.selectedPreviewUserId;
      return `
        <tr class="clickable ${isSel ? "selected" : ""}" data-uid="${u.userId}">
          <td>
            <div class="user-cell">
              <span class="mini-avatar" style="background:${col};">U${u.userId}</span>
              <div>
                <div style="font-weight:600;">User #${u.userId}</div>
                <div class="meta" style="max-width:190px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${esc(u.favorite_movie)}</div>
              </div>
            </div>
          </td>
          <td>
            <span class="tag">
              <span class="chip-dot" style="background:${col};"></span>
              Cluster ${u.user_cluster} · ${u.cluster_prob}%
            </span>
          </td>
          <td class="mono">${u.n_ratings}</td>
          <td class="mono">★ ${u.avg_rating.toFixed(2)}</td>
          <td>${u.top_genres.slice(0, 2).map((g) => `<span class="tag" style="margin-right:4px;">${esc(g)}</span>`).join("")}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.selectedPreviewUserId = Number(tr.dataset.uid);
      renderUsersView();
    });
    tr.addEventListener("dblclick", () => {
      selectActiveUser(Number(tr.dataset.uid));
      switchView("recommend");
    });
  });

  const selU = data.users.find((x) => x.userId === state.selectedPreviewUserId) || slice[0];
  renderUserPreviewInspector(selU);
}

function renderUserPreviewInspector(u) {
  const box = $("#usersPreviewBody");
  if (!u) {
    box.innerHTML = `<div class="meta" style="padding:20px;text-align:center;">Tidak ada pengguna yang cocok.</div>`;
    return;
  }
  const col = CLUSTER_COLORS[(u.user_cluster - 1) % CLUSTER_COLORS.length];
  box.innerHTML = `
    <div class="insp-header">
      <div class="user-avatar" style="background:${col};">U${u.userId}</div>
      <div class="insp-title-block">
        <div class="insp-name-row">
          <span class="insp-name">User #${u.userId}</span>
          <span class="tag mono">CL ${u.user_cluster}</span>
        </div>
        <div class="meta mono">ID ${u.userId} · MovieLens Active User</div>
      </div>
    </div>

    <div class="insp-section">
      <div class="insp-kv-row"><span class="meta">Primary Cluster</span><strong>User Cluster ${u.user_cluster} (${u.cluster_prob}%)</strong></div>
      <div class="insp-kv-row"><span class="meta">Total Movies Rated</span><strong class="mono">${u.n_ratings}</strong></div>
      <div class="insp-kv-row"><span class="meta">Average Rating</span><strong class="mono">★ ${u.avg_rating.toFixed(2)}</strong></div>
      <div class="insp-kv-row"><span class="meta">User Bias (b_u)</span><strong class="mono">${u.user_bias >= 0 ? "+" : ""}${u.user_bias.toFixed(3)}</strong></div>
    </div>

    <div class="insp-section">
      <div class="insp-sec-title">Top Genres</div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        ${u.top_genres.map((g) => `<span class="tag">${esc(g)}</span>`).join("")}
      </div>
    </div>

    <div class="insp-section">
      <div class="insp-sec-title">Highest-Rated Film</div>
      <div style="font-size:13px;font-weight:600;">${esc(u.favorite_movie)}</div>
    </div>

    <div class="insp-section">
      <button class="btn btn-primary btn-block" id="btnJumpUserRec" type="button">
        Generate Top-N Recommendations →
      </button>
    </div>
  `;

  $("#btnJumpUserRec").addEventListener("click", () => {
    selectActiveUser(u.userId);
    switchView("recommend");
  });
}

/* ==========================================================================
   VIEW 3: EVALUATION (5-FOLD CV DASHBOARD)
   ========================================================================== */
function renderEvaluationView() {
  const s = state.bootstrap.summary;
  const best = s.best_model;
  const bs = best.cv.summary;
  const sysM = s.system_metrics_non_cv;

  const cards = [
    { lbl: "RMSE (5-Fold)", val: bs.rmse_mean.toFixed(4), sub: `± ${bs.rmse_std.toFixed(4)}`, tone: "var(--ok)" },
    { lbl: "MAE (5-Fold)", val: bs.mae_mean.toFixed(4), sub: `± ${bs.mae_std.toFixed(4)}`, tone: "var(--fg)" },
    { lbl: "Precision@10", val: bs.precision_at_10_mean.toFixed(4), sub: `± ${bs.precision_at_10_std.toFixed(4)}`, tone: "var(--ok)" },
    { lbl: "Recall@10", val: bs.recall_at_10_mean.toFixed(4), sub: `± ${bs.recall_at_10_std.toFixed(4)}`, tone: "var(--info)" },
    { lbl: "F1-Score@10", val: bs.f1_at_10_mean.toFixed(4), sub: `± ${bs.f1_at_10_std.toFixed(4)}`, tone: "var(--fg)" },
    { lbl: "NDCG@10", val: bs.ndcg_at_10_mean.toFixed(4), sub: `± ${bs.ndcg_at_10_std.toFixed(4)}`, tone: "var(--ok)" },
  ];
  $("#evalStatCards").innerHTML = cards
    .map(
      (c) => `
      <div class="stat-card">
        <div class="stat-lbl">${c.lbl}</div>
        <div class="stat-val mono" style="color:${c.tone};">${c.val}</div>
        <div class="stat-sub mono">${c.sub}</div>
      </div>
    `
    )
    .join("");

  $("#evalTotalTimeTag").textContent = `Total ${best.cv.total_seconds.toFixed(2)}s`;

  // Folds table
  const fRows = best.cv.folds
    .map(
      (f) => `
      <tr>
        <td style="font-weight:600;">Fold ${f.fold}</td>
        <td class="num-col">${f.train_size.toLocaleString()}</td>
        <td class="num-col">${f.test_size.toLocaleString()}</td>
        <td class="num-col">${f.rmse.toFixed(4)}</td>
        <td class="num-col">${f.mae.toFixed(4)}</td>
        <td class="num-col">${f.precision_at_10.toFixed(4)}</td>
        <td class="num-col">${f.recall_at_10.toFixed(4)}</td>
        <td class="num-col">${f.f1_at_10.toFixed(4)}</td>
        <td class="num-col">${f.ndcg_at_10.toFixed(4)}</td>
        <td class="num-col">${f.fit_eval_seconds.toFixed(2)}s</td>
      </tr>
    `
    )
    .join("");
  $("#foldsTableBody").innerHTML =
    fRows +
    `
      <tr class="summary-tr">
        <td>Mean ± Std</td>
        <td class="num-col">80,669</td>
        <td class="num-col">20,167</td>
        <td class="num-col">${bs.rmse_mean.toFixed(4)} ± ${bs.rmse_std.toFixed(4)}</td>
        <td class="num-col">${bs.mae_mean.toFixed(4)} ± ${bs.mae_std.toFixed(4)}</td>
        <td class="num-col">${bs.precision_at_10_mean.toFixed(4)}</td>
        <td class="num-col">${bs.recall_at_10_mean.toFixed(4)}</td>
        <td class="num-col">${bs.f1_at_10_mean.toFixed(4)}</td>
        <td class="num-col">${bs.ndcg_at_10_mean.toFixed(4)}</td>
        <td class="num-col">${(best.cv.total_seconds / 5).toFixed(2)}s</td>
      </tr>
    `;

  // Experiments comparison table
  $("#expTableBody").innerHTML = s.experiments
    .map((e) => {
      const es = e.summary;
      const isBest = e.label === best.label;
      return `
        <tr class="${isBest ? "best-tr" : ""}">
          <td>${esc(e.label)} ${isBest ? '<span class="tag best" style="margin-left:6px;">Best</span>' : ""}</td>
          <td class="num-col">${es.rmse_mean.toFixed(4)}</td>
          <td class="num-col">${es.mae_mean.toFixed(4)}</td>
          <td class="num-col">${es.precision_at_10_mean.toFixed(4)}</td>
          <td class="num-col">${es.recall_at_10_mean.toFixed(4)}</td>
          <td class="num-col">${es.f1_at_10_mean.toFixed(4)}</td>
          <td class="num-col">${es.ndcg_at_10_mean.toFixed(4)}</td>
        </tr>
      `;
    })
    .join("");

  // Non-CV System metrics
  $("#nonCvMetricsBox").innerHTML = `
    <div class="non-cv-card">
      <div class="stat-lbl">Catalog Coverage@10</div>
      <div class="non-cv-val mono">${sysM.unique_recommended_items} Film Unik</div>
      <div class="meta">${sysM.eligible_coverage_pct.toFixed(2)}% dari ${sysM.eligible_catalog_items.toLocaleString()} film eligible (≥10 votes)</div>
    </div>
    <div class="non-cv-card">
      <div class="stat-lbl">Rata-rata Prediksi Rating Top-10</div>
      <div class="non-cv-val mono" style="color:var(--ok);">★ ${sysM.mean_top_n_predicted_rating.toFixed(3)}</div>
      <div class="meta">Rata-rata skor rekomendasi seluruh ${sysM.n_active_users} active users</div>
    </div>
    <div class="non-cv-card">
      <div class="stat-lbl">Intra-List Genre Diversity</div>
      <div class="non-cv-val mono" style="color:var(--info);">${sysM.mean_genre_diversity.toFixed(2)} Genre Unik</div>
      <div class="meta">Rata-rata keragaman genre di dalam setiap daftar Top-10</div>
    </div>
  `;

  drawCvFoldsSvg(best.cv.folds);
  drawModelCompSvg(s.experiments, best.label);
}

function drawCvFoldsSvg(folds) {
  const W = 560, H = 228, padL = 42, padR = 16, padT = 26, padB = 30;
  const cw = W - padL - padR, ch = H - padT - padB;
  const minY = 0.46, maxY = 0.93;
  const xPos = (idx) => padL + (idx / (folds.length - 1)) * cw;
  const yPos = (val) => padT + (1 - (val - minY) / (maxY - minY)) * ch;

  const series = [
    { key: "rmse", label: "RMSE", color: "#fb923c" },
    { key: "ndcg_at_10", label: "NDCG@10", color: "#4ade80" },
    { key: "precision_at_10", label: "P@10", color: "#60a5fa" },
    { key: "mae", label: "MAE", color: "#c084fc" },
    { key: "recall_at_10", label: "R@10", color: "#f87171" },
  ];

  let grid = "";
  [0.50, 0.60, 0.70, 0.80, 0.90].forEach((v) => {
    const y = yPos(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--line)" stroke-dasharray="3 3"/>`;
    grid += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10" fill="var(--fg-3)" font-family="var(--font-code)">${v.toFixed(2)}</text>`;
  });

  let xLabels = folds
    .map((f, i) => `<text x="${xPos(i)}" y="${H - 8}" text-anchor="middle" font-size="10.5" fill="var(--fg-2)">Fold ${f.fold}</text>`)
    .join("");

  let lines = "";
  series.forEach((s) => {
    const pts = folds.map((f, i) => `${xPos(i)},${yPos(f[s.key])}`).join(" ");
    lines += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" points="${pts}"/>`;
    folds.forEach((f, i) => {
      const cx = xPos(i), cy = yPos(f[s.key]);
      lines += `<circle cx="${cx}" cy="${cy}" r="3.6" fill="${s.color}"/>`;
    });
  });

  let legend = series
    .map(
      (s, idx) =>
        `<g transform="translate(${padL + idx * 96}, 12)"><circle cx="4" cy="-3" r="4" fill="${s.color}"/><text x="13" y="0" font-size="10.5" fill="var(--fg-2)">${s.label}</text></g>`
    )
    .join("");

  $("#svgCvFoldsChart").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${xLabels}${lines}${legend}</svg>`;
}

function drawModelCompSvg(exps, bestLabel) {
  const W = 560, H = 228, padL = 152, padR = 54, padT = 10, padB = 14;
  const cw = W - padL - padR, ch = H - padT - padB;
  const rowH = ch / exps.length;
  const minX = 0.80, maxX = 1.07;
  const barW = (val) => Math.max(8, ((val - minX) / (maxX - minX)) * cw);

  let bars = "";
  exps.forEach((e, idx) => {
    const y = padT + idx * rowH + 4;
    const bh = Math.max(12, rowH - 8);
    const val = e.summary.rmse_mean;
    const w = barW(val);
    const isBest = e.label === bestLabel;
    const fill = isBest ? "#4ade80" : e.type === "baseline" ? "#fb923c" : e.type === "hard_coclustering" ? "#fbbf24" : "#60a5fa";
    bars += `
      <text x="${padL - 8}" y="${y + bh / 2 + 4}" text-anchor="end" font-size="10.5" fill="${isBest ? "var(--fg)" : "var(--fg-2)"}" font-weight="${isBest ? 700 : 400}">${esc(e.short_label)}</text>
      <rect x="${padL}" y="${y}" width="${cw}" height="${bh}" rx="4" fill="var(--surface-2)"/>
      <rect x="${padL}" y="${y}" width="${w}" height="${bh}" rx="4" fill="${fill}" opacity="${isBest ? 1 : 0.82}"/>
      <text x="${padL + w + 6}" y="${y + bh / 2 + 4}" font-size="10.5" font-weight="${isBest ? 700 : 500}" fill="var(--fg)" font-family="var(--font-code)">${val.toFixed(4)}</text>
    `;
  });

  $("#svgModelCompChart").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${bars}</svg>`;
}

/* ==========================================================================
   VIEW 4: INTERACTIVE CLUSTERS & DATASET EXPLORER
   ========================================================================== */
function renderClustersView() {
  const s = state.bootstrap.summary;
  const cs = s.best_model.cluster_summary;
  const delta = cs.cocluster_delta;
  const uSizes = cs.user_cluster_sizes;
  const iSizes = cs.item_cluster_sizes;

  let html = `<div class="heatmap-grid"><div></div>`;
  for (let c = 0; c < cs.n_cltr_i; c++) {
    html += `<div class="hm-col-lbl">Item Cl. ${c + 1}<br><span style="font-weight:400;opacity:0.75;">(${iSizes[c]})</span></div>`;
  }
  for (let r = 0; r < cs.n_cltr_u; r++) {
    html += `<div class="hm-row-lbl">User Cl. ${r + 1} <span style="font-weight:400;opacity:0.7;">(${uSizes[r]})</span></div>`;
    for (let c = 0; c < cs.n_cltr_i; c++) {
      const v = delta[r][c];
      const bg = heatCellColor(v);
      const isSel = state.selectedCell.u === r && state.selectedCell.i === c;
      const txtCol = Math.abs(v) > 0.25 ? "#ffffff" : "var(--fg)";
      html += `
        <button class="hm-cell ${isSel ? "selected" : ""}" data-r="${r}" data-c="${c}" style="background:${bg};color:${txtCol};" type="button">
          ${v >= 0 ? "+" : ""}${v.toFixed(2)}
        </button>
      `;
    }
  }
  html += `</div>`;
  $("#coclusterHeatmap").innerHTML = html;

  $("#coclusterHeatmap").querySelectorAll(".hm-cell").forEach((cell) => {
    cell.addEventListener("click", () => {
      state.selectedCell = { u: Number(cell.dataset.r), i: Number(cell.dataset.c) };
      renderClustersView();
    });
  });

  renderClusterCellInspector(cs);
  drawConvergenceSvg(cs.training_rmse_history);
  drawRatingDistSvg(s.dataset_stats.rating_distribution);
}

function heatCellColor(val) {
  const clamped = Math.max(-1.0, Math.min(0.6, val));
  if (clamped >= 0) {
    const t = clamped / 0.6;
    return `rgba(34, 197, 94, ${(0.08 + t * 0.72).toFixed(2)})`;
  }
  const t = Math.abs(clamped) / 1.0;
  return `rgba(239, 68, 68, ${(0.08 + t * 0.75).toFixed(2)})`;
}

function renderClusterCellInspector(cs) {
  const { u, i } = state.selectedCell;
  const dv = cs.cocluster_delta[u][i];
  const meanR = cs.cocluster_means[u][i];
  const cntR = cs.cocluster_counts[u][i];
  const repMovies = state.bootstrap.item_cluster_movies[String(i + 1)] || [];
  const col = CLUSTER_COLORS[u % CLUSTER_COLORS.length];

  $("#clusterCellInspector").innerHTML = `
    <div class="insp-header">
      <div class="user-avatar" style="background:${col};">C${u + 1}×${i + 1}</div>
      <div class="insp-title-block">
        <div class="insp-name-row">
          <span class="insp-name">User Cl. ${u + 1} × Item Cl. ${i + 1}</span>
        </div>
        <div class="meta">Co-Cluster Block Inspector</div>
      </div>
    </div>

    <div class="insp-section">
      <div class="insp-kv-row"><span class="meta">Afinitas Interaksi (Δ)</span><strong class="mono" style="color:${dv >= 0 ? "var(--ok)" : "var(--err)"};">${dv >= 0 ? "+" : ""}${dv.toFixed(3)}</strong></div>
      <div class="insp-kv-row"><span class="meta">Rata-rata Rating Blok</span><strong class="mono">★ ${meanR.toFixed(2)}</strong></div>
      <div class="insp-kv-row"><span class="meta">Bobot Observasi Soft</span><strong class="mono">${Math.round(cntR).toLocaleString()} ratings</strong></div>
      <div class="insp-kv-row"><span class="meta">Ukuran Klaster</span><strong class="mono">${cs.user_cluster_sizes[u]} users × ${cs.item_cluster_sizes[i]} films</strong></div>
    </div>

    <div class="insp-section">
      <div class="insp-sec-title">Film Representatif di Item Cluster ${i + 1}</div>
      ${repMovies
        .map(
          (m) => `
          <div class="hist-item">
            <div style="min-width:0;">
              <div class="hist-title" title="${esc(m.title)}">${esc(m.title)}</div>
              <div class="hist-sub">${esc(m.genres.join(" · "))} · ${m.count} votes</div>
            </div>
            <span class="hist-rate">★ ${m.mean.toFixed(2)}</span>
          </div>
        `
        )
        .join("")}
    </div>
  `;
}

function drawConvergenceSvg(hist) {
  const W = 560, H = 220, padL = 46, padR = 18, padT = 16, padB = 30;
  const cw = W - padL - padR, ch = H - padT - padB;
  const minY = Math.min(...hist) - 0.006, maxY = Math.max(...hist) + 0.006;
  const xPos = (i) => padL + (i / (hist.length - 1)) * cw;
  const yPos = (v) => padT + (1 - (v - minY) / (maxY - minY)) * ch;

  $("#convFinalTag").textContent = `${hist[0].toFixed(4)} → ${hist[hist.length - 1].toFixed(4)}`;

  const pts = hist.map((v, i) => `${xPos(i)},${yPos(v)}`).join(" ");
  const area = `${padL},${H - padB} ${pts} ${xPos(hist.length - 1)},${H - padB}`;
  const transX = xPos(2.5);

  let ticks = "";
  [0, 5, 10, 15, 20, 25].forEach((ep) => {
    if (ep < hist.length) {
      ticks += `<text x="${xPos(ep)}" y="${H - 8}" text-anchor="middle" font-size="10" fill="var(--fg-3)" font-family="var(--font-code)">Ep ${ep}</text>`;
    }
  });
  [0.78, 0.80, 0.82, 0.84].forEach((v) => {
    if (v >= minY && v <= maxY) {
      const y = yPos(v);
      ticks += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--line)" stroke-dasharray="3 3"/>`;
      ticks += `<text x="${padL - 8}" y="${y + 3}" text-anchor="end" font-size="10" fill="var(--fg-3)" font-family="var(--font-code)">${v.toFixed(2)}</text>`;
    }
  });

  $("#svgConvergenceChart").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      ${ticks}
      <line x1="${transX}" y1="${padT}" x2="${transX}" y2="${H - padB}" stroke="#fbbf24" stroke-dasharray="3 3" stroke-width="1.4"/>
      <text x="${transX + 6}" y="${H - padB - 8}" font-size="10" fill="#fbbf24">Soft EM (β=0.6)</text>
      <polygon points="${area}" fill="rgba(74, 222, 128, 0.10)"/>
      <polyline fill="none" stroke="#4ade80" stroke-width="2.2" points="${pts}"/>
      <circle cx="${xPos(0)}" cy="${yPos(hist[0])}" r="4" fill="#fb923c"/>
      <circle cx="${xPos(hist.length - 1)}" cy="${yPos(hist[hist.length - 1])}" r="4" fill="#4ade80"/>
    </svg>
  `;
}

function drawRatingDistSvg(dist) {
  const keys = Object.keys(dist);
  const vals = keys.map((k) => dist[k]);
  const maxV = Math.max(...vals);
  const W = 560, H = 220, padL = 44, padR = 14, padT = 18, padB = 30;
  const cw = W - padL - padR, ch = H - padT - padB;
  const slot = cw / keys.length;

  let bars = "";
  keys.forEach((k, idx) => {
    const v = dist[k];
    const h = (v / maxV) * ch;
    const x = padL + idx * slot + 6;
    const y = padT + (ch - h);
    const bw = slot - 12;
    const col = parseFloat(k) >= 3.5 ? "#4ade80" : "#64748b";
    bars += `
      <rect x="${x}" y="${y}" width="${bw}" height="${h}" rx="4" fill="${col}" opacity="0.88"/>
      <text x="${x + bw / 2}" y="${y - 5}" text-anchor="middle" font-size="9.2" fill="var(--fg-2)" font-family="var(--font-code)">${(v / 1000).toFixed(1)}k</text>
      <text x="${x + bw / 2}" y="${H - 8}" text-anchor="middle" font-size="10.5" fill="var(--fg-2)" font-family="var(--font-code)">${parseFloat(k).toFixed(1)}</text>
    `;
  });

  $("#svgRatingDistChart").innerHTML = `<svg viewBox="0 0 ${W} ${H}">${bars}</svg>`;
}

/* ==========================================================================
   ACTIONS & EVENT WIRING
   ========================================================================== */
function selectActiveUser(uid) {
  const clamped = Math.max(1, Math.min(610, Number(uid) || 1));
  state.activeUserId = clamped;
  $("#inputUserId").value = clamped;
  loadRecommendations();
}

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  $("#themeIconSun").classList.toggle("hidden", theme === "light");
  $("#themeIconMoon").classList.toggle("hidden", theme === "dark");
}

function exportRecsCsv() {
  if (!state.recData || !state.recData.recommendations.length) return;
  const rows = [
    ["Rank", "MovieID", "Title", "Genres", "PredictedRating", "CoClusterDelta", "ItemCluster", "VoteCount"],
    ...state.recData.recommendations.map((r) => [
      r.rank,
      r.movieId,
      `"${r.title.replaceAll('"', '""')}"`,
      `"${r.genres.join("|")}"`,
      r.predicted_rating,
      r.cocluster_interaction,
      r.item_cluster,
      r.item_rating_count,
    ]),
  ];
  const blob = new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `recommendations_user_${state.activeUserId}.csv`;
  a.click();
  URL.revokeObjectURL(url);
  showToast(`Exported Top-${state.recData.recommendations.length} for User #${state.activeUserId}`);
}

function bindEvents() {
  $$(".island-item").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  window.addEventListener("resize", positionIslandDrop);

  $("#modelCapsule").addEventListener("click", () => switchView("evaluation"));
  $("#liveUsersPill").addEventListener("click", () => switchView("users"));
  $("#btnBrowseAllUsers").addEventListener("click", () => switchView("users"));

  const pickRandom = () => {
    const r = Math.floor(Math.random() * 610) + 1;
    selectActiveUser(r);
    showToast(`Switched to Active User #${r}`);
  };
  $("#btnRandomUser").addEventListener("click", pickRandom);
  $("#btnRandomTop").addEventListener("click", pickRandom);
  $("#btnExportCsv").addEventListener("click", exportRecsCsv);

  $("#btnThemeToggle").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    setTheme(cur === "dark" ? "light" : "dark");
  });

  $("#btnFocusSearch").addEventListener("click", () => {
    const inp = state.view === "users" ? $("#inputUserSearch") : $("#inputMovieSearch");
    inp?.focus();
  });

  // Active User ID input & steppers
  const uidInput = $("#inputUserId");
  let uidTimer;
  uidInput.addEventListener("input", () => {
    clearTimeout(uidTimer);
    uidTimer = setTimeout(() => {
      const val = parseInt(uidInput.value, 10);
      if (!isNaN(val) && val >= 1 && val <= 610) {
        state.activeUserId = val;
        loadRecommendations();
      }
    }, 220);
  });
  uidInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") selectActiveUser(uidInput.value);
  });
  $("#btnUidDec").addEventListener("click", () => selectActiveUser(state.activeUserId - 1));
  $("#btnUidInc").addEventListener("click", () => selectActiveUser(state.activeUserId + 1));

  // Movie search
  let mSearchTimer;
  $("#inputMovieSearch").addEventListener("input", (e) => {
    clearTimeout(mSearchTimer);
    mSearchTimer = setTimeout(() => {
      state.movieSearch = e.target.value;
      loadRecommendations();
    }, 180);
  });

  $("#selectTopN").addEventListener("change", (e) => {
    state.topN = Number(e.target.value);
    loadRecommendations();
  });
  $("#selectMinVotes").addEventListener("change", (e) => {
    state.minRatings = Number(e.target.value);
    loadRecommendations();
  });

  // Detailed / Compact segmented toggle
  $("#recDensitySeg").querySelectorAll(".seg").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.density = btn.dataset.density;
      $("#recDensitySeg").querySelectorAll(".seg").forEach((b) => b.setAttribute("aria-checked", String(b === btn)));
      renderRecommendView();
    });
  });

  // Inspector sub-tabs
  $("#inspTabs").querySelectorAll(".seg").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.inspTab = btn.dataset.tab;
      $("#inspTabs").querySelectorAll(".seg").forEach((b) => b.setAttribute("aria-checked", String(b === btn)));
      if (state.recData) renderInspectorTab(state.recData.user);
    });
  });

  // Users directory search & sort
  let uSearchTimer;
  $("#inputUserSearch").addEventListener("input", (e) => {
    clearTimeout(uSearchTimer);
    uSearchTimer = setTimeout(() => {
      state.userSearch = e.target.value;
      loadUsers();
    }, 180);
  });
  $("#selectUserSort").addEventListener("change", (e) => {
    state.userSort = e.target.value;
    loadUsers();
  });
  $("#btnOpenSelectedUser").addEventListener("click", () => {
    selectActiveUser(state.selectedPreviewUserId);
    switchView("recommend");
  });

  // Ctrl+F shortcut to focus RoALT search field
  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") {
      if (state.view === "recommend" || state.view === "users") {
        e.preventDefault();
        (state.view === "users" ? $("#inputUserSearch") : $("#inputMovieSearch")).focus();
      }
    }
  });
}

document.addEventListener("DOMContentLoaded", initApp);
