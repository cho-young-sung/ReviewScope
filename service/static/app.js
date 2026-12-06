const $ = (selector) => document.querySelector(selector);
let aspects = ["성능·버그", "플레이", "콘텐츠", "스토리·연출", "운영"];
const sentimentNames = {positive: "긍정", negative: "부정", mixed: "혼합", not_mentioned: "항목 미분류"};
const icons = ["▥", "▤", "⊕", "◷", "▧"];
const state = {
  mode: "steam", result: null, jobId: null, resultJobId: null,
  aspect: "all", sentiment: "all", search: "", visible: 15,
  selectedGame: null, gameResults: [], activeGameIndex: -1
};
let pollTimer;
let gameSearchTimer;
let gameSearchController;
let gameSearchVersion = 0;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showError(message) {
  $("#error-message").textContent = message;
  $("#error-message").hidden = !message;
}

function setMode(mode) {
  state.mode = mode;
  if (mode !== "steam") closeGameSuggestions();
  for (const tab of document.querySelectorAll(".tab")) {
    const selected = tab.dataset.mode === mode;
    tab.classList.toggle("active", selected);
    tab.setAttribute("aria-selected", String(selected));
    $("#" + tab.getAttribute("aria-controls")).hidden = !selected;
    document.querySelectorAll("#" + tab.getAttribute("aria-controls") + " input, #" + tab.getAttribute("aria-controls") + " textarea, #" + tab.getAttribute("aria-controls") + " select")
      .forEach(input => { input.disabled = !selected; });
  }
  $("#source-hint").textContent = {
    steam: "한국어 리뷰 · 최신 작성순 · Steam 구매 여부 전체",
    text: "긴 리뷰는 짧은 구절로 나누어 분석합니다",
  }[mode];
}

function closeGameSuggestions() {
  $("#game-suggestions").hidden = true;
  $("#game-search").setAttribute("aria-expanded", "false");
  $("#game-search").removeAttribute("aria-activedescendant");
  state.activeGameIndex = -1;
}

function selectGame(game) {
  gameSearchVersion += 1;
  clearTimeout(gameSearchTimer);
  gameSearchController?.abort();
  state.selectedGame = game;
  $("#game-search").value = game.name;
  $("#selected-game-name").textContent = game.name;
  const image = $("#selected-game-image");
  image.hidden = !game.image;
  if (game.image) image.src = game.image;
  $("#selected-game").hidden = false;
  $("#game-search-status").textContent = "";
  closeGameSuggestions();
  showError("");
  $("#game-search").focus();
}

function highlightGame(index) {
  state.activeGameIndex = index;
  const options = [...$("#game-suggestions").children];
  options.forEach((option, i) => {
    option.classList.toggle("highlighted", i === index);
    option.setAttribute("aria-selected", String(i === index));
  });
  if (options[index]) {
    $("#game-search").setAttribute("aria-activedescendant", options[index].id);
    options[index].scrollIntoView({block: "nearest"});
  }
}

function renderGameSuggestions(games) {
  state.gameResults = games;
  const list = $("#game-suggestions");
  list.replaceChildren();
  for (const [index, game] of games.entries()) {
    const option = el("button", "game-option");
    option.type = "button";
    option.id = "game-option-" + index;
    option.tabIndex = -1;
    option.setAttribute("role", "option");
    option.setAttribute("aria-selected", "false");
    const image = el("img", "game-option-image");
    image.alt = "";
    image.loading = "lazy";
    image.hidden = !game.image;
    if (game.image) image.src = game.image;
    image.addEventListener("error", () => { image.hidden = true; });
    option.append(image, el("span", "game-option-name", game.name));
    option.addEventListener("click", () => selectGame(game));
    list.append(option);
  }
  list.hidden = games.length === 0;
  $("#game-search").setAttribute("aria-expanded", String(games.length > 0));
  $("#game-search-status").textContent = games.length
    ? "검색 결과 " + games.length + "개 · 게임을 선택해 주세요."
    : "검색 결과가 없습니다. 영문 이름으로도 검색해 보세요.";
  if (games.length) highlightGame(0);
}

function scheduleGameSearch() {
  clearTimeout(gameSearchTimer);
  gameSearchController?.abort();
  const version = ++gameSearchVersion;
  const query = $("#game-search").value.trim();
  state.selectedGame = null;
  state.gameResults = [];
  $("#selected-game").hidden = true;
  closeGameSuggestions();
  if (query.length < 2) {
    $("#game-search-status").textContent = "게임 이름을 두 글자 이상 입력해 주세요.";
    return;
  }
  $("#game-search-status").textContent = "Steam에서 검색 중…";
  gameSearchTimer = setTimeout(async () => {
    const controller = new AbortController();
    gameSearchController = controller;
    try {
      const response = await request("/api/games?q=" + encodeURIComponent(query), {signal: controller.signal});
      if (version !== gameSearchVersion || state.mode !== "steam") return;
      renderGameSuggestions(response.games);
    } catch (error) {
      if (error.name === "AbortError" || version !== gameSearchVersion) return;
      closeGameSuggestions();
      $("#game-search-status").textContent = error.message;
    }
  }, 350);
}

async function request(url, options) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "요청을 처리하지 못했습니다.");
  return result;
}

function busy(value) {
  $("#analyze-button").disabled = value;
  $("#analyze-button").textContent = value ? "분석 중…" : "리뷰 분석하기";
}

async function startAnalysis(payload) {
  if ($("#analyze-button").disabled) return;
  clearTimeout(pollTimer);
  showError("");
  busy(true);
  $("#progress-area").hidden = false;
  $("#progress-message").textContent = "분석 요청 중";
  $("#progress-number").textContent = "0%";
  $("#progress-fill").style.width = "0%";
  try {
    const job = await request("/api/jobs", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)});
    state.jobId = job.id;
    await poll(job.id);
  } catch (error) {
    showError(error.message);
    busy(false);
    $("#progress-area").hidden = true;
  }
}

async function poll(jobId) {
  try {
    const job = await request("/api/jobs/" + jobId);
    if (jobId !== state.jobId) return;
    $("#progress-message").textContent = job.message;
    $("#progress-number").textContent = job.progress + "%";
    $("#progress-fill").style.width = job.progress + "%";
    if (job.status === "failed") throw new Error(job.message);
    if (job.status === "completed") {
      state.result = job.result;
      state.resultJobId = jobId;
      resetFilters(false);
      renderResult();
      $("#progress-area").hidden = true;
      busy(false);
      $("#model-status").lastChild.textContent = job.result.device.startsWith("cuda") ? "BERT · GPU 연결됨" : "BERT · CPU 연결됨";
      return;
    }
    pollTimer = setTimeout(() => poll(jobId), 650);
  } catch (error) {
    showError(error.message);
    $("#progress-area").hidden = true;
    busy(false);
  }
}

function renderResult() {
  const result = state.result;
  aspects = result.categories.map(category => category.aspect);
  $("#results").hidden = false;
  $("#empty-state").hidden = true;
  $("#game-title").textContent = result.title;
  $("#game-cover").textContent = result.app_id === "949230" ? "CS" : result.app_id === "1091500" ? "CP" : "R";
  $("#game-cover").classList.toggle("city", result.app_id === "949230");
  $("#result-meta").textContent = result.source + " · " + result.review_count.toLocaleString() + "개 · " + result.elapsed_seconds + "초";
  $("#stat-total").textContent = result.review_count.toLocaleString();
  $("#stat-mentioned").textContent = result.reviews.filter(r => Object.values(r.aspects).some(a => a.label !== "not_mentioned")).length.toLocaleString();
  $("#stat-passages").textContent = result.passage_count.toLocaleString();
  const mostNegative = [...result.categories].sort((a, b) => b.negative - a.negative)[0];
  $("#stat-top-negative").textContent = mostNegative.negative ? mostNegative.aspect : "없음";
  $("#stat-top-negative-count").textContent = mostNegative.negative ? mostNegative.negative + "개 리뷰" : "";
  const chart = $("#category-chart");
  chart.replaceChildren();
  result.categories.forEach((category, index) => {
    const row = el("div", "chart-row");
    const name = el("button", "category-button");
    name.append(el("span", "category-icon", icons[index]), el("span", "", category.aspect));
    name.addEventListener("click", () => selectAspect(category.aspect));
    name.setAttribute("aria-label", category.aspect + " 리뷰 보기");
    const track = el("div", "bar-track");
    if (!category.mentioned) track.append(el("span", "bar-empty", "언급 없음"));
    for (const sentiment of ["positive", "negative", "mixed"]) {
      if (!category[sentiment]) continue;
      const ratio = category.ratios[sentiment];
      const segment = el("button", "bar-segment " + sentiment, ratio >= 9 ? Math.round(ratio) + "%" : "");
      segment.style.width = ratio + "%";
      segment.title = category.aspect + " · " + sentimentNames[sentiment] + " " + category[sentiment] + "개 (" + ratio + "%)";
      segment.setAttribute("aria-label", segment.title);
      segment.addEventListener("click", () => selectAspect(category.aspect, sentiment));
      track.append(segment);
    }
    const count = el("div", "row-count");
    count.append(el("span", "", category.mentioned.toLocaleString()), el("small", "", "개"));
    row.append(name, track, count);
    chart.append(row);
  });
  renderFilters();
  renderReviews();
}

function renderFilters() {
  const container = $("#aspect-filters");
  container.replaceChildren();
  for (const aspect of ["all", ...aspects]) {
    const button = el("button", "filter-chip" + (state.aspect === aspect ? " selected" : ""), aspect === "all" ? "전체 항목" : aspect);
    button.setAttribute("aria-pressed", String(state.aspect === aspect));
    button.addEventListener("click", () => selectAspect(aspect));
    container.append(button);
  }
  $("#sentiment-filter").value = state.sentiment;
  document.querySelectorAll(".category-button").forEach((button, index) => button.classList.toggle("selected", aspects[index] === state.aspect));
}

function selectAspect(aspect, sentiment = "all") {
  state.aspect = aspect;
  state.sentiment = sentiment;
  state.visible = 15;
  renderFilters();
  renderReviews();
}

function resetFilters(render = true) {
  state.aspect = "all";
  state.sentiment = "all";
  state.search = "";
  state.visible = 15;
  $("#review-search").value = "";
  if (render && state.result) { renderFilters(); renderReviews(); }
}

function matchingEntries(review) {
  return Object.entries(review.aspects).filter(([aspect, item]) => {
    if (state.aspect !== "all" && aspect !== state.aspect) return false;
    if (state.sentiment !== "all") return item.label === state.sentiment;
    return item.label !== "not_mentioned";
  });
}

function renderReviews() {
  const result = state.result;
  if (!result) return;
  const reviews = result.reviews.filter(review => {
    if (state.search && !review.text.toLowerCase().includes(state.search.toLowerCase())) return false;
    if (state.aspect === "all" && state.sentiment === "all") return true;
    return matchingEntries(review).length > 0;
  });
  $("#review-count").textContent = reviews.length.toLocaleString() + "개";
  const list = $("#review-list");
  list.replaceChildren();
  for (const review of reviews.slice(0, state.visible)) {
    const card = el("article", "review-card");
    const header = el("div", "review-card-header");
    const tags = el("div", "review-card-labels");
    const entries = matchingEntries(review);
    for (const [aspect, item] of entries) tags.append(el("span", "sentiment-tag " + item.label, aspect + " · " + sentimentNames[item.label]));
    if (!entries.length) tags.append(el("span", "sentiment-tag not_mentioned", "항목 미분류"));
    header.append(tags);
    if (review.review_url) {
      const link = el("a", "original-link", "Steam 원문");
      link.href = review.review_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      header.append(link);
    }
    card.append(header);
    const snippets = new Map();
    for (const [aspect, item] of entries) {
      for (const evidence of item.evidence) {
        if (!snippets.has(evidence.text)) snippets.set(evidence.text, {labels: [], text: evidence.text, sentiment: evidence.label});
        snippets.get(evidence.text).labels.push(aspect + " " + sentimentNames[evidence.label]);
      }
    }
    for (const snippet of [...snippets.values()].slice(0, 4)) {
      const quote = el("blockquote", "evidence " + snippet.sentiment);
      quote.append(el("span", "evidence-caption", [...new Set(snippet.labels)].join(" · ")), document.createTextNode(snippet.text));
      card.append(quote);
    }
    if (!snippets.size) card.append(el("p", "no-evidence", review.text.length > 240 ? review.text.slice(0, 240) + "…" : review.text));
    const details = el("details");
    details.append(el("summary", "", "리뷰 전체 보기"), el("p", "review-original", review.text));
    card.append(details);
    list.append(card);
  }
  if (!reviews.length) list.append(el("div", "list-empty", "선택한 조건에 맞는 리뷰가 없습니다."));
  $("#load-more").hidden = reviews.length <= state.visible;
}

document.querySelectorAll(".tab").forEach(button => button.addEventListener("click", () => setMode(button.dataset.mode)));
$("#analysis-form").addEventListener("submit", event => {
  event.preventDefault();
  const payload = {mode: state.mode};
  if (state.mode === "steam") {
    if (!state.selectedGame) {
      showError("게임을 검색한 뒤 검색 결과에서 선택해 주세요.");
      $("#game-search").focus();
      return;
    }
    payload.app_id = state.selectedGame.app_id;
    payload.count = Number($("#steam-count").value);
  }
  if (state.mode === "text") payload.text = $("#review-text").value;
  startAnalysis(payload);
});
$("#game-search").addEventListener("input", event => {
  if (!event.isComposing) scheduleGameSearch();
});
$("#game-search").addEventListener("compositionend", scheduleGameSearch);
$("#game-search").addEventListener("keydown", event => {
  if (event.isComposing) return;
  const open = !$("#game-suggestions").hidden && state.gameResults.length > 0;
  if (event.key === "Escape") {
    closeGameSuggestions();
  } else if (open && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
    event.preventDefault();
    const delta = event.key === "ArrowDown" ? 1 : -1;
    highlightGame((state.activeGameIndex + delta + state.gameResults.length) % state.gameResults.length);
  } else if (open && event.key === "Enter") {
    event.preventDefault();
    selectGame(state.gameResults[state.activeGameIndex < 0 ? 0 : state.activeGameIndex]);
  }
});
$("#clear-game").addEventListener("click", () => {
  $("#game-search").value = "";
  scheduleGameSearch();
  $("#game-search").focus();
});
$("#selected-game-image").addEventListener("error", event => { event.target.hidden = true; });
document.addEventListener("click", event => {
  if (!event.target.closest(".game-search-field")) closeGameSuggestions();
});
$("#sentiment-filter").addEventListener("change", event => { state.sentiment = event.target.value; state.visible = 15; renderReviews(); });
$("#review-search").addEventListener("input", event => { state.search = event.target.value; state.visible = 15; renderReviews(); });
$("#reset-filters").addEventListener("click", () => resetFilters());
$("#load-more").addEventListener("click", () => { state.visible += 15; renderReviews(); });
$("#export-button").addEventListener("click", () => { if (state.resultJobId) window.location.href = "/api/export/" + state.resultJobId; });
setMode("steam");
request("/api/health").then(health => {
  if (Array.isArray(health.aspects) && health.aspects.length) aspects = health.aspects;
  if (health.training_reviews) {
    $("#model-name").textContent = "KLUE BERT · " + health.training_reviews.toLocaleString() + "개 리뷰 학습";
  }
  $("#model-status").lastChild.textContent = health.model_available ? "BERT 연결 준비됨" : "BERT 모델 확인 필요";
}).catch(() => { $("#model-status").lastChild.textContent = "서버 연결 확인 필요"; });
