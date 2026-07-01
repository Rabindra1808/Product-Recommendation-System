const CSV_PATH = "flipkart_com-ecommerce_sample.csv";
const MAX_PRODUCTS_FOR_MODEL = 15000;
const MAX_FEATURES = 15000;
const RESULT_LIMIT = 8;
const PANEL_PREVIEW_LIMIT = 12;

const state = {
  products: [],
  searchResults: [],
  recommendationResults: [],
  history: JSON.parse(localStorage.getItem("smartcart-history") || "[]"),
  currentQuery: "",
  showAllSimilar: false,
  vocabulary: new Map(),
  idf: [],
  vectors: [],
  categoryModel: null,
  categories: [],
};

const elements = {
  searchInput: document.querySelector("#searchInput"),
  searchButton: document.querySelector("#searchButton"),
  searchGrid: document.querySelector("#searchGrid"),
  recommendationGrid: document.querySelector("#recommendationGrid"),
  productCount: document.querySelector("#productCount"),
  predictedCategory: document.querySelector("#predictedCategory"),
  historyProfile: document.querySelector("#historyProfile"),
  searchStatusText: document.querySelector("#searchStatusText"),
  recommendationStatusText: document.querySelector("#recommendationStatusText"),
  searchResultsTitle: document.querySelector("#searchResultsTitle"),
  recommendationTitle: document.querySelector("#recommendationTitle"),
  searchPanel: document.querySelector("#searchPanel"),
  searchPanelTitle: document.querySelector("#searchPanelTitle"),
  panelSimilarGrid: document.querySelector("#panelSimilarGrid"),
  panelSimilarStatus: document.querySelector("#panelSimilarStatus"),
  viewMoreSimilar: document.querySelector("#viewMoreSimilar"),
  categorySearch: document.querySelector("#categorySearch"),
  categoryFilter: document.querySelector("#categoryFilter"),
  historyChips: document.querySelector("#historyChips"),
  clearHistory: document.querySelector("#clearHistory"),
  template: document.querySelector("#productCardTemplate"),
  detailsPanel: document.querySelector("#detailsPanel"),
  detailsImage: document.querySelector("#detailsImage"),
  detailsCategory: document.querySelector("#detailsCategory"),
  detailsTitle: document.querySelector("#detailsTitle"),
  detailsPrice: document.querySelector("#detailsPrice"),
  detailsMrp: document.querySelector("#detailsMrp"),
  detailsBrand: document.querySelector("#detailsBrand"),
  detailsRating: document.querySelector("#detailsRating"),
  detailsDescription: document.querySelector("#detailsDescription"),
  detailsSpecs: document.querySelector("#detailsSpecs"),
};

function parseCsv(text) {
  const rows = [];
  let row = [];
  let value = "";
  let inQuotes = false;

  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    const next = text[index + 1];

    if (char === '"' && inQuotes && next === '"') {
      value += '"';
      index += 1;
    } else if (char === '"') {
      inQuotes = !inQuotes;
    } else if (char === "," && !inQuotes) {
      row.push(value);
      value = "";
    } else if ((char === "\n" || char === "\r") && !inQuotes) {
      if (char === "\r" && next === "\n") index += 1;
      row.push(value);
      if (row.some((cell) => cell.trim() !== "")) rows.push(row);
      row = [];
      value = "";
    } else {
      value += char;
    }
  }

  if (value || row.length) {
    row.push(value);
    rows.push(row);
  }

  return rows;
}

function getFirstImage(imageField) {
  const match = (imageField || "").match(/https?:\/\/[^",\]]+/);
  return match ? match[0] : "";
}

function parseCategoryTree(categoryTree) {
  const parts = (categoryTree || "")
    .replace(/[[\]"]/g, "")
    .split(">>")
    .map((part) => part.trim())
    .filter(Boolean);

  return {
    category: parts[0] || "General",
    categoryPath: parts.join(" > ") || "General",
  };
}

function money(value) {
  const number = Number(value || 0);
  return number ? `Rs. ${number.toLocaleString("en-IN")}` : "Price unavailable";
}

function cleanText(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/https?:\/\/\S+/g, " ")
    .replace(/[^a-z0-9]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function tokenize(text) {
  const stopWords = new Set([
    "the",
    "and",
    "for",
    "with",
    "from",
    "this",
    "that",
    "your",
    "price",
    "specifications",
    "details",
    "general",
    "available",
    "product",
  ]);
  return cleanText(text)
    .split(" ")
    .filter((token) => token.length > 2 && !stopWords.has(token));
}

function makeSearchText(product) {
  return [
    product.name,
    product.category,
    product.categoryPath,
    product.brand,
    product.description,
    product.specifications,
  ].join(" ");
}

function vectorizeTokens(tokens) {
  const counts = new Map();
  tokens.forEach((token) => {
    const index = state.vocabulary.get(token);
    if (index !== undefined) counts.set(index, (counts.get(index) || 0) + 1);
  });

  let norm = 0;
  const vector = [];
  counts.forEach((count, index) => {
    const weight = (1 + Math.log(count)) * state.idf[index];
    vector.push([index, weight]);
    norm += weight * weight;
  });

  norm = Math.sqrt(norm) || 1;
  return vector
    .sort((a, b) => a[0] - b[0])
    .map(([index, weight]) => [index, weight / norm]);
}

function cosineSimilarity(a, b) {
  let score = 0;
  let ai = 0;
  let bi = 0;

  while (ai < a.length && bi < b.length) {
    const [aIndex, aWeight] = a[ai];
    const [bIndex, bWeight] = b[bi];
    if (aIndex === bIndex) {
      score += aWeight * bWeight;
      ai += 1;
      bi += 1;
    } else if (aIndex < bIndex) {
      ai += 1;
    } else {
      bi += 1;
    }
  }

  return score;
}

function buildTfidf(products) {
  const docs = products.map((product) => tokenize(makeSearchText(product)));
  const frequency = new Map();
  const docFrequency = new Map();

  docs.forEach((tokens) => {
    const seen = new Set();
    tokens.forEach((token) => {
      frequency.set(token, (frequency.get(token) || 0) + 1);
      seen.add(token);
    });
    seen.forEach((token) => docFrequency.set(token, (docFrequency.get(token) || 0) + 1));
  });

  const features = [...frequency.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, MAX_FEATURES)
    .map(([token]) => token);

  state.vocabulary = new Map(features.map((token, index) => [token, index]));
  state.idf = features.map((token) => Math.log((1 + docs.length) / (1 + docFrequency.get(token))) + 1);
  state.vectors = docs.map(vectorizeTokens);
}

function buildNaiveBayes(products) {
  const categories = new Map();
  const vocabularySize = state.vocabulary.size || 1;

  products.forEach((product) => {
    const category = product.category;
    if (!categories.has(category)) {
      categories.set(category, {
        docs: 0,
        tokenTotal: 0,
        tokenCounts: new Map(),
      });
    }

    const bucket = categories.get(category);
    bucket.docs += 1;
    tokenize(makeSearchText(product)).forEach((token) => {
      if (!state.vocabulary.has(token)) return;
      bucket.tokenTotal += 1;
      bucket.tokenCounts.set(token, (bucket.tokenCounts.get(token) || 0) + 1);
    });
  });

  return {
    totalDocs: products.length,
    vocabularySize,
    categories,
  };
}

function predictCategory(query) {
  const tokens = tokenize(query).filter((token) => state.vocabulary.has(token));
  if (!tokens.length || !state.categoryModel) return "";

  let bestCategory = "";
  let bestScore = -Infinity;

  state.categoryModel.categories.forEach((bucket, category) => {
    let score = Math.log(bucket.docs / state.categoryModel.totalDocs);
    tokens.forEach((token) => {
      const count = bucket.tokenCounts.get(token) || 0;
      score += Math.log((count + 1) / (bucket.tokenTotal + state.categoryModel.vocabularySize));
    });

    if (score > bestScore) {
      bestScore = score;
      bestCategory = category;
    }
  });

  return bestCategory;
}

function hydrateProducts(rows) {
  const headers = rows[0];
  const index = Object.fromEntries(headers.map((header, column) => [header, column]));

  return rows
    .slice(1)
    .map((row, id) => {
      const categoryData = parseCategoryTree(row[index.product_category_tree]);
      return {
        id,
        name: row[index.product_name] || "Untitled product",
        ...categoryData,
        retailPrice: Number(row[index.retail_price]) || 0,
        discountedPrice: Number(row[index.discounted_price]) || 0,
        image: getFirstImage(row[index.image]),
        description: row[index.description] || "",
        brand: row[index.brand] || "Unbranded",
        rating: row[index.product_rating] || "No rating available",
        url: row[index.product_url] || "",
        specifications: row[index.product_specifications] || "",
      };
    })
    .filter((product) => product.name && (product.description || product.category))
    .slice(0, MAX_PRODUCTS_FOR_MODEL);
}

function uniqueSorted(items) {
  return [...new Set(items.filter(Boolean))].sort((a, b) => a.localeCompare(b));
}

function fillCategorySelect(search = "") {
  const selected = elements.categoryFilter.value;
  const normalized = cleanText(search);
  const categories = state.categories.filter((category) => cleanText(category).includes(normalized));

  elements.categoryFilter.innerHTML = "";
  const all = document.createElement("option");
  all.value = "";
  all.textContent = "All categories";
  elements.categoryFilter.append(all);

  categories.forEach((category) => {
    const option = document.createElement("option");
    option.value = category;
    option.textContent = category;
    elements.categoryFilter.append(option);
  });

  if (categories.includes(selected)) {
    elements.categoryFilter.value = selected;
  }
}

function getHistoryProfileText() {
  if (!state.history.length) return "No history yet";
  const counts = new Map();
  state.history.forEach((term) => {
    tokenize(term).forEach((token) => counts.set(token, (counts.get(token) || 0) + 1));
  });

  return [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 3)
    .map(([token]) => token)
    .join(", ");
}

function splitSearchTerms(rawQuery) {
  return rawQuery
    .split(/[,;]+/)
    .map((term) => term.trim())
    .filter(Boolean);
}

function addSearchHistory(rawQuery) {
  const terms = splitSearchTerms(rawQuery);
  if (!terms.length) return;
  state.history = [...state.history, ...terms].slice(-20);
  localStorage.setItem("smartcart-history", JSON.stringify(state.history));
}

function predictHistoryCategory(profile) {
  const votes = new Map();
  state.history.forEach((term, index) => {
    const category = predictCategory(term);
    if (!category) return;
    if (!votes.has(category)) {
      votes.set(category, { count: 0, firstIndex: index });
    }
    votes.get(category).count += 1;
  });

  const ranked = [...votes.entries()].sort((a, b) => {
    if (b[1].count !== a[1].count) return b[1].count - a[1].count;
    return a[1].firstIndex - b[1].firstIndex;
  });

  return ranked[0]?.[0] || predictCategory(profile);
}

function renderHistory() {
  elements.historyChips.innerHTML = "";
  const history = state.history.slice(-8);

  if (!history.length) {
    const empty = document.createElement("span");
    empty.className = "chip";
    empty.textContent = "No searches yet";
    elements.historyChips.append(empty);
    elements.historyProfile.textContent = "No history yet";
    return;
  }

  history.forEach((term) => {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.type = "button";
    chip.textContent = term;
    chip.addEventListener("click", () => {
      elements.searchInput.value = term;
      runSearch(false);
    });
    elements.historyChips.append(chip);
  });

  elements.historyProfile.textContent = getHistoryProfileText();
}

function productMatchesFilters(product) {
  const category = elements.categoryFilter.value;
  return !category || product.category === category;
}

function cleanSpecifications(rawSpecs) {
  const text = String(rawSpecs || "")
    .replace(/^\{"product_specification"=>\[/, "")
    .replace(/\]\}$/, "")
    .replace(/"\}, \{"/g, "\n")
    .replace(/[{}"]/g, "")
    .replace(/=>/g, ": ")
    .replace(/key: /g, "")
    .replace(/value: /g, "")
    .replace(/\s+/g, " ")
    .trim();

  return text || "No specifications available.";
}

function openDetails(product) {
  elements.detailsImage.src = product.image;
  elements.detailsImage.alt = product.name;
  elements.detailsCategory.textContent = product.categoryPath;
  elements.detailsTitle.textContent = product.name;
  elements.detailsPrice.textContent = money(product.discountedPrice || product.retailPrice);
  elements.detailsMrp.textContent =
    product.retailPrice && product.discountedPrice && product.retailPrice > product.discountedPrice
      ? money(product.retailPrice)
      : "";
  elements.detailsBrand.textContent = product.brand;
  elements.detailsRating.textContent = product.rating;
  elements.detailsDescription.textContent =
    product.description || "Product details are available in the specification section.";
  elements.detailsSpecs.textContent = cleanSpecifications(product.specifications);
  elements.detailsPanel.classList.add("is-open");
  elements.detailsPanel.setAttribute("aria-hidden", "false");
}

function closeDetails() {
  elements.detailsPanel.classList.remove("is-open");
  elements.detailsPanel.setAttribute("aria-hidden", "true");
}

function renderProducts(products, target, emptyMessage) {
  target.innerHTML = "";

  if (!products.length) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = emptyMessage;
    target.append(empty);
    return;
  }

  products.forEach((product) => {
    const card = elements.template.content.firstElementChild.cloneNode(true);
    const image = card.querySelector("img");
    image.src = product.image;
    image.alt = product.name;
    image.onerror = () => {
      image.removeAttribute("src");
      image.alt = "Image unavailable";
      image.parentElement.textContent = "Image unavailable";
    };

    card.querySelector(".category-pill").textContent = product.category;
    card.querySelector(".score-pill").textContent =
      product.score === undefined ? "Trending" : `${Math.min(100, Math.round(product.score * 100))}% match`;
    card.querySelector("h3").textContent = product.name;
    card.querySelector(".description").textContent =
      product.description.slice(0, 220) || "Details available in product specifications.";
    card.querySelector(".price").textContent = money(product.discountedPrice || product.retailPrice);
    card.querySelector(".mrp").textContent =
      product.retailPrice && product.discountedPrice && product.retailPrice > product.discountedPrice
        ? money(product.retailPrice)
        : "";
    card.querySelector(".brand").textContent = product.brand;
    card.addEventListener("click", () => openDetails(product));
    card.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        openDetails(product);
      }
    });
    target.append(card);
  });
}

function renderPanelProducts() {
  const similarFiltered = state.searchResults.filter(productMatchesFilters);
  const similarVisible = state.showAllSimilar
    ? similarFiltered
    : similarFiltered.slice(0, PANEL_PREVIEW_LIMIT);

  elements.panelSimilarStatus.textContent = `${similarFiltered.length} similar products`;
  renderProducts(
    similarVisible,
    elements.panelSimilarGrid,
    "No similar products found. Try a broader search.",
  );

  elements.viewMoreSimilar.hidden = similarFiltered.length <= PANEL_PREVIEW_LIMIT;
  elements.viewMoreSimilar.textContent = state.showAllSimilar ? "Show less" : "View more >>";
}

function applyFilters() {
  const searchFiltered = state.searchResults.filter(productMatchesFilters).slice(0, RESULT_LIMIT);
  const recommendationFiltered = state.recommendationResults.filter(productMatchesFilters).slice(0, 21);
  elements.searchStatusText.textContent = `${searchFiltered.length} results`;
  elements.recommendationStatusText.textContent = state.history.length
    ? `${recommendationFiltered.length} suggestions`
    : "Search something to personalize";
  renderProducts(
    searchFiltered,
    elements.searchGrid,
    "No search results found. Try a broader search or clear the category.",
  );
  renderProducts(
    recommendationFiltered,
    elements.recommendationGrid,
    "Recommendations will appear after you search a few products.",
  );
  renderPanelProducts();
}

function rankMixedIntents(terms, fallbackText, fallbackCategoryBoost = 0.22) {
  const intents = terms
    .map((term) => ({
      term,
      category: predictCategory(term),
      vector: vectorizeTokens(tokenize(term)),
    }))
    .filter((intent) => intent.vector.length);

  if (intents.length > 1) {
    const lanes = intents.map((intent) =>
      state.products
        .map((product, index) => {
          const categoryBoost = intent.category && product.category === intent.category ? 0.12 : 0;
          return {
            ...product,
            score: cosineSimilarity(intent.vector, state.vectors[index]) + categoryBoost,
            matchedIntent: intent.term,
          };
        })
        .filter((product) => product.score > 0)
        .sort((a, b) => b.score - a.score)
        .slice(0, 36),
    );

    const mixed = [];
    const used = new Set();
    for (let rank = 0; rank < 36; rank += 1) {
      lanes.forEach((lane) => {
        const product = lane[rank];
        if (!product || used.has(product.id)) return;
        used.add(product.id);
        mixed.push(product);
      });
    }
    return mixed.slice(0, 140);
  }

  const profile = cleanText(fallbackText);
  const profileVector = vectorizeTokens(tokenize(profile));
  const category = predictCategory(profile);
  return state.products
    .map((product, index) => {
      const categoryBoost = category && product.category === category ? fallbackCategoryBoost : 0;
      const score = cosineSimilarity(profileVector, state.vectors[index]) + categoryBoost;
      return { ...product, score };
    })
    .filter((product) => product.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, 140);
}

function openDetails(product) {
  elements.detailsImage.src = product.image;
  elements.detailsImage.alt = product.name;
  elements.detailsCategory.textContent = product.categoryPath;
  elements.detailsTitle.textContent = product.name;
  elements.detailsPrice.textContent = money(product.discountedPrice || product.retailPrice);
  elements.detailsMrp.textContent =
    product.retailPrice && product.discountedPrice && product.retailPrice > product.discountedPrice
      ? money(product.retailPrice)
      : "";
  elements.detailsBrand.textContent = product.brand;
  elements.detailsRating.textContent = product.rating;
  elements.detailsDescription.textContent =
    product.description || "Product details are available in the specification section.";
  elements.detailsSpecs.textContent = cleanSpecifications(product.specifications);

  // --- UPDATE HISTORY PROFILE ON CLICK ---
  // 1. Format a clean search term from the clicked item
  const clickQuery = `${product.name} ${product.category}`;

  // 2. Push it into your existing history array (keeping the last 20 items limit)
  state.history = [...state.history, clickQuery].slice(-20);
  localStorage.setItem("smartcart-history", JSON.stringify(state.history));

  // 3. Re-calculate history vectors and re-render both history chips & grids
  buildRecommendations();
  renderHistory();
  applyFilters();
  // ---------------------------------------

  elements.detailsPanel.classList.add("is-open");
  elements.detailsPanel.setAttribute("aria-hidden", "false");
}

function buildRecommendations() {
  const profile = cleanText(state.history.join(" "));
  const category = predictHistoryCategory(profile);
  state.recommendationResults = state.history.length
    ? rankMixedIntents(state.history, profile, 0.18)
    : [];
  elements.predictedCategory.textContent = category || "General";
  elements.recommendationTitle.textContent = state.history.length
    ? "Recommended from your search history"
    : "Recommended for you";
}

function searchProducts(rawQuery, saveHistory = true) {
  state.currentQuery = rawQuery.trim();
  state.showAllSimilar = false;
  if (saveHistory && state.currentQuery) {
    addSearchHistory(state.currentQuery);
  }

  const searchTerms = splitSearchTerms(state.currentQuery);
  state.searchResults = state.currentQuery
    ? rankMixedIntents(searchTerms, state.currentQuery, 0.2)
    : state.products
        .slice()
        .sort((a, b) => (b.discountedPrice || 0) - (a.discountedPrice || 0))
        .slice(0, 140);

  if (!state.searchResults.length) {
    state.searchResults = state.products.slice(0, 140);
  }

  elements.searchResultsTitle.textContent = state.currentQuery
    ? `Search results for "${state.currentQuery}"`
    : "Explore products";
  elements.searchPanelTitle.textContent = state.currentQuery
    ? `Results for "${state.currentQuery}"`
    : "Explore products";
  buildRecommendations();
  renderHistory();
  applyFilters();
}

function openSearchPanel() {
  elements.searchPanel.classList.add("is-open");
  elements.searchPanel.setAttribute("aria-hidden", "false");
}

function closeSearchPanel() {
  elements.searchPanel.classList.remove("is-open");
  elements.searchPanel.setAttribute("aria-hidden", "true");
}

function updateSearchUrl(query) {
  const url = new URL(window.location.href);
  if (query) {
    url.searchParams.set("q", query);
  } else {
    url.searchParams.delete("q");
  }
  window.history.pushState({}, "", url);
}

function runSearch(saveHistory = true) {
  if (!state.products.length || !state.vectors.length) {
    elements.searchStatusText.textContent = "Please wait, model is still loading...";
    return;
  }
  elements.categorySearch.value = "";
  elements.categoryFilter.value = "";
  searchProducts(elements.searchInput.value, saveHistory);
  const query = elements.searchInput.value.trim();
  if (query) {
    updateSearchUrl(query);
    openSearchPanel();
  }
}

function bootFilters() {
  state.categories = uniqueSorted(state.products.map((product) => product.category));
  fillCategorySelect();
}

function bootEvents() {
  elements.searchButton.addEventListener("click", () => runSearch(true));
  elements.searchInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") runSearch(true);
  });
  elements.categorySearch.addEventListener("input", () => fillCategorySelect(elements.categorySearch.value));
  elements.categoryFilter.addEventListener("change", applyFilters);
  elements.clearHistory.addEventListener("click", () => {
    state.history = [];
    localStorage.removeItem("smartcart-history");
    renderHistory();
    buildRecommendations();
    applyFilters();
  });
  elements.viewMoreSimilar.addEventListener("click", () => {
    state.showAllSimilar = !state.showAllSimilar;
    renderPanelProducts();
  });
  elements.searchPanel.addEventListener("click", (event) => {
    if (event.target.matches("[data-close-search]")) closeSearchPanel();
  });
  elements.detailsPanel.addEventListener("click", (event) => {
    if (event.target.matches("[data-close-details]")) closeDetails();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      closeDetails();
      closeSearchPanel();
    }
  });
}

async function init() {
  try {
    const response = await fetch(CSV_PATH);
    if (!response.ok) throw new Error(`Dataset request failed: ${response.status}`);

    const text = await response.text();
    const rows = parseCsv(text);
    state.products = hydrateProducts(rows);
    elements.searchStatusText.textContent = "Building recommendation model...";

    buildTfidf(state.products);
    state.categoryModel = buildNaiveBayes(state.products);
    bootFilters();
    bootEvents();

    elements.productCount.textContent = state.products.length.toLocaleString("en-IN");
    elements.searchStatusText.textContent = "Ready";
    elements.searchButton.disabled = false;
    state.searchResults = state.products
      .slice()
      .sort((a, b) => (b.discountedPrice || 0) - (a.discountedPrice || 0))
      .slice(0, 140);
    buildRecommendations();
    renderHistory();
    const initialQuery = new URLSearchParams(window.location.search).get("q") || "";
    if (initialQuery) {
      elements.searchInput.value = initialQuery;
      searchProducts(initialQuery, false);
      openSearchPanel();
    } else {
      applyFilters();
    }
  } catch (error) {
    console.error(error);
    elements.searchStatusText.textContent = "Could not load dataset";
    elements.searchGrid.innerHTML =
      '<div class="empty-state">Dataset loading failed. Start the local server from this folder and refresh.</div>';
  }
}

init();
