const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

let currentMode = "hybrid";
let alpha = 0.5;

// mode buttons
$$(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
        $$(".mode-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentMode = btn.dataset.mode;

        const alphaSection = $("#alpha-section");
        alphaSection.style.display = currentMode === "hybrid" ? "block" : "none";
    });
});

// alpha slider
const slider = $("#alpha-slider");
const alphaDisplay = $("#alpha-value");
slider.addEventListener("input", () => {
    alpha = parseFloat(slider.value);
    alphaDisplay.textContent = alpha.toFixed(2);
});

// search
const searchInput = $("#search-input");
const searchBtn = $("#search-btn");
const resultsDiv = $("#results");
const resultsInfo = $("#results-info");

searchBtn.addEventListener("click", doSearch);
searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") doSearch();
});

async function doSearch() {
    const query = searchInput.value.trim();
    if (!query) return;

    resultsDiv.innerHTML = '<div class="loading"><div class="spinner"></div></div>';
    resultsInfo.style.display = "none";

    try {
        const resp = await fetch("/api/search", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                query,
                mode: currentMode,
                alpha,
                limit: 10,
            }),
        });
        const data = await resp.json();

        if (!resp.ok) {
            resultsDiv.innerHTML = `<div class="empty-state"><p>Error: ${data.detail || "Search failed"}</p></div>`;
            return;
        }

        renderResults(data, query);
    } catch (err) {
        resultsDiv.innerHTML = `<div class="empty-state"><p>Error: ${err.message}</p></div>`;
    }
}

function renderResults(data, query) {
    resultsInfo.style.display = "block";
    resultsInfo.textContent = `${data.total} results in ${data.latency_ms}ms — mode: ${data.mode}, alpha: ${data.alpha}`;

    if (!data.results.length) {
        resultsDiv.innerHTML = '<div class="empty-state"><p>No results found</p></div>';
        return;
    }

    resultsDiv.innerHTML = data.results
        .map((r, i) => {
            const highlighted = highlightMatch(r.content, query);
            const truncated = highlighted.length > 400 ? highlighted.substring(0, 400) + "..." : highlighted;

            return `
                <div class="result-card">
                    <div class="result-header">
                        <span class="result-source">${r.source || "unknown"}</span>
                        <span class="result-score">${r.score.toFixed(4)}</span>
                    </div>
                    <div class="result-content">${truncated}</div>
                    <div class="result-meta">
                        <span class="result-badge">${r.search_type}</span>
                        <span>chunk #${r.chunk_index}</span>
                        ${r.semantic_score ? `<span>sem: ${r.semantic_score.toFixed(3)}</span>` : ""}
                        ${r.keyword_score ? `<span>kw: ${r.keyword_score.toFixed(3)}</span>` : ""}
                    </div>
                </div>
            `;
        })
        .join("");
}

function highlightMatch(text, query) {
    if (!query) return escapeHtml(text);
    const escaped = escapeHtml(text);
    const words = query.split(/\s+/).filter((w) => w.length > 2);
    if (!words.length) return escaped;

    const pattern = new RegExp(`(${words.map(escapeRegex).join("|")})`, "gi");
    return escaped.replace(pattern, "<mark>$1</mark>");
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

function escapeRegex(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

// file upload
const uploadZone = $("#upload-zone");
const fileInput = $("#file-input");

uploadZone.addEventListener("click", () => fileInput.click());
uploadZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = "var(--accent)";
});
uploadZone.addEventListener("dragleave", () => {
    uploadZone.style.borderColor = "";
});
uploadZone.addEventListener("drop", (e) => {
    e.preventDefault();
    uploadZone.style.borderColor = "";
    if (e.dataTransfer.files.length) uploadFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
    if (fileInput.files.length) uploadFile(fileInput.files[0]);
});

async function uploadFile(file) {
    const form = new FormData();
    form.append("file", file);

    uploadZone.querySelector("p").textContent = "Uploading...";

    try {
        const resp = await fetch("/api/documents/upload", { method: "POST", body: form });
        const data = await resp.json();

        if (resp.ok) {
            showToast(`Indexed "${file.name}" — ${data.chunks} chunks in ${data.latency_ms}ms`, "success");
            loadIndexInfo();
        } else {
            showToast(`Upload failed: ${data.detail}`, "error");
        }
    } catch (err) {
        showToast(`Upload error: ${err.message}`, "error");
    }

    uploadZone.querySelector("p").textContent = "Drop files here or click";
}

// toast
function showToast(msg, type = "success") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = msg;
    document.body.appendChild(toast);
    setTimeout(() => toast.remove(), 4000);
}

// index info
async function loadIndexInfo() {
    const infoDiv = $("#index-info");
    try {
        const resp = await fetch("/health");
        const data = await resp.json();
        infoDiv.innerHTML = `
            Status: <strong>${data.status}</strong><br>
            Weaviate: ${data.weaviate_connected ? "connected" : "offline"}<br>
            Model: ${data.embedding_model.split("/").pop()}<br>
            Indexed: ${data.documents_indexed} chunks
        `;
    } catch {
        infoDiv.textContent = "Could not load info";
    }
}

loadIndexInfo();
