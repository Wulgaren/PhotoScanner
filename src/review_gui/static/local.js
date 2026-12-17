// Loaded before the phone site's app.js by review_gui.py. It adds the desktop
// bits the static site relies on a server for: opening the focused photo in
// Photos, saving through /api/save, and dropping reviewed progress when a new
// window arrives. It shares the site's localStorage keys, so keep them in sync
// with app.js (selection, reviewed, lasttapped, aimarks).
(() => {
  "use strict";

  const WINDOW = "1";
  const SELECTION_KEY = "interactivephotoreview.selection.v1";
  const REVIEWED_KEY = "interactivephotoreview.reviewed.v1";
  const LAST_TAPPED_KEY = "interactivephotoreview.lasttapped.v1";
  const AI_KEY = "interactivephotoreview.aimarks.v1";
  const FINGERPRINT_KEY = "photoscanner.local.fingerprint.v1";
  const SAVE_SETTLE_MS = 200;

  let saving = false;

  function isPlainObject(value) {
    return typeof value === "object" && value !== null && !Array.isArray(value);
  }

  function readObject(key) {
    const raw = localStorage.getItem(key);
    if (raw === null) return {};
    const parsed = JSON.parse(raw);
    if (!isPlainObject(parsed)) {
      throw new Error(`${key} is not a JSON object`);
    }
    return parsed;
  }

  async function postJson(url, body) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let payload = null;
    try {
      payload = await response.json();
    } catch (err) {
      payload = null;
    }
    if (!response.ok) {
      const message =
        payload && typeof payload.error === "string"
          ? payload.error
          : `HTTP ${response.status}`;
      throw new Error(message);
    }
    if (!isPlainObject(payload)) {
      throw new Error(`Bad response from ${url}`);
    }
    if (payload.ok === false) {
      throw new Error(
        typeof payload.error === "string" ? payload.error : "Request failed"
      );
    }
    return payload;
  }

  function currentPhotoId() {
    const viewer = document.getElementById("viewer");
    if (viewer && !viewer.classList.contains("hidden")) {
      const img = document.getElementById("viewer-img");
      const src = img ? img.getAttribute("src") : null;
      if (!src) return null;
      const match = /thumbs\/([^/?#]+)\.jpg$/.exec(src);
      return match ? match[1] : null;
    }
    const focused = document.querySelector("#grid [data-id].focused");
    return focused ? focused.dataset.id : null;
  }

  function openInPhotos(uuid) {
    postJson("/api/open", { uuid }).catch((err) => {
      alert(`Could not open in Photos: ${err.message}`);
    });
  }

  function isMarked(photo, selections, aiOn) {
    if (Object.prototype.hasOwnProperty.call(selections, photo.id)) {
      const value = selections[photo.id];
      if (typeof value !== "boolean") {
        throw new Error(`Selection for ${photo.id} is not a boolean`);
      }
      return value;
    }
    return aiOn && Boolean(photo.default_delete);
  }

  async function save() {
    if (saving) return;
    saving = true;
    const button = document.getElementById("save");
    const originalLabel = button ? button.textContent : "Save";
    try {
      await new Promise((resolve) => setTimeout(resolve, SAVE_SETTLE_MS));

      const response = await fetch("data.json", { cache: "no-store" });
      if (!response.ok) throw new Error(`data.json returned ${response.status}`);
      const data = await response.json();
      const photos = Array.isArray(data.photos) ? data.photos : [];

      const reviewedMap = readObject(REVIEWED_KEY);
      const reviewedThrough = reviewedMap[WINDOW];
      if (!Number.isInteger(reviewedThrough) || reviewedThrough < 0) {
        alert("Nothing reviewed yet. Tap a photo to start, then save.");
        return;
      }

      const reviewed = photos.slice(0, reviewedThrough + 1);
      const selections = readObject(SELECTION_KEY);
      const aiOn = localStorage.getItem(AI_KEY) !== "0";
      const markedIds = [];
      for (const photo of reviewed) {
        if (isMarked(photo, selections, aiOn)) markedIds.push(photo.id);
      }
      const kept = reviewed.length - markedIds.length;

      const confirmed = confirm(
        `Add ${markedIds.length} photos to To Delete and keep ${kept}? ` +
          `(photos 1–${reviewed.length})`
      );
      if (!confirmed) return;

      if (button) {
        button.disabled = true;
        button.textContent = "Saving…";
      }

      const ids = reviewed.map((photo) => photo.id);
      await postJson("/api/save", {
        fingerprint: window.PHOTOSCANNER_LOCAL.fingerprint,
        reviewed: ids,
        delete: markedIds,
      });
      location.reload();
    } catch (err) {
      alert(`Save failed: ${err.message}`);
      if (button) {
        button.disabled = false;
        button.textContent = originalLabel;
      }
    } finally {
      saving = false;
    }
  }

  function isTypingTarget(target) {
    if (!target) return false;
    const tag = target.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
    return target.isContentEditable === true;
  }

  function init() {
    const local = window.PHOTOSCANNER_LOCAL;
    if (!local || typeof local.fingerprint !== "string" || !local.fingerprint) {
      throw new Error(
        "window.PHOTOSCANNER_LOCAL.fingerprint is missing; review_gui.py must inject it"
      );
    }
    const fingerprint = local.fingerprint;

    if (localStorage.getItem(FINGERPRINT_KEY) !== fingerprint) {
      const reviewed = readObject(REVIEWED_KEY);
      delete reviewed[WINDOW];
      localStorage.setItem(REVIEWED_KEY, JSON.stringify(reviewed));

      const lastTapped = readObject(LAST_TAPPED_KEY);
      delete lastTapped[WINDOW];
      localStorage.setItem(LAST_TAPPED_KEY, JSON.stringify(lastTapped));

      localStorage.setItem(FINGERPRINT_KEY, fingerprint);
    }

    const syncButton = document.getElementById("sync-button");
    if (syncButton) syncButton.style.display = "none";

    const saveButton = document.getElementById("save");
    if (saveButton) {
      saveButton.addEventListener(
        "click",
        (event) => {
          event.preventDefault();
          event.stopImmediatePropagation();
          save();
        },
        { capture: true }
      );
    }

    // Registered before app.js's keydown handler, so it runs first.
    document.addEventListener("keydown", (event) => {
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (isTypingTarget(event.target)) return;

      if (event.key === "o" || event.key === "O") {
        const uuid = currentPhotoId();
        if (!uuid) return;
        event.preventDefault();
        openInPhotos(uuid);
        return;
      }

      if (event.key === "S" && event.shiftKey) {
        event.preventDefault();
        event.stopImmediatePropagation();
        save();
      }
    });
  }

  init();
})();
