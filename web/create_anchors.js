// Create Anchors tile UI: one card per seam anchor (from the segment plan), each with
// Record-microphone / Load-file / Listen buttons that collapse to Clear once a fragment
// is set, a Clear-all on top, and pages of 64. Fragments are uploaded to the pack's
// server route (ComfyUI/input/ace_anchors) so they persist; the mapping lives in the
// node's hidden "supplied" widget (travels with the workflow) and is mirrored to
// localStorage (survives a page refresh). Key/time/tempo come from the segments.

const { app } = window.comfyAPI.app;
const { api } = window.comfyAPI.api;

const PAGE_SIZE = 16;  // 4x4 tiles per page; more anchors -> more pages
const STYLE_ID = "ace-anchors-style";
const LS_NS = "aceAnchorsCache";
// Latest node outputs pushed by the frontend's onNodeOutputsUpdated hook, so the tile UI can
// read a wired input's resolved value (e.g. the Segment Planner's segments) client-side.
let capturedOutputs = {};

function injectStyle() {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
    .aa { display: flex; flex-direction: column; gap: 6px; padding: 6px; box-sizing: border-box;
      width: 100%; max-width: 100%; min-width: 0; overflow: hidden;
      background: #16161a; border-radius: 6px; font-family: system-ui, sans-serif; }
    .aa-top { display: flex; align-items: center; gap: 6px; }
    .aa-top .aa-title { font: 12px system-ui; color: #c9d1e0; font-weight: 600; margin-right: auto; }
    .aa-top button { background: #2a2a31; color: #e6e6e6; border: 1px solid #3a3a44; border-radius: 4px;
      font: 11px system-ui; cursor: pointer; padding: 3px 8px; }
    .aa-top button:hover { background: #34343d; }
    .aa-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; width: 100%; min-width: 0; }
    .aa-card { display: flex; flex-direction: column; gap: 4px; background: #1b1b21; border: 1px solid #2c2c34;
      border-radius: 5px; padding: 5px; min-width: 0; }
    .aa-card.aa-set { border-color: #2f6fd6; }
    .aa-card.aa-rec { border-color: #d6524f; }
    .aa-head { display: flex; align-items: baseline; gap: 6px; }
    .aa-head .aa-key { font: 11px system-ui; color: #e6e6e6; font-weight: 600; }
    .aa-head .aa-time { font: 9px system-ui; color: #8d95a6; margin-left: auto; white-space: nowrap; }
    .aa-sub { font: 9px system-ui; color: #8d95a6; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .aa-row { display: flex; gap: 4px; }
    .aa-row button { flex: 1; background: #2a2a31; color: #e6e6e6; border: 1px solid #3a3a44; border-radius: 4px;
      font: 10px system-ui; cursor: pointer; padding: 3px 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .aa-row button:hover { background: #34343d; }
    .aa-row button:disabled { opacity: 0.4; cursor: default; }
    .aa-row button.aa-clear { background: #3a2a2a; border-color: #5a3a3a; color: #f0baba; }
    .aa-row button.aa-recbtn { background: #d6524f; border-color: #d6524f; color: #fff; }
    .aa-file { font: 9px system-ui; color: #7fb2ff; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .aa-pager { display: flex; align-items: center; gap: 6px; justify-content: center; }
    .aa-pager button { background: #2a2a31; color: #e6e6e6; border: 1px solid #3a3a44; border-radius: 4px;
      font: 11px system-ui; cursor: pointer; padding: 2px 10px; }
    .aa-pager span { font: 10px system-ui; color: #8d95a6; }
    .aa-hint { color: #e0b34c; font: 10px system-ui; padding: 2px 4px; }
    .aa-toast { position: fixed; bottom: 24px; left: 50%; transform: translateX(-50%); z-index: 10060;
      background: #2b3140; color: #fff; border: 1px solid #4a5568; border-radius: 8px; padding: 8px 16px;
      font: 13px system-ui; }
  `;
  document.head.append(style);
}

function toast(text) {
  const t = document.createElement("div");
  t.className = "aa-toast";
  t.textContent = text;
  document.body.append(t);
  setTimeout(() => t.remove(), 2200);
}

// ---- segments -> anchors ----------------------------------------------------
// Tolerant parse of 'end;bpm;[keyscale;][tension;]caption' lines (same format the
// Accompaniment/Segment Planner nodes use). Returns [{start,end,bpm,keyscale,caption}].
function isKeyscale(text) {
  return /^(?:[A-G](?:#|b)?\s+)?(?:minor|major|dorian|mixolydian|lydian|phrygian|aeolian|ionian|locrian)(?:\s+(?:harmonic|melodic))?$|^[A-G](?:#|b)?m$/i.test((text || "").trim());
}
function parseSegments(text) {
  // Strip <think> reasoning blocks (LLM planner output), like the backend parse_segments.
  let t = text || "";
  const lower = t.toLowerCase();
  if (lower.includes("<think>")) {
    const close = lower.indexOf("</think>");
    t = close >= 0 ? t.slice(close + "</think>".length) : "";
  }
  const entries = [];
  for (const raw of t.split("\n")) {
    const line = raw.trim();
    if (!line || line.startsWith("#") || line.startsWith("%")) continue;
    const parts = line.split(";").map((p) => p.trim());
    if (parts.length < 2) continue;
    let endText = parts[0].replace(/[–—]/g, "-");
    if (endText.includes("-")) endText = endText.split("-").pop();
    const end = parseFloat((endText.match(/\d+(\.\d+)?/) || [])[0]);
    const bpm = parseFloat((parts[1].match(/\d+(\.\d+)?/) || [])[0]);
    if (!isFinite(end) || !isFinite(bpm) || end <= 0) continue;
    let keyscale = null;
    let caption;
    if (parts.length >= 4 && isKeyscale(parts[2])) {
      keyscale = parts[2];
      caption = parts.slice(3).join("; ").trim();
    } else {
      caption = parts.slice(2).join("; ").trim();
    }
    entries.push({ end, bpm, keyscale, caption });
  }
  // De-dup by end (last occurrence wins) and sort by end, like the backend — so a few
  // out-of-order or duplicated LLM lines still yield the right tile count.
  const byEnd = new Map();
  for (const e of entries) byEnd.set(e.end, e);
  const rows = [...byEnd.values()].sort((a, b) => a.end - b.end);
  let prevEnd = 0;
  for (const e of rows) { e.start = prevEnd; prevEnd = e.end; }
  return rows;
}

// Anchor list: '2'..'N' (each opens segment i at its start) + 'end' (closing).
function buildAnchors(segments) {
  const anchors = [];
  for (let i = 1; i < segments.length; i++) {
    const s = segments[i];
    anchors.push({ key: String(i + 1), start: s.start, end: s.end, bpm: s.bpm, keyscale: s.keyscale, caption: s.caption });
  }
  const last = segments[segments.length - 1];
  if (last) anchors.push({ key: "end", start: last.end, end: last.end, bpm: last.bpm, keyscale: last.keyscale, caption: last.caption, closing: true });
  return anchors;
}

function fmtTime(t) { return `${t.toFixed(1)}s`; }

// ---- cache (hidden supplied widget + localStorage mirror) -------------------
function readSupplied(widget) {
  const cache = {};
  for (const line of (widget?.value || "").replace(/;/g, "\n").split("\n")) {
    const s = line.trim();
    if (!s || !s.includes(":")) continue;
    const i = s.indexOf(":");
    const key = s.slice(0, i).trim();
    const name = s.slice(i + 1).trim();
    if (key && name) cache[key] = name;
  }
  return cache;
}
function writeSupplied(widget, cache) {
  if (!widget) return;
  widget.value = Object.entries(cache).map(([k, v]) => `${k}:${v}`).join(";");
  widget.callback?.(widget.value);
}
const lsKey = (id) => `${LS_NS}:${id}`;
function loadLs(id) { try { return JSON.parse(localStorage.getItem(lsKey(id)) || "{}"); } catch { return {}; } }
function saveLs(id, cache) { try { localStorage.setItem(lsKey(id), JSON.stringify(cache)); } catch { /* page-only */ } }

function extFromMime(mime) {
  if (/ogg/i.test(mime)) return ".ogg";
  if (/mp4|aac|m4a/i.test(mime)) return ".m4a";
  if (/wav/i.test(mime)) return ".wav";
  return ".webm";
}
function extFromName(name) {
  const m = /\.(wav|webm|ogg|mp3|m4a|flac|aac|opus)$/i.exec(name || "");
  return m ? "." + m[1].toLowerCase() : ".webm";
}

app.registerExtension({
  name: "AceMusicFlash.CreateAnchors",
  // The frontend pushes every node's latest outputs here after a run; keep them so the tile
  // UI can read a wired segments input (the Segment Planner's output) without running anything.
  async onNodeOutputsUpdated(nodeOutputs) {
    capturedOutputs = nodeOutputs || {};
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "AceFlashCreateAnchors") return;
    injectStyle();
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      const node = this;

      const supplied = this.widgets?.find((w) => w.name === "supplied");
      const segmentsWidget = this.widgets?.find((w) => w.name === "segments_text")
        || this.widgets?.find((w) => w.name === "segments");
      const modeWidget = this.widgets?.find((w) => w.name === "mode");
      // The tile UI owns fragment input; hide the cache widget it drives, plus the internal
      // load/generate mode widget (updateMode keeps it in sync with the anchors output link).
      for (const name of ["supplied", "mode"]) {
        const w = this.widgets?.find((x) => x.name === name);
        if (w) { w.hidden = true; w.computeSize = () => [0, -4]; }
      }

      // The node builds real anchors (SheetSage2 + LM) only when its `anchors` output is wired
      // into a generator; with the output disconnected, running the node just loads/parses the
      // segments (no models). `mode` is a hidden widget input so ComfyUI's cache keys on it.
      const updateMode = () => {
        if (!modeWidget) return;
        const linked = (node.outputs?.[0]?.links?.length ?? 0) > 0;
        const val = linked ? "generate" : "load";
        if (modeWidget.value !== val) {
          modeWidget.value = val;
          modeWidget.callback?.(val);
          node.setDirtyCanvas?.(true, true);
        }
      };

      let cache = readSupplied(supplied);
      if (Object.keys(cache).length === 0) cache = loadLs(node.id); // page-refresh fallback
      let anchors = [];
      let page = 0;
      let recordingKey = null;
      let mediaRecorder = null;
      let audio = null;

      const persist = () => { writeSupplied(supplied, cache); saveLs(node.id, cache); node.setDirtyCanvas?.(true, true); };

      const stopAudio = () => { if (audio) { audio.onended = null; audio.pause(); audio = null; } };

      const stopRecording = () => {
        if (mediaRecorder && mediaRecorder.state !== "inactive") { try { mediaRecorder.stop(); } catch { /* already stopped */ } }
      };

      const uploadBlob = async (blob, key, ext) => {
        const name = `anchor_${key === "end" ? "end" : key}_${Date.now()}${ext}`;
        try {
          const res = await api.fetchApi("/ace_music_flash/anchor_upload?name=" + encodeURIComponent(name), { method: "POST", body: blob });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
          cache[key] = data.name;
          persist();
          render();
          toast(`Anchor ${key}: fragment saved`);
        } catch (err) {
          console.warn("Create Anchors upload:", err);
          toast(`Upload failed: ${err.message || err}`);
        }
      };

      const startRecording = async (key) => {
        if (recordingKey === key) { stopRecording(); return; }
        stopRecording();
        let stream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        } catch (err) {
          toast("Microphone access denied or unavailable");
          return;
        }
        // stream/chunks/recorder are per-session (closures) so switching recordings
        // never leaks one session's audio or state into another.
        let chunks = [];
        let recorder;
        try {
          recorder = new MediaRecorder(stream); // default codec (webm/opus) — decodes via ffmpeg/av
        } catch (err) {
          stream.getTracks().forEach((t) => t.stop());
          toast(`Recording not supported: ${err.message || err}`);
          return;
        }
        recorder.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
        recorder.onstop = async () => {
          stream.getTracks().forEach((t) => t.stop());
          if (recordingKey === key) recordingKey = null;
          const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
          render();
          if (blob.size) await uploadBlob(blob, key, extFromMime(recorder.mimeType));
        };
        mediaRecorder = recorder;
        recordingKey = key;
        recorder.start();
        render();
        toast(`Recording anchor ${key} — press Stop when done`);
      };

      const listen = async (key, bpm) => {
        const name = cache[key];
        if (!name) return;
        stopAudio();
        const barsWidget = node.widgets?.find((w) => w.name === "bars");
        const bars = barsWidget?.value ?? 2;
        try {
          const res = await api.fetchApi("/ace_music_flash/anchor_synth", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name, bpm, bars }),
          });
          if (!res.ok) { const d = await res.json().catch(() => ({})); throw new Error(d.error || `HTTP ${res.status}`); }
          const url = URL.createObjectURL(await res.blob());
          audio = new Audio(url);
          audio.onended = () => { URL.revokeObjectURL(url); audio = null; render(); };
          await audio.play();
          render();
        } catch (err) {
          console.warn("Create Anchors synth:", err);
          toast(`Synth failed: ${err.message || err}`);
        }
      };

      const picker = document.createElement("input");
      picker.type = "file";
      picker.accept = "audio/*,.wav,.webm,.ogg,.mp3,.m4a,.flac";
      picker.style.display = "none";
      let targetKey = null;
      picker.onchange = () => {
        const file = picker.files?.[0];
        picker.value = "";
        if (file && targetKey != null) uploadBlob(file, targetKey, extFromName(file.name));
      };

      // ---- DOM ----
      const root = document.createElement("div");
      root.className = "aa";
      const top = document.createElement("div");
      top.className = "aa-top";
      const title = document.createElement("div");
      title.className = "aa-title";
      title.textContent = "Seam anchors";
      const refreshBtn = document.createElement("button");
      refreshBtn.textContent = "⟳ Segments";
      refreshBtn.title = "Parse the node's Segments text field (or a wired segments input) and rebuild the anchor tiles";
      refreshBtn.onclick = () => {
        const wired = wiredText();
        if (wired.trim()) setSegmentsText(wired);
        rebuild();
        const text = segmentsText();
        const count = parseSegments(text).length;
        console.log("[CreateAnchors] ⟳ Segments:", {
          wiredLink: Boolean(linkedInputName()),
          fromWired: wired.trim() !== "",
          fromText: text.trim() !== "",
          parsed: count,
        });
        toast(count
          ? `⟳ ${count} segments -> ${anchors.length} anchors`
          : linkedInputName()
            ? "No segments yet — the connected node hasn't produced text yet (run the workflow once), or fill the Segments field"
            : "No segments found — fill the node's Segments text field (or wire its input), then press ⟳ Segments");
      };
      const clearAllBtn = document.createElement("button");
      clearAllBtn.textContent = "✕ Clear all";
      clearAllBtn.title = "Drop every fragment (files stay on disk; only the anchors reset)";
      clearAllBtn.onclick = () => { stopAudio(); stopRecording(); cache = {}; persist(); render(); toast("All anchors cleared"); };
      top.append(title, refreshBtn, clearAllBtn);

      const hint = document.createElement("div");
      hint.className = "aa-hint";
      hint.hidden = true;
      const grid = document.createElement("div");
      grid.className = "aa-grid";
      const pager = document.createElement("div");
      pager.className = "aa-pager";
      root.append(top, hint, grid, pager);

      // Pull a scalar string out of any wrapper the frontend uses for output values:
      // raw string, [string], {text: string}, or named-output maps {segments: [string]}.
      const scalarText = (val) => {
        if (typeof val === "string") return val;
        if (Array.isArray(val)) {
          for (const item of val) {
            const s = scalarText(item);
            if (s) return s;
          }
          return "";
        }
        if (val && typeof val === "object") {
          for (const key of ["text", "string", "value", "prompt", "segments", "content", "result", "strings"]) {
            if (key in val) {
              const s = scalarText(val[key]);
              if (s) return s;
            }
          }
          for (const v of Object.values(val)) {
            const s = scalarText(v);
            if (s) return s;
          }
        }
        return "";
      };

      // Pull the wired output slot's text out of a node's stored output object.
      const outputText = (out, origin = null, slot = null) => {
        if (!out) return "";
        if (typeof out === "string") return out;
        if (Array.isArray(out)) {
          if (slot != null && typeof out[slot] === "string") return out[slot];
          if (slot != null && out[slot] != null) {
            const slotText = scalarText(out[slot]);
            if (slotText) return slotText;
          }
          return scalarText(out);
        }
        if (typeof out === "object") {
          const names = [];
          const info = origin?.outputs?.[slot];
          if (info?.name) names.push(info.name);
          if (info?.localized_name) names.push(info.localized_name);
          if (slot != null && String(slot) in out) names.push(String(slot));
          names.push("result", "segments", "text", "string", "value", "output");
          for (const key of names) {
            if (key in out) {
              const s = scalarText(out[key]);
              if (s) return s;
            }
          }
          return scalarText(out);
        }
        return "";
      };

      const readWidgetValue = (w) => {
        const v = w?.value;
        if (typeof v === "string") return v;
        if (v && typeof v.text === "string") return v.text;
        return "";
      };

      // The segments in the node's standard multiline widget (`segments_text`; fallback to
      // the old `segments` name). Looked up dynamically so it works even if the widget
      // was not present when the node was created.
      const fieldText = () => {
        const w = node.widgets?.find((x) => x.name === "segments_text")
          || node.widgets?.find((x) => x.name === "segments");
        return readWidgetValue(w);
      };

      // The `segments` input socket, or `segments_text` if its widget was converted to an
      // input. If both are linked the optional `segments` socket wins (as in the backend).
      const linkedInputName = () => {
        for (const name of ["segments", "segments_text"]) {
          const input = node.inputs?.find((i) => i.name === name);
          if (input && input.link != null) return name;
        }
        return null;
      };
      const linkById = (id) => {
        const links = node.graph?.links;
        if (!links) return null;
        return typeof links.get === "function" ? links.get(id) : links[id];
      };
      const nodeById = (id) => {
        const g = node.graph;
        if (!g) return null;
        return g.getNodeById?.(id)
          || g._nodes_by_id?.[id]
          || g._nodes?.find((n) => String(n.id) === String(id))
          || null;
      };

      // Current text of a constant-string source node (PrimitiveString,
      // PrimitiveStringMultiline, StringConstant, easy string, ...). These primitive
      // nodes get no `executed` event with their value: it stays in the widget until the
      // prompt is queued, so read it straight from the source node. Returns null when
      // the node is not a simple constant-string source (an empty string is a valid value).
      const constantSourceText = (origin) => {
        if (!origin) return null;
        if ((origin.inputs || []).some((i) => i && i.link != null)) return null;
        const outs = origin.outputs || [];
        if (outs.length !== 1 || !/STRING/i.test(String(outs[0]?.type || ""))) return null;
        const candidates = (origin.widgets || [])
          .filter((w) => typeof w?.value === "string")
          .map((w) => ({ name: w.name, value: w.value }));
        if (!candidates.length) return null;
        for (const name of ["value", "string", "text", "segments", "content", "prompt"]) {
          const hit = candidates.find((c) => c.name === name);
          if (hit) return hit.value;
        }
        return candidates.length === 1 ? candidates[0].value : null;
      };

      // Resolve the text arriving at a link, walking Reroute nodes and handling all the
      // stores/shapes the frontend keeps previous outputs in.
      const linkText = (link, depth = 0) => {
        if (!link || depth > 8) return "";
        const origin = nodeById(link.origin_id);
        if (!origin) return "";
        const slot = link.origin_slot ?? 0;
        if (origin.type === "Reroute" || origin.comfyClass === "Reroute") {
          const up = origin.inputs?.find((i) => i && i.link != null)?.link;
          return up == null ? "" : linkText(linkById(up), depth + 1);
        }
        // Primitive text nodes keep their live value in the widget, so it is authoritative
        // (and may be newer than a stored output from an earlier run/reused node id).
        const constant = constantSourceText(origin);
        if (constant !== null) return constant;
        for (const store of [app.nodeOutputs, app.nodeOutputsData, capturedOutputs]) {
          if (!store) continue;
          const entry = store[origin.id] ?? store[String(origin.id)];
          if (entry === undefined) continue;
          const text = outputText(entry, origin, slot);
          if (text && text.trim()) return text;
        }
        const direct = scalarText(origin.outputs?.[slot]?.value);
        if (direct.trim()) return direct;
        return "";
      };

      // The latest output of the node wired into `segments` (e.g. a text primitive or
      // the Segment Planner's plan, once it has run and its output is stored).
      const wiredText = () => {
        const name = linkedInputName();
        if (!name || !node.graph) return "";
        const input = node.inputs?.find((i) => i.name === name);
        return linkText(linkById(input.link));
      };

      const setSegmentsText = (text) => {
        const value = typeof text === "string" ? text : String(text ?? "");
        if (segmentsWidget && segmentsWidget.value !== value) segmentsWidget.value = value;
        node.setDirtyCanvas?.(true, true);
      };
      const inputLinked = () => Boolean(linkedInputName());
      // Read the standard multiline `segments` widget value; if it is linked, prefer the
      // resolved wired value. The field stays the fallback when a connected compute node
      // has not produced its output in this page session yet.
      const segmentsText = () => {
        if (inputLinked()) {
          const wired = wiredText();
          if (wired.trim()) return wired;
        }
        const field = fieldText();
        if (field && field.trim()) return field;
        return wiredText();
      };

      function render() {
        grid.replaceChildren();
        const totalPages = Math.max(1, Math.ceil(anchors.length / PAGE_SIZE));
        if (page >= totalPages) page = totalPages - 1;
        const slice = anchors.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
        for (const a of slice) {
          const filled = Boolean(cache[a.key]);
          const rec = recordingKey === a.key;
          const card = document.createElement("div");
          card.className = "aa-card" + (filled ? " aa-set" : "") + (rec ? " aa-rec" : "");
          const head = document.createElement("div");
          head.className = "aa-head";
          const keyEl = document.createElement("span");
          keyEl.className = "aa-key";
          keyEl.textContent = a.closing ? "Anchor · end" : `Anchor ${a.key}`;
          const timeEl = document.createElement("span");
          timeEl.className = "aa-time";
          timeEl.textContent = a.closing ? fmtTime(a.end) : `${fmtTime(a.start)}–${fmtTime(a.end)}`;
          head.append(keyEl, timeEl);
          const sub = document.createElement("div");
          sub.className = "aa-sub";
          const bits = [`${a.bpm} bpm`];
          if (a.keyscale) bits.push(a.keyscale);
          if (a.caption) bits.push(a.caption);
          sub.textContent = bits.join(" · ");
          sub.title = sub.textContent;
          const row = document.createElement("div");
          row.className = "aa-row";
          if (filled || rec) {
            const clearBtn = document.createElement("button");
            clearBtn.className = "aa-clear";
            clearBtn.textContent = rec ? "■ Stop" : "✕ Clear";
            clearBtn.title = rec ? "Stop recording" : "Remove this fragment and record/load a new one";
            clearBtn.onclick = () => { if (rec) stopRecording(); else { delete cache[a.key]; persist(); render(); } };
            row.append(clearBtn);
          } else {
            const recBtn = document.createElement("button");
            recBtn.textContent = "🎤 Record";
            recBtn.title = "Hum/play into the microphone for this transition";
            recBtn.onclick = () => startRecording(a.key);
            const loadBtn = document.createElement("button");
            loadBtn.textContent = "📁 Load";
            loadBtn.title = "Load an audio clip from this computer";
            loadBtn.onclick = () => { targetKey = a.key; picker.click(); };
            row.append(recBtn, loadBtn);
          }
          const listenBtn = document.createElement("button");
          listenBtn.textContent = "▶ Listen";
          listenBtn.title = filled ? "Generate this anchor mechanically (SheetSage2 + ABC synth, no model) and play it" : "Nothing recorded yet";
          listenBtn.disabled = !filled;
          listenBtn.onclick = () => listen(a.key, a.bpm);
          row.append(listenBtn);
          card.append(head, sub, row);
          if (filled) {
            const file = document.createElement("div");
            file.className = "aa-file";
            file.textContent = cache[a.key].split("/").pop();
            file.title = cache[a.key];
            card.append(file);
          }
          grid.append(card);
        }
        // pager
        pager.replaceChildren();
        if (totalPages > 1) {
          const prev = document.createElement("button");
          prev.textContent = "‹";
          prev.disabled = page === 0;
          prev.onclick = () => { page--; render(); };
          const next = document.createElement("button");
          next.textContent = "›";
          next.disabled = page >= totalPages - 1;
          next.onclick = () => { page++; render(); };
          const info = document.createElement("span");
          info.textContent = `page ${page + 1} / ${totalPages} (${anchors.length} anchors)`;
          pager.append(prev, info, next);
        }
        const filledCount = anchors.filter((a) => cache[a.key]).length;
        title.textContent = `Seam anchors · ${filledCount}/${anchors.length} filled`;
      }

      function rebuild() {
        const text = segmentsText();
        const segments = parseSegments(text);
        anchors = buildAnchors(segments);
        // Drop fragment mappings for anchors that no longer exist in the plan;
        // the backend rejects supplied keys outside the current segment list.
        const validKeys = new Set(anchors.map((a) => a.key));
        let pruned = false;
        for (const key of Object.keys(cache)) {
          if (!validKeys.has(key)) { delete cache[key]; pruned = true; }
        }
        if (pruned) persist();
        if (!anchors.length) {
          hint.hidden = false;
          hint.textContent = "No segments yet — paste the segment lines in the field above, then press ⟳ Segments.";
        } else {
          hint.hidden = true;
        }
        render();
      }

      root.append(picker);
      const dom = this.addDOMWidget("anchors_grid", "div", root, { serialize: false, getMinHeight: () => 200 });
      dom.serialize = false;
      if (!this.size || this.size[0] < 420 || this.size[1] < 260) {
        this.setSize([Math.max(this.size?.[0] ?? 0, 440), Math.max(this.size?.[1] ?? 0, 280)]);
      }

      // Rebuild the anchor tiles from the standard multiline `segments` widget.
      if (segmentsWidget) {
        const orig = segmentsWidget.callback;
        segmentsWidget.callback = function (value) {
          orig?.(value);
          rebuild();
        };
      }
      const onConfigure = this.onConfigure;
      this.onConfigure = function () {
        onConfigure?.apply(this, arguments);
        updateMode();
        cache = readSupplied(supplied);
        if (Object.keys(cache).length === 0) cache = loadLs(node.id);
        rebuild();
      };
      // Keep `mode` in sync with the anchors output connection: connected -> generate the real
      // anchors; disconnected -> the run button only loads/parses the segments (no models).
      const onConnectionsChange = this.onConnectionsChange;
      this.onConnectionsChange = function (type, slot, isConnected, link, slotInfo) {
        onConnectionsChange?.apply(this, arguments);
        updateMode();
        // Connecting or disconnecting segments should immediately refresh the tiles
        // instead of waiting for ⟳ Segments (same result as pressing it).
        const isInput = type === (window.LiteGraph?.INPUT ?? 1);
        const changed = slotInfo?.name;
        if (isInput && (changed === "segments" || changed === "segments_text")) {
          try {
            const wired = wiredText();
            if (wired.trim()) setSegmentsText(wired);
            rebuild();
          } catch (err) {
            console.warn("Create Anchors: rebuild on connection:", err);
          }
        }
      };
      // After the node runs, use the resolved segments/anchors returned in its UI
      // output: a wired Segment Planner input arrives here even though the
      // planner is not an output node.
      const onExecuted = this.onExecuted;
      this.onExecuted = function (output) {
        onExecuted?.apply(this, arguments);
        const resolved = output && output.segments !== undefined ? outputText(output.segments) : "";
        if (resolved.trim()) setSegmentsText(resolved);
        rebuild();
      };
      const onRemoved = this.onRemoved;
      this.onRemoved = function () {
        onRemoved?.apply(this, arguments);
        stopAudio();
        stopRecording();
      };

      updateMode();
      rebuild();
      return r;
    };
  },
});