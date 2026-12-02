/* doc-rag Lens — Interactive Knowledge Graph & File Content Reader */
(() => {
  "use strict";

  const TYPE_COLORS = {
    DOCUMENT: "#38bdf8",
    TECH: "#a78bfa",
    ORG: "#fb923c",
    PERSON: "#34d399",
    PRODUCT: "#f472b6",
    METRIC: "#facc15",
    LOCATION: "#2dd4bf",
    SECTION: "#60a5fa",
    CONCEPT: "#c084fc",
  };

  const COMMUNITY_PALETTE = [
    "#38bdf8", "#a78bfa", "#34d399", "#fb923c", "#f472b6",
    "#facc15", "#2dd4bf", "#60a5fa", "#fb7185", "#4ade80",
    "#818cf8", "#f59e0b", "#22d3ee", "#e879f9", "#a3e635",
  ];

  const state = {
    meta: null,
    rawGraph: { nodes: [], edges: [], communities: [], documents: [] },
    documentsList: [],
    architecture: null,

    // Active view
    view: "galaxy", // galaxy | explore | architecture | search

    // Galaxy display settings
    layout: "galaxy", // galaxy | platforms
    colorMode: "type", // type | community | hotspot | document
    showDocs: true,
    showPulses: true,
    showLabels: true,
    crossDocOnly: false,
    docFilter: "",
    relFilter: "",
    hiddenTypes: new Set(),

    // Graph runtime structures
    visibleNodes: [],
    visibleEdges: [],
    nodeById: new Map(),
    platforms: [], // computed document platform boxes in 'platforms' mode

    // Camera
    cam: { x: 0, y: 0, zoom: 1 },
    canvasW: 800,
    canvasH: 600,
    dpr: window.devicePixelRatio || 1,

    // Interaction
    hoveredNode: null,
    hoveredEdge: null,
    selectedNodeId: null,
    selectedEdgeId: null,
    draggingNode: null,
    panning: false,
    dragMoved: false,
    pointerDownPos: { x: 0, y: 0 },
    lastPointer: { x: 0, y: 0 },

    // Ego focus
    egoFocus: false,
    egoHops: 1,
    egoDir: "both",
    egoNodeIds: null, // Set<string> | null
    egoEdgeIds: null, // Set<string> | null
    searchHighlightNodeIds: null, // Set<string> | null

    // Force simulation
    simAlpha: 0,

    // Explore / Reader state
    activeDocId: null,
    activeDocData: null, // active metadata/graph context (original or converted)
    activeOriginalData: null, // payload from /api/documents/{id}/original
    activeConvertedData: null, // lazy payload from /api/documents/{id}/content
    readerMode: "original", // original | converted
    convertedSubMode: "source", // source | markdown
    origTextSubMode: "lines", // lines | preview | table
    origSlideMode: "all", // all | single
    origPdfPage: 1,
    origActiveSheetIdx: 0,
    origActiveSlideNum: 1,
    origImageActualSize: false,
    pdfRenderedKey: null,
    readerRightTab: "entities", // entities | relations | chunks
    highlightChunkId: null,
    highlightStartLine: null,
    highlightEndLine: null,
    highlightEntityName: null,
    highlightOccurrences: [], // [{doc_id, chunk_id, start_line, end_line, file_name, position_label}]
    highlightOccIdx: 0,
  };

  // ==================== HELPERS ====================
  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function escRegex(str) {
    return String(str).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function formatBytes(bytes) {
    const n = Number(bytes || 0);
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  }

  function hashColor(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return COMMUNITY_PALETTE[Math.abs(h) % COMMUNITY_PALETTE.length];
  }

  function getTypeColor(type) {
    const key = String(type || "CONCEPT").toUpperCase();
    return TYPE_COLORS[key] || hashColor(key);
  }

  function getNodeColor(node) {
    if (node.kind === "document") return TYPE_COLORS.DOCUMENT;
    if (state.colorMode === "community") {
      const cid = Number(node.community ?? 0);
      return COMMUNITY_PALETTE[Math.abs(cid) % COMMUNITY_PALETTE.length];
    }
    if (state.colorMode === "document") {
      return hashColor(String(node.primary_doc_id ?? "none"));
    }
    if (state.colorMode === "hotspot") {
      const h = Math.min(1, Number(node.hotspot || 0) / 18);
      // Cool blue -> cyan -> gold -> rose
      if (h < 0.33) return "#38bdf8";
      if (h < 0.66) return "#facc15";
      return "#fb7185";
    }
    return getTypeColor(node.entity_type);
  }

  function getNodeRadius(node) {
    if (node.kind === "document") {
      return Math.max(13, Math.min(24, 12 + Math.sqrt(node.entity_count || 1) * 1.9));
    }
    return Math.max(6, Math.min(20, 6 + Math.sqrt((node.hotspot || 1) * 1.45)));
  }

  async function apiJson(url) {
    const resp = await fetch(url);
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      try {
        const body = await resp.json();
        if (body && body.error) msg = body.error;
      } catch (_) {}
      throw new Error(msg);
    }
    return resp.json();
  }

  // ==================== BOOTSTRAP ====================
  async function init() {
    bindUIEvents();
    initCanvas();
    showGraphOverlay("Loading Knowledge Graph…");

    try {
      const [meta, graph, docsResp] = await Promise.all([
        apiJson("/api/meta"),
        apiJson("/api/graph?include_docs=true&max_nodes=800"),
        apiJson("/api/documents"),
      ]);

      state.meta = meta;
      state.rawGraph = graph;
      state.documentsList = docsResp.documents || [];

      renderTopbarMeta();
      populateFilterControls();
      renderDocTree();
      rebuildVisibleGraph(true);

      if (state.visibleNodes.length === 0) {
        showGraphOverlay("Knowledge graph is empty. Run `doc_rag index <folder>` first.");
      } else {
        hideGraphOverlay();
      }

      requestAnimationFrame(renderLoop);
    } catch (err) {
      showGraphOverlay(`Failed to load Knowledge Graph: ${err.message}`);
    }
  }

  function renderTopbarMeta() {
    const m = state.meta;
    if (!m) return;
    const badge = $("#dbBadge");
    badge.textContent = m.db_name || "knowledge_graph.db";
    badge.title = m.db_path || "";

    const c = m.counts || {};
    $("#statsSummary").textContent =
      `${c.documents ?? 0} docs · ${c.chunks ?? 0} chunks · ${c.entities ?? 0} entities · ${c.relations ?? 0} edges`;
  }

  function populateFilterControls() {
    // Document filter dropdown
    const docSel = $("#docFilterSelect");
    docSel.innerHTML = `<option value="">All Documents (${state.documentsList.length})</option>`;
    for (const d of state.documentsList) {
      const opt = document.createElement("option");
      opt.value = String(d.id);
      opt.textContent = `${d.rel_path || d.file_name} (${d.entity_count} ent)`;
      docSel.appendChild(opt);
    }

    // Relation type filter dropdown
    const relSel = $("#relFilterSelect");
    const relTypes = (state.meta && state.meta.relation_types) || [];
    relSel.innerHTML = `<option value="">All Relations (${relTypes.length} types)</option>`;
    for (const r of relTypes) {
      const opt = document.createElement("option");
      opt.value = r.type;
      opt.textContent = `${r.type} (${r.count})`;
      relSel.appendChild(opt);
    }

    // Entity type filter chips
    const chipWrap = $("#entityTypeChips");
    chipWrap.innerHTML = "";
    const types = [{ type: "DOCUMENT", count: state.documentsList.length }, ...((state.meta && state.meta.entity_types) || [])];
    for (const item of types) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "type-chip";
      chip.dataset.etype = item.type;
      const col = getTypeColor(item.type);
      chip.innerHTML = `<span class="dot" style="background:${col}"></span>${escHtml(item.type)} <span style="opacity:.6">${item.count}</span>`;
      chip.addEventListener("click", () => {
        if (state.hiddenTypes.has(item.type)) {
          state.hiddenTypes.delete(item.type);
          chip.classList.remove("inactive");
        } else {
          state.hiddenTypes.add(item.type);
          chip.classList.add("inactive");
        }
        rebuildVisibleGraph(false);
      });
      chipWrap.appendChild(chip);
    }
  }

  // ==================== GRAPH FILTERING & LAYOUT ====================
  function rebuildVisibleGraph(relayout) {
    const prevPos = new Map();
    for (const n of state.visibleNodes) {
      prevPos.set(n.id, { x: n.x, y: n.y, vx: n.vx || 0, vy: n.vy || 0, pinned: !!n.pinned });
    }

    const docFilterId = state.docFilter ? Number(state.docFilter) : null;
    const relFilter = state.relFilter || "";

    const keptNodes = [];
    const keptIds = new Set();

    for (const raw of state.rawGraph.nodes) {
      if (raw.kind === "document" && !state.showDocs) continue;
      if (state.hiddenTypes.has(raw.entity_type)) continue;
      if (raw.kind === "entity" && state.crossDocOnly && (raw.doc_count || 0) < 2) continue;

      if (docFilterId !== null) {
        if (raw.kind === "document" && raw.doc_id !== docFilterId) continue;
        if (raw.kind === "entity" && !(raw.doc_ids || []).includes(docFilterId)) continue;
      }

      const copy = { ...raw };
      const old = prevPos.get(copy.id);
      if (old && !relayout) {
        copy.x = old.x;
        copy.y = old.y;
        copy.vx = old.vx;
        copy.vy = old.vy;
        copy.pinned = old.pinned;
      }
      copy.r = getNodeRadius(copy);
      keptNodes.push(copy);
      keptIds.add(copy.id);
    }

    const keptEdges = [];
    for (const e of state.rawGraph.edges) {
      if (!keptIds.has(e.source) || !keptIds.has(e.target)) continue;
      if (relFilter && e.kind === "relation" && e.relation_type !== relFilter) continue;
      if (docFilterId !== null && e.kind === "relation" && e.doc_id !== docFilterId) continue;
      keptEdges.push({ ...e });
    }

    state.visibleNodes = keptNodes;
    state.visibleEdges = keptEdges;
    state.nodeById = new Map(keptNodes.map((n) => [n.id, n]));

    if (relayout || prevPos.size === 0) {
      applySpatialLayout();
    }
  }

  function applySpatialLayout() {
    state.platforms = [];
    const nodes = state.visibleNodes;
    if (nodes.length === 0) return;

    if (state.layout === "platforms") {
      layoutDocumentPlatforms();
      state.simAlpha = 0;
      fitGraphToViewport();
      return;
    }

    // Galaxy mode: seed communities in golden-angle spiral so clusters separate cleanly
    const byComm = new Map();
    for (const n of nodes) {
      const key = n.kind === "document" ? `doc:${n.doc_id}` : `c:${n.community ?? 0}`;
      if (!byComm.has(key)) byComm.set(key, []);
      byComm.get(key).push(n);
    }

    const groups = Array.from(byComm.values()).sort((a, b) => b.length - a.length);
    const golden = Math.PI * (3 - Math.sqrt(5));
    const baseSpacing = Math.max(110, Math.sqrt(nodes.length) * 26);

    groups.forEach((grp, gIdx) => {
      const dist = gIdx === 0 ? 0 : baseSpacing * Math.sqrt(gIdx + 0.6);
      const angle = gIdx * golden;
      const cx = Math.cos(angle) * dist;
      const cy = Math.sin(angle) * dist;

      grp.sort((a, b) => (b.hotspot || 0) - (a.hotspot || 0));
      grp.forEach((n, i) => {
        const subR = i === 0 ? 0 : 28 + Math.sqrt(i) * 28;
        const subA = i * golden;
        n.x = cx + Math.cos(subA) * subR;
        n.y = cy + Math.sin(subA) * subR;
        n.vx = 0;
        n.vy = 0;
        n.pinned = false;
      });
    });

    // Run deterministic synchronous warm-up ticks so initial frame already looks crisp
    state.simAlpha = 1.0;
    const warmup = nodes.length > 350 ? 45 : 85;
    for (let i = 0; i < warmup; i++) {
      stepForceSimulation();
    }
    fitGraphToViewport();
  }

  function layoutDocumentPlatforms() {
    // Group entities under their primary document platform (CBM Lens nested platform metaphor)
    const docNodes = state.visibleNodes.filter((n) => n.kind === "document");
    const entNodes = state.visibleNodes.filter((n) => n.kind === "entity");

    const docMap = new Map();
    for (const d of state.rawGraph.documents || []) {
      docMap.set(d.id, d);
    }

    const groups = new Map();
    for (const d of docNodes) {
      groups.set(d.doc_id, {
        docId: d.doc_id,
        title: d.label,
        folder: d.folder || ".",
        ext: d.file_ext || "",
        docNode: d,
        entities: [],
      });
    }

    for (const e of entNodes) {
      const did = e.primary_doc_id ?? -1;
      if (!groups.has(did)) {
        const metaDoc = docMap.get(did);
        groups.set(did, {
          docId: did,
          title: metaDoc ? metaDoc.file_name : "Unassigned",
          folder: metaDoc ? metaDoc.folder : ".",
          ext: metaDoc ? metaDoc.file_ext : "",
          docNode: null,
          entities: [],
        });
      }
      groups.get(did).entities.push(e);
    }

    const list = Array.from(groups.values()).sort((a, b) => {
      if (a.folder !== b.folder) return a.folder.localeCompare(b.folder);
      return b.entities.length - a.entities.length;
    });

    const cols = Math.max(1, Math.ceil(Math.sqrt(list.length * 1.25)));
    const padX = 58;
    const padY = 64;
    const headerH = 44;
    const cellW = 92;
    const cellH = 68;

    // Measure each platform box first
    const boxes = list.map((g) => {
      g.entities.sort((a, b) => (b.hotspot || 0) - (a.hotspot || 0));
      const count = g.entities.length;
      const innerCols = Math.max(2, Math.min(6, Math.ceil(Math.sqrt(Math.max(1, count) * 1.3))));
      const innerRows = Math.max(1, Math.ceil(count / innerCols));
      const w = Math.max(230, innerCols * cellW + 44);
      const h = Math.max(120, headerH + innerRows * cellH + 26);
      return { g, innerCols, w, h };
    });

    // Arrange boxes in rows
    const platforms = [];
    let curY = 0;
    for (let r = 0; r < boxes.length; r += cols) {
      const rowSlice = boxes.slice(r, r + cols);
      const rowW = rowSlice.reduce((acc, b) => acc + b.w, 0) + (rowSlice.length - 1) * padX;
      const rowH = Math.max(...rowSlice.map((b) => b.h));
      let curX = -rowW / 2;

      for (const b of rowSlice) {
        const px = curX;
        const py = curY;
        platforms.push({
          docId: b.g.docId,
          title: b.g.title,
          folder: b.g.folder,
          ext: b.g.ext,
          x: px,
          y: py,
          w: b.w,
          h: b.h,
          color: hashColor(String(b.g.docId)),
        });

        if (b.g.docNode) {
          b.g.docNode.x = px + 26;
          b.g.docNode.y = py + 23;
          b.g.docNode.pinned = true;
        }

        b.g.entities.forEach((e, idx) => {
          const ic = idx % b.innerCols;
          const ir = Math.floor(idx / b.innerCols);
          e.x = px + 44 + ic * cellW + (ir % 2 === 1 ? 14 : 0);
          e.y = py + headerH + 34 + ir * cellH;
          e.vx = 0;
          e.vy = 0;
          e.pinned = true;
        });

        curX += b.w + padX;
      }
      curY += rowH + padY;
    }

    // Vertically center platforms around y=0
    const totalH = curY - padY;
    const shiftY = -totalH / 2;
    for (const p of platforms) p.y += shiftY;
    for (const n of state.visibleNodes) n.y += shiftY;

    state.platforms = platforms;
  }

  function stepForceSimulation() {
    if (state.simAlpha < 0.008 || state.layout === "platforms") return;
    const nodes = state.visibleNodes;
    const edges = state.visibleEdges;
    const nCount = nodes.length;
    if (nCount === 0) return;

    const alpha = state.simAlpha;
    const repulsion = nCount > 250 ? 2200 : 3400;
    const centerPull = 0.012;

    // Pairwise repulsion (spatial grid acceleration when large)
    if (nCount <= 260) {
      for (let i = 0; i < nCount; i++) {
        const a = nodes[i];
        for (let j = i + 1; j < nCount; j++) {
          const b = nodes[j];
          let dx = b.x - a.x;
          let dy = b.y - a.y;
          let d2 = dx * dx + dy * dy + 0.01;
          const minDist = (a.r + b.r + 22);
          if (d2 < minDist * minDist * 6) {
            const dist = Math.sqrt(d2);
            const force = (repulsion / d2) * alpha;
            const fx = (dx / dist) * force;
            const fy = (dy / dist) * force;
            a.vx -= fx;
            a.vy -= fy;
            b.vx += fx;
            b.vy += fy;
          }
        }
      }
    } else {
      // Cell-hashed repulsion for 260+ nodes
      const cellSize = 140;
      const grid = new Map();
      for (const n of nodes) {
        const gx = Math.floor(n.x / cellSize);
        const gy = Math.floor(n.y / cellSize);
        const key = `${gx},${gy}`;
        if (!grid.has(key)) grid.set(key, []);
        grid.get(key).push(n);
      }
      for (const n of nodes) {
        const gx = Math.floor(n.x / cellSize);
        const gy = Math.floor(n.y / cellSize);
        for (let ox = -1; ox <= 1; ox++) {
          for (let oy = -1; oy <= 1; oy++) {
            const bucket = grid.get(`${gx + ox},${gy + oy}`);
            if (!bucket) continue;
            for (const b of bucket) {
              if (b.id <= n.id) continue;
              const dx = b.x - n.x;
              const dy = b.y - n.y;
              const d2 = dx * dx + dy * dy + 1;
              const dist = Math.sqrt(d2);
              const force = (repulsion / d2) * alpha;
              const fx = (dx / dist) * force;
              const fy = (dy / dist) * force;
              n.vx -= fx;
              n.vy -= fy;
              b.vx += fx;
              b.vy += fy;
            }
          }
        }
      }
    }

    // Spring forces along edges
    for (const e of edges) {
      const s = state.nodeById.get(e.source);
      const t = state.nodeById.get(e.target);
      if (!s || !t) continue;
      const dx = t.x - s.x;
      const dy = t.y - s.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const targetLen = e.kind === "doc_mention" ? 105 : 88;
      const strength = e.kind === "doc_mention" ? 0.032 : 0.062;
      const pull = (dist - targetLen) * strength * alpha;
      const fx = (dx / dist) * pull;
      const fy = (dy / dist) * pull;
      s.vx += fx;
      s.vy += fy;
      t.vx -= fx;
      t.vy -= fy;
    }

    // Mild gravity & velocity damping
    for (const n of nodes) {
      if (n.pinned || state.draggingNode === n) {
        n.vx = 0;
        n.vy = 0;
        continue;
      }
      n.vx = (n.vx - n.x * centerPull * alpha) * 0.80;
      n.vy = (n.vy - n.y * centerPull * alpha) * 0.80;
      const maxStep = 28;
      n.x += Math.max(-maxStep, Math.min(maxStep, n.vx));
      n.y += Math.max(-maxStep, Math.min(maxStep, n.vy));
    }

    state.simAlpha *= 0.965;
  }

  // ==================== CANVAS RENDERER ====================
  let canvas, ctx;

  function initCanvas() {
    canvas = $("#graphCanvas");
    ctx = canvas.getContext("2d");

    const resize = () => {
      const rect = canvas.parentElement.getBoundingClientRect();
      state.canvasW = Math.max(300, rect.width);
      state.canvasH = Math.max(240, rect.height);
      state.dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(state.canvasW * state.dpr);
      canvas.height = Math.round(state.canvasH * state.dpr);
    };
    resize();
    window.addEventListener("resize", resize);

    canvas.addEventListener("mousedown", onCanvasMouseDown);
    window.addEventListener("mousemove", onCanvasMouseMove);
    window.addEventListener("mouseup", onCanvasMouseUp);
    canvas.addEventListener("wheel", onCanvasWheel, { passive: false });
    canvas.addEventListener("dblclick", onCanvasDoubleClick);
  }

  function worldToScreen(wx, wy) {
    return {
      x: (wx - state.cam.x) * state.cam.zoom + state.canvasW / 2,
      y: (wy - state.cam.y) * state.cam.zoom + state.canvasH / 2,
    };
  }

  function screenToWorld(sx, sy) {
    return {
      x: (sx - state.canvasW / 2) / state.cam.zoom + state.cam.x,
      y: (sy - state.canvasH / 2) / state.cam.zoom + state.cam.y,
    };
  }

  function fitGraphToViewport() {
    const nodes = state.visibleNodes;
    if (nodes.length === 0) return;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of nodes) {
      minX = Math.min(minX, n.x - 40);
      maxX = Math.max(maxX, n.x + 40);
      minY = Math.min(minY, n.y - 40);
      maxY = Math.max(maxY, n.y + 40);
    }
    for (const p of state.platforms) {
      minX = Math.min(minX, p.x - 20);
      maxX = Math.max(maxX, p.x + p.w + 20);
      minY = Math.min(minY, p.y - 20);
      maxY = Math.max(maxY, p.y + p.h + 20);
    }
    const spanX = Math.max(200, maxX - minX);
    const spanY = Math.max(200, maxY - minY);
    const padW = state.canvasW * 0.78;
    const padH = state.canvasH * 0.78;
    state.cam.x = (minX + maxX) / 2;
    state.cam.y = (minY + maxY) / 2;
    state.cam.zoom = Math.max(0.12, Math.min(2.2, Math.min(padW / spanX, padH / spanY)));
  }

  function focusCameraOnNode(nodeId) {
    const n = state.nodeById.get(nodeId);
    if (!n) return;
    state.cam.x = n.x;
    state.cam.y = n.y;
    if (state.cam.zoom < 0.85) state.cam.zoom = 1.05;
  }

  function drawRoundedRect(c, x, y, w, h, r) {
    c.beginPath();
    c.moveTo(x + r, y);
    c.lineTo(x + w - r, y);
    c.quadraticCurveTo(x + w, y, x + w, y + r);
    c.lineTo(x + w, y + h - r);
    c.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    c.lineTo(x + r, y + h);
    c.quadraticCurveTo(x, y + h, x, y + h - r);
    c.lineTo(x, y + r);
    c.quadraticCurveTo(x, y, x + r, y);
    c.closePath();
  }

  function drawHexagon(c, x, y, r) {
    c.beginPath();
    for (let i = 0; i < 6; i++) {
      const a = (Math.PI / 3) * i - Math.PI / 6;
      const px = x + r * Math.cos(a);
      const py = y + r * Math.sin(a);
      if (i === 0) c.moveTo(px, py);
      else c.lineTo(px, py);
    }
    c.closePath();
  }

  function renderLoop(ts) {
    if (state.view === "galaxy") {
      stepForceSimulation();
      drawGraph(ts || 0);
    }
    requestAnimationFrame(renderLoop);
  }

  function drawGraph(ts) {
    const c = ctx;
    c.save();
    c.scale(state.dpr, state.dpr);
    c.clearRect(0, 0, state.canvasW, state.canvasH);

    // Subtle spatial coordinate grid
    const gridStep = 80 * state.cam.zoom;
    if (gridStep >= 18) {
      c.strokeStyle = "rgba(148, 163, 184, 0.045)";
      c.lineWidth = 1;
      const ox = ((-state.cam.x * state.cam.zoom + state.canvasW / 2) % gridStep + gridStep) % gridStep;
      const oy = ((-state.cam.y * state.cam.zoom + state.canvasH / 2) % gridStep + gridStep) % gridStep;
      c.beginPath();
      for (let x = ox; x < state.canvasW; x += gridStep) {
        c.moveTo(x, 0);
        c.lineTo(x, state.canvasH);
      }
      for (let y = oy; y < state.canvasH; y += gridStep) {
        c.moveTo(0, y);
        c.lineTo(state.canvasW, y);
      }
      c.stroke();
    }

    // Apply camera transform
    c.translate(state.canvasW / 2, state.canvasH / 2);
    c.scale(state.cam.zoom, state.cam.zoom);
    c.translate(-state.cam.x, -state.cam.y);

    // 1. Draw Document Platforms (when in Platforms mode)
    if (state.layout === "platforms" && state.platforms.length > 0) {
      for (const p of state.platforms) {
        // Subtle 3D platform base extrusion
        drawRoundedRect(c, p.x, p.y + 7, p.w, p.h, 12);
        c.fillStyle = "rgba(2, 6, 18, 0.72)";
        c.fill();

        drawRoundedRect(c, p.x, p.y, p.w, p.h, 12);
        c.fillStyle = "rgba(15, 23, 42, 0.78)";
        c.fill();
        c.lineWidth = 1.4 / state.cam.zoom;
        c.strokeStyle = "rgba(56, 189, 248, 0.28)";
        c.stroke();

        // Platform header bar
        drawRoundedRect(c, p.x, p.y, p.w, 42, 12);
        c.fillStyle = "rgba(30, 41, 59, 0.65)";
        c.fill();

        c.fillStyle = "#e2e8f0";
        c.font = `700 12px ${getComputedStyle(document.body).fontFamily}`;
        c.textAlign = "left";
        c.textBaseline = "middle";
        const label = p.title.length > 30 ? p.title.slice(0, 29) + "…" : p.title;
        c.fillText(label, p.x + 48, p.y + 18);

        c.fillStyle = "#64748b";
        c.font = `500 10px monospace`;
        c.fillText(p.folder === "." ? "root" : p.folder, p.x + 48, p.y + 32);
      }
    }

    const activeFocusSet = state.egoFocus && state.egoNodeIds
      ? state.egoNodeIds
      : state.searchHighlightNodeIds;
    const selectedId = state.selectedNodeId;
    const hoveredId = state.hoveredNode ? state.hoveredNode.id : null;

    // Connected set for soft hover/selection emphasis even when not isolating
    const directNeighbors = new Set();
    const activeAnchor = selectedId || hoveredId;
    if (activeAnchor) {
      directNeighbors.add(activeAnchor);
      for (const e of state.visibleEdges) {
        if (e.source === activeAnchor) directNeighbors.add(e.target);
        else if (e.target === activeAnchor) directNeighbors.add(e.source);
      }
    }

    // 2. Draw Edges + Animated Directional Pulses
    const pulsePhase = (ts * 0.00045) % 1;
    for (let i = 0; i < state.visibleEdges.length; i++) {
      const e = state.visibleEdges[i];
      const s = state.nodeById.get(e.source);
      const t = state.nodeById.get(e.target);
      if (!s || !t) continue;

      const isSelectedEdge = state.selectedEdgeId === e.id;
      const isHoveredEdge = state.hoveredEdge && state.hoveredEdge.id === e.id;
      const inEgo = activeFocusSet
        ? activeFocusSet.has(e.source) && activeFocusSet.has(e.target)
        : true;
      const touchesAnchor = activeAnchor && (e.source === activeAnchor || e.target === activeAnchor);

      if (activeFocusSet && !inEgo) {
        c.strokeStyle = "rgba(100, 116, 139, 0.05)";
        c.lineWidth = 0.7 / state.cam.zoom;
      } else if (isSelectedEdge || isHoveredEdge) {
        c.strokeStyle = "#38bdf8";
        c.lineWidth = 2.6 / state.cam.zoom;
      } else if (touchesAnchor) {
        c.strokeStyle = e.kind === "doc_mention" ? "rgba(56, 189, 248, 0.45)" : "rgba(129, 140, 248, 0.78)";
        c.lineWidth = 1.8 / state.cam.zoom;
      } else if (e.kind === "doc_mention") {
        c.strokeStyle = "rgba(56, 189, 248, 0.13)";
        c.lineWidth = 0.85 / state.cam.zoom;
      } else {
        c.strokeStyle = "rgba(148, 163, 184, 0.26)";
        c.lineWidth = Math.min(2.2, 0.9 + Math.log1p(e.weight || 1) * 0.45) / state.cam.zoom;
      }

      // Slight arc in platforms mode for cross-platform links
      const dx = t.x - s.x;
      const dy = t.y - s.y;
      const mx = (s.x + t.x) / 2;
      const my = (s.y + t.y) / 2;
      const curved = state.layout === "platforms" && e.kind === "relation";
      const cx = curved ? mx - dy * 0.12 : mx;
      const cy = curved ? my + dx * 0.12 : my;

      c.beginPath();
      c.moveTo(s.x, s.y);
      if (curved) c.quadraticCurveTo(cx, cy, t.x, t.y);
      else c.lineTo(t.x, t.y);
      c.stroke();

      // Directional arrowhead for highlighted / selected / relation edges at medium+ zoom
      if ((touchesAnchor || isSelectedEdge || isHoveredEdge || state.cam.zoom > 1.05) && e.kind === "relation" && inEgo) {
        const angle = curved
          ? Math.atan2(t.y - cy, t.x - cx)
          : Math.atan2(dy, dx);
        const arrowX = t.x - Math.cos(angle) * (t.r + 4);
        const arrowY = t.y - Math.sin(angle) * (t.r + 4);
        const sz = Math.max(4, 6 / Math.sqrt(state.cam.zoom));
        c.fillStyle = isSelectedEdge ? "#38bdf8" : touchesAnchor ? "#a5b4fc" : "rgba(148, 163, 184, 0.55)";
        c.beginPath();
        c.moveTo(arrowX, arrowY);
        c.lineTo(arrowX - sz * Math.cos(angle - 0.45), arrowY - sz * Math.sin(angle - 0.45));
        c.lineTo(arrowX - sz * Math.cos(angle + 0.45), arrowY - sz * Math.sin(angle + 0.45));
        c.closePath();
        c.fill();
      }

      // Animated directional pulse particles (CBM Lens signature touch!)
      if (state.showPulses && e.kind === "relation" && inEgo && (touchesAnchor || state.visibleEdges.length < 450)) {
        const p = (pulsePhase + (i * 0.173) % 1) % 1;
        let px, py;
        if (curved) {
          const inv = 1 - p;
          px = inv * inv * s.x + 2 * inv * p * cx + p * p * t.x;
          py = inv * inv * s.y + 2 * inv * p * cy + p * p * t.y;
        } else {
          px = s.x + dx * p;
          py = s.y + dy * p;
        }
        c.beginPath();
        c.arc(px, py, (touchesAnchor ? 2.6 : 1.7) / Math.sqrt(state.cam.zoom), 0, Math.PI * 2);
        c.fillStyle = touchesAnchor ? "#38bdf8" : "rgba(165, 180, 252, 0.65)";
        c.fill();
      }

      // Edge label when selected/hovered or zoomed in on focused neighborhood
      if ((isSelectedEdge || isHoveredEdge || (touchesAnchor && e.kind === "relation" && state.cam.zoom > 0.72)) && inEgo) {
        const lx = curved ? 0.25 * s.x + 0.5 * cx + 0.25 * t.x : mx;
        const ly = curved ? 0.25 * s.y + 0.5 * cy + 0.25 * t.y : my;
        c.font = `600 ${Math.max(8, 10 / Math.sqrt(state.cam.zoom))}px monospace`;
        c.textAlign = "center";
        c.textBaseline = "middle";
        const lbl = e.relation_type;
        const tw = c.measureText(lbl).width + 8;
        c.fillStyle = "rgba(8, 13, 26, 0.86)";
        c.fillRect(lx - tw / 2, ly - 7, tw, 14);
        c.fillStyle = isSelectedEdge ? "#7dd3fc" : "#cbd5e1";
        c.fillText(lbl, lx, ly);
      }
    }

    // 3. Draw Nodes
    for (const n of state.visibleNodes) {
      const col = getNodeColor(n);
      const isSelected = n.id === selectedId;
      const isHovered = n.id === hoveredId;
      const inFocus = activeFocusSet ? activeFocusSet.has(n.id) : true;
      const dimmed = (activeFocusSet && !inFocus) || (activeAnchor && !directNeighbors.has(n.id) && !activeFocusSet);

      c.save();
      c.globalAlpha = dimmed ? 0.16 : 1.0;

      // Outer hotspot halo for hubs / selected / hovered
      if (isSelected || isHovered || (!dimmed && (n.doc_count >= 2 || n.hotspot >= 8))) {
        c.beginPath();
        c.arc(n.x, n.y, n.r + (isSelected ? 8 : 5), 0, Math.PI * 2);
        c.fillStyle = isSelected ? "rgba(56, 189, 248, 0.26)" : `${col}22`;
        c.fill();
      }

      if (n.kind === "document") {
        // Hexagon prism for Document nodes
        drawHexagon(c, n.x, n.y, n.r);
        c.fillStyle = "#0e1c36";
        c.fill();
        c.lineWidth = (isSelected ? 3 : 2) / Math.sqrt(state.cam.zoom);
        c.strokeStyle = isSelected ? "#fff" : col;
        c.stroke();

        // Inner doc glyph
        c.fillStyle = col;
        c.font = `700 ${Math.max(8, n.r * 0.58)}px monospace`;
        c.textAlign = "center";
        c.textBaseline = "middle";
        const ext = (n.file_ext || "DOC").replace(".", "").toUpperCase().slice(0, 4);
        c.fillText(ext, n.x, n.y + 0.5);
      } else {
        // Glowing orb for Entity nodes
        c.beginPath();
        c.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        c.fillStyle = col;
        c.fill();

        c.lineWidth = (isSelected ? 2.8 : 1.3) / Math.sqrt(state.cam.zoom);
        c.strokeStyle = isSelected ? "#ffffff" : "rgba(255, 255, 255, 0.35)";
        c.stroke();

        // Cross-document ring indicator
        if (n.doc_count >= 2 && !dimmed) {
          c.beginPath();
          c.arc(n.x, n.y, n.r + 3, 0, Math.PI * 2);
          c.setLineDash([3, 2]);
          c.strokeStyle = "rgba(250, 204, 21, 0.7)";
          c.lineWidth = 1.1 / Math.sqrt(state.cam.zoom);
          c.stroke();
          c.setLineDash([]);
        }
      }

      // Labels
      const showLbl =
        state.showLabels &&
        !dimmed &&
        (isSelected ||
          isHovered ||
          n.kind === "document" ||
          state.layout === "platforms" ||
          state.cam.zoom > 0.72 ||
          n.hotspot >= 6 ||
          state.visibleNodes.length < 75);

      if (showLbl) {
        const fontSize = Math.max(9.5, Math.min(13, 11.5 / Math.sqrt(state.cam.zoom)));
        c.font = `${isSelected || n.kind === "document" ? "700" : "500"} ${fontSize}px ${getComputedStyle(document.body).fontFamily}`;
        c.textAlign = "center";
        c.textBaseline = "top";
        const lbl = n.label.length > 26 ? n.label.slice(0, 25) + "…" : n.label;
        const ty = n.y + n.r + 4;
        // Subtle dark text shadow for legibility over edges
        c.fillStyle = "rgba(6, 9, 19, 0.85)";
        c.fillText(lbl, n.x + 1, ty + 1);
        c.fillStyle = isSelected ? "#ffffff" : n.kind === "document" ? "#bae6fd" : "#e2e8f0";
        c.fillText(lbl, n.x, ty);
      }

      c.restore();
    }

    c.restore();
  }

  // ==================== CANVAS HIT TESTING & INTERACTION ====================
  function hitTestNode(wx, wy) {
    for (let i = state.visibleNodes.length - 1; i >= 0; i--) {
      const n = state.visibleNodes[i];
      const dx = wx - n.x;
      const dy = wy - n.y;
      const rad = Math.max(n.r + 4, 10 / state.cam.zoom);
      if (dx * dx + dy * dy <= rad * rad) return n;
    }
    return null;
  }

  function hitTestEdge(wx, wy) {
    const tol = 7 / state.cam.zoom;
    for (const e of state.visibleEdges) {
      if (e.kind !== "relation") continue;
      const s = state.nodeById.get(e.source);
      const t = state.nodeById.get(e.target);
      if (!s || !t) continue;
      const dx = t.x - s.x;
      const dy = t.y - s.y;
      const len2 = dx * dx + dy * dy;
      if (len2 < 1) continue;
      const proj = Math.max(0.05, Math.min(0.95, ((wx - s.x) * dx + (wy - s.y) * dy) / len2));
      const px = s.x + proj * dx;
      const py = s.y + proj * dy;
      const d = Math.hypot(wx - px, wy - py);
      if (d <= tol) return e;
    }
    return null;
  }

  function getCanvasLocalCoords(evt) {
    const rect = canvas.getBoundingClientRect();
    return { x: evt.clientX - rect.left, y: evt.clientY - rect.top };
  }

  function onCanvasMouseDown(evt) {
    const pt = getCanvasLocalCoords(evt);
    state.pointerDownPos = pt;
    state.lastPointer = pt;
    state.dragMoved = false;

    const w = screenToWorld(pt.x, pt.y);
    const hit = hitTestNode(w.x, w.y);
    if (hit) {
      state.draggingNode = hit;
    } else {
      state.panning = true;
    }
  }

  function onCanvasMouseMove(evt) {
    if (state.view !== "galaxy") return;
    const pt = getCanvasLocalCoords(evt);

    if (state.draggingNode) {
      const dx = pt.x - state.pointerDownPos.x;
      const dy = pt.y - state.pointerDownPos.y;
      if (Math.hypot(dx, dy) > 4) state.dragMoved = true;
      const w = screenToWorld(pt.x, pt.y);
      state.draggingNode.x = w.x;
      state.draggingNode.y = w.y;
      state.draggingNode.pinned = true;
      hideTooltip();
      return;
    }

    if (state.panning) {
      const dx = pt.x - state.lastPointer.x;
      const dy = pt.y - state.lastPointer.y;
      if (Math.hypot(pt.x - state.pointerDownPos.x, pt.y - state.pointerDownPos.y) > 4) {
        state.dragMoved = true;
      }
      state.cam.x -= dx / state.cam.zoom;
      state.cam.y -= dy / state.cam.zoom;
      state.lastPointer = pt;
      hideTooltip();
      return;
    }

    // Hover detection
    if (evt.target !== canvas) {
      state.hoveredNode = null;
      state.hoveredEdge = null;
      hideTooltip();
      return;
    }

    const w = screenToWorld(pt.x, pt.y);
    const hitN = hitTestNode(w.x, w.y);
    state.hoveredNode = hitN;
    state.hoveredEdge = hitN ? null : hitTestEdge(w.x, w.y);

    if (hitN) {
      canvas.style.cursor = "pointer";
      showNodeTooltip(hitN, pt.x, pt.y);
    } else if (state.hoveredEdge) {
      canvas.style.cursor = "pointer";
      showEdgeTooltip(state.hoveredEdge, pt.x, pt.y);
    } else {
      canvas.style.cursor = "grab";
      hideTooltip();
    }
  }

  function onCanvasMouseUp(evt) {
    const wasDragging = state.draggingNode;
    const wasPanning = state.panning;
    state.draggingNode = null;
    state.panning = false;

    if (!wasDragging && !wasPanning) return;
    if (state.dragMoved) return;

    const pt = getCanvasLocalCoords(evt);
    const w = screenToWorld(pt.x, pt.y);
    const hitN = hitTestNode(w.x, w.y);
    if (hitN) {
      selectNode(hitN.id);
      return;
    }
    const hitE = hitTestEdge(w.x, w.y);
    if (hitE) {
      selectEdge(hitE);
      return;
    }
    // Clicked empty background -> clear selection
    clearSelection();
  }

  function onCanvasDoubleClick(evt) {
    const pt = getCanvasLocalCoords(evt);
    const w = screenToWorld(pt.x, pt.y);
    const hitN = hitTestNode(w.x, w.y);
    if (!hitN) return;
    if (hitN.kind === "document") {
      openDocumentInReader(hitN.doc_id);
    } else if (hitN.primary_doc_id != null) {
      openDocumentInReader(hitN.primary_doc_id, {
        chunkId: hitN.primary_chunk_id,
        startLine: hitN.primary_line,
        entityName: hitN.label,
      });
    }
  }

  function onCanvasWheel(evt) {
    evt.preventDefault();
    const pt = getCanvasLocalCoords(evt);
    const before = screenToWorld(pt.x, pt.y);
    const factor = evt.deltaY < 0 ? 1.14 : 1 / 1.14;
    state.cam.zoom = Math.max(0.08, Math.min(5.0, state.cam.zoom * factor));
    const after = screenToWorld(pt.x, pt.y);
    state.cam.x += before.x - after.x;
    state.cam.y += before.y - after.y;
  }

  function showNodeTooltip(n, sx, sy) {
    const tt = $("#graphTooltip");
    tt.classList.remove("hidden");
    const sub =
      n.kind === "document"
        ? `DOCUMENT · ${n.chunk_count} chunks · ${n.entity_count} entities<br/><em>Double-click to read file</em>`
        : `${escHtml(n.entity_type)} · deg ${n.degree} (in ${n.in_degree} / out ${n.out_degree}) · ${n.doc_count} file(s)<br/><em>Click to inspect · Double-click to open file</em>`;
    tt.innerHTML = `<div class="tt-title">${escHtml(n.label)}</div><div class="tt-sub">${sub}</div>`;
    tt.style.left = `${Math.min(state.canvasW - 290, sx + 14)}px`;
    tt.style.top = `${Math.min(state.canvasH - 90, sy + 14)}px`;
  }

  function showEdgeTooltip(e, sx, sy) {
    const tt = $("#graphTooltip");
    const s = state.nodeById.get(e.source);
    const t = state.nodeById.get(e.target);
    tt.classList.remove("hidden");
    tt.innerHTML = `<div class="tt-title">${escHtml(e.relation_type)}</div>
      <div class="tt-sub">${escHtml(s ? s.label : e.source)} → ${escHtml(t ? t.label : e.target)}<br/><em>Click to inspect evidence chunk</em></div>`;
    tt.style.left = `${Math.min(state.canvasW - 290, sx + 14)}px`;
    tt.style.top = `${Math.min(state.canvasH - 90, sy + 14)}px`;
  }

  function hideTooltip() {
    $("#graphTooltip").classList.add("hidden");
  }

  function showGraphOverlay(msg) {
    const el = $("#graphStatusOverlay");
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  function hideGraphOverlay() {
    $("#graphStatusOverlay").classList.add("hidden");
  }

  // ==================== SELECTION & INSPECTOR DRAWER ====================
  async function selectNode(nodeId, { center = false } = {}) {
    state.selectedNodeId = nodeId;
    state.selectedEdgeId = null;
    state.searchHighlightNodeIds = null;

    const node = state.nodeById.get(nodeId);
    if (!node) return;
    if (center) focusCameraOnNode(nodeId);

    // Update bottom Ego bar
    $("#egoBar").classList.remove("hidden");
    $("#egoNodeLabel").textContent = node.label;

    const drawer = $("#inspectorDrawer");
    drawer.classList.remove("hidden");
    $("#inspectorTypeBadge").textContent = node.entity_type;
    $("#inspectorTypeBadge").style.color = getNodeColor(node);
    $("#inspectorTitle").textContent = node.label;
    $("#inspectorBody").innerHTML = `<div class="inspector-desc">Loading details…</div>`;

    if (state.egoFocus && node.kind === "entity") {
      await refreshEgoExpansion();
    } else if (state.egoFocus && node.kind === "document") {
      const set = new Set([node.id]);
      for (const e of state.visibleEdges) {
        if (e.source === node.id) set.add(e.target);
        if (e.target === node.id) set.add(e.source);
      }
      state.egoNodeIds = set;
    }

    if (node.kind === "document") {
      try {
        const docData = await apiJson(`/api/documents/${node.doc_id}/content?include_content=false`);
        renderDocumentInspector(docData);
      } catch (err) {
        $("#inspectorBody").innerHTML = `<div class="inspector-desc">Error: ${escHtml(err.message)}</div>`;
      }
      return;
    }

    try {
      const detail = await apiJson(`/api/entities/${node.entity_id}`);
      renderEntityInspector(detail, node);
    } catch (err) {
      $("#inspectorBody").innerHTML = `<div class="inspector-desc">Error: ${escHtml(err.message)}</div>`;
    }
  }

  function renderEntityInspector(detail, graphNode) {
    const m = detail.metrics;
    const occs = detail.occurrences || [];
    const outgoing = detail.outgoing || [];
    const incoming = detail.incoming || [];

    const openPrimaryHtml = occs.length > 0
      ? `<button class="btn-primary" style="width:100%;margin-bottom:12px" data-action="open-first-occ">Open Linked File Content (${escHtml(occs[0].file_name)} · L${occs[0].start_line}) ↗</button>`
      : "";

    const occCards = occs.length === 0
      ? `<div class="inspector-desc">No linked file chunks recorded.</div>`
      : occs.map((o, idx) => `
          <div class="occ-card">
            <div class="occ-top">
              <span class="occ-file" title="${escHtml(o.file_path)}">${escHtml(o.file_name)}</span>
              <button class="btn-secondary compact" data-occ-idx="${idx}">Read in File ↗</button>
            </div>
            <div class="occ-pos">${escHtml(o.position_label)}</div>
            <div class="occ-excerpt">${highlightTermHtml(o.excerpt, detail.name)}</div>
          </div>
        `).join("");

    const outCards = outgoing.map((r) => `
      <div class="rel-card">
        <div class="rel-line">
          <span class="rel-pill">${escHtml(r.relation_type)}</span>
          <span>→</span>
          <span class="rel-node-link" data-jump-node="${escHtml(r.target_node_id)}">${escHtml(r.target_name)}</span>
        </div>
        ${r.description ? `<div class="occ-pos" style="color:var(--text-secondary)">${escHtml(r.description)}</div>` : ""}
        <div class="rel-meta-row">
          <span>${escHtml(r.file_name)} · L${r.start_line}-${r.end_line}</span>
          <button class="link-btn" data-jump-file="${r.doc_id}" data-jump-chunk="${r.chunk_id}" data-jump-start="${r.start_line}" data-jump-end="${r.end_line}">View Evidence ↗</button>
        </div>
      </div>
    `).join("");

    const inCards = incoming.map((r) => `
      <div class="rel-card">
        <div class="rel-line">
          <span class="rel-node-link" data-jump-node="${escHtml(r.source_node_id)}">${escHtml(r.source_name)}</span>
          <span class="rel-pill">${escHtml(r.relation_type)}</span>
          <span>→ this</span>
        </div>
        ${r.description ? `<div class="occ-pos" style="color:var(--text-secondary)">${escHtml(r.description)}</div>` : ""}
        <div class="rel-meta-row">
          <span>${escHtml(r.file_name)} · L${r.start_line}-${r.end_line}</span>
          <button class="link-btn" data-jump-file="${r.doc_id}" data-jump-chunk="${r.chunk_id}" data-jump-start="${r.start_line}" data-jump-end="${r.end_line}">View Evidence ↗</button>
        </div>
      </div>
    `).join("");

    const body = $("#inspectorBody");
    body.innerHTML = `
      ${detail.description ? `<p class="inspector-desc">${escHtml(detail.description)}</p>` : ""}
      <div class="metrics-grid">
        <div class="metric-box"><div class="metric-val">${m.doc_count}</div><div class="metric-lbl">Files</div></div>
        <div class="metric-box"><div class="metric-val">${m.chunk_count}</div><div class="metric-lbl">Chunks</div></div>
        <div class="metric-box"><div class="metric-val">${m.in_degree}</div><div class="metric-lbl">In Edges</div></div>
        <div class="metric-box"><div class="metric-val">${m.out_degree}</div><div class="metric-lbl">Out Edges</div></div>
      </div>
      ${openPrimaryHtml}
      <div class="inspector-section">
        <h3>File Content Occurrences <span>${occs.length}</span></h3>
        ${occCards}
      </div>
      ${outgoing.length ? `<div class="inspector-section"><h3>Outgoing Relations <span>${outgoing.length}</span></h3>${outCards}</div>` : ""}
      ${incoming.length ? `<div class="inspector-section"><h3>Incoming Relations <span>${incoming.length}</span></h3>${inCards}</div>` : ""}
    `;

    // Bind clicks
    const openFirst = body.querySelector('[data-action="open-first-occ"]');
    if (openFirst && occs.length > 0) {
      openFirst.addEventListener("click", () => {
        openDocumentInReader(occs[0].doc_id, {
          chunkId: occs[0].chunk_id,
          startLine: occs[0].start_line,
          endLine: occs[0].end_line,
          entityName: detail.name,
          occurrences: occs,
          occIdx: 0,
        });
      });
    }

    body.querySelectorAll("[data-occ-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.occIdx);
        const o = occs[idx];
        openDocumentInReader(o.doc_id, {
          chunkId: o.chunk_id,
          startLine: o.start_line,
          endLine: o.end_line,
          entityName: detail.name,
          occurrences: occs,
          occIdx: idx,
        });
      });
    });

    body.querySelectorAll("[data-jump-node]").forEach((el) => {
      el.addEventListener("click", () => selectNode(el.dataset.jumpNode, { center: true }));
    });

    body.querySelectorAll("[data-jump-file]").forEach((el) => {
      el.addEventListener("click", () => {
        openDocumentInReader(Number(el.dataset.jumpFile), {
          chunkId: Number(el.dataset.jumpChunk),
          startLine: Number(el.dataset.jumpStart),
          endLine: Number(el.dataset.jumpEnd),
          entityName: detail.name,
        });
      });
    });
  }

  function renderDocumentInspector(docData) {
    const d = docData.document;
    const ents = docData.entities || [];
    const rels = docData.relations || [];
    const chunks = docData.chunks || [];

    const body = $("#inspectorBody");
    body.innerHTML = `
      <p class="inspector-desc" style="font-family:var(--font-mono);font-size:11px;word-break:break-all">${escHtml(d.file_path)}</p>
      <div class="metrics-grid">
        <div class="metric-box"><div class="metric-val">${chunks.length}</div><div class="metric-lbl">Chunks</div></div>
        <div class="metric-box"><div class="metric-val">${ents.length}</div><div class="metric-lbl">Entities</div></div>
        <div class="metric-box"><div class="metric-val">${rels.length}</div><div class="metric-lbl">Relations</div></div>
        <div class="metric-box"><div class="metric-val">${formatBytes(d.file_size)}</div><div class="metric-lbl">Size</div></div>
      </div>
      <div style="display:flex;gap:8px;margin-bottom:14px">
        <button id="inspOpenDocBtn" class="btn-primary" style="flex:1">Read File Content ↗</button>
        ${d.source_exists ? `<a href="/api/documents/${d.id}/raw" target="_blank" rel="noopener" class="btn-secondary">Original ↗</a>` : ""}
      </div>
      <div class="inspector-section">
        <h3>Top Entities in Document <span>${ents.length}</span></h3>
        ${ents.slice(0, 25).map((e) => `
          <div class="ctx-entity-row" data-jump-ent="${escHtml(e.node_id)}" data-first-line="${e.first_line}" data-first-chunk="${e.chunk_ids[0] || ''}">
            <div class="ctx-entity-left">
              <span class="dot" style="width:8px;height:8px;border-radius:50%;background:${getTypeColor(e.entity_type)};flex-shrink:0"></span>
              <div style="min-width:0">
                <div class="ctx-entity-name">${escHtml(e.name)}</div>
                <div class="ctx-entity-sub">${escHtml(e.entity_type)} · ${e.mention_count} chunk(s) · L${e.first_line}</div>
              </div>
            </div>
            <button class="link-btn" data-read-ent="${escHtml(e.name)}" data-line="${e.first_line}" data-chunk="${e.chunk_ids[0] || ''}">Read</button>
          </div>
        `).join("")}
      </div>
    `;

    $("#inspOpenDocBtn").addEventListener("click", () => openDocumentInReader(d.id));
    body.querySelectorAll("[data-jump-ent]").forEach((row) => {
      row.addEventListener("click", (ev) => {
        if (ev.target.dataset.readEnt) {
          ev.stopPropagation();
          openDocumentInReader(d.id, {
            chunkId: ev.target.dataset.chunk ? Number(ev.target.dataset.chunk) : null,
            startLine: Number(ev.target.dataset.line || 1),
            entityName: ev.target.dataset.readEnt,
          });
          return;
        }
        selectNode(row.dataset.jumpEnt, { center: true });
      });
    });
  }

  async function selectEdge(edge) {
    state.selectedEdgeId = edge.id;
    state.selectedNodeId = null;
    $("#egoBar").classList.add("hidden");

    const s = state.nodeById.get(edge.source);
    const t = state.nodeById.get(edge.target);

    const drawer = $("#inspectorDrawer");
    drawer.classList.remove("hidden");
    $("#inspectorTypeBadge").textContent = "RELATION";
    $("#inspectorTypeBadge").style.color = "#818cf8";
    $("#inspectorTitle").textContent = edge.relation_type;
    $("#inspectorBody").innerHTML = `<div class="inspector-desc">Loading relation evidence…</div>`;

    try {
      const chunk = await apiJson(`/api/chunks/${edge.chunk_id}`);
      $("#inspectorBody").innerHTML = `
        <div class="rel-card" style="margin-bottom:12px">
          <div class="rel-line">
            <span class="rel-node-link" data-jump-node="${escHtml(edge.source)}">${escHtml(s ? s.label : edge.source)}</span>
            <span class="rel-pill">${escHtml(edge.relation_type)}</span>
            <span class="rel-node-link" data-jump-node="${escHtml(edge.target)}">${escHtml(t ? t.label : edge.target)}</span>
          </div>
          ${edge.description ? `<p class="inspector-desc" style="margin:6px 0 0">${escHtml(edge.description)}</p>` : ""}
        </div>
        <div class="inspector-section">
          <h3>Evidence Chunk</h3>
          <div class="occ-card">
            <div class="occ-top">
              <span class="occ-file">${escHtml(chunk.file_name)}</span>
              <button id="edgeOpenFileBtn" class="btn-primary compact">Read Evidence in File ↗</button>
            </div>
            <div class="occ-pos">${escHtml(chunk.position_label)}</div>
            <div class="occ-excerpt" style="max-height:240px;overflow-y:auto">${escHtml(chunk.content)}</div>
          </div>
        </div>
      `;

      $("#edgeOpenFileBtn").addEventListener("click", () => {
        openDocumentInReader(chunk.doc_id, {
          chunkId: chunk.chunk_id,
          startLine: chunk.start_line,
          endLine: chunk.end_line,
          entityName: s ? s.label : null,
        });
      });

      $("#inspectorBody").querySelectorAll("[data-jump-node]").forEach((el) => {
        el.addEventListener("click", () => selectNode(el.dataset.jumpNode, { center: true }));
      });
    } catch (err) {
      $("#inspectorBody").innerHTML = `<div class="inspector-desc">Error: ${escHtml(err.message)}</div>`;
    }
  }

  function clearSelection() {
    state.selectedNodeId = null;
    state.selectedEdgeId = null;
    state.egoNodeIds = null;
    state.egoEdgeIds = null;
    state.searchHighlightNodeIds = null;
    $("#inspectorDrawer").classList.add("hidden");
    $("#egoBar").classList.add("hidden");
  }

  async function refreshEgoExpansion() {
    if (!state.selectedNodeId) return;
    const node = state.nodeById.get(state.selectedNodeId);
    if (!node || node.kind !== "entity") return;
    const res = await apiJson(
      `/api/entities/${node.entity_id}/expand?hops=${state.egoHops}&direction=${state.egoDir}`
    );
    state.egoNodeIds = new Set(res.node_ids || [node.id]);
    state.egoEdgeIds = new Set(res.edge_ids || []);
  }

  // ==================== EXPLORE & INTEGRATED FILE CONTENT READER ====================
  function renderDocTree(filter = "") {
    const list = $("#docTreeList");
    const q = filter.trim().toLowerCase();
    const docs = state.documentsList.filter(
      (d) =>
        !q ||
        d.file_name.toLowerCase().includes(q) ||
        (d.rel_path || "").toLowerCase().includes(q)
    );
    $("#docTreeCount").textContent = String(docs.length);

    if (docs.length === 0) {
      list.innerHTML = `<div class="empty-state" style="padding:24px 12px">No documents match.</div>`;
      return;
    }

    const byFolder = new Map();
    for (const d of docs) {
      const f = d.folder || ".";
      if (!byFolder.has(f)) byFolder.set(f, []);
      byFolder.get(f).push(d);
    }

    let html = "";
    for (const [folder, items] of byFolder.entries()) {
      html += `<div class="folder-heading">📁 ${escHtml(folder === "." ? "root" : folder)}</div>`;
      for (const d of items) {
        const active = d.id === state.activeDocId ? "active" : "";
        const ext = (d.file_ext || "txt").replace(".", "").toUpperCase().slice(0, 4);
        html += `
          <div class="doc-tree-item ${active}" data-doc-id="${d.id}">
            <span class="ext-badge">${escHtml(ext)}</span>
            <div class="doc-tree-info">
              <div class="doc-tree-name" title="${escHtml(d.rel_path)}">${escHtml(d.file_name)}</div>
              <div class="doc-tree-sub">${d.chunk_count} chunks · ${d.entity_count} entities · ${formatBytes(d.file_size)}</div>
            </div>
          </div>
        `;
      }
    }
    list.innerHTML = html;

    list.querySelectorAll("[data-doc-id]").forEach((el) => {
      el.addEventListener("click", () => openDocumentInReader(Number(el.dataset.docId)));
    });
  }

  function parsePageFromLocation(locStr) {
    if (!locStr) return null;
    const m = String(locStr).match(/\bPage\s+(\d+)\b/i);
    return m ? Math.max(1, Number(m[1])) : null;
  }

  function parseSlideFromLocation(locStr) {
    if (!locStr) return null;
    const m = String(locStr).match(/\bSlide\s+(\d+)\b/i);
    return m ? Math.max(1, Number(m[1])) : null;
  }

  function parseSheetFromLocation(locStr) {
    if (!locStr) return null;
    const m = String(locStr).match(/\bSheet\s+['"]?([^'"|]+?)['"]?(?:\s*\||$)/i);
    return m ? m[1].trim() : null;
  }

  function syncOriginalLocationFromChunk(chunk) {
    if (!chunk) return;
    const loc = chunk.page_or_sheet || chunk.position_label || "";
    const orig = state.activeOriginalData && state.activeOriginalData.original;
    if (!orig) return;

    if (orig.viewer_type === "pdf") {
      const p = parsePageFromLocation(loc) || parsePageFromLocation(chunk.position_label);
      if (p != null) {
        const maxP = orig.page_count || p;
        state.origPdfPage = Math.max(1, Math.min(maxP, p));
      }
    } else if (orig.viewer_type === "slides") {
      const s = parseSlideFromLocation(loc) || parseSlideFromLocation(chunk.position_label);
      if (s != null) {
        const maxS = orig.slide_count || s;
        state.origActiveSlideNum = Math.max(1, Math.min(maxS, s));
      }
    } else if (orig.viewer_type === "spreadsheet") {
      const sheetName = parseSheetFromLocation(loc) || parseSheetFromLocation(chunk.position_label);
      if (sheetName && Array.isArray(orig.sheets)) {
        const idx = orig.sheets.findIndex(
          (sh) => sh.name.toLowerCase() === sheetName.toLowerCase()
        );
        if (idx >= 0) state.origActiveSheetIdx = idx;
      }
    }
  }

  async function ensureActiveModeData(docId) {
    if (state.readerMode === "original") {
      if (!state.activeOriginalData || state.activeDocId !== docId) {
        state.activeOriginalData = await apiJson(`/api/documents/${docId}/original`);
        const orig = state.activeOriginalData.original || {};
        state.origPdfPage = 1;
        state.origActiveSheetIdx = 0;
        state.origActiveSlideNum = 1;
        state.origImageActualSize = false;
        state.pdfRenderedKey = null;
        state.origTextSubMode = orig.is_csv ? "table" : "lines";
      }
      state.activeDocData = state.activeOriginalData;
    } else {
      if (!state.activeConvertedData || state.activeDocId !== docId) {
        state.activeConvertedData = await apiJson(`/api/documents/${docId}/content`);
      }
      state.activeDocData = state.activeConvertedData;
    }
  }

  async function switchReaderMode(mode) {
    state.readerMode = mode;
    $$("#readerModeSeg .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.rmode === mode);
    });
    if (state.activeDocId == null) return;

    const needsFetch =
      (mode === "original" && !state.activeOriginalData) ||
      (mode === "converted" && !state.activeConvertedData);
    if (needsFetch) {
      const vp = $("#readerViewport");
      vp.classList.remove("orig-flex-viewport");
      vp.innerHTML = `<div class="empty-state">Loading ${mode === "original" ? "original file" : "converted Markdown"}…</div>`;
      state.pdfRenderedKey = null;
    }
    try {
      await ensureActiveModeData(state.activeDocId);
      const ch = getActiveHighlightChunk(state.activeDocData);
      if (ch) syncOriginalLocationFromChunk(ch);
      renderActiveDocument();
    } catch (err) {
      $("#readerViewport").innerHTML = `<div class="empty-state">Failed to load file: ${escHtml(err.message)}</div>`;
    }
  }

  function getActiveHighlightChunk(data) {
    if (!data || !Array.isArray(data.chunks) || data.chunks.length === 0) return null;
    if (state.highlightChunkId != null) {
      const found = data.chunks.find((c) => c.chunk_id === state.highlightChunkId);
      if (found) return found;
    }
    if (state.highlightStartLine != null) {
      const found = data.chunks.find(
        (c) => c.start_line <= state.highlightStartLine && c.end_line >= state.highlightStartLine
      );
      if (found) return found;
    }
    return null;
  }

  async function openDocumentInReader(docId, opts = {}) {
    switchView("explore");

    state.highlightChunkId = opts.chunkId ?? null;
    state.highlightStartLine = opts.startLine ?? null;
    state.highlightEndLine = opts.endLine ?? null;
    state.highlightEntityName = opts.entityName ?? null;
    if (opts.occurrences) {
      state.highlightOccurrences = opts.occurrences;
      state.highlightOccIdx = opts.occIdx ?? 0;
    } else if (!opts.keepOccurrences) {
      state.highlightOccurrences = [];
      state.highlightOccIdx = 0;
    }

    const docChanged = state.activeDocId !== docId;
    if (docChanged) {
      state.activeDocId = docId;
      state.activeOriginalData = null;
      state.activeConvertedData = null;
      state.activeDocData = null;
      state.pdfRenderedKey = null;
      renderDocTree($("#docTreeFilter").value || "");
      const vp = $("#readerViewport");
      vp.classList.remove("orig-flex-viewport");
      vp.innerHTML = `<div class="empty-state">Loading ${state.readerMode === "original" ? "original file" : "file content"}…</div>`;
    }

    try {
      await ensureActiveModeData(docId);
    } catch (err) {
      $("#readerViewport").innerHTML = `<div class="empty-state">Failed to load file: ${escHtml(err.message)}</div>`;
      return;
    }

    // Resolve chunk line range & original location (page/sheet/slide)
    const ch = getActiveHighlightChunk(state.activeDocData);
    if (ch) {
      state.highlightChunkId = ch.chunk_id;
      if (state.highlightStartLine == null) state.highlightStartLine = ch.start_line;
      if (state.highlightEndLine == null) state.highlightEndLine = ch.end_line;
      syncOriginalLocationFromChunk(ch);
    }

    renderActiveDocument();
  }

  function renderActiveDocument() {
    const data = state.activeDocData;
    if (!data) return;
    const doc = data.document;
    const isOriginal = state.readerMode === "original";
    const orig = isOriginal ? (data.original || {}) : null;

    $$("#readerModeSeg .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.rmode === state.readerMode);
    });

    $("#readerFileName").textContent = doc.file_name;

    // Header subtitle & source badge
    const srcBadge = $("#readerSourceBadge");
    srcBadge.classList.remove("hidden");

    if (isOriginal) {
      let metaExtra = `${formatBytes(doc.file_size)} · ${data.chunks.length} chunks`;
      let badgeTxt = `Original File (${doc.file_ext || "text"})`;
      if (orig.viewer_type === "pdf") {
        metaExtra = `${orig.page_count || "?"} pages · ${formatBytes(doc.file_size)} · ${data.chunks.length} chunks`;
        badgeTxt = `Original PDF${orig.page_count ? ` (${orig.page_count}p)` : ""}`;
      } else if (orig.viewer_type === "spreadsheet") {
        const sc = (orig.sheets || []).length;
        metaExtra = `${sc} sheet(s) · ${formatBytes(doc.file_size)} · ${data.chunks.length} chunks`;
        badgeTxt = `Original Workbook (${sc} sheet${sc === 1 ? "" : "s"})`;
      } else if (orig.viewer_type === "docx") {
        const bc = (orig.blocks || []).length;
        metaExtra = `${bc} blocks · ${formatBytes(doc.file_size)} · ${data.chunks.length} chunks`;
        badgeTxt = orig.converted_from ? `Original ${orig.converted_from.toUpperCase()}` : "Original DOCX";
      } else if (orig.viewer_type === "slides") {
        const sc = orig.slide_count || (orig.slides || []).length;
        metaExtra = `${sc} slide(s) · ${formatBytes(doc.file_size)} · ${data.chunks.length} chunks`;
        badgeTxt = `Original Slides (${sc})`;
      } else if (orig.viewer_type === "text") {
        metaExtra = `${orig.total_lines || 0} lines · ${formatBytes(doc.file_size)} · ${data.chunks.length} chunks`;
        badgeTxt = `Original Source (${doc.file_ext || "text"})`;
      } else if (orig.viewer_type === "image") {
        badgeTxt = `Original Image (${doc.file_ext || ""})`;
      } else if (orig.viewer_type === "missing") {
        badgeTxt = "Original Missing on Disk";
      } else if (orig.viewer_type === "binary" || orig.viewer_type === "error") {
        badgeTxt = "Original Preview Unavailable";
      }
      $("#readerFilePath").textContent = `${doc.file_path}  (${metaExtra})`;
      srcBadge.textContent = badgeTxt;
    } else {
      $("#readerFilePath").textContent = `${doc.file_path}  (${data.total_lines || 0} lines · ${data.chunks.length} chunks)`;
      const srcLabels = {
        temp_md: "Converted Markdown (.temp)",
        source_file: "Original Text Source",
        chunks_reconstructed: "Reconstructed from DB Chunks",
      };
      srcBadge.textContent = srcLabels[data.content_source] || data.content_source;
    }

    const showGalaxyBtn = $("#readerShowInGalaxyBtn");
    showGalaxyBtn.classList.remove("hidden");

    const openRawBtn = $("#readerOpenRawBtn");
    if (doc.source_exists) {
      openRawBtn.href = `/api/documents/${doc.id}/raw`;
      openRawBtn.classList.remove("hidden");
    } else {
      openRawBtn.classList.add("hidden");
    }

    // Highlight Banner
    const activeChunk = getActiveHighlightChunk(data);
    const banner = $("#readerHighlightBanner");
    if (state.highlightStartLine != null || state.highlightEntityName || activeChunk) {
      banner.classList.remove("hidden");
      const parts = [];
      if (state.highlightEntityName) {
        parts.push(`<strong>Entity:</strong> ${escHtml(state.highlightEntityName)}`);
      }
      if (activeChunk && activeChunk.page_or_sheet && activeChunk.page_or_sheet !== "Document") {
        parts.push(`<strong>Location:</strong> ${escHtml(activeChunk.page_or_sheet)}`);
      }
      if (activeChunk && activeChunk.section_title) {
        parts.push(`<strong>Section:</strong> ${escHtml(activeChunk.section_title)}`);
      }
      if (!isOriginal || (orig && orig.viewer_type === "text")) {
        if (state.highlightStartLine != null) {
          const endL = state.highlightEndLine || state.highlightStartLine;
          parts.push(`<strong>Lines:</strong> ${state.highlightStartLine}–${endL}`);
        }
      }
      if (state.highlightOccurrences.length > 1) {
        parts.push(`<strong>Occurrence:</strong> ${state.highlightOccIdx + 1} / ${state.highlightOccurrences.length}`);
      }
      $("#readerHighlightInfo").innerHTML = parts.join(" &nbsp;·&nbsp; ") || "Active chunk highlighted";

      const multi = state.highlightOccurrences.length > 1;
      $("#readerPrevOccBtn").classList.toggle("hidden", !multi);
      $("#readerNextOccBtn").classList.toggle("hidden", !multi);
    } else {
      banner.classList.add("hidden");
    }

    // Chunk Strip Navigator
    const strip = $("#readerChunkStrip");
    if (data.chunks.length > 0) {
      strip.classList.remove("hidden");
      strip.innerHTML = data.chunks
        .map((ch) => {
          const active = ch.chunk_id === state.highlightChunkId ? "active" : "";
          const loc = ch.page_or_sheet && ch.page_or_sheet !== "Document" ? ch.page_or_sheet : "";
          const label = loc || ch.section_title || `Chunk #${ch.chunk_index + 1}`;
          const shortLbl = label.length > 24 ? label.slice(0, 23) + "…" : label;
          const suffix = loc ? "" : ` (L${ch.start_line})`;
          return `<button class="chunk-pill ${active}" data-strip-chunk="${ch.chunk_id}" title="${escHtml(ch.position_label)}">${escHtml(shortLbl)}${suffix}</button>`;
        })
        .join("");

      strip.querySelectorAll("[data-strip-chunk]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const cid = Number(btn.dataset.stripChunk);
          const ch = data.chunks.find((c) => c.chunk_id === cid);
          if (!ch) return;
          state.highlightChunkId = ch.chunk_id;
          state.highlightStartLine = ch.start_line;
          state.highlightEndLine = ch.end_line;
          syncOriginalLocationFromChunk(ch);
          renderActiveDocument();
        });
      });
    } else {
      strip.classList.add("hidden");
    }

    // Render content viewport
    if (isOriginal) {
      renderOriginalContent(data, activeChunk);
    } else {
      state.pdfRenderedKey = null;
      renderConvertedContent(data);
    }

    // Render Right Sidebar context
    $("#docEntityCount").textContent = String(data.entities.length);
    renderDocContextRightbar(data);
  }

  // ==================== ORIGINAL FILE VIEWERS ====================
  function renderOriginalContent(data, activeChunk) {
    const orig = data.original || { viewer_type: "missing" };
    const doc = data.document;
    const viewport = $("#readerViewport");

    if (orig.viewer_type === "pdf") {
      renderOriginalPdf(doc, orig);
      return;
    }

    state.pdfRenderedKey = null;

    if (orig.viewer_type === "spreadsheet") {
      renderOriginalSpreadsheet(doc, orig, activeChunk);
    } else if (orig.viewer_type === "docx") {
      renderOriginalDocx(doc, orig, activeChunk);
    } else if (orig.viewer_type === "slides") {
      renderOriginalSlides(doc, orig, activeChunk);
    } else if (orig.viewer_type === "text") {
      renderOriginalText(doc, orig, activeChunk);
    } else if (orig.viewer_type === "image") {
      renderOriginalImage(doc, orig);
    } else {
      viewport.classList.remove("orig-flex-viewport");
      const reason = orig.reason || "Original file could not be rendered inline.";
      viewport.innerHTML = `
        <div class="empty-state">
          <div class="empty-icon">📄</div>
          <h3>Original File Preview Unavailable</h3>
          <p>${escHtml(reason)}</p>
          <div style="display:flex;gap:10px;margin-top:16px;flex-wrap:wrap;justify-content:center">
            ${doc.source_exists ? `<a class="btn-secondary" href="/api/documents/${doc.id}/raw?download=1" target="_blank" rel="noopener">Download Original ↗</a>` : ""}
            <button id="btnFallbackConverted" class="btn-primary">View Converted MD / Indexed Chunks</button>
          </div>
        </div>
      `;
      const fb = $("#btnFallbackConverted");
      if (fb) fb.addEventListener("click", () => switchReaderMode("converted"));
    }
  }

  function renderOriginalPdf(doc, orig) {
    const viewport = $("#readerViewport");
    const totalPages = orig.page_count || 0;
    const curPage = totalPages > 0 ? Math.max(1, Math.min(totalPages, state.origPdfPage || 1)) : (state.origPdfPage || 1);
    state.origPdfPage = curPage;

    const key = `${doc.id}:${curPage}`;
    if (state.pdfRenderedKey === key && viewport.querySelector(".orig-pdf-frame")) {
      // Already displaying this exact doc+page; avoid flickering iframe reload
      const inp = $("#origPdfPageInput");
      if (inp) inp.value = String(curPage);
      return;
    }

    viewport.classList.add("orig-flex-viewport");
    const pdfUrl = `${orig.raw_url}?p=${curPage}#page=${curPage}&view=FitH`;
    viewport.innerHTML = `
      <div class="orig-toolbar">
        <div class="orig-toolbar-group">
          <button id="origPdfPrevBtn" class="btn-secondary compact" ${curPage <= 1 ? "disabled" : ""}>‹ Prev</button>
          <span class="orig-toolbar-meta">Page</span>
          <input id="origPdfPageInput" class="orig-page-input" type="number" min="1" ${totalPages ? `max="${totalPages}"` : ""} value="${curPage}" />
          <span class="orig-toolbar-meta">${totalPages ? `/ ${totalPages}` : ""}</span>
          <button id="origPdfNextBtn" class="btn-secondary compact" ${totalPages && curPage >= totalPages ? "disabled" : ""}>Next ›</button>
        </div>
        <div class="orig-toolbar-group">
          <span class="orig-toolbar-meta">Native PDF Viewer</span>
          <a class="btn-secondary compact" href="${orig.raw_url}#page=${curPage}" target="_blank" rel="noopener">Open in New Tab ↗</a>
        </div>
      </div>
      <div class="orig-pdf-wrap">
        <iframe class="orig-pdf-frame" src="${escHtml(pdfUrl)}" title="${escHtml(doc.file_name)}"></iframe>
      </div>
    `;
    state.pdfRenderedKey = key;

    const goPage = (p) => {
      const next = Math.max(1, totalPages ? Math.min(totalPages, p) : p);
      if (next === state.origPdfPage) return;
      state.origPdfPage = next;
      renderOriginalPdf(doc, orig);
    };

    const prevBtn = $("#origPdfPrevBtn");
    const nextBtn = $("#origPdfNextBtn");
    const pageInp = $("#origPdfPageInput");
    if (prevBtn) prevBtn.addEventListener("click", () => goPage(state.origPdfPage - 1));
    if (nextBtn) nextBtn.addEventListener("click", () => goPage(state.origPdfPage + 1));
    if (pageInp) {
      pageInp.addEventListener("change", () => {
        const v = Number(pageInp.value);
        if (Number.isFinite(v) && v >= 1) goPage(Math.floor(v));
      });
      pageInp.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          const v = Number(pageInp.value);
          if (Number.isFinite(v) && v >= 1) goPage(Math.floor(v));
        }
      });
    }
  }

  function extractChunkMatchTokens(chunk) {
    if (!chunk || !chunk.content) return [];
    const lines = String(chunk.content)
      .split("\n")
      .map((l) => l.replace(/<!--[\s\S]*?-->/g, "").replace(/^[#>*|\s-]+/, "").trim())
      .filter((l) => l.length >= 6 && !/^[-|:\s]+$/.test(l));
    const tokens = [];
    for (const line of lines.slice(0, 6)) {
      if (line.includes("|")) {
        for (const cell of line.split("|")) {
          const c = cell.trim();
          if (c.length >= 4 && !/^[-:\s]+$/.test(c)) tokens.push(c.toLowerCase());
        }
      } else {
        tokens.push(line.slice(0, 80).toLowerCase());
      }
      if (tokens.length >= 8) break;
    }
    return tokens;
  }

  function renderOriginalSpreadsheet(doc, orig, activeChunk) {
    const viewport = $("#readerViewport");
    viewport.classList.add("orig-flex-viewport");

    const sheets = orig.sheets || [];
    if (sheets.length === 0) {
      viewport.innerHTML = `<div class="empty-state">This workbook has no sheets.</div>`;
      return;
    }

    const activeIdx = Math.max(0, Math.min(sheets.length - 1, state.origActiveSheetIdx || 0));
    state.origActiveSheetIdx = activeIdx;
    const sheet = sheets[activeIdx];
    const term = state.highlightEntityName;
    const termLower = (term || "").toLowerCase();
    const chunkTokens = extractChunkMatchTokens(activeChunk);

    const tabsHtml = sheets
      .map(
        (sh, idx) => `
        <button class="orig-sheet-tab${idx === activeIdx ? " active" : ""}" data-sheet-idx="${idx}">
          <span>${escHtml(sh.name)}</span>
          <span class="orig-sheet-dim">${sh.total_rows}×${sh.total_cols}</span>
        </button>
      `
      )
      .join("");

    const noticeHtml =
      sheet.truncated_rows || sheet.truncated_cols
        ? `<div class="orig-notice-bar">Showing ${sheet.shown_rows} of ${sheet.total_rows} rows and ${sheet.shown_cols} of ${sheet.total_cols} columns for smooth performance. Use <strong>Open Raw ↗</strong> to download the full workbook.</div>`
        : "";

    let tableHtml = "";
    let firstMatchedRowId = null;

    if (!sheet.rows || sheet.rows.length === 0) {
      tableHtml = `<div class="empty-state" style="padding:40px">Sheet "${escHtml(sheet.name)}" is empty.</div>`;
    } else {
      const colHeaders = (sheet.col_headers || [])
        .map((ch) => `<th>${escHtml(ch)}</th>`)
        .join("");

      const bodyRows = sheet.rows
        .map((rowObj) => {
          const rowTextLower = rowObj.cells.map((c) => c.v || "").join(" ").toLowerCase();
          let isHl = false;
          if (termLower && termLower.length >= 2 && rowTextLower.includes(termLower)) {
            isHl = true;
          } else if (chunkTokens.length > 0 && rowTextLower.trim().length > 0) {
            let hits = 0;
            for (const tk of chunkTokens) {
              if (rowTextLower.includes(tk)) hits++;
            }
            if (hits >= 2 || (chunkTokens.length === 1 && hits === 1 && chunkTokens[0].length >= 10)) {
              isHl = true;
            }
          }
          const rowId = `orig-xl-r-${rowObj.r}`;
          if (isHl && !firstMatchedRowId) firstMatchedRowId = rowId;

          const tds = rowObj.cells
            .map((cell) => {
              const attrs = [];
              if (cell.cs && cell.cs > 1) attrs.push(`colspan="${cell.cs}"`);
              if (cell.rs && cell.rs > 1) attrs.push(`rowspan="${cell.rs}"`);
              if (cell.num) attrs.push(`class="num"`);
              const htmlVal = highlightTermHtml(cell.v || "", term);
              return `<td ${attrs.join(" ")}>${htmlVal || "&nbsp;"}</td>`;
            })
            .join("");

          return `<tr id="${rowId}" class="${isHl ? "orig-row-hl" : ""}"><td class="orig-row-num">${rowObj.r}</td>${tds}</tr>`;
        })
        .join("");

      tableHtml = `
        <table class="orig-xlsx-table">
          <thead><tr><th class="orig-row-num">#</th>${colHeaders}</tr></thead>
          <tbody>${bodyRows}</tbody>
        </table>
      `;
    }

    const imgsHtml =
      sheet.images && sheet.images.length > 0
        ? `<div class="orig-sheet-images">${sheet.images.map((src) => `<img src="${src}" alt="Embedded worksheet image" />`).join("")}</div>`
        : "";

    viewport.innerHTML = `
      <div class="orig-sheet-tabs">${tabsHtml}</div>
      ${noticeHtml}
      <div class="orig-xlsx-scroll">${tableHtml}${imgsHtml}</div>
    `;

    viewport.querySelectorAll("[data-sheet-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.origActiveSheetIdx = Number(btn.dataset.sheetIdx);
        renderOriginalSpreadsheet(doc, orig, activeChunk);
      });
    });

    if (firstMatchedRowId) {
      const target = document.getElementById(firstMatchedRowId);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function renderDocxRunsHtml(runs, term) {
    if (!Array.isArray(runs) || runs.length === 0) return "";
    return runs
      .map((r) => {
        let h = highlightTermHtml(r.t || "", term);
        if (r.code) h = `<code>${h}</code>`;
        if (r.b) h = `<strong>${h}</strong>`;
        if (r.i) h = `<em>${h}</em>`;
        if (r.u) h = `<u>${h}</u>`;
        if (r.s) h = `<s>${h}</s>`;
        return h;
      })
      .join("");
  }

  function renderOriginalDocx(doc, orig, activeChunk) {
    const viewport = $("#readerViewport");
    viewport.classList.add("orig-flex-viewport");

    const blocks = orig.blocks || [];
    const term = state.highlightEntityName;
    const termLower = (term || "").toLowerCase();
    const secTitleLower = (activeChunk && activeChunk.section_title ? activeChunk.section_title : "")
      .replace(/^#+\s*/, "")
      .trim()
      .toLowerCase();
    const chunkTokens = extractChunkMatchTokens(activeChunk);

    let firstMatchBlockId = null;

    const blocksHtml = blocks
      .map((b, idx) => {
        const bid = `orig-docx-b-${idx}`;
        const plainLower = String(b.text || "").toLowerCase();
        let isHl = false;

        if (secTitleLower && secTitleLower.length >= 3 && plainLower.includes(secTitleLower)) {
          isHl = true;
        } else if (chunkTokens.length > 0 && plainLower.length >= 8) {
          for (const tk of chunkTokens) {
            if (tk.length >= 10 && plainLower.includes(tk.slice(0, 48))) {
              isHl = true;
              break;
            }
          }
        } else if (!activeChunk && termLower && termLower.length >= 2 && plainLower.includes(termLower)) {
          isHl = true;
        }

        if (b.type === "table") {
          const allCellsText = (b.rows || [])
            .map((r) => r.map((c) => c.text || "").join(" "))
            .join(" ")
            .toLowerCase();
          if (!isHl && termLower && termLower.length >= 2 && allCellsText.includes(termLower)) {
            isHl = true;
          }
          if (isHl && !firstMatchBlockId) firstMatchBlockId = bid;
          const rowsHtml = (b.rows || [])
            .map(
              (row) =>
                `<tr>${row
                  .map((cell) => {
                    const attrs = [];
                    if (cell.cs && cell.cs > 1) attrs.push(`colspan="${cell.cs}"`);
                    if (cell.rs && cell.rs > 1) attrs.push(`rowspan="${cell.rs}"`);
                    return `<td ${attrs.join(" ")}>${highlightTermHtml(cell.text || "", term) || "&nbsp;"}</td>`;
                  })
                  .join("")}</tr>`
            )
            .join("");
          return `<div id="${bid}" class="orig-docx-table-wrap${isHl ? " orig-block-hl" : ""}"><table class="orig-docx-table"><tbody>${rowsHtml}</tbody></table></div>`;
        }

        if (b.type === "image") {
          return `<img id="${bid}" class="orig-docx-img" src="${b.src}" alt="Embedded document image" />`;
        }

        if (isHl && !firstMatchBlockId) firstMatchBlockId = bid;
        const inner = renderDocxRunsHtml(b.runs, term) || highlightTermHtml(b.text || "", term);
        const hlCls = isHl ? " orig-block-hl" : "";

        if (b.type === "heading") {
          const lvl = Math.max(1, Math.min(6, Number(b.level || 1)));
          return `<h${lvl} id="${bid}" class="${hlCls.trim()}">${inner}</h${lvl}>`;
        }
        if (b.type === "list_item") {
          const bullet = b.list_kind === "number" ? "▸" : "•";
          return `<div id="${bid}" class="orig-docx-list-item${hlCls}">${bullet} ${inner}</div>`;
        }
        return `<p id="${bid}" class="${hlCls.trim()}">${inner}</p>`;
      })
      .join("");

    viewport.innerHTML = `
      <div class="orig-toolbar">
        <div class="orig-toolbar-group">
          <span class="orig-toolbar-meta">${orig.converted_from ? `Original ${orig.converted_from.toUpperCase()} Document` : "Original Word Document (.docx)"} · ${blocks.length} block(s)</span>
        </div>
        <div class="orig-toolbar-group">
          <a class="btn-secondary compact" href="/api/documents/${doc.id}/raw?download=1" target="_blank" rel="noopener">Download Original ↗</a>
        </div>
      </div>
      <div class="orig-docx-scroll">
        <div class="orig-docx-sheet">
          ${blocksHtml || '<div class="empty-state" style="padding:30px">Document has no readable blocks.</div>'}
        </div>
      </div>
    `;

    if (firstMatchBlockId) {
      const target = document.getElementById(firstMatchBlockId);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function renderOriginalSlides(doc, orig, activeChunk) {
    const viewport = $("#readerViewport");
    viewport.classList.add("orig-flex-viewport");

    const slides = orig.slides || [];
    if (slides.length === 0) {
      viewport.innerHTML = `<div class="empty-state">Presentation has no slides.</div>`;
      return;
    }

    const total = slides.length;
    const curSlide = Math.max(1, Math.min(total, state.origActiveSlideNum || 1));
    state.origActiveSlideNum = curSlide;
    const term = state.highlightEntityName;

    const toRender =
      state.origSlideMode === "single"
        ? slides.filter((s) => s.number === curSlide)
        : slides;

    const slideOptions = slides
      .map(
        (s) =>
          `<option value="${s.number}" ${s.number === curSlide ? "selected" : ""}>Slide ${s.number}${s.title ? `: ${escHtml(s.title.slice(0, 40))}` : ""}</option>`
      )
      .join("");

    const cardsHtml = toRender
      .map((s) => {
        const isHl = s.number === curSlide && (activeChunk != null || state.origSlideMode === "single");
        const itemsHtml = (s.items || [])
          .map((item) => {
            if (item.type === "text") {
              return (item.paragraphs || [])
                .map((p) => {
                  const lvl = Math.min(4, Number(p.level || 0));
                  const pad = lvl * 18;
                  const bullet = lvl > 0 ? "• " : "";
                  return `<div class="orig-slide-para" style="padding-left:${pad}px">${bullet}${highlightTermHtml(p.text, term)}</div>`;
                })
                .join("");
            }
            if (item.type === "table") {
              const rowsHtml = (item.rows || [])
                .map(
                  (r) =>
                    `<tr>${r.map((c) => `<td>${highlightTermHtml(c, term) || "&nbsp;"}</td>`).join("")}</tr>`
                )
                .join("");
              return `<div class="orig-docx-table-wrap"><table class="orig-docx-table"><tbody>${rowsHtml}</tbody></table></div>`;
            }
            if (item.type === "chart") {
              const rowsHtml = (item.rows || [])
                .map(
                  (r) =>
                    `<tr>${r.map((c) => `<td>${highlightTermHtml(c, term) || "&nbsp;"}</td>`).join("")}</tr>`
                )
                .join("");
              return `
                <div class="orig-docx-table-wrap">
                  ${item.title ? `<div class="orig-toolbar-meta" style="margin-bottom:6px">Chart: ${highlightTermHtml(item.title, term)}</div>` : ""}
                  ${rowsHtml ? `<table class="orig-docx-table"><tbody>${rowsHtml}</tbody></table>` : ""}
                </div>
              `;
            }
            if (item.type === "image") {
              return `<img class="orig-slide-img" src="${item.src}" alt="Slide ${s.number} image" />`;
            }
            return "";
          })
          .join("");

        const notesHtml = s.notes
          ? `<div class="orig-slide-notes"><strong>Speaker Notes</strong>${highlightTermHtml(s.notes, term)}</div>`
          : "";

        return `
          <article class="orig-slide-card${isHl ? " hl-slide" : ""}" id="orig-slide-${s.number}">
            <div class="orig-slide-header">
              <span class="orig-slide-badge">Slide ${s.number} / ${total}</span>
              <h3 class="orig-slide-title">${highlightTermHtml(s.title || `Slide ${s.number}`, term)}</h3>
            </div>
            <div class="orig-slide-body">
              ${itemsHtml || '<div class="orig-toolbar-meta">(No text or image shapes on this slide)</div>'}
            </div>
            ${notesHtml}
          </article>
        `;
      })
      .join("");

    viewport.innerHTML = `
      <div class="orig-toolbar">
        <div class="orig-toolbar-group">
          <button id="origSlidePrevBtn" class="btn-secondary compact" ${curSlide <= 1 ? "disabled" : ""}>‹ Prev</button>
          <select id="origSlideSelect" class="select-input" style="width:auto;max-width:260px;padding:4px 8px;font-size:11.5px">${slideOptions}</select>
          <button id="origSlideNextBtn" class="btn-secondary compact" ${curSlide >= total ? "disabled" : ""}>Next ›</button>
        </div>
        <div class="orig-toolbar-group">
          <div class="segmented compact" id="origSlideModeSeg">
            <button class="seg-btn${state.origSlideMode === "all" ? " active" : ""}" data-smode="all">All Slides</button>
            <button class="seg-btn${state.origSlideMode === "single" ? " active" : ""}" data-smode="single">Single Slide</button>
          </div>
          <a class="btn-secondary compact" href="/api/documents/${doc.id}/raw?download=1" target="_blank" rel="noopener">Download ↗</a>
        </div>
      </div>
      <div class="orig-slides-scroll">
        <div class="orig-slide-deck">${cardsHtml}</div>
      </div>
    `;

    const jumpSlide = (num) => {
      state.origActiveSlideNum = Math.max(1, Math.min(total, num));
      renderOriginalSlides(doc, orig, activeChunk);
    };

    const prev = $("#origSlidePrevBtn");
    const next = $("#origSlideNextBtn");
    const sel = $("#origSlideSelect");
    if (prev) prev.addEventListener("click", () => jumpSlide(state.origActiveSlideNum - 1));
    if (next) next.addEventListener("click", () => jumpSlide(state.origActiveSlideNum + 1));
    if (sel) sel.addEventListener("change", () => jumpSlide(Number(sel.value)));
    viewport.querySelectorAll("#origSlideModeSeg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.origSlideMode = b.dataset.smode;
        renderOriginalSlides(doc, orig, activeChunk);
      });
    });

    const target = document.getElementById(`orig-slide-${curSlide}`);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function resolveOriginalTextLineRange(origLines, activeChunk) {
    if (!activeChunk && state.highlightStartLine == null) return { start: null, end: null };

    // 1. Try matching active chunk text directly inside original file lines (eliminates 1-line loc-marker drift)
    if (activeChunk && activeChunk.content) {
      const chunkLines = String(activeChunk.content)
        .split("\n")
        .filter((l) => !/^\s*<!--\s*doc_rag:loc\b/.test(l));
      const firstNonEmpty = chunkLines.find((l) => l.trim().length > 0);
      if (firstNonEmpty) {
        const needle = firstNonEmpty.trim();
        const hint = Math.max(0, (activeChunk.start_line || 2) - 2);
        // Search near the hint first, then whole file
        const searchOrder = [];
        for (let d = 0; d <= 15; d++) {
          if (hint + d < origLines.length) searchOrder.push(hint + d);
          if (d > 0 && hint - d >= 0) searchOrder.push(hint - d);
        }
        for (const i of searchOrder) {
          if (origLines[i].trim() === needle || origLines[i].includes(needle)) {
            const span = Math.max(1, chunkLines.length);
            return { start: i + 1, end: Math.min(origLines.length, i + span) };
          }
        }
        for (let i = 0; i < origLines.length; i++) {
          if (origLines[i].trim() === needle) {
            const span = Math.max(1, chunkLines.length);
            return { start: i + 1, end: Math.min(origLines.length, i + span) };
          }
        }
      }
    }

    // 2. Fallback: subtract 1-line doc_rag:loc header offset if present
    if (state.highlightStartLine != null) {
      const s = Math.max(1, state.highlightStartLine - 1);
      const e = Math.max(s, (state.highlightEndLine || state.highlightStartLine) - 1);
      return { start: s, end: Math.min(origLines.length, e) };
    }
    return { start: null, end: null };
  }

  function renderOriginalText(doc, orig, activeChunk) {
    const viewport = $("#readerViewport");
    viewport.classList.add("orig-flex-viewport");

    const text = orig.text || "";
    const term = state.highlightEntityName;
    const isMd = !!orig.is_markdown;
    const isCsv = !!orig.is_csv && Array.isArray(orig.csv_rows);

    let subToggleHtml = "";
    if (isMd) {
      const cur = state.origTextSubMode === "preview" ? "preview" : "lines";
      subToggleHtml = `
        <div class="segmented compact" id="origTextModeSeg">
          <button class="seg-btn${cur === "lines" ? " active" : ""}" data-tmode="lines">Original Lines</button>
          <button class="seg-btn${cur === "preview" ? " active" : ""}" data-tmode="preview">Markdown Preview</button>
        </div>
      `;
    } else if (isCsv) {
      const cur = state.origTextSubMode === "raw" ? "raw" : "table";
      subToggleHtml = `
        <div class="segmented compact" id="origTextModeSeg">
          <button class="seg-btn${cur === "table" ? " active" : ""}" data-tmode="table">Table View</button>
          <button class="seg-btn${cur === "raw" ? " active" : ""}" data-tmode="raw">Raw Lines</button>
        </div>
      `;
    }

    const noticeHtml = orig.truncated
      ? `<div class="orig-notice-bar">Large file truncated to first 4 MB for fast preview. Use <strong>Open Raw ↗</strong> for the complete file.</div>`
      : "";

    let bodyHtml = "";
    let scrollTargetId = null;

    if (isCsv && state.origTextSubMode !== "raw") {
      const rows = orig.csv_rows || [];
      const head = rows[0] || [];
      const colHeaders = head.map((h) => `<th>${highlightTermHtml(h, term)}</th>`).join("");
      const bodyRows = rows
        .slice(1)
        .map((r, i) => {
          const rowText = r.join(" ").toLowerCase();
          const isHl = term && term.length >= 2 && rowText.includes(term.toLowerCase());
          const rid = `orig-csv-r-${i + 2}`;
          if (isHl && !scrollTargetId) scrollTargetId = rid;
          return `<tr id="${rid}" class="${isHl ? "orig-row-hl" : ""}"><td class="orig-row-num">${i + 2}</td>${r.map((c) => `<td>${highlightTermHtml(c, term) || "&nbsp;"}</td>`).join("")}</tr>`;
        })
        .join("");
      bodyHtml = `
        <div class="orig-xlsx-scroll">
          <table class="orig-xlsx-table">
            <thead><tr><th class="orig-row-num">1</th>${colHeaders}</tr></thead>
            <tbody>${bodyRows}</tbody>
          </table>
        </div>
      `;
    } else if (isMd && state.origTextSubMode === "preview") {
      bodyHtml = `<div class="orig-scroll-body"><div class="md-reader">${renderMiniMarkdown(text, term)}</div></div>`;
    } else {
      const lines = text.split("\n");
      const { start: hlStart, end: hlEnd } = resolveOriginalTextLineRange(lines, activeChunk);
      const rows = [];
      for (let i = 0; i < lines.length; i++) {
        const ln = i + 1;
        const inHl = hlStart != null && ln >= hlStart && ln <= hlEnd;
        const isStart = hlStart != null && ln === hlStart;
        const cls = `src-line${inHl ? " hl-chunk" : ""}${isStart ? " hl-chunk-start" : ""}`;
        rows.push(
          `<div class="${cls}" id="orig-line-${ln}"><span class="src-ln">${ln}</span><span class="src-txt">${highlightTermHtml(lines[i], term) || "&nbsp;"}</span></div>`
        );
      }
      if (hlStart != null) scrollTargetId = `orig-line-${Math.max(1, hlStart - 2)}`;
      bodyHtml = `<div class="orig-scroll-body"><div class="source-lines">${rows.join("")}</div></div>`;
    }

    viewport.innerHTML = `
      <div class="orig-toolbar">
        <div class="orig-toolbar-group">
          <span class="orig-toolbar-meta">Original File (${escHtml(orig.file_ext || "plain text")}) · ${orig.total_lines || 0} lines</span>
        </div>
        <div class="orig-toolbar-group">
          ${subToggleHtml}
          <a class="btn-secondary compact" href="/api/documents/${doc.id}/raw" target="_blank" rel="noopener">Raw File ↗</a>
        </div>
      </div>
      ${noticeHtml}
      ${bodyHtml}
    `;

    viewport.querySelectorAll("#origTextModeSeg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.origTextSubMode = b.dataset.tmode;
        renderOriginalText(doc, orig, activeChunk);
      });
    });

    if (scrollTargetId) {
      const target = document.getElementById(scrollTargetId);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function renderOriginalImage(doc, orig) {
    const viewport = $("#readerViewport");
    viewport.classList.add("orig-flex-viewport");
    const actual = !!state.origImageActualSize;
    viewport.innerHTML = `
      <div class="orig-toolbar">
        <div class="orig-toolbar-group">
          <span class="orig-toolbar-meta">Original Image (${escHtml(orig.file_ext || "")})</span>
        </div>
        <div class="orig-toolbar-group">
          <button id="origImgZoomBtn" class="btn-secondary compact">${actual ? "Fit to Viewport" : "Actual Size (100%)"}</button>
          <a class="btn-secondary compact" href="${orig.raw_url}" target="_blank" rel="noopener">Open in New Tab ↗</a>
        </div>
      </div>
      <div class="orig-image-scroll">
        <img class="orig-image-preview${actual ? " actual-size" : ""}" src="${orig.raw_url}" alt="${escHtml(doc.file_name)}" />
      </div>
    `;
    const btn = $("#origImgZoomBtn");
    if (btn) {
      btn.addEventListener("click", () => {
        state.origImageActualSize = !state.origImageActualSize;
        renderOriginalImage(doc, orig);
      });
    }
  }

  // ==================== CONVERTED MARKDOWN VIEWER (OPTIONAL TAB) ====================
  function renderConvertedContent(data) {
    const viewport = $("#readerViewport");
    viewport.classList.add("orig-flex-viewport");
    const sub = state.convertedSubMode === "markdown" ? "markdown" : "source";

    const toolbarHtml = `
      <div class="orig-toolbar">
        <div class="orig-toolbar-group">
          <span class="orig-toolbar-meta">Converted RAG Index View (${escHtml(data.content_source || "temp_md")})</span>
        </div>
        <div class="orig-toolbar-group">
          <div class="segmented compact" id="convSubModeSeg">
            <button class="seg-btn${sub === "source" ? " active" : ""}" data-cmode="source">Source Lines</button>
            <button class="seg-btn${sub === "markdown" ? " active" : ""}" data-cmode="markdown">Rendered Chunks</button>
          </div>
        </div>
      </div>
    `;

    let bodyHtml = "";
    let scrollTargetId = null;

    if (sub === "markdown") {
      const term = state.highlightEntityName;
      if (data.chunks && data.chunks.length > 0) {
        const blocks = data.chunks.map((ch) => {
          const isHl =
            ch.chunk_id === state.highlightChunkId ||
            (state.highlightStartLine != null &&
              ch.start_line <= state.highlightStartLine &&
              ch.end_line >= state.highlightStartLine);
          if (isHl && !scrollTargetId) scrollTargetId = `md-chunk-${ch.chunk_id}`;
          return `
            <div class="md-chunk-block${isHl ? " hl-chunk" : ""}" id="md-chunk-${ch.chunk_id}">
              <div class="md-chunk-tag">
                <span>${escHtml(ch.position_label)}</span>
                <span>Chunk #${ch.chunk_index + 1}</span>
              </div>
              ${renderMiniMarkdown(ch.content, term)}
            </div>
          `;
        });
        bodyHtml = `<div class="orig-scroll-body"><div class="md-reader">${blocks.join("")}</div></div>`;
      } else {
        bodyHtml = `<div class="orig-scroll-body"><div class="md-reader">${renderMiniMarkdown(data.content, term)}</div></div>`;
      }
    } else {
      const lines = (data.content || "").split("\n");
      const hlStart = state.highlightStartLine;
      const hlEnd = state.highlightEndLine || hlStart;
      const term = state.highlightEntityName;
      const rows = [];
      for (let i = 0; i < lines.length; i++) {
        const ln = i + 1;
        const inHl = hlStart != null && ln >= hlStart && ln <= hlEnd;
        const isStart = hlStart != null && ln === hlStart;
        const cls = `src-line${inHl ? " hl-chunk" : ""}${isStart ? " hl-chunk-start" : ""}`;
        rows.push(
          `<div class="${cls}" id="src-line-${ln}"><span class="src-ln">${ln}</span><span class="src-txt">${highlightTermHtml(lines[i], term) || "&nbsp;"}</span></div>`
        );
      }
      if (hlStart != null) scrollTargetId = `src-line-${Math.max(1, hlStart - 2)}`;
      bodyHtml = `<div class="orig-scroll-body"><div class="source-lines">${rows.join("")}</div></div>`;
    }

    viewport.innerHTML = `${toolbarHtml}${bodyHtml}`;

    viewport.querySelectorAll("#convSubModeSeg .seg-btn").forEach((b) => {
      b.addEventListener("click", () => {
        state.convertedSubMode = b.dataset.cmode;
        renderConvertedContent(data);
      });
    });

    if (scrollTargetId) {
      const target = document.getElementById(scrollTargetId);
      if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function highlightTermHtml(rawText, term) {
    const safe = escHtml(rawText);
    if (!term || term.length < 2) return safe;
    try {
      const re = new RegExp(`(${escRegex(escHtml(term))})`, "gi");
      return safe.replace(re, '<mark class="entity-mark">$1</mark>');
    } catch (_) {
      return safe;
    }
  }

  function renderMiniMarkdown(mdText, highlightTerm) {
    const lines = String(mdText || "").split("\n");
    const out = [];
    let inCode = false;
    let codeBuf = [];
    let inTable = false;
    let tableRows = [];

    const flushTable = () => {
      if (!inTable || tableRows.length === 0) return;
      const parseRow = (r) =>
        r.replace(/^\||\|$/g, "").split("|").map((c) => formatInline(c.trim(), highlightTerm));
      const head = parseRow(tableRows[0]);
      let bodyStart = 1;
      if (tableRows.length > 1 && /^[\s|:-]+$/.test(tableRows[1])) bodyStart = 2;
      let html = "<table><thead><tr>" + head.map((h) => `<th>${h}</th>`).join("") + "</tr></thead><tbody>";
      for (let i = bodyStart; i < tableRows.length; i++) {
        const cols = parseRow(tableRows[i]);
        html += "<tr>" + cols.map((c) => `<td>${c}</td>`).join("") + "</tr>";
      }
      html += "</tbody></table>";
      out.push(html);
      inTable = false;
      tableRows = [];
    };

    const formatInline = (text, term) => {
      let s = highlightTermHtml(text, term);
      s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
      s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      return s;
    };

    for (const line of lines) {
      if (line.trim().startsWith("```")) {
        flushTable();
        if (inCode) {
          out.push(`<pre><code>${escHtml(codeBuf.join("\n"))}</code></pre>`);
          codeBuf = [];
          inCode = false;
        } else {
          inCode = true;
        }
        continue;
      }
      if (inCode) {
        codeBuf.push(line);
        continue;
      }
      if (/^\s*\|.*\|\s*$/.test(line)) {
        inTable = true;
        tableRows.push(line.trim());
        continue;
      } else {
        flushTable();
      }

      const hm = line.match(/^(#{1,4})\s+(.+)$/);
      if (hm) {
        const lvl = hm[1].length;
        out.push(`<h${lvl}>${formatInline(hm[2], highlightTerm)}</h${lvl}>`);
      } else if (/^\s*>\s?/.test(line)) {
        out.push(`<blockquote>${formatInline(line.replace(/^\s*>\s?/, ""), highlightTerm)}</blockquote>`);
      } else if (/^\s*[-*]\s+/.test(line)) {
        out.push(`<p style="margin:3px 0 3px 14px">• ${formatInline(line.replace(/^\s*[-*]\s+/, ""), highlightTerm)}</p>`);
      } else if (line.trim() === "") {
        out.push("");
      } else {
        out.push(`<p>${formatInline(line, highlightTerm)}</p>`);
      }
    }
    flushTable();
    if (inCode) out.push(`<pre><code>${escHtml(codeBuf.join("\n"))}</code></pre>`);
    return out.join("\n");
  }

  function renderDocContextRightbar(data) {
    const box = $("#docContextList");
    if (state.readerRightTab === "entities") {
      if (!data.entities.length) {
        box.innerHTML = `<div class="empty-state" style="padding:20px">No entities extracted in this file.</div>`;
        return;
      }
      box.innerHTML = data.entities
        .map(
          (e) => `
          <div class="ctx-entity-row" data-ent-id="${e.id}" data-ent-name="${escHtml(e.name)}" data-first-chunk="${e.chunk_ids[0] || ""}" data-first-line="${e.first_line}">
            <div class="ctx-entity-left">
              <span class="dot" style="width:8px;height:8px;border-radius:50%;background:${getTypeColor(e.entity_type)};flex-shrink:0"></span>
              <div style="min-width:0">
                <div class="ctx-entity-name">${escHtml(e.name)}</div>
                <div class="ctx-entity-sub">${escHtml(e.entity_type)} · ${e.mention_count}x · L${e.first_line}</div>
              </div>
            </div>
            <button class="link-btn" data-ent-galaxy="${escHtml(e.node_id)}">Galaxy</button>
          </div>
        `
        )
        .join("");

      box.querySelectorAll("[data-ent-id]").forEach((row) => {
        row.addEventListener("click", (ev) => {
          if (ev.target.dataset.entGalaxy) {
            ev.stopPropagation();
            jumpToNodeInGalaxy(ev.target.dataset.entGalaxy);
            return;
          }
          const cid = row.dataset.firstChunk ? Number(row.dataset.firstChunk) : null;
          const ch = data.chunks.find((c) => c.chunk_id === cid);
          state.highlightEntityName = row.dataset.entName;
          state.highlightChunkId = cid;
          state.highlightStartLine = ch ? ch.start_line : Number(row.dataset.firstLine || 1);
          state.highlightEndLine = ch ? ch.end_line : state.highlightStartLine;
          if (ch) syncOriginalLocationFromChunk(ch);
          renderActiveDocument();
        });
      });
    } else if (state.readerRightTab === "relations") {
      if (!data.relations.length) {
        box.innerHTML = `<div class="empty-state" style="padding:20px">No relations extracted in this file.</div>`;
        return;
      }
      box.innerHTML = data.relations
        .map(
          (r) => `
          <div class="rel-card" style="cursor:pointer" data-rel-chunk="${r.chunk_id}" data-rel-src="${escHtml(r.source_name)}">
            <div class="rel-line">
              <strong>${escHtml(r.source_name)}</strong>
              <span class="rel-pill">${escHtml(r.relation_type)}</span>
              <strong>${escHtml(r.target_name)}</strong>
            </div>
            ${r.description ? `<div class="occ-pos">${escHtml(r.description)}</div>` : ""}
          </div>
        `
        )
        .join("");
      box.querySelectorAll("[data-rel-chunk]").forEach((card) => {
        card.addEventListener("click", () => {
          const cid = Number(card.dataset.relChunk);
          const ch = data.chunks.find((c) => c.chunk_id === cid);
          if (!ch) return;
          state.highlightChunkId = cid;
          state.highlightStartLine = ch.start_line;
          state.highlightEndLine = ch.end_line;
          state.highlightEntityName = card.dataset.relSrc;
          syncOriginalLocationFromChunk(ch);
          renderActiveDocument();
        });
      });
    } else {
      box.innerHTML = data.chunks
        .map(
          (ch) => {
            const locBadge =
              ch.page_or_sheet && ch.page_or_sheet !== "Document"
                ? ch.page_or_sheet
                : `L${ch.start_line}-${ch.end_line}`;
            return `
          <div class="occ-card" style="cursor:pointer" data-ch-jump="${ch.chunk_id}">
            <div class="occ-top">
              <span class="occ-file">Chunk #${ch.chunk_index + 1}</span>
              <span class="muted-count">${escHtml(locBadge)}</span>
            </div>
            <div class="occ-pos">${escHtml(ch.section_title || ch.page_or_sheet || ch.position_label)}</div>
            <div class="occ-excerpt">${escHtml(ch.content.slice(0, 140))}</div>
          </div>
        `;
          }
        )
        .join("");
      box.querySelectorAll("[data-ch-jump]").forEach((card) => {
        card.addEventListener("click", () => {
          const cid = Number(card.dataset.chJump);
          const ch = data.chunks.find((c) => c.chunk_id === cid);
          if (!ch) return;
          state.highlightChunkId = cid;
          state.highlightStartLine = ch.start_line;
          state.highlightEndLine = ch.end_line;
          syncOriginalLocationFromChunk(ch);
          renderActiveDocument();
        });
      });
    }
  }

  function jumpToNodeInGalaxy(nodeId) {
    switchView("galaxy");
    // Ensure node isn't filtered out
    if (!state.nodeById.has(nodeId)) {
      state.docFilter = "";
      state.relFilter = "";
      state.crossDocOnly = false;
      state.hiddenTypes.clear();
      $("#docFilterSelect").value = "";
      $("#relFilterSelect").value = "";
      $("#chkCrossDocOnly").checked = false;
      $$(".type-chip").forEach((c) => c.classList.remove("inactive"));
      rebuildVisibleGraph(false);
    }
    selectNode(nodeId, { center: true });
  }

  // ==================== ARCHITECTURE VIEW ====================
  async function loadArchitectureView() {
    const container = $("#architectureContent");
    container.innerHTML = `<div class="empty-state">Computing Knowledge Graph topology…</div>`;
    try {
      const arch = await apiJson("/api/architecture");
      state.architecture = arch;
      renderArchitecture(arch);
    } catch (err) {
      container.innerHTML = `<div class="empty-state">Error: ${escHtml(err.message)}</div>`;
    }
  }

  function renderArchitecture(arch) {
    const c = arch.meta.counts || {};
    const entTypes = arch.meta.entity_types || [];
    const relTypes = arch.meta.relation_types || [];
    const maxEnt = Math.max(1, ...entTypes.map((x) => x.count));
    const maxRel = Math.max(1, ...relTypes.map((x) => x.count));

    const container = $("#architectureContent");
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-value">${c.documents ?? 0}</div><div class="kpi-label">Indexed Documents</div></div>
        <div class="kpi-card"><div class="kpi-value">${c.chunks ?? 0}</div><div class="kpi-label">Indexed Chunks</div></div>
        <div class="kpi-card"><div class="kpi-value">${c.entities ?? 0}</div><div class="kpi-label">KG Entities</div></div>
        <div class="kpi-card"><div class="kpi-value">${c.relations ?? 0}</div><div class="kpi-label">KG Relations</div></div>
        <div class="kpi-card"><div class="kpi-value">${(arch.communities || []).length}</div><div class="kpi-label">Detected Clusters</div></div>
        <div class="kpi-card"><div class="kpi-value" style="font-size:17px">${escHtml(arch.meta.sqlite_vec_version)}</div><div class="kpi-label">sqlite-vec (dim ${arch.meta.embedding_dim})</div></div>
      </div>

      <div class="arch-grid">
        <div class="arch-card">
          <h3>Hotspot Entities (Gravity &amp; Fan-In/Out) <span>Top ${(arch.hotspots || []).length}</span></h3>
          <table class="arch-table">
            <thead><tr><th>Entity</th><th>Type</th><th>Deg</th><th>Files</th><th>Hotspot</th><th></th></tr></thead>
            <tbody>
              ${(arch.hotspots || []).map((h) => `
                <tr>
                  <td><strong>${escHtml(h.label)}</strong></td>
                  <td><span class="type-badge" style="color:${getTypeColor(h.entity_type)}">${escHtml(h.entity_type)}</span></td>
                  <td>${h.degree}</td>
                  <td>${h.doc_count}</td>
                  <td style="font-family:var(--font-mono)">${h.hotspot}</td>
                  <td>
                    <button class="link-btn" data-arch-node="${escHtml(h.id)}">Galaxy</button>
                    ${h.primary_doc_id != null ? ` · <button class="link-btn" data-arch-doc="${h.primary_doc_id}" data-arch-chunk="${h.primary_chunk_id || ''}" data-arch-line="${h.primary_line || 1}" data-arch-name="${escHtml(h.label)}">File</button>` : ""}
                  </td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>

        <div class="arch-card">
          <h3>Cross-Document Bridges (Shared Entities) <span>${(arch.doc_bridges || []).length} links</span></h3>
          ${(arch.doc_bridges || []).length === 0
            ? `<div class="inspector-desc">No entities are shared across multiple documents yet.</div>`
            : `<table class="arch-table">
                <thead><tr><th>Document A</th><th>Document B</th><th>Shared</th><th>Bridge Entities</th></tr></thead>
                <tbody>
                  ${arch.doc_bridges.slice(0, 15).map((b) => `
                    <tr>
                      <td><button class="link-btn" data-arch-open-doc="${b.source_doc_id}">${escHtml(b.source_file_name)}</button></td>
                      <td><button class="link-btn" data-arch-open-doc="${b.target_doc_id}">${escHtml(b.target_file_name)}</button></td>
                      <td style="font-family:var(--font-mono)">${b.shared_count}</td>
                      <td style="color:var(--text-secondary)">${escHtml(b.shared_entities.slice(0, 4).join(", "))}</td>
                    </tr>
                  `).join("")}
                </tbody>
              </table>`
          }
        </div>

        <div class="arch-card">
          <h3>Community Clusters (Label Propagation) <span>${(arch.communities || []).length}</span></h3>
          ${(arch.communities || []).slice(0, 10).map((cm) => `
            <div class="cluster-card">
              <div class="cluster-head">
                <strong style="color:${COMMUNITY_PALETTE[cm.id % COMMUNITY_PALETTE.length]}">Cluster #${cm.id + 1}: ${escHtml(cm.label)}</strong>
                <span class="muted-count">${cm.size} entities</span>
              </div>
              <div class="pill-list">
                ${(cm.top_entities || []).map((name) => `<span class="mini-pill" data-cluster-ent="${escHtml(name)}">${escHtml(name)}</span>`).join("")}
              </div>
            </div>
          `).join("")}
        </div>

        <div class="arch-card">
          <h3>Entity &amp; Relation Distribution</h3>
          <div style="margin-bottom:16px">
            ${entTypes.slice(0, 10).map((t) => `
              <div class="bar-row">
                <span class="bar-label">${escHtml(t.type)}</span>
                <div class="bar-track"><div class="bar-fill" style="width:${(t.count / maxEnt) * 100}%;background:${getTypeColor(t.type)}"></div></div>
                <span class="bar-num">${t.count}</span>
              </div>
            `).join("")}
          </div>
          <h3 style="margin-top:14px">Top Relation Types</h3>
          <div>
            ${relTypes.slice(0, 10).map((r) => `
              <div class="bar-row">
                <span class="bar-label" title="${escHtml(r.type)}">${escHtml(r.type)}</span>
                <div class="bar-track"><div class="bar-fill" style="width:${(r.count / maxRel) * 100}%;background:#818cf8"></div></div>
                <span class="bar-num">${r.count}</span>
              </div>
            `).join("")}
          </div>
        </div>
      </div>
    `;

    container.querySelectorAll("[data-arch-node]").forEach((btn) => {
      btn.addEventListener("click", () => jumpToNodeInGalaxy(btn.dataset.archNode));
    });
    container.querySelectorAll("[data-arch-doc]").forEach((btn) => {
      btn.addEventListener("click", () =>
        openDocumentInReader(Number(btn.dataset.archDoc), {
          chunkId: btn.dataset.archChunk ? Number(btn.dataset.archChunk) : null,
          startLine: Number(btn.dataset.archLine || 1),
          entityName: btn.dataset.archName,
        })
      );
    });
    container.querySelectorAll("[data-arch-open-doc]").forEach((btn) => {
      btn.addEventListener("click", () => openDocumentInReader(Number(btn.dataset.archOpenDoc)));
    });
    container.querySelectorAll("[data-cluster-ent]").forEach((pill) => {
      pill.addEventListener("click", () => {
        const target = state.rawGraph.nodes.find((n) => n.label === pill.dataset.clusterEnt);
        if (target) jumpToNodeInGalaxy(target.id);
      });
    });
  }

  // ==================== SEARCH VIEW ====================
  async function runSearchQuery(evt) {
    evt.preventDefault();
    const q = ($("#searchQueryInput").value || "").trim();
    if (!q) return;
    const mode = $("#searchModeSelect").value;
    const synthesize = $("#chkSynthesize").checked;
    const area = $("#searchResultsArea");
    area.innerHTML = `<div class="empty-state">Searching Knowledge Graph…</div>`;

    try {
      const res = await apiJson(
        `/api/search?q=${encodeURIComponent(q)}&mode=${encodeURIComponent(mode)}&synthesize=${synthesize ? "true" : "false"}&top_k=12`
      );
      renderSearchResults(res);
    } catch (err) {
      area.innerHTML = `<div class="empty-state">Search error: ${escHtml(err.message)}</div>`;
    }
  }

  function renderSearchResults(res) {
    const area = $("#searchResultsArea");
    const hits = res.hits || [];
    const matchedIds = res.matched_entity_ids || [];
    const triples = res.graph_context || [];

    let html = "";
    if (res.answer) {
      html += `<div class="answer-card"><strong style="color:var(--accent);display:block;margin-bottom:6px">Synthesized Answer</strong>${escHtml(res.answer)}</div>`;
    }

    if (matchedIds.length > 0 || triples.length > 0) {
      html += `
        <div class="arch-card" style="margin-bottom:14px">
          <h3>Knowledge Graph Context
            ${matchedIds.length ? `<button id="btnHighlightInGalaxy" class="btn-secondary compact">Highlight ${matchedIds.length} Entities in Galaxy ↗</button>` : ""}
          </h3>
          ${triples.slice(0, 10).map((t) => `
            <div class="rel-line" style="margin-bottom:5px">
              <strong>${escHtml(t.source)}</strong>
              <span class="rel-pill">${escHtml(t.relation)}</span>
              <strong>${escHtml(t.target)}</strong>
            </div>
          `).join("") || `<div class="inspector-desc">Matched ${matchedIds.length} graph entities.</div>`}
        </div>
      `;
    }

    if (hits.length === 0) {
      html += `<div class="empty-state">No matching chunks found for "${escHtml(res.query)}".</div>`;
    } else {
      html += hits
        .map((h, i) => {
          const sigs = [];
          if (h.signals && h.signals.vector_rank != null) sigs.push(`vec #${h.signals.vector_rank}`);
          if (h.signals && h.signals.fts_rank != null) sigs.push(`fts #${h.signals.fts_rank}`);
          if (h.signals && h.signals.graph_rank != null) sigs.push(`kg #${h.signals.graph_rank}`);
          return `
            <div class="hit-card">
              <div class="hit-header">
                <span class="hit-title">#${i + 1} · ${escHtml(h.file_name)}</span>
                <div class="hit-signals">
                  ${sigs.map((s) => `<span class="sig-badge">${escHtml(s)}</span>`).join("")}
                  <button class="btn-primary compact" data-hit-idx="${i}">Read in File ↗</button>
                </div>
              </div>
              <div class="occ-pos">${escHtml(h.position_label)}</div>
              <div class="hit-content">${highlightTermHtml(h.content, res.query)}</div>
            </div>
          `;
        })
        .join("");
    }

    area.innerHTML = html;

    area.querySelectorAll("[data-hit-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const h = hits[Number(btn.dataset.hitIdx)];
        openDocumentInReader(h.doc_id, {
          chunkId: h.chunk_id,
          startLine: h.start_line,
          endLine: h.end_line,
          entityName: (h.signals && h.signals.matched_entities && h.signals.matched_entities[0]) || res.query,
        });
      });
    });

    const hlBtn = $("#btnHighlightInGalaxy");
    if (hlBtn) {
      hlBtn.addEventListener("click", () => {
        switchView("galaxy");
        state.searchHighlightNodeIds = new Set(matchedIds);
        state.egoFocus = false;
        $("#chkEgoFocus").checked = false;
        if (matchedIds[0] && state.nodeById.has(matchedIds[0])) {
          focusCameraOnNode(matchedIds[0]);
        }
      });
    }
  }

  // ==================== QUICK SEARCH & NAVIGATION ====================
  function updateQuickSearch(query) {
    const dd = $("#quickSearchDropdown");
    const q = query.trim().toLowerCase();
    if (!q) {
      dd.classList.add("hidden");
      return;
    }

    const matches = state.rawGraph.nodes
      .filter((n) => n.label.toLowerCase().includes(q) || (n.description || "").toLowerCase().includes(q))
      .sort((a, b) => {
        const aStarts = a.label.toLowerCase().startsWith(q) ? 0 : 1;
        const bStarts = b.label.toLowerCase().startsWith(q) ? 0 : 1;
        if (aStarts !== bStarts) return aStarts - bStarts;
        return (b.hotspot || 0) - (a.hotspot || 0);
      })
      .slice(0, 14);

    if (matches.length === 0) {
      dd.innerHTML = `<div class="qs-item"><span class="qs-meta">No matching nodes or files</span></div>`;
    } else {
      dd.innerHTML = matches
        .map(
          (n) => `
          <div class="qs-item" data-qs-id="${escHtml(n.id)}">
            <span class="qs-label"><span style="color:${getNodeColor(n)}">●</span> ${escHtml(n.label)}</span>
            <span class="qs-meta">${escHtml(n.entity_type)}</span>
          </div>
        `
        )
        .join("");
      dd.querySelectorAll("[data-qs-id]").forEach((el) => {
        el.addEventListener("click", () => {
          dd.classList.add("hidden");
          $("#quickSearchInput").value = "";
          jumpToNodeInGalaxy(el.dataset.qsId);
        });
      });
    }
    dd.classList.remove("hidden");
  }

  function switchView(viewName) {
    state.view = viewName;
    $$(".mode-tab").forEach((t) => {
      const active = t.dataset.view === viewName;
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", active ? "true" : "false");
    });
    $$(".view-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `view-${viewName}`);
    });
    if (viewName === "architecture" && !state.architecture) {
      loadArchitectureView();
    }
    if (viewName === "explore" && state.activeDocId == null && state.documentsList.length > 0) {
      openDocumentInReader(state.documentsList[0].id);
    }
  }

  // ==================== EVENT BINDINGS ====================
  function bindUIEvents() {
    // Topbar tabs
    $$(".mode-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    // Quick search
    const qsInput = $("#quickSearchInput");
    qsInput.addEventListener("input", (e) => updateQuickSearch(e.target.value));
    qsInput.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        $("#quickSearchDropdown").classList.add("hidden");
        qsInput.blur();
      }
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".quick-search-wrap")) {
        $("#quickSearchDropdown").classList.add("hidden");
      }
    });

    // Controls panel collapse
    $("#toggleControlsBtn").addEventListener("click", () => {
      $("#galaxyControls").classList.add("hidden");
      $("#openControlsBtn").classList.remove("hidden");
    });
    $("#openControlsBtn").addEventListener("click", () => {
      $("#galaxyControls").classList.remove("hidden");
      $("#openControlsBtn").classList.add("hidden");
    });

    // Layout segmented control
    $$("#layoutSegmented .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#layoutSegmented .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.layout = btn.dataset.layout;
        applySpatialLayout();
      });
    });

    // Color mode & dropdown filters
    $("#colorModeSelect").addEventListener("change", (e) => {
      state.colorMode = e.target.value;
    });
    $("#docFilterSelect").addEventListener("change", (e) => {
      state.docFilter = e.target.value;
      rebuildVisibleGraph(true);
    });
    $("#relFilterSelect").addEventListener("change", (e) => {
      state.relFilter = e.target.value;
      rebuildVisibleGraph(false);
    });

    // Display checkboxes
    $("#chkShowDocs").addEventListener("change", (e) => {
      state.showDocs = e.target.checked;
      rebuildVisibleGraph(false);
    });
    $("#chkPulses").addEventListener("change", (e) => {
      state.showPulses = e.target.checked;
    });
    $("#chkLabels").addEventListener("change", (e) => {
      state.showLabels = e.target.checked;
    });
    $("#chkCrossDocOnly").addEventListener("change", (e) => {
      state.crossDocOnly = e.target.checked;
      rebuildVisibleGraph(true);
    });

    $("#resetTypeFiltersBtn").addEventListener("click", () => {
      state.hiddenTypes.clear();
      $$(".type-chip").forEach((c) => c.classList.remove("inactive"));
      rebuildVisibleGraph(false);
    });

    // Camera buttons
    $("#btnZoomFit").addEventListener("click", fitGraphToViewport);
    $("#btnZoomIn").addEventListener("click", () => {
      state.cam.zoom = Math.min(5.0, state.cam.zoom * 1.25);
    });
    $("#btnZoomOut").addEventListener("click", () => {
      state.cam.zoom = Math.max(0.08, state.cam.zoom / 1.25);
    });
    $("#btnRelayout").addEventListener("click", () => applySpatialLayout());

    // Ego bar controls
    $("#chkEgoFocus").addEventListener("change", async (e) => {
      state.egoFocus = e.target.checked;
      if (state.egoFocus) {
        await refreshEgoExpansion();
      } else {
        state.egoNodeIds = null;
        state.egoEdgeIds = null;
      }
    });

    $$("#hopsSegmented .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        $$("#hopsSegmented .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.egoHops = Number(btn.dataset.hops);
        state.egoFocus = true;
        $("#chkEgoFocus").checked = true;
        await refreshEgoExpansion();
      });
    });

    $$("#dirSegmented .seg-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        $$("#dirSegmented .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.egoDir = btn.dataset.dir;
        state.egoFocus = true;
        $("#chkEgoFocus").checked = true;
        await refreshEgoExpansion();
      });
    });

    $("#egoOpenFileBtn").addEventListener("click", () => {
      const node = state.nodeById.get(state.selectedNodeId);
      if (!node) return;
      if (node.kind === "document") {
        openDocumentInReader(node.doc_id);
      } else if (node.primary_doc_id != null) {
        openDocumentInReader(node.primary_doc_id, {
          chunkId: node.primary_chunk_id,
          startLine: node.primary_line,
          entityName: node.label,
        });
      }
    });

    $("#egoClearBtn").addEventListener("click", clearSelection);
    $("#closeInspectorBtn").addEventListener("click", clearSelection);

    // Explore view controls
    $("#docTreeFilter").addEventListener("input", (e) => renderDocTree(e.target.value));
    $$("#readerModeSeg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        switchReaderMode(btn.dataset.rmode);
      });
    });

    $$(".subtab").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$(".subtab").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.readerRightTab = btn.dataset.rtab;
        if (state.activeDocData) renderDocContextRightbar(state.activeDocData);
      });
    });

    $("#readerShowInGalaxyBtn").addEventListener("click", () => {
      if (state.activeDocId != null) jumpToNodeInGalaxy(`d:${state.activeDocId}`);
    });

    $("#readerClearHighlightBtn").addEventListener("click", () => {
      state.highlightChunkId = null;
      state.highlightStartLine = null;
      state.highlightEndLine = null;
      state.highlightEntityName = null;
      state.highlightOccurrences = [];
      renderActiveDocument();
    });

    const stepOcc = (delta) => {
      const list = state.highlightOccurrences;
      if (!list || list.length <= 1) return;
      const next = (state.highlightOccIdx + delta + list.length) % list.length;
      const o = list[next];
      openDocumentInReader(o.doc_id, {
        chunkId: o.chunk_id,
        startLine: o.start_line,
        endLine: o.end_line,
        entityName: state.highlightEntityName,
        occurrences: list,
        occIdx: next,
        keepOccurrences: true,
      });
    };
    $("#readerPrevOccBtn").addEventListener("click", () => stepOcc(-1));
    $("#readerNextOccBtn").addEventListener("click", () => stepOcc(1));

    // Search form
    $("#searchForm").addEventListener("submit", runSearchQuery);

    // Global keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName);
      if (e.key === "/" && !typing) {
        e.preventDefault();
        $("#quickSearchInput").focus();
        return;
      }
      if (e.key === "Escape") {
        clearSelection();
        return;
      }
      if (typing) return;
      if (e.key === "1") switchView("galaxy");
      else if (e.key === "2") switchView("explore");
      else if (e.key === "3") switchView("architecture");
      else if (e.key === "4") switchView("search");
      else if ((e.key === "f" || e.key === "F") && state.view === "galaxy") fitGraphToViewport();
    });
  }

  document.addEventListener("DOMContentLoaded", init);
})();
