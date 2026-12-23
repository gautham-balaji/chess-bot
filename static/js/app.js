/* ==========================================================================
   ExplainMate — frontend application
   Vanilla JS. No framework, no build step.

   Backend contract is FROZEN and unchanged:
     GET  /state   POST /move    POST /engine_move  POST /analyse
     POST /forfeit POST /reset   POST /game_stats
     GET  /model_info            POST /benchmark
   Exactly two requests per move (/move then /engine_move). No polling.
   The server remains authoritative for legality and for board state.
   ========================================================================== */
'use strict';

/* ── Piece art (Lichess cburnett, unchanged from the original UI) ────────── */
const PIECE_URL = {
  wP: 'https://lichess1.org/assets/piece/cburnett/wP.svg',
  wN: 'https://lichess1.org/assets/piece/cburnett/wN.svg',
  wB: 'https://lichess1.org/assets/piece/cburnett/wB.svg',
  wR: 'https://lichess1.org/assets/piece/cburnett/wR.svg',
  wQ: 'https://lichess1.org/assets/piece/cburnett/wQ.svg',
  wK: 'https://lichess1.org/assets/piece/cburnett/wK.svg',
  bP: 'https://lichess1.org/assets/piece/cburnett/bP.svg',
  bN: 'https://lichess1.org/assets/piece/cburnett/bN.svg',
  bB: 'https://lichess1.org/assets/piece/cburnett/bB.svg',
  bR: 'https://lichess1.org/assets/piece/cburnett/bR.svg',
  bQ: 'https://lichess1.org/assets/piece/cburnett/bQ.svg',
  bK: 'https://lichess1.org/assets/piece/cburnett/bK.svg',
};

const UNICODE = {
  wP: '♙', wN: '♘', wB: '♗', wR: '♖', wQ: '♕', wK: '♔',
  bP: '♟', bN: '♞', bB: '♝', bR: '♜', bQ: '♛', bK: '♚',
};

const PIECE_NAME = { P: 'pawn', N: 'knight', B: 'bishop', R: 'rook', Q: 'queen', K: 'king' };
const PIECE_VALUE = { P: 1, N: 3, B: 3, R: 5, Q: 9, K: 0 };

const FILES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
const RANKS = ['8', '7', '6', '5', '4', '3', '2', '1'];

const METRIC_DEFS = {
  material: 'Piece values (P=1, N/B=3, R=5, Q=9). Positive means White is ahead.',
  space:    'Squares each side attacks. More space means more available options.',
  center:   'Attacks on d4, e4, d5 and e5. Central control is a core chess idea.',
  mobility: 'Difference in the number of legal moves available.',
};

/* ── Application state ──────────────────────────────────────────────────── */
let pieces   = {};       // { square: pieceCode }
let legalMap = {};       // { fromSquare: [toSquare, ...] } — UX convenience only
let turn     = 'white';
let gameOver = false;
let busy     = false;
let thinking = false;

let selected  = null;
let topMoves  = [];
let activeIdx = 0;

let lastPlayerMove = null;   // { from, to }
let lastEngineMove = null;   // { from, to } — shown alongside, never replacing
let moveHistory    = [];
let capturedWhite  = [];
let capturedBlack  = [];
let lastMetrics    = null;

/* drag state */
let dragging  = false;
let dragFrom  = null;
let dragMoved = false;
let touchId   = null;
let touchSelectedNew = false;   // tap on own piece must not select-then-deselect

/* keyboard cursor (roving tabindex) */
let cursorSq = 'e2';

const squareEls = {};    // square name -> element
const pieceEls  = {};    // square name -> piece element (diff-rendered)

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ── DOM refs ───────────────────────────────────────────────────────────── */
const $ = (id) => document.getElementById(id);

const boardEl     = $('board');
const boardStack  = $('board-stack');
const overlayEl   = $('board-overlay');
const ghost       = $('ghost');
const statusEl    = $('status');
const turnTextEl  = $('turn-text');
const checkChip   = $('check-chip');
const liveRegion  = $('live-region');
const evalFill    = $('evalbar-fill');
const evalReadout = $('eval-readout');
const evalBig     = $('eval-big');
const evalDesc    = $('eval-desc');
const topMovesEl  = $('top-moves');
const whyPanel    = $('panel-why');
const whyMoveEl   = $('why-move');
const whyBodyEl   = $('why-body');
const enginePanel = $('panel-engine');
const engineBody  = $('engine-body');
const thinkingEl  = $('thinking');
const movelistEl  = $('movelist');
const metricGrid  = $('metric-grid');
const capTopRow   = $('cap-top');
const capBotRow   = $('cap-bottom');
const gameoverEl  = $('panel-gameover');
const btnAnalyse  = $('btn-analyse');
const toastRegion = $('toast-region');

/* ── Small helpers ──────────────────────────────────────────────────────── */
function announce(msg) { if (liveRegion) liveRegion.textContent = msg; }

function icon(name, cls) {
  return `<svg class="icon ${cls || ''}" aria-hidden="true"><use href="#i-${name}"></use></svg>`;
}

function fmtSigned(v) {
  const n = Number(v) || 0;
  return (n > 0 ? '+' : n < 0 ? '−' : '') + Math.abs(n);
}

/** Centipawns -> human pawn units, e.g. 71.8 -> "+0.72". */
function fmtPawns(cp) {
  const p = (Number(cp) || 0) / 100;
  const sign = p > 0 ? '+' : p < 0 ? '−' : '';
  return sign + Math.abs(p).toFixed(2);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function materialValue(list) {
  return (list || []).reduce((sum, code) => sum + (PIECE_VALUE[code[1]] || 0), 0);
}

/* ── Toasts (replaces the turn-badge hijack) ────────────────────────────── */
let toastTimer = null;
function toast(message, kind, action) {
  if (!toastRegion) return;
  toastRegion.innerHTML = '';
  const el = document.createElement('div');
  el.className = 'toast' + (kind === 'error' ? ' toast-error' : '');
  el.innerHTML =
    icon(kind === 'error' ? 'alert' : 'info') +
    `<div class="toast-body">${escapeHtml(message)}</div>`;
  if (action) {
    const btn = document.createElement('button');
    btn.className = 'toast-action';
    btn.textContent = action.label;
    btn.addEventListener('click', () => { toastRegion.innerHTML = ''; action.run(); });
    el.querySelector('.toast-body').appendChild(btn);
  }
  toastRegion.appendChild(el);
  announce(message);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toastRegion.innerHTML = ''; }, action ? 12000 : 5000);
}

/* ── Board construction (once) ──────────────────────────────────────────── */
function buildBoard() {
  const frag = document.createDocumentFragment();
  RANKS.forEach((rank, ri) => {
    FILES.forEach((file, fi) => {
      const name = file + rank;
      const sq = document.createElement('div');
      sq.className = 'sq ' + ((fi + ri) % 2 === 0 ? 'light' : 'dark');
      sq.id = 'sq-' + name;
      sq.dataset.sq = name;
      sq.setAttribute('role', 'gridcell');
      sq.tabIndex = -1;

      // Coordinates live inside the board so they scale with it.
      if (ri === 7) {
        const f = document.createElement('span');
        f.className = 'coord coord-file';
        f.setAttribute('aria-hidden', 'true');
        f.textContent = file;
        sq.appendChild(f);
      }
      if (fi === 0) {
        const r = document.createElement('span');
        r.className = 'coord coord-rank';
        r.setAttribute('aria-hidden', 'true');
        r.textContent = rank;
        sq.appendChild(r);
      }

      squareEls[name] = sq;
      frag.appendChild(sq);
    });
  });
  boardEl.appendChild(frag);
}

function squareLabel(name) {
  const code = pieces[name];
  if (!code) return `${name}, empty`;
  const colour = code[0] === 'w' ? 'white' : 'black';
  return `${name}, ${colour} ${PIECE_NAME[code[1]]}`;
}

function refreshSquareLabels() {
  for (const name in squareEls) squareEls[name].setAttribute('aria-label', squareLabel(name));
}

/* ── Diff-based piece rendering (replaces full teardown) ─────────────────── */
function renderPieces() {
  // remove pieces that moved away or changed identity
  for (const sq in pieceEls) {
    if (pieces[sq] !== pieceEls[sq].dataset.code) {
      pieceEls[sq].remove();
      delete pieceEls[sq];
    }
  }
  // add pieces that are new to their square
  for (const sq in pieces) {
    if (!pieceEls[sq]) {
      const d = document.createElement('div');
      d.className = 'piece';
      d.dataset.code = pieces[sq];
      d.style.backgroundImage = `url('${PIECE_URL[pieces[sq]]}')`;
      squareEls[sq].appendChild(d);
      pieceEls[sq] = d;
    }
  }
  refreshInteractivity();
  refreshSquareLabels();
}

/** FLIP-lite: slide the piece from its origin square into place. */
function animateMove(from, to) {
  if (reduceMotion) return;
  const el = pieceEls[to];
  if (!el || !squareEls[from]) return;
  const a = squareEls[from].getBoundingClientRect();
  const b = squareEls[to].getBoundingClientRect();
  const dx = a.left - b.left;
  const dy = a.top - b.top;
  if (!dx && !dy) return;
  el.style.transition = 'none';
  el.style.transform = `translate(${dx}px, ${dy}px)`;
  requestAnimationFrame(() => {
    el.style.transition = 'transform .18s cubic-bezier(.2,.7,.3,1)';
    el.style.transform = 'translate(0, 0)';
  });
}

function boardEnabled() { return !gameOver && !busy; }

function refreshInteractivity() {
  const enabled = boardEnabled();
  boardEl.classList.toggle('is-locked', !enabled);
  for (const name in squareEls) {
    const own = enabled && !!pieces[name] && legalMap[name] !== undefined;
    const target = enabled && !!selected && (legalMap[selected] || []).includes(name);
    squareEls[name].classList.toggle('can-move', own || target);
  }
}

/* ── Highlights ─────────────────────────────────────────────────────────── */
function clearClass(cls) {
  boardEl.querySelectorAll('.' + cls).forEach((el) => el.classList.remove(cls));
}

function clearSelection() {
  selected = null;
  clearClass('selected');
  boardEl.querySelectorAll('.legal-dot, .legal-ring').forEach((el) => el.remove());
  refreshInteractivity();
}

function selectSquare(name) {
  clearSelection();
  selected = name;
  squareEls[name].classList.add('selected');
  (legalMap[name] || []).forEach((dest) => {
    const marker = document.createElement('span');
    marker.className = pieces[dest] ? 'legal-ring' : 'legal-dot';
    squareEls[dest].appendChild(marker);
  });
  refreshInteractivity();
}

/** Both last moves are rendered together — the player's is never erased. */
function renderLastMoves() {
  clearClass('last-player');
  clearClass('last-engine');
  if (lastPlayerMove) {
    squareEls[lastPlayerMove.from]?.classList.add('last-player');
    squareEls[lastPlayerMove.to]?.classList.add('last-player');
  }
  if (lastEngineMove) {
    squareEls[lastEngineMove.from]?.classList.add('last-engine');
    squareEls[lastEngineMove.to]?.classList.add('last-engine');
  }
}

/** Check / checkmate derived from SAN suffix + the piece map. No backend change. */
function renderCheckState() {
  clearClass('in-check');
  clearClass('in-checkmate');
  checkChip.hidden = true;
  if (!moveHistory.length) return;
  const last = moveHistory[moveHistory.length - 1];
  if (!/[+#]/.test(last)) return;
  const mate = last.indexOf('#') !== -1;
  const kingCode = (turn === 'white' ? 'w' : 'b') + 'K';
  const sq = Object.keys(pieces).find((s) => pieces[s] === kingCode);
  if (sq) squareEls[sq].classList.add(mate ? 'in-checkmate' : 'in-check');
  checkChip.hidden = false;
  checkChip.textContent = mate ? 'Checkmate' : 'Check';
}

/* ── Move preview: analysis <-> board link ──────────────────────────────── */
function clearPreview() {
  clearClass('preview-from');
  clearClass('preview-to');
  overlayEl.innerHTML = '';
}

function previewMove(uci) {
  clearPreview();
  if (!uci || uci.length < 4 || !boardEnabled()) return;
  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  if (!squareEls[from] || !squareEls[to]) return;
  squareEls[from].classList.add('preview-from');
  squareEls[to].classList.add('preview-to');

  const pt = (sq) => ({
    x: (FILES.indexOf(sq[0]) + 0.5) * 12.5,
    y: (RANKS.indexOf(sq[1]) + 0.5) * 12.5,
  });
  const a = pt(from);
  const b = pt(to);
  // stop the line short of the target square so the arrowhead sits cleanly
  const dx = b.x - a.x, dy = b.y - a.y;
  const len = Math.hypot(dx, dy) || 1;
  const trim = 4.2;
  const ex = b.x - (dx / len) * trim;
  const ey = b.y - (dy / len) * trim;

  overlayEl.innerHTML =
    '<svg viewBox="0 0 100 100" width="100%" height="100%" aria-hidden="true">' +
      '<defs><marker id="pv-head" markerWidth="4" markerHeight="4" refX="2.4" refY="2" orient="auto">' +
        '<path d="M0,0 L4,2 L0,4 z" fill="rgba(201,168,76,0.8)"/></marker></defs>' +
      `<line x1="${a.x}" y1="${a.y}" x2="${ex}" y2="${ey}" ` +
        'stroke="rgba(201,168,76,0.8)" stroke-width="1.15" stroke-linecap="round" ' +
        'marker-end="url(#pv-head)"/>' +
    '</svg>';
}

/* ── Input: click ───────────────────────────────────────────────────────── */
function onSquareActivate(name) {
  if (!boardEnabled()) return;

  if (selected === name) { clearSelection(); return; }

  if (selected && (legalMap[selected] || []).includes(name)) {
    const from = selected;
    clearSelection();
    attemptMove(from, name);
    return;
  }

  if (pieces[name] && legalMap[name] !== undefined) selectSquare(name);
  else clearSelection();
}

boardEl.addEventListener('click', (e) => {
  const sq = e.target.closest('[data-sq]');
  if (!sq) return;
  if (dragMoved) { dragMoved = false; return; }
  onSquareActivate(sq.dataset.sq);
});

/* ── Input: mouse drag ──────────────────────────────────────────────────── */
boardEl.addEventListener('mousedown', (e) => {
  if (!boardEnabled() || e.button !== 0) return;
  const sqEl = e.target.closest('[data-sq]');
  if (!sqEl) return;
  const name = sqEl.dataset.sq;
  if (!pieces[name] || legalMap[name] === undefined) return;

  dragging = true;
  dragFrom = name;
  dragMoved = false;

  selectSquare(name);
  pieceEls[name]?.classList.add('is-dragging');

  ghost.style.backgroundImage = `url('${PIECE_URL[pieces[name]]}')`;
  ghost.style.display = 'block';
  sizeGhost();
  moveGhost(e.clientX, e.clientY);

  window.addEventListener('mousemove', onMouseMove);
  window.addEventListener('mouseup', onMouseUp);
  e.preventDefault();
});

function sizeGhost() {
  const r = squareEls.a1.getBoundingClientRect();
  ghost.style.width = r.width + 'px';
  ghost.style.height = r.height + 'px';
}
function moveGhost(x, y) { ghost.style.left = x + 'px'; ghost.style.top = y + 'px'; }

function onMouseMove(e) {
  if (!dragging) return;
  dragMoved = true;
  moveGhost(e.clientX, e.clientY);
}

function endDragVisuals() {
  ghost.style.display = 'none';
  if (dragFrom) pieceEls[dragFrom]?.classList.remove('is-dragging');
}

function onMouseUp(e) {
  if (!dragging) return;
  dragging = false;
  window.removeEventListener('mousemove', onMouseMove);
  window.removeEventListener('mouseup', onMouseUp);
  endDragVisuals();

  const from = dragFrom;
  dragFrom = null;
  if (!dragMoved) return;   // treated as a click by the click handler

  const to = squareFromPoint(e.clientX, e.clientY);
  if (to && to !== from && (legalMap[from] || []).includes(to)) {
    clearSelection();
    attemptMove(from, to);
  }
}

function squareFromPoint(x, y) {
  const target = document.elementFromPoint(x, y);
  const el = target ? target.closest('[data-sq]') : null;
  return el ? el.dataset.sq : null;
}

/* ── Input: touch ───────────────────────────────────────────────────────── */
boardEl.addEventListener('touchstart', (e) => {
  if (!boardEnabled()) return;
  const sqEl = e.target.closest('[data-sq]');
  if (!sqEl) return;
  const name = sqEl.dataset.sq;
  if (!pieces[name] || legalMap[name] === undefined) return;

  touchId = e.touches[0].identifier;
  dragging = true;
  dragFrom = name;
  dragMoved = false;
  touchSelectedNew = (selected !== name);

  selectSquare(name);
  pieceEls[name]?.classList.add('is-dragging');
  ghost.style.backgroundImage = `url('${PIECE_URL[pieces[name]]}')`;
  ghost.style.display = 'block';
  sizeGhost();
  moveGhost(e.touches[0].clientX, e.touches[0].clientY);
  e.preventDefault();
}, { passive: false });

boardEl.addEventListener('touchmove', (e) => {
  const t = Array.from(e.changedTouches).find((x) => x.identifier === touchId);
  if (!t) return;
  dragMoved = true;
  moveGhost(t.clientX, t.clientY);
  e.preventDefault();
}, { passive: false });

boardEl.addEventListener('touchend', (e) => {
  const t = Array.from(e.changedTouches).find((x) => x.identifier === touchId);
  if (!t) return;
  endDragVisuals();
  dragging = false;
  touchId = null;

  const from = dragFrom;
  dragFrom = null;

  if (!dragMoved) {
    // touchstart already selected this square; only a second tap should clear it
    if (touchSelectedNew) { touchSelectedNew = false; return; }
    onSquareActivate(from);
    return;
  }

  const to = squareFromPoint(t.clientX, t.clientY);
  if (to && to !== from && (legalMap[from] || []).includes(to)) {
    clearSelection();
    attemptMove(from, to);
  }
  e.preventDefault();
}, { passive: false });

boardEl.addEventListener('touchcancel', () => {
  endDragVisuals();
  dragging = false; dragFrom = null; touchId = null;
});

/* ── Input: keyboard ────────────────────────────────────────────────────── */
function setCursor(name, focus) {
  if (!squareEls[name]) return;
  squareEls[cursorSq]?.setAttribute('tabindex', '-1');
  cursorSq = name;
  squareEls[name].setAttribute('tabindex', '0');
  if (focus) squareEls[name].focus();
}

boardEl.addEventListener('keydown', (e) => {
  const sqEl = e.target.closest('[data-sq]');
  if (!sqEl) return;
  const name = sqEl.dataset.sq;
  let f = FILES.indexOf(name[0]);
  let r = RANKS.indexOf(name[1]);

  switch (e.key) {
    case 'ArrowRight': f = Math.min(7, f + 1); break;
    case 'ArrowLeft':  f = Math.max(0, f - 1); break;
    case 'ArrowUp':    r = Math.max(0, r - 1); break;
    case 'ArrowDown':  r = Math.min(7, r + 1); break;
    case 'Enter':
    case ' ':
      e.preventDefault();
      onSquareActivate(name);
      return;
    case 'Escape':
      if (selected) { e.preventDefault(); clearSelection(); }
      return;
    default: return;
  }
  e.preventDefault();
  setCursor(FILES[f] + RANKS[r], true);
});

boardEl.addEventListener('focusin', (e) => {
  const sqEl = e.target.closest('[data-sq]');
  if (sqEl) setCursor(sqEl.dataset.sq, false);
});

/* ── Promotion ──────────────────────────────────────────────────────────── */
function attemptMove(from, to) {
  const piece = pieces[from];
  if (!piece) return;
  const isPromo = (piece === 'wP' && to[1] === '8') || (piece === 'bP' && to[1] === '1');
  if (isPromo) showPromo(from, to, piece[0] === 'w');
  else sendMove(from + to);
}

function showPromo(from, to, isWhite) {
  const overlay = $('promo-overlay');
  const choices = $('promo-choices');
  choices.innerHTML = '';
  const codes = isWhite ? ['wQ', 'wR', 'wB', 'wN'] : ['bQ', 'bR', 'bB', 'bN'];
  const letters = ['q', 'r', 'b', 'n'];
  codes.forEach((code, i) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'promo-piece';
    btn.style.backgroundImage = `url('${PIECE_URL[code]}')`;
    btn.setAttribute('aria-label', 'Promote to ' + PIECE_NAME[code[1]]);
    btn.addEventListener('click', () => {
      overlay.classList.remove('show');
      sendMove(from + to + letters[i]);
    });
    choices.appendChild(btn);
  });
  overlay.classList.add('show');
  choices.firstChild?.focus();
}

/* ── Optimistic local move (reconciled against the server immediately) ──── */
function applyMoveLocally(map, uci) {
  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  const promo = uci.slice(4, 5);
  const code = map[from];
  if (!code) return map;
  const colour = code[0];
  const type = code[1];

  delete map[from];

  // en passant: a pawn changing file onto an empty square
  if (type === 'P' && from[0] !== to[0] && !map[to]) delete map[to[0] + from[1]];

  // castling: king travelling two files drags the rook with it
  if (type === 'K' && Math.abs(from.charCodeAt(0) - to.charCodeAt(0)) === 2) {
    const rank = from[1];
    if (to[0] === 'g' && map['h' + rank]) { map['f' + rank] = map['h' + rank]; delete map['h' + rank]; }
    if (to[0] === 'c' && map['a' + rank]) { map['d' + rank] = map['a' + rank]; delete map['a' + rank]; }
  }

  map[to] = promo ? colour + promo.toUpperCase() : code;
  return map;
}

/* ── Applying authoritative server state ────────────────────────────────── */
function applyState(data) {
  pieces = data.pieces || {};
  legalMap = data.legal_map || {};
  turn = data.turn || 'white';
  gameOver = !!data.game_over;
  moveHistory = data.move_history || [];
  capturedWhite = data.captured_white || [];
  capturedBlack = data.captured_black || [];
  renderPieces();
  renderLastMoves();
  renderCheckState();
  renderMoveList();
  renderCaptures();
  updateMetrics(data.metrics);
  setStatus();
}

/* ── Status ─────────────────────────────────────────────────────────────── */
function setStatus() {
  if (gameOver) {
    statusEl.dataset.state = 'over';
    turnTextEl.textContent = 'Game over';
  } else if (thinking) {
    statusEl.dataset.state = 'engine';
    turnTextEl.textContent = 'Engine is thinking';
  } else if (turn === 'white') {
    statusEl.dataset.state = 'you';
    turnTextEl.textContent = 'Your turn';
  } else {
    statusEl.dataset.state = 'engine';
    turnTextEl.textContent = 'Engine to move';
  }
  refreshInteractivity();
}

function showThinking(on) {
  thinking = on;
  thinkingEl.hidden = !on;
  setStatus();
}

/* ── The move flow — immediate feedback, no artificial delay ────────────── */
async function sendMove(uci) {
  if (busy || gameOver) return;

  const from = uci.slice(0, 2);
  const to = uci.slice(2, 4);
  const snapshotPieces = Object.assign({}, pieces);
  const snapshotLegal = legalMap;
  const snapshotPlayer = lastPlayerMove;
  const snapshotEngine = lastEngineMove;

  busy = true;
  clearSelection();
  clearPreview();

  // 1. Immediate optimistic feedback — piece moves and highlights update now.
  lastPlayerMove = { from, to };
  lastEngineMove = null;
  pieces = applyMoveLocally(Object.assign({}, pieces), uci);
  legalMap = {};
  renderPieces();
  renderLastMoves();
  animateMove(from, to);

  // 2. Engine-thinking state is raised immediately, not after /move returns.
  setTopMovesPending();
  showThinking(true);
  announce('Move played. Engine is thinking.');

  const rollback = () => {
    pieces = snapshotPieces;
    legalMap = snapshotLegal;
    lastPlayerMove = snapshotPlayer;
    lastEngineMove = snapshotEngine;
    renderPieces();
    renderLastMoves();
    renderCheckState();
  };

  try {
    const res1 = await fetch('/move', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ uci }),
    });
    const data1 = await res1.json();

    if (data1.error) {
      rollback();
      showThinking(false);
      busy = false;
      setStatus();
      renderTopMoves(topMoves);
      toast(data1.error, 'error');
      return;
    }

    // 3. Reconcile with the authoritative response.
    applyState(data1);
    lastPlayerMove = { from: data1.player_move.from, to: data1.player_move.to };
    renderLastMoves();

    if (data1.game_over) {
      showThinking(false);
      busy = false;
      finishGame(data1.result);
      return;
    }

    // 4. Engine move — the second and final request for this turn.
    const res2 = await fetch('/engine_move', { method: 'POST' });
    const data2 = await res2.json();
    showThinking(false);

    if (data2.error) {
      busy = false;
      setStatus();
      renderTopMoves([]);
      toast('Engine: ' + data2.error, 'error');
      return;
    }

    const eng = data2.engine;
    applyState(data2);
    lastEngineMove = { from: eng.from, to: eng.to };
    renderLastMoves();
    animateMove(eng.from, eng.to);
    renderEngineCard(eng);

    busy = false;                 // unlock before rendering Play buttons
    setStatus();
    renderTopMoves(eng.top_moves || []);

    if (data2.game_over) finishGame(data2.result);
    else announce(`Engine played ${eng.san}. Your turn.`);

  } catch (err) {
    rollback();
    showThinking(false);
    busy = false;
    setStatus();
    toast('Network error: ' + err.message, 'error', { label: 'Reload position', run: boot });
  }
}

/* ── Analyse ────────────────────────────────────────────────────────────── */
async function analysePosition() {
  if (gameOver || busy) return;
  busy = true;
  btnAnalyse.disabled = true;
  setTopMovesPending();
  refreshInteractivity();
  try {
    const res = await fetch('/analyse', { method: 'POST' });
    const data = await res.json();
    busy = false;
    btnAnalyse.disabled = false;
    if (data.error) {
      renderTopMoves(topMoves);
      toast(data.error, 'error');
    } else {
      updateMetrics(data.metrics);
      renderTopMoves(data.top_moves || []);
      announce('Analysis updated.');
    }
  } catch (e) {
    busy = false;
    btnAnalyse.disabled = false;
    renderTopMoves(topMoves);
    toast('Analysis failed: ' + e.message, 'error');
  }
  setStatus();
}

function playTopMove(uci) {
  if (gameOver || busy) return;
  sendMove(uci);
}

/* ── Evaluation & metrics ───────────────────────────────────────────────── */
function updateMetrics(m) {
  if (!m || !Object.keys(m).length) { clearEvaluation(); return; }
  lastMetrics = m;

  const cp = Number(m.cnn_eval) || 0;
  const pct = Math.max(2, Math.min(98, 50 + 50 * Math.tanh(cp / 400)));
  evalFill.style.setProperty('--eval-pct', pct + '%');
  evalReadout.textContent = fmtPawns(cp);
  evalBig.textContent = fmtPawns(cp);
  evalDesc.innerHTML =
    `<span title="Raw model output for this position">${cp.toFixed(1)} cp</span><br>` +
    (cp > 15 ? 'White is better' : cp < -15 ? 'Black is better' : 'Roughly balanced');

  renderMetricGrid(m);
}

function clearEvaluation() {
  evalFill.style.setProperty('--eval-pct', '50%');
  evalReadout.textContent = '—';
  evalBig.textContent = '—';
  evalDesc.textContent = gameOver ? 'Not evaluated (game over)' : 'No evaluation yet';
  renderMetricGrid(null);
}

function renderMetricGrid(m) {
  const keys = ['material', 'space', 'center', 'mobility'];
  metricGrid.innerHTML = keys.map((k) => `
    <div class="metric">
      <div class="metric-name">${k}</div>
      <div class="metric-value">${m ? fmtSigned(m[k] ?? 0) : '—'}</div>
      <div class="metric-def">${METRIC_DEFS[k]}</div>
    </div>`).join('');
}

/* ── Move history ───────────────────────────────────────────────────────── */
function renderMoveList() {
  if (!moveHistory.length) {
    movelistEl.innerHTML = '<li class="movelist-empty">No moves yet.</li>';
    return;
  }
  let html = '';
  for (let i = 0; i < moveHistory.length; i += 2) {
    const n = i / 2 + 1;
    const w = moveHistory[i];
    const b = moveHistory[i + 1];
    const wLatest = i === moveHistory.length - 1 ? ' latest' : '';
    const bLatest = i + 1 === moveHistory.length - 1 ? ' latest' : '';
    html += `<li><span class="num">${n}.</span>` +
            `<span class="ply${wLatest}">${escapeHtml(w)}</span>` +
            `<span class="ply${bLatest}">${b ? escapeHtml(b) : ''}</span></li>`;
  }
  movelistEl.innerHTML = html;
  movelistEl.scrollTop = movelistEl.scrollHeight;   // was scrollLeft on a vertical box
}

/* ── Captured pieces ────────────────────────────────────────────────────── */
function renderCaptures() {
  const delta = materialValue(capturedBlack) - materialValue(capturedWhite);
  // top rail = pieces YOU lost (engine captured them)
  fillCapRow(capTopRow, capturedWhite, 'Engine captured', delta < 0 ? -delta : 0);
  // bottom rail = pieces the ENGINE lost (you captured them)
  fillCapRow(capBotRow, capturedBlack, 'You captured', delta > 0 ? delta : 0);
}

function fillCapRow(row, list, label, advantage) {
  if (!list || !list.length) { row.hidden = true; return; }
  row.hidden = false;
  const order = ['wQ', 'bQ', 'wR', 'bR', 'wB', 'bB', 'wN', 'bN', 'wP', 'bP'];
  const sorted = list.slice().sort((a, b) => order.indexOf(a) - order.indexOf(b));
  row.innerHTML =
    `<span class="cap-label">${label}</span>` +
    `<span class="cap-pieces">${sorted.map((c) =>
      `<span title="${c}">${UNICODE[c] || c}</span>`).join('')}</span>` +
    (advantage > 0 ? `<span class="cap-delta">+${advantage}</span>` : '');
}

/* ── Best moves ─────────────────────────────────────────────────────────── */
function setTopMovesPending() {
  topMovesEl.innerHTML =
    '<div class="empty-note">' + icon('spark') + ' Calculating best moves…</div>';
  whyPanel.hidden = true;
}

function renderTopMoves(moves) {
  topMoves = moves || [];
  activeIdx = 0;

  if (gameOver) {
    topMovesEl.innerHTML = '<div class="empty-note">The game has finished.</div>';
    whyPanel.hidden = true;
    return;
  }
  if (!topMoves.length) {
    topMovesEl.innerHTML =
      '<div class="empty-note">Play a move, or choose Analyse, to see recommendations.</div>';
    whyPanel.hidden = true;
    return;
  }

  topMovesEl.innerHTML = '';
  topMoves.slice(0, 3).forEach((m, i) => {
    const row = document.createElement('div');
    row.className = 'move-row' + (i === 0 ? ' active' : '');
    row.dataset.uci = m.uci;
    row.setAttribute('role', 'button');
    row.tabIndex = 0;
    row.setAttribute('aria-label',
      `Suggestion ${i + 1}: ${m.san}, model evaluation ${fmtPawns(m.cnn_cp)}. Select to see why.`);
    row.innerHTML =
      `<span class="move-rank">${i + 1}</span>` +
      `<span class="move-main"><span class="move-san">${escapeHtml(m.san)}</span>` +
      `<span class="move-uci">${escapeHtml(m.uci)}</span></span>` +
      `<span class="move-eval" title="Model evaluation ${m.cnn_cp} cp · internal ranking score ${m.score}">` +
        `${fmtPawns(m.cnn_cp)}</span>`;

    const play = document.createElement('button');
    play.type = 'button';
    play.className = 'btn-play';
    play.innerHTML = icon('play') + 'Play';
    play.setAttribute('aria-label', 'Play ' + m.san);
    play.addEventListener('click', (e) => { e.stopPropagation(); playTopMove(m.uci); });
    row.appendChild(play);

    row.addEventListener('click', () => selectTopMove(i));
    row.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectTopMove(i); }
    });
    row.addEventListener('mouseenter', () => previewMove(m.uci));
    row.addEventListener('mouseleave', restoreActivePreview);
    row.addEventListener('focus', () => previewMove(m.uci));
    play.addEventListener('focus', () => previewMove(m.uci));

    topMovesEl.appendChild(row);
  });

  renderWhy(0);
  previewMove(topMoves[0].uci);
}

/** Hovering away returns the board to whichever suggestion is currently selected. */
function restoreActivePreview() {
  if (topMoves[activeIdx]) previewMove(topMoves[activeIdx].uci);
  else clearPreview();
}

function selectTopMove(idx) {
  activeIdx = idx;
  Array.from(topMovesEl.querySelectorAll('.move-row'))
    .forEach((el, i) => el.classList.toggle('active', i === idx));
  renderWhy(idx);
  if (topMoves[idx]) previewMove(topMoves[idx].uci);
}

function renderWhy(idx) {
  const m = topMoves[idx];
  if (!m) { whyPanel.hidden = true; return; }
  whyMoveEl.textContent = m.san;
  const reasons = m.reasons || [];
  whyBodyEl.innerHTML = reasons.length
    ? reasons.map((r) => `<li class="reason">${escapeHtml(r)}</li>`).join('')
    : '<li class="empty-note">No explanation available for this move.</li>';
  whyPanel.hidden = false;
}

/* ── Engine's move ──────────────────────────────────────────────────────── */
function renderEngineCard(eng) {
  const reasons = eng.explanation || [];
  engineBody.innerHTML =
    `<div class="engine-move-line">` +
      `<span class="engine-move-san">${escapeHtml(eng.san)}</span>` +
      `<span class="engine-move-uci">${escapeHtml(eng.uci)}</span>` +
    `</div>` +
    (reasons.length
      ? `<ul class="reason-list">${reasons.map((r) =>
          `<li class="reason reason-engine">${escapeHtml(r)}</li>`).join('')}</ul>`
      : '<p class="empty-note">No explanation available for this move.</p>');
  enginePanel.hidden = false;
}

/* ── Game over ──────────────────────────────────────────────────────────── */
function finishGame(result) {
  gameOver = true;
  busy = false;
  showThinking(false);
  clearSelection();
  clearPreview();
  renderCheckState();

  // nothing stale or actionable may survive the end of the game
  topMoves = [];
  renderTopMoves([]);
  clearEvaluation();
  setStatus();

  const r = result ? result.result : '';
  const reason = result ? result.reason : '';
  const headline = r === '1-0' ? 'You win' : r === '0-1' ? 'Engine wins' : 'Draw';

  $('gameover-headline').textContent = headline;
  $('gameover-detail').textContent = [r, reason].filter(Boolean).join(' · ');
  gameoverEl.hidden = false;
  announce(`Game over. ${headline}. ${reason}`);
}

/* ── Reset ──────────────────────────────────────────────────────────────── */
async function resetGame() {
  try {
    const res = await fetch('/reset', { method: 'POST' });
    const data = await res.json();

    busy = false;
    thinking = false;
    gameOver = false;
    selected = null;
    topMoves = [];
    lastPlayerMove = null;
    lastEngineMove = null;

    clearSelection();
    clearPreview();
    gameoverEl.hidden = true;
    enginePanel.hidden = true;
    whyPanel.hidden = true;
    thinkingEl.hidden = true;

    applyState(data);            // uses the server's fresh metrics (was updateMetrics({}))
    renderTopMoves([]);
    setCursor('e2', false);
    announce('New game started. Your turn as White.');
  } catch (e) {
    toast('Could not start a new game: ' + e.message, 'error');
  }
}

/* ── Forfeit (styled confirm, not window.confirm) ───────────────────────── */
async function forfeitGame() {
  if (gameOver) return;
  const ok = await confirmDialog({
    title: 'Forfeit this game?',
    body: 'The engine wins by resignation. Your current game cannot be resumed afterwards.',
    confirmLabel: 'Forfeit',
    danger: true,
  });
  if (!ok) return;
  try {
    const res = await fetch('/forfeit', { method: 'POST' });
    const data = await res.json();
    pieces = data.pieces || pieces;
    legalMap = {};
    moveHistory = data.move_history || moveHistory;
    capturedWhite = data.captured_white || [];
    capturedBlack = data.captured_black || [];
    renderPieces();
    renderMoveList();
    renderCaptures();
    finishGame({ result: '0-1', reason: 'Resignation' });
  } catch (e) {
    toast('Forfeit failed: ' + e.message, 'error');
  }
}

function confirmDialog({ title, body, confirmLabel, danger }) {
  return new Promise((resolve) => {
    const dlg = $('dlg-confirm');
    $('confirm-title').textContent = title;
    $('confirm-body').textContent = body;
    const yes = $('confirm-yes');
    yes.textContent = confirmLabel;
    yes.className = 'btn ' + (danger ? 'btn-danger' : 'btn-primary');
    let done = false;
    const finish = (v) => { if (done) return; done = true; dlg.close(); resolve(v); };
    yes.onclick = () => finish(true);
    $('confirm-no').onclick = () => finish(false);
    dlg.addEventListener('close', () => finish(false), { once: true });
    dlg.showModal();
  });
}

/* ── Dialogs: Model Info / Benchmark / Metrics / Game Report ────────────── */
function openDialog(id) { const d = $(id); if (d && !d.open) d.showModal(); }
function closeDialog(id) { const d = $(id); if (d && d.open) d.close(); }

function openMetrics() { openDialog('dlg-metrics'); }
function closeMetrics() { closeDialog('dlg-metrics'); }

async function showModelInfo() {
  const body = $('dev-body');
  $('dev-title').textContent = 'CNN architecture';
  body.innerHTML = '<div class="state-msg">Loading model information…</div>';
  openDialog('dlg-dev');
  try {
    const res = await fetch('/model_info');
    const data = await res.json();
    if (data.error) { body.innerHTML = `<div class="state-msg error">${escapeHtml(data.error)}</div>`; return; }
    const t = data.training || {};
    body.innerHTML = `
      <div class="dialog-section">
        <div class="kv-grid">
          <div class="kv"><div class="kv-label">Architecture</div><div class="kv-value">${escapeHtml(data.architecture)}</div></div>
          <div class="kv"><div class="kv-label">Input shape</div><div class="kv-value">${escapeHtml(JSON.stringify(data.input_shape))}</div></div>
          <div class="kv"><div class="kv-label">Total params</div><div class="kv-value gold">${Number(data.total_params).toLocaleString()}</div></div>
          <div class="kv"><div class="kv-label">Estimated size</div><div class="kv-value">${escapeHtml(String(data.estimated_size_mb))} MB</div></div>
          <div class="kv"><div class="kv-label">Dataset</div><div class="kv-value">${escapeHtml(String(t.dataset_size || '—'))}</div></div>
          <div class="kv"><div class="kv-label">Correlation vs Stockfish</div><div class="kv-value">${escapeHtml(String(t.correlation_vs_stockfish || '—'))}</div></div>
        </div>
      </div>
      <div class="dialog-section">
        <div class="dialog-section-title">Layers</div>
        <table class="data-table">
          <thead><tr><th>#</th><th>Layer</th><th>Type</th><th>Output shape</th><th>Params</th></tr></thead>
          <tbody>${(data.layers || []).map((l) => `<tr>
            <td>${l.index}</td>
            <td class="t-gold">${escapeHtml(l.name)}</td>
            <td class="t-blue">${escapeHtml(l.type)}</td>
            <td>${escapeHtml(String(l.output_shape))}</td>
            <td>${Number(l.params).toLocaleString()}</td></tr>`).join('')}</tbody>
        </table>
        <p class="panel-note" style="margin-top:12px">
          Framework: ${escapeHtml(String(t.framework || 'TensorFlow/Keras'))} ·
          Target: ${escapeHtml(String(t.target || 'Stockfish evaluations'))}
        </p>
      </div>`;
  } catch (e) {
    body.innerHTML = `<div class="state-msg error">Could not load model info: ${escapeHtml(e.message)}</div>`;
  }
}

async function showBenchmark() {
  const body = $('dev-body');
  $('dev-title').textContent = 'Benchmark · hybrid vs Stockfish';
  body.innerHTML = '<div class="state-msg">Running benchmark on the current position…</div>';
  openDialog('dlg-dev');
  try {
    const res = await fetch('/benchmark', { method: 'POST' });
    const data = await res.json();
    if (data.error) { body.innerHTML = `<div class="state-msg error">${escapeHtml(data.error)}</div>`; return; }
    const h = data.hybrid || {};
    const s = data.stockfish || {};
    const c = data.comparison || {};
    const sfAvail = s.available !== false && s.time_ms != null;

    const top3 = (h.top_3 || []).map((m, i) =>
      `<tr><td>${i + 1}</td><td class="t-gold">${escapeHtml(m.san)}</td><td>${escapeHtml(String(m.score))}</td></tr>`).join('');

    body.innerHTML = `
      <div class="dialog-section">
        <div class="kv-grid">
          <div class="kv"><div class="kv-label">Hybrid move</div><div class="kv-value gold">${escapeHtml(String(h.san || h.move || '—'))}</div></div>
          <div class="kv"><div class="kv-label">Hybrid time</div><div class="kv-value">${h.time_ms != null ? h.time_ms + ' ms' : '—'}</div></div>
          <div class="kv"><div class="kv-label">Hybrid eval</div><div class="kv-value">${h.eval_cp != null ? h.eval_cp + ' cp' : '—'}</div></div>
          ${sfAvail ? `
          <div class="kv"><div class="kv-label">Stockfish move</div><div class="kv-value">${escapeHtml(String(s.san || s.move || '—'))}</div></div>
          <div class="kv"><div class="kv-label">Stockfish time</div><div class="kv-value">${s.time_ms} ms</div></div>
          <div class="kv"><div class="kv-label">Stockfish eval</div><div class="kv-value">${s.eval_cp} cp</div></div>`
          : `<div class="kv" style="grid-column:1/-1"><div class="kv-label">Stockfish</div>
             <div class="kv-value" style="color:var(--text-muted);font-size:var(--fs-sm)">Not installed in this environment</div></div>`}
        </div>
      </div>
      ${sfAvail ? `
      <div class="dialog-section">
        <div class="kv-grid">
          <div class="kv"><div class="kv-label">Same move chosen</div>
            <div class="kv-value ${c.agreement ? 'yes' : 'no'}">${c.agreement ? 'Yes' : 'No'}</div></div>
          <div class="kv"><div class="kv-label">Engine time ÷ Stockfish time</div>
            <div class="kv-value gold">${c.engine_time_ratio_vs_stockfish != null ? c.engine_time_ratio_vs_stockfish + '×' : '—'}</div>
            <div class="kv-sub">Above 1 means this engine is slower</div></div>
        </div>
      </div>
      <div class="dialog-section">
        <div class="notice">
          <div class="notice-title">How to read this</div>
          Evaluations are shown side by side but are <strong>not directly comparable</strong>:
          the hybrid figure is the CNN's own output, while Stockfish's is a search evaluation
          relative to the side to move. No difference is computed. Single-position timings are
          noisy and include Stockfish process startup.
        </div>
      </div>` : ''}
      ${top3 ? `
      <div class="dialog-section">
        <div class="dialog-section-title">Hybrid top 3 moves</div>
        <table class="data-table">
          <thead><tr><th>#</th><th>Move</th><th>Score</th></tr></thead>
          <tbody>${top3}</tbody>
        </table>
      </div>` : ''}`;
  } catch (e) {
    body.innerHTML = `<div class="state-msg error">Benchmark failed: ${escapeHtml(e.message)}</div>`;
  }
}

/* ── Game report (stats + captures + saliency) ──────────────────────────── */
async function showStats() {
  const body = $('report-body');
  body.innerHTML = '<div class="state-msg">Building game report…</div>';
  openDialog('dlg-report');
  try {
    const res = await fetch('/game_stats', { method: 'POST' });
    const data = await res.json();

    const headline = $('gameover-headline').textContent || 'Game report';
    const detail = $('gameover-detail').textContent || '';

    const capRow = (list, label) => `
      <div class="kv" style="grid-column:1/-1">
        <div class="kv-label">${label}</div>
        <div class="cap-pieces" style="margin-top:6px">${
          (list || []).length
            ? list.map((c) => `<span title="${c}">${UNICODE[c] || c}</span>`).join('')
            : '<span class="panel-note">None</span>'}</div>
      </div>`;

    body.innerHTML = `
      <div class="dialog-section">
        <div class="gameover-label">Result</div>
        <div class="gameover-headline">${escapeHtml(headline)}</div>
        <div class="gameover-detail">${escapeHtml(detail)}</div>
      </div>

      <div class="dialog-section">
        <div class="dialog-section-title">Game statistics</div>
        <div class="kv-grid">
          <div class="kv"><div class="kv-label">Total half-moves</div><div class="kv-value">${data.total_moves}</div>
            <div class="kv-sub">One move by either side</div></div>
          <div class="kv"><div class="kv-label">White moves</div><div class="kv-value">${data.white_moves}</div></div>
          <div class="kv"><div class="kv-label">Black moves</div><div class="kv-value">${data.black_moves}</div></div>
          <div class="kv"><div class="kv-label">Average material</div><div class="kv-value">${fmtSigned(data.avg_material)}</div>
            <div class="kv-sub">Positive = White ahead on average</div></div>
          <div class="kv"><div class="kv-label">Average space</div><div class="kv-value">${fmtSigned(data.avg_space)}</div>
            <div class="kv-sub">Difference in squares attacked</div></div>
          <div class="kv"><div class="kv-label">Average centre</div><div class="kv-value">${fmtSigned(data.avg_center)}</div>
            <div class="kv-sub">Difference in centre control</div></div>
          <div class="kv"><div class="kv-label">White pieces lost</div><div class="kv-value">${(data.captured_white || []).length}</div></div>
          <div class="kv"><div class="kv-label">Black pieces lost</div><div class="kv-value">${(data.captured_black || []).length}</div></div>
        </div>
      </div>

      <div class="dialog-section">
        <div class="dialog-section-title">Captures</div>
        <div class="kv-grid">
          ${capRow(data.captured_white, 'Pieces captured by Black (White lost)')}
          ${capRow(data.captured_black, 'Pieces captured by White (Black lost)')}
        </div>
      </div>

      <div class="dialog-section" id="saliency-section">
        <div class="dialog-section-title">Model attention · final position</div>
        <p class="prose" style="margin-bottom:12px">
          Integrated Gradients: which squares the neural network weighted most heavily when
          evaluating the final board position. Brighter means a larger influence on the
          model's evaluation.
        </p>
        <figure class="saliency-figure">
          <canvas id="saliency-canvas" class="saliency-canvas" width="480" height="480"
                  role="img" aria-label="Saliency heat map of the final position"></canvas>
          <figcaption>Select the map to view it full screen.</figcaption>
        </figure>
      </div>`;

    if (data.saliency) {
      drawSaliency(data.saliency);
      const canvas = $('saliency-canvas');
      canvas.addEventListener('click', () => openImageViewer(canvas.toDataURL('image/png')));
    } else {
      $('saliency-section').innerHTML =
        '<div class="dialog-section-title">Model attention</div>' +
        '<p class="panel-note">Saliency map unavailable (game too short, or the model could not produce one).</p>';
    }
  } catch (e) {
    body.innerHTML = `<div class="state-msg error">Could not build the game report: ${escapeHtml(e.message)}</div>`;
  }
}

function drawSaliency(grid) {
  const canvas = $('saliency-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const sqW = W / 8, sqH = H / 8;
  ctx.clearRect(0, 0, W, H);

  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const val = grid[row][col];
      const rank = 8 - row;
      const isLight = (col + (8 - rank)) % 2 === 0;
      const baseR = isLight ? 239 : 181;
      const baseG = isLight ? 218 : 136;
      const baseB = isLight ? 182 : 99;
      const t = val * 0.85;
      const r = Math.round(baseR + (255 - baseR) * t);
      const g = Math.round(baseG + (80 - baseG) * t);
      const b = Math.round(baseB + (20 - baseB) * t);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(col * sqW, row * sqH, sqW, sqH);

      if (val > 0.3) {
        ctx.fillStyle = `rgba(255,255,255,${0.6 + val * 0.4})`;
        ctx.font = `600 ${Math.round(sqW * 0.26)}px "JetBrains Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(val.toFixed(2), col * sqW + sqW / 2, row * sqH + sqH / 2);
      }
    }
  }

  ctx.fillStyle = 'rgba(255,255,255,0.55)';
  ctx.font = '500 11px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  FILES.forEach((f, i) => ctx.fillText(f, i * sqW + sqW / 2, H - 5));
  ctx.textAlign = 'right';
  for (let i = 0; i < 8; i++) ctx.fillText(String(8 - i), sqW - 5, i * sqH + sqH / 2 + 4);
}

/* ── Fullscreen image viewer ────────────────────────────────────────────── */
function openImageViewer(src) {
  $('viewer-img').src = src;
  openDialog('img-viewer');
}

/* ── More menu ──────────────────────────────────────────────────────────── */
function setupMenu() {
  const btn = $('btn-more');
  const menu = $('more-menu');
  const close = () => { menu.hidden = true; btn.setAttribute('aria-expanded', 'false'); };
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    const open = menu.hidden;
    menu.hidden = !open;
    btn.setAttribute('aria-expanded', String(open));
    if (open) menu.querySelector('.menu-item')?.focus();
  });
  document.addEventListener('click', (e) => {
    if (!menu.hidden && !menu.contains(e.target) && e.target !== btn) close();
  });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
  menu.addEventListener('click', (e) => { if (e.target.closest('.menu-item')) close(); });
}

/* ── Mobile tabs ────────────────────────────────────────────────────────── */
function setupTabs() {
  const tabs = Array.from(document.querySelectorAll('.tab'));
  const panels = Array.from(document.querySelectorAll('.sidebar > .panel[data-tab]'));
  const activate = (name) => {
    tabs.forEach((t) => t.setAttribute('aria-selected', String(t.dataset.tabTarget === name)));
    panels.forEach((p) => p.classList.toggle('tab-active', p.dataset.tab === name));
  };
  tabs.forEach((t) => t.addEventListener('click', () => activate(t.dataset.tabTarget)));
  activate('best');
}

/* ── Collapsible sections ───────────────────────────────────────────────── */
function setupCollapse() {
  document.querySelectorAll('[data-collapse]').forEach((head) => {
    const body = $(head.dataset.collapse);
    head.addEventListener('click', () => {
      const open = head.getAttribute('aria-expanded') === 'true';
      head.setAttribute('aria-expanded', String(!open));
      body.hidden = open;
    });
  });
}

/* ── Boot ───────────────────────────────────────────────────────────────── */
async function boot() {
  try {
    const res = await fetch('/state');
    const ct = res.headers.get('content-type') || '';
    if (!res.ok || ct.indexOf('application/json') === -1) {
      const raw = await res.text();
      console.error('Non-JSON from server:', raw.slice(0, 500));
      toast('The server returned an unexpected response. Check the console (F12).', 'error');
      return;
    }
    const data = await res.json();
    applyState(data);

    if (data.game_over && data.result) {
      finishGame(data.result);
    } else {
      gameoverEl.hidden = true;
      // Refresh recovery: a reload mid-game otherwise leaves the panel empty.
      // One request, only when a game is already in progress. No polling.
      if ((data.move_history || []).length) {
        setTopMovesPending();
        try {
          const a = await fetch('/analyse', { method: 'POST' });
          const ad = await a.json();
          if (!ad.error) { updateMetrics(ad.metrics); renderTopMoves(ad.top_moves || []); }
          else renderTopMoves([]);
        } catch { renderTopMoves([]); }
      } else {
        renderTopMoves([]);
      }
    }
  } catch (e) {
    console.error('Boot error:', e);
    toast('Could not reach the server. Is Flask running?', 'error',
          { label: 'Try again', run: boot });
  }
}

/* ── Wiring ─────────────────────────────────────────────────────────────── */
buildBoard();
setCursor('e2', false);
setupMenu();
setupTabs();
setupCollapse();

$('btn-analyse').addEventListener('click', analysePosition);
$('btn-newgame').addEventListener('click', resetGame);
$('mi-model').addEventListener('click', showModelInfo);
$('mi-metrics').addEventListener('click', openMetrics);
$('mi-benchmark').addEventListener('click', showBenchmark);
$('mi-report').addEventListener('click', showStats);
$('mi-forfeit').addEventListener('click', forfeitGame);
$('btn-gameover-new').addEventListener('click', resetGame);
$('btn-gameover-report').addEventListener('click', showStats);

document.querySelectorAll('[data-close]').forEach((btn) =>
  btn.addEventListener('click', () => closeDialog(btn.dataset.close)));

// clicking the backdrop closes a dialog (Escape is handled natively by <dialog>)
document.querySelectorAll('dialog').forEach((dlg) => {
  dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });
});

// keep the drag ghost sized to the (fluid) squares
window.addEventListener('resize', () => { if (ghost.style.display === 'block') sizeGhost(); });

// preserved: any .metric-img opens in the fullscreen viewer
document.addEventListener('click', (e) => {
  const img = e.target.closest('.metric-img');
  if (img) openImageViewer(img.src);
});

/* Expose the handful of entry points that other code / manual use may call. */
Object.assign(window, {
  openMetrics, closeMetrics, showModelInfo, showBenchmark, showStats,
  resetGame, forfeitGame, analysePosition, playTopMove, selectTopMove, openImageViewer,
});

boot();
