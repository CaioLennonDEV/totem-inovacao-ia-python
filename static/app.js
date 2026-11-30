(() => {
  "use strict";

  const STAGE_LABELS = {
    "0_chegada": "Chegada",
    "1_entender": "Entender",
    "2_lapidar": "Lapidar",
    "3_mvp": "MVP",
    "4_cartao_final": "Cartão Final",
    "5_encerramento": "Encerramento",
  };

  const WELCOME_MESSAGE =
    "Olá! Sou o facilitador do **Totem de Inovação**. Qual é o seu **nome**, o seu **setor** e a **ideia** que você trouxe hoje?";

  // DOM references
  const chatMessagesEl = document.getElementById("chat-messages");
  const stageBadgeEl = document.getElementById("stage-badge");
  const voiceSelectEl = document.getElementById("voice-select");
  const ttsToggleEl = document.getElementById("tts-toggle");
  const diagToggleEl = document.getElementById("diag-toggle");
  const diagPanelEl = document.getElementById("diag-panel");
  const diagCloseBtnEl = document.getElementById("diag-close-btn");
  const matrixToggleEl = document.getElementById("matrix-toggle");
  const matrixPanelEl = document.getElementById("matrix-panel");
  const matrixCloseBtnEl = document.getElementById("matrix-close-btn");
  const matrixCopyBtnEl = document.getElementById("matrix-copy-btn");
  const matrixSubtitleEl = document.getElementById("matrix-subtitle");
  const matrixBodyEl = document.getElementById("matrix-body");
  const stageStepsEl = document.getElementById("stage-steps");
  const metaEstagioEl = document.getElementById("meta-estagio");
  const metaNomeEl = document.getElementById("meta-nome");
  const metaSetorEl = document.getElementById("meta-setor");
  const metaDorEl = document.getElementById("meta-dor");
  const metaQuemSofreEl = document.getElementById("meta-quem-sofre");
  const metaLapidadaEl = document.getElementById("meta-lapidada");
  const metaSolucaoEl = document.getElementById("meta-solucao");
  const metaPontosCegosEl = document.getElementById("meta-pontos-cegos");
  const metaFocoEl = document.getElementById("meta-foco");
  const metaSessionEl = document.getElementById("meta-session");
  const metaConfirmadaEl = document.getElementById("meta-confirmada");
  const metaMvpEl = document.getElementById("meta-mvp");
  const metaMatrizEl = document.getElementById("meta-matriz");
  const metaTurnosEl = document.getElementById("meta-turnos");
  const resetBtnEl = document.getElementById("reset-btn");
  const sessionBadgeEl = document.getElementById("session-badge");
  const sessionBadgeNameEl = document.getElementById("session-badge-name");
  const sessionModalEl = document.getElementById("session-modal");
  const sessionFormEl = document.getElementById("session-form");
  const sessionInputEl = document.getElementById("session-input");
  const btnRandomSessionEl = document.getElementById("btn-random-session");
  const btnCancelSessionEl = document.getElementById("btn-cancel-session");
  const modalCloseBtnEl = document.getElementById("modal-close-btn");
  const statusBarEl = document.getElementById("status-bar");
  const stopAudioBtnEl = document.getElementById("stop-audio-btn");
  const chatFormEl = document.getElementById("chat-form");
  const textInputEl = document.getElementById("text-input");
  const sendBtnEl = document.getElementById("send-btn");
  const micBtnEl = document.getElementById("mic-btn");
  const recordingTimerEl = document.getElementById("recording-timer");
  const uploadAudioBtnEl = document.getElementById("upload-audio-btn");
  const audioFileInputEl = document.getElementById("audio-file-input");

  function createSessionId() {
    const now = new Date();
    const dateStr = `${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(now.getDate()).padStart(2, "0")}`;
    const rand = Math.random().toString(36).slice(2, 6);
    return `sessao-${dateStr}-${rand}`;
  }

  function getInitialSessionId() {
    try {
      const urlParams = new URLSearchParams(window.location.search);
      const q = urlParams.get("session") || urlParams.get("sessionId");
      if (q && q.trim()) return q.trim();
      const stored = localStorage.getItem("totem_session_id");
      if (stored && stored.trim()) return stored.trim();
    } catch (_) {}
    return createSessionId();
  }

  const state = {
    sessionId: getInitialSessionId(),
    ttsEnabled: true,
    isBusy: false,
    isRecording: false,
    mediaRecorder: null,
    mediaStream: null,
    recordedChunks: [],
    timerInterval: null,
    recordingSeconds: 0,
    streamAbortController: null,
    requestCounter: 0,
    diagOpen: false,
    matrixOpen: false,
    matrixRawText: "",
    matrixItems: null,
    lastDiag: {},
    messages: [],
  };

  function saveSessionCache() {
    try {
      localStorage.setItem("totem_session_id", state.sessionId);
      const payload = {
        messages: state.messages || [],
        diag: state.lastDiag || {},
        matrixRawText: state.matrixRawText || "",
        matrixItems: state.matrixItems || null,
      };
      localStorage.setItem(`totem_cache_${state.sessionId}`, JSON.stringify(payload));
    } catch (_) {
      // Ignore storage quota errors
    }
  }

  function loadSessionCache(sessionId) {
    try {
      const raw = localStorage.getItem(`totem_cache_${sessionId}`);
      if (!raw) return null;
      return JSON.parse(raw);
    } catch (_) {
      return null;
    }
  }

  /**
   * Fila de reprodução sequencial de chunks de áudio ordenados por `seq`.
   */
  class AudioQueue {
    constructor({ onPlayStart, onChunkStart, onChunkDuration, onIdle }) {
      this.onPlayStart = onPlayStart;
      this.onChunkStart = onChunkStart;
      this.onChunkDuration = onChunkDuration;
      this.onIdle = onIdle;
      this.pending = new Map();
      this.nextSeq = 0;
      this.fallbackSeq = 0;
      this.isPlaying = false;
      this.streamActive = false;
      this.currentAudio = null;
      this.currentUrl = null;
      this.generation = 0;
    }

    beginStream() {
      this.stop();
      this.streamActive = true;
    }

    endStream() {
      this.streamActive = false;
      this._playNext();
    }

    enqueue(item) {
      if (!item || !item.data) return;
      const seq = typeof item.seq === "number" ? item.seq : this.fallbackSeq++;
      this.pending.set(seq, {
        seq,
        text: item.text || "",
        mime: item.mime || "audio/wav",
        data: item.data,
      });
      this._playNext();
    }

    stop() {
      this.generation += 1;
      this.streamActive = false;
      this.pending.clear();
      this.nextSeq = 0;
      this.fallbackSeq = 0;
      this.isPlaying = false;

      if (this.currentAudio) {
        try {
          this.currentAudio.onended = null;
          this.currentAudio.onerror = null;
          this.currentAudio.onloadedmetadata = null;
          this.currentAudio.pause();
          this.currentAudio.src = "";
        } catch (_) {
          // Ignore cleanup errors
        }
        this.currentAudio = null;
      }

      if (this.currentUrl) {
        URL.revokeObjectURL(this.currentUrl);
        this.currentUrl = null;
      }

      if (this.onIdle) {
        this.onIdle();
      }
    }

    _decodeBase64ToBlob(base64, mime) {
      const binary = window.atob(base64);
      const len = binary.length;
      const bytes = new Uint8Array(len);
      for (let i = 0; i < len; i += 1) {
        bytes[i] = binary.charCodeAt(i);
      }
      return new Blob([bytes], { type: mime });
    }

    _playNext() {
      if (this.isPlaying) return;

      if (!this.pending.has(this.nextSeq)) {
        if (!this.streamActive && this.pending.size > 0) {
          this.nextSeq = Math.min(...this.pending.keys());
        } else {
          if (this.pending.size === 0 && this.onIdle) {
            this.onIdle();
          }
          return;
        }
      }

      const item = this.pending.get(this.nextSeq);
      this.pending.delete(this.nextSeq);
      this.nextSeq += 1;

      let url = null;
      try {
        const blob = this._decodeBase64ToBlob(item.data, item.mime);
        url = URL.createObjectURL(blob);
      } catch (_) {
        this._playNext();
        return;
      }

      const gen = this.generation;
      const audio = new Audio(url);
      this.isPlaying = true;
      this.currentAudio = audio;
      this.currentUrl = url;

      const estDuration = Math.max(0.8, (item.text || "").length / 15);
      if (this.onPlayStart) {
        this.onPlayStart();
      }
      if (this.onChunkStart) {
        this.onChunkStart(item, estDuration);
      }

      audio.onloadedmetadata = () => {
        if (this.generation !== gen) return;
        if (Number.isFinite(audio.duration) && audio.duration > 0 && this.onChunkDuration) {
          this.onChunkDuration(item, audio.duration);
        }
      };

      const finish = () => {
        if (this.generation !== gen) {
          URL.revokeObjectURL(url);
          return;
        }
        if (this.currentUrl === url) {
          URL.revokeObjectURL(url);
          this.currentUrl = null;
        }
        if (this.currentAudio === audio) {
          this.currentAudio = null;
        }
        this.isPlaying = false;
        this._playNext();
      };

      audio.onended = finish;
      audio.onerror = finish;

      const playPromise = audio.play();
      if (playPromise && typeof playPromise.catch === "function") {
        playPromise.catch(() => {
          finish();
        });
      }
    }
  }

  let activeChunkHooks = null;

  const audioQueue = new AudioQueue({
    onPlayStart: () => {
      stopAudioBtnEl.hidden = false;
      if (!state.isBusy) {
        setStatus("Falando...");
      }
    },
    onChunkStart: (item, estDuration) => {
      if (activeChunkHooks && activeChunkHooks.onChunkStart) {
        activeChunkHooks.onChunkStart(item, estDuration);
      }
    },
    onChunkDuration: (item, realDuration) => {
      if (activeChunkHooks && activeChunkHooks.onChunkDuration) {
        activeChunkHooks.onChunkDuration(item, realDuration);
      }
    },
    onIdle: () => {
      stopAudioBtnEl.hidden = true;
      if (activeChunkHooks && activeChunkHooks.onIdle) {
        activeChunkHooks.onIdle();
      }
      if (!state.isBusy && (statusBarEl.textContent === "Falando..." || statusBarEl.textContent === "Gerando voz...")) {
        setStatus("");
      }
    },
  });

  function setStatus(text, isError = false) {
    statusBarEl.textContent = text || "";
    statusBarEl.classList.toggle("error", Boolean(isError));
  }

  function updateStageBadge(stage) {
    if (!stage) return;
    stageBadgeEl.textContent = stage;
    stageBadgeEl.title = STAGE_LABELS[stage] || stage;
  }

  function setMetaField(el, value, fallback) {
    if (!el) return;
    const clean = typeof value === "string" ? value.trim() : "";
    if (clean) {
      el.textContent = clean;
      el.classList.remove("empty");
    } else {
      el.textContent = fallback;
      el.classList.add("empty");
    }
  }

  function setFlagPill(el, truthy) {
    if (!el) return;
    el.textContent = truthy ? "Sim" : "Não";
    el.classList.toggle("yes", Boolean(truthy));
    el.classList.toggle("no", !truthy);
  }

  function updateDiagnosticPanel(data) {
    const diag = data || {};
    state.lastDiag = { ...diag };
    const estagio = diag.estagio || "0_chegada";

    if (metaEstagioEl) metaEstagioEl.textContent = estagio;
    setMetaField(metaNomeEl, diag.nome_usuario, "Não informado");
    setMetaField(metaSetorEl, diag.setor_usuario, "Não informado");
    setMetaField(metaDorEl, diag.dor, "Em investigação");
    setMetaField(metaQuemSofreEl, diag.quem_sofre, "Ainda não identificado");
    setMetaField(metaLapidadaEl, diag.ideia_lapidada, "Ainda não formulada");
    setMetaField(metaSolucaoEl, diag.solucao, "Ainda não definida");
    setMetaField(metaPontosCegosEl, diag.pontos_cegos_auditados, "Nenhum ajuste registrado");
    setMetaField(
      metaFocoEl,
      diag.foco,
      "Descobrir nome, setor e a ideia do colaborador."
    );

    setFlagPill(metaConfirmadaEl, Boolean(diag.ideia_confirmada));
    setFlagPill(metaMvpEl, Boolean(diag.mvp_definido));
    setFlagPill(metaMatrizEl, Boolean(diag.matriz_entregue));
    if (metaTurnosEl) {
      metaTurnosEl.textContent = String(diag.turns_in_stage ?? 0);
    }
    if (metaSessionEl) {
      metaSessionEl.textContent = state.sessionId;
    }
    if (sessionBadgeNameEl) {
      sessionBadgeNameEl.textContent = state.sessionId;
    }

    if (stageStepsEl) {
      const parsedNum = parseInt(String(estagio).split("_")[0], 10);
      const stageNum = Number.isNaN(parsedNum) ? 0 : Math.min(parsedNum, 4);
      const dots = stageStepsEl.querySelectorAll(".step-dot");
      for (const dot of dots) {
        const idx = parseInt(dot.getAttribute("data-stage"), 10);
        dot.classList.toggle("active", idx === stageNum);
        dot.classList.toggle("done", idx < stageNum || (stageNum >= 4 && idx < 4));
      }
    }
    saveSessionCache();
  }

  function toggleDiagPanel(forceOpen) {
    const next = typeof forceOpen === "boolean" ? forceOpen : !state.diagOpen;
    state.diagOpen = next;
    if (diagPanelEl) {
      diagPanelEl.classList.toggle("open", next);
      diagPanelEl.setAttribute("aria-hidden", String(!next));
    }
    if (diagToggleEl) {
      diagToggleEl.setAttribute("aria-expanded", String(next));
      diagToggleEl.classList.toggle("active", next);
    }
  }

  function toggleMatrixPanel(forceOpen) {
    const next = typeof forceOpen === "boolean" ? forceOpen : !state.matrixOpen;
    state.matrixOpen = next;
    if (matrixPanelEl) {
      matrixPanelEl.classList.toggle("open", next);
      matrixPanelEl.setAttribute("aria-hidden", String(!next));
    }
    if (matrixToggleEl) {
      matrixToggleEl.setAttribute("aria-expanded", String(next));
      matrixToggleEl.classList.toggle("active", next);
    }
  }

  function clearMatrixPanel() {
    state.matrixRawText = "";
    if (matrixBodyEl) matrixBodyEl.textContent = "";
    if (matrixSubtitleEl) matrixSubtitleEl.textContent = "Resumo estruturado da solução";
    if (matrixToggleEl) matrixToggleEl.hidden = true;
    toggleMatrixPanel(false);
  }

  /**
   * Separa parabéns + pergunta final (chat) dos 6 itens da Matriz (painel lateral).
   */
  function splitMatrixMessage(rawText) {
    const text = (rawText || "").replace(/\r\n/g, "\n");
    const headerRegex = /(?:📊\s*)?(?:\*\*)?Matriz(?:\s+Completa)?\s+de\s+Validação[^\n]*/i;
    const match = headerRegex.exec(text);
    if (!match) {
      return { hasMatrix: false, chatText: text, items: [], rawMatrix: "" };
    }

    const intro = text.slice(0, match.index).trim();
    const afterHeader = text.slice(match.index + match[0].length);
    const lines = afterHeader.split("\n");

    const items = [];
    const outroLines = [];
    let currentItem = null;
    let sawBlankSinceItem = false;
    let inOutro = false;

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        if (currentItem) sawBlankSinceItem = true;
        if (inOutro && outroLines.length > 0) outroLines.push("");
        continue;
      }

      if (inOutro) {
        outroLines.push(trimmed);
        continue;
      }

      const itemMatch = trimmed.match(/^(\d+)\.\s*(.*)$/);
      if (itemMatch) {
        sawBlankSinceItem = false;
        const num = parseInt(itemMatch[1], 10);
        let rest = (itemMatch[2] || "").trim();
        let title = `Item ${num}`;
        let body = "";

        const boldTitleMatch = rest.match(/^\*\*([^*]+?)\*\*\s*:?\s*(.*)$/);
        if (boldTitleMatch) {
          title = boldTitleMatch[1].replace(/:$/, "").trim();
          body = (boldTitleMatch[2] || "").trim();
        } else {
          const colonIdx = rest.indexOf(":");
          if (colonIdx > 0 && colonIdx < 60) {
            title = rest.slice(0, colonIdx).replace(/\*\*/g, "").trim();
            body = rest.slice(colonIdx + 1).trim();
          } else {
            body = rest.replace(/\*\*/g, "").trim();
          }
        }

        currentItem = { num, title, body };
        items.push(currentItem);
        continue;
      }

      const isBullet = /^[-*•]\s+/.test(trimmed);
      const isFinalQuestion =
        !isBullet &&
        currentItem &&
        (sawBlankSinceItem || (currentItem.num >= 4 && trimmed.endsWith("?")));

      if (isFinalQuestion) {
        inOutro = true;
        outroLines.push(trimmed);
        continue;
      }

      if (currentItem) {
        sawBlankSinceItem = false;
        const cleanCont = isBullet ? trimmed.replace(/^[-*•]\s+/, "• ") : trimmed;
        currentItem.body = currentItem.body
          ? `${currentItem.body}\n${cleanCont}`
          : cleanCont;
      } else {
        outroLines.push(trimmed);
      }
    }

    const outro = outroLines.join("\n").trim();
    const chatParts = [];
    if (intro) chatParts.push(intro);
    if (outro) chatParts.push(outro);
    const chatText = chatParts.join("\n\n");

    const rawMatrixLines = ["📊 Matriz de Validação da Ideia"];
    for (const it of items) {
      rawMatrixLines.push(`${it.num}. ${it.title}: ${it.body}`);
    }

    return {
      hasMatrix: true,
      chatText,
      items,
      rawMatrix: rawMatrixLines.join("\n"),
    };
  }

  function renderMatrixPanel(items, rawMatrix, isStreaming = false) {
    if (!matrixBodyEl) return;
    state.matrixRawText = rawMatrix || "";
    state.matrixItems = items || null;
    if (!isStreaming && Array.isArray(items)) {
      const pcItem = items.find((it) => it.num === 4 && it.body);
      if (pcItem && (!state.lastDiag || !state.lastDiag.pontos_cegos_auditados)) {
        state.lastDiag = { ...(state.lastDiag || {}), pontos_cegos_auditados: pcItem.body };
        setMetaField(metaPontosCegosEl, pcItem.body, "Nenhum ajuste registrado");
      }
    }
    if (!isStreaming) saveSessionCache();
    if (matrixToggleEl) matrixToggleEl.hidden = false;

    const nome = (state.lastDiag && state.lastDiag.nome_usuario) || "";
    const setor = (state.lastDiag && state.lastDiag.setor_usuario) || "";
    if (matrixSubtitleEl) {
      const metaParts = [nome, setor].filter(Boolean);
      matrixSubtitleEl.textContent = metaParts.length
        ? metaParts.join(" • ")
        : "Resumo estruturado da solução";
    }

    matrixBodyEl.textContent = "";
    if (!items || items.length === 0) {
      const empty = document.createElement("p");
      empty.className = "matrix-empty";
      empty.textContent = isStreaming
        ? "Estruturando os 4 pontos da matriz..."
        : "Nenhum item estruturado encontrado.";
      matrixBodyEl.appendChild(empty);
      return;
    }

    for (const it of items) {
      const card = document.createElement("article");
      card.className = "matrix-card";

      const head = document.createElement("div");
      head.className = "matrix-card-head";

      const badge = document.createElement("span");
      badge.className = "matrix-num";
      badge.textContent = String(it.num);

      const title = document.createElement("span");
      title.className = "matrix-item-title";
      title.textContent = it.title;

      head.appendChild(badge);
      head.appendChild(title);
      card.appendChild(head);

      const desc = document.createElement("p");
      desc.className = "matrix-item-desc";
      const lines = (it.body || "").split("\n");
      lines.forEach((ln, idx) => {
        if (idx > 0) desc.appendChild(document.createElement("br"));
        appendInlineMarkdown(desc, ln);
      });
      card.appendChild(desc);

      matrixBodyEl.appendChild(card);
    }
  }

  function setBusy(busy) {
    state.isBusy = busy;
    sendBtnEl.disabled = busy;
    uploadAudioBtnEl.disabled = busy;
    micBtnEl.disabled = busy && !state.isRecording;
  }

  function scrollChatToBottom() {
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  }

  /**
   * Anexa texto inline interpretando apenas **negrito** de forma segura via DOM (sem innerHTML).
   */
  function appendInlineMarkdown(parent, text) {
    if (!text) return;
    let cursor = 0;
    while (cursor < text.length) {
      const start = text.indexOf("**", cursor);
      if (start === -1) {
        parent.appendChild(document.createTextNode(text.slice(cursor)));
        break;
      }
      const end = text.indexOf("**", start + 2);
      if (end === -1) {
        parent.appendChild(document.createTextNode(text.slice(cursor)));
        break;
      }
      if (start > cursor) {
        parent.appendChild(document.createTextNode(text.slice(cursor, start)));
      }
      const strong = document.createElement("strong");
      strong.textContent = text.slice(start + 2, end);
      parent.appendChild(strong);
      cursor = end + 2;
    }
  }

  /**
   * Renderiza markdown simples (**negrito**, quebras de linha e listas 1–6 / bullets) com DOM seguro.
   */
  function renderSafeMarkdown(container, rawText, showCursor = false) {
    container.textContent = "";
    const text = (rawText || "").replace(/\r\n/g, "\n");
    const lines = text.split("\n");

    let listEl = null;
    let listType = null;
    let currentParagraph = null;
    let lastTarget = null;

    const flushParagraph = () => {
      currentParagraph = null;
    };

    const flushList = () => {
      listEl = null;
      listType = null;
    };

    for (const line of lines) {
      const trimmed = line.trim();

      if (!trimmed) {
        flushParagraph();
        flushList();
        continue;
      }

      const orderedMatch = line.match(/^\s*(\d+)\.\s+(.*)$/);
      if (orderedMatch) {
        flushParagraph();
        const itemNum = parseInt(orderedMatch[1], 10);
        if (listType !== "ol") {
          listEl = document.createElement("ol");
          listEl.className = "md-list";
          if (!Number.isNaN(itemNum) && itemNum > 1) {
            listEl.start = itemNum;
          }
          container.appendChild(listEl);
          listType = "ol";
        }
        const li = document.createElement("li");
        if (!Number.isNaN(itemNum)) {
          li.value = itemNum;
        }
        appendInlineMarkdown(li, orderedMatch[2]);
        listEl.appendChild(li);
        lastTarget = li;
        continue;
      }

      const bulletMatch = line.match(/^\s*[-*•]\s+(.*)$/);
      if (bulletMatch) {
        flushParagraph();
        if (listType !== "ul") {
          listEl = document.createElement("ul");
          listEl.className = "md-bullets";
          container.appendChild(listEl);
          listType = "ul";
        }
        const li = document.createElement("li");
        appendInlineMarkdown(li, bulletMatch[1]);
        listEl.appendChild(li);
        lastTarget = li;
        continue;
      }

      flushList();
      if (!currentParagraph) {
        currentParagraph = document.createElement("p");
        container.appendChild(currentParagraph);
      } else {
        currentParagraph.appendChild(document.createElement("br"));
      }
      appendInlineMarkdown(currentParagraph, line);
      lastTarget = currentParagraph;
    }

    if (showCursor) {
      const cursorEl = document.createElement("span");
      cursorEl.className = "typing-cursor";
      cursorEl.setAttribute("aria-hidden", "true");
      if (lastTarget) {
        lastTarget.appendChild(cursorEl);
      } else {
        const p = document.createElement("p");
        p.appendChild(cursorEl);
        container.appendChild(p);
      }
    }
  }

  function appendMessage(role, initialText = "", showCursor = false, skipSave = false) {
    const row = document.createElement("div");
    row.className = `message-row ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "bubble";

    renderSafeMarkdown(bubble, initialText, showCursor);
    row.appendChild(bubble);
    chatMessagesEl.appendChild(row);
    scrollChatToBottom();

    let msgIndex = -1;
    if (!skipSave) {
      state.messages.push({ role, text: initialText });
      msgIndex = state.messages.length - 1;
      saveSessionCache();
    }

    return {
      row,
      bubble,
      text: initialText,
      update(newText, cursor) {
        this.text = newText;
        renderSafeMarkdown(this.bubble, this.text, cursor);
        scrollChatToBottom();
        if (msgIndex >= 0 && state.messages[msgIndex]) {
          state.messages[msgIndex].text = newText;
          if (!cursor) {
            saveSessionCache();
          }
        }
      },
    };
  }

  function showWelcomeMessage() {
    chatMessagesEl.textContent = "";
    state.messages = [];
    appendMessage("assistant", WELCOME_MESSAGE, false);
  }

  async function loadAudioStatus() {
    try {
      const res = await fetch("/api/audio/status");
      if (!res.ok) return;
      const data = await res.json();

      if (Array.isArray(data.voices) && data.voices.length > 0) {
        voiceSelectEl.textContent = "";
        for (const v of data.voices) {
          const opt = document.createElement("option");
          opt.value = v.id;
          opt.textContent = v.label || v.id;
          voiceSelectEl.appendChild(opt);
        }
      }

      if (data.default_voice) {
        const hasOption = Array.from(voiceSelectEl.options).some(
          (opt) => opt.value === data.default_voice
        );
        if (hasOption) {
          voiceSelectEl.value = data.default_voice;
        }
      }
    } catch (_) {
      // Fallback default options already exist in HTML
    }
  }

  function updateTtsToggleUI() {
    const iconEl = ttsToggleEl.querySelector(".btn-icon");
    const labelEl = ttsToggleEl.querySelector(".btn-label");
    ttsToggleEl.setAttribute("aria-pressed", String(state.ttsEnabled));
    ttsToggleEl.classList.toggle("active", state.ttsEnabled);
    ttsToggleEl.classList.toggle("muted", !state.ttsEnabled);
    if (iconEl) iconEl.textContent = state.ttsEnabled ? "🔊" : "🔇";
    if (labelEl) labelEl.textContent = state.ttsEnabled ? "Voz ativa" : "Voz silenciada";
  }

  /**
   * Dispara um bloco SSE individual parseado (event + data JSON).
   */
  function handleSseBlock(rawBlock, handlers) {
    const lines = rawBlock.split(/\r?\n/);
    let eventName = "message";
    const dataLines = [];

    for (const line of lines) {
      if (!line || line.startsWith(":")) continue;
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return;

    const dataText = dataLines.join("\n");
    let payload = null;
    try {
      payload = JSON.parse(dataText);
    } catch (_) {
      payload = { raw: dataText };
    }

    handlers.onEvent(eventName, payload);
  }

  /**
   * Consome o stream SSE de POST /api/chat/stream tratando chunks quebrados
   * e sincronizando a revelação token a token com o ritmo da fala ou cadência natural.
   */
  async function sendChatMessage(messageText) {
    const cleanText = (messageText || "").trim();
    if (!cleanText || state.isBusy) return;

    audioQueue.stop();
    if (state.streamAbortController) {
      state.streamAbortController.abort();
    }

    const reqId = ++state.requestCounter;
    const abortController = new AbortController();
    state.streamAbortController = abortController;

    setBusy(true);
    setStatus("Analisando sua mensagem...");
    appendMessage("user", cleanText, false);

    const botMsg = appendMessage("assistant", "", true);
    let fullStreamText = "";
    let revealedLen = 0;
    let targetLen = 0;
    let chunkSearchFrom = 0;
    let charsPerMs = 0.18;
    let streamEnded = false;
    let finishedCleanly = false;
    let sawAudioChunk = false;
    let freeRevealUnlocked = true;
    let matrixOpenedThisTurn = false;
    let rafId = null;
    let lastTick = 0;
    let fallbackUnlockTimer = null;

    const applyBotDisplay = (textSlice, keepCursor) => {
      const parsed = splitMatrixMessage(textSlice);
      if (parsed.hasMatrix) {
        if (!matrixOpenedThisTurn) {
          matrixOpenedThisTurn = true;
          toggleMatrixPanel(true);
        }
        renderMatrixPanel(parsed.items, parsed.rawMatrix, keepCursor);
        botMsg.update(parsed.chatText || (keepCursor ? "Organizando sua Matriz de Validação ao lado..." : ""), keepCursor);
      } else {
        botMsg.update(textSlice, keepCursor);
      }
    };

    const clearRevealTimers = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (fallbackUnlockTimer !== null) {
        clearTimeout(fallbackUnlockTimer);
        fallbackUnlockTimer = null;
      }
    };

    const findPhraseEnd = (phrase) => {
      const trimmed = (phrase || "").trim();
      if (!trimmed) return fullStreamText.length;
      const exactIdx = fullStreamText.indexOf(trimmed, chunkSearchFrom);
      if (exactIdx !== -1) {
        return exactIdx + trimmed.length;
      }
      // Fallback caso o texto tenha pequenas diferenças de espaço/formatação
      const words = trimmed.split(/\s+/).filter((w) => w.length >= 3);
      if (words.length > 0) {
        const lastWord = words[words.length - 1].replace(/[.,!?;:*_`]+$/, "");
        if (lastWord) {
          const wIdx = fullStreamText.indexOf(lastWord, chunkSearchFrom);
          if (wIdx !== -1) {
            const after = wIdx + lastWord.length;
            const punctMatch = fullStreamText.slice(after, after + 4).match(/^[.,!?;:*\s]+/);
            return after + (punctMatch ? punctMatch[0].length : 0);
          }
        }
      }
      return Math.min(fullStreamText.length, chunkSearchFrom + trimmed.length + 4);
    };

    const tickReveal = (now) => {
      if (reqId !== state.requestCounter) {
        clearRevealTimers();
        return;
      }
      if (!lastTick) lastTick = now;
      const dt = Math.min(60, Math.max(8, now - lastTick));
      lastTick = now;

      if (freeRevealUnlocked) {
        targetLen = fullStreamText.length;
      }

      if (revealedLen < targetLen) {
        const step = Math.max(1, Math.round(dt * charsPerMs));
        revealedLen = Math.min(targetLen, revealedLen + step);
        const keepCursor = !(streamEnded && revealedLen >= fullStreamText.length);
        applyBotDisplay(fullStreamText.slice(0, revealedLen), keepCursor);
      }

      if (streamEnded && revealedLen >= fullStreamText.length) {
        applyBotDisplay(fullStreamText, false);
        rafId = null;
        return;
      }

      rafId = requestAnimationFrame(tickReveal);
    };

    const ensureRevealLoop = () => {
      if (rafId === null) {
        lastTick = 0;
        rafId = requestAnimationFrame(tickReveal);
      }
    };

    const unlockSmoothReveal = () => {
      freeRevealUnlocked = true;
      targetLen = fullStreamText.length;
      charsPerMs = 0.2;
      ensureRevealLoop();
    };

    activeChunkHooks = {
      onChunkStart: (item, estDuration) => {
        if (reqId !== state.requestCounter) return;
        if (fallbackUnlockTimer !== null) {
          clearTimeout(fallbackUnlockTimer);
          fallbackUnlockTimer = null;
        }
        const endIdx = findPhraseEnd(item.text);
        chunkSearchFrom = Math.max(chunkSearchFrom, endIdx);
        targetLen = Math.max(targetLen, endIdx);
        const remaining = Math.max(1, targetLen - revealedLen);
        const durationMs = Math.max(350, (estDuration || 1.2) * 900);
        charsPerMs = Math.max(0.03, remaining / durationMs);
        setStatus("Falando...");
        ensureRevealLoop();
      },
      onChunkDuration: (item, realDuration) => {
        if (reqId !== state.requestCounter) return;
        const remaining = Math.max(1, targetLen - revealedLen);
        const durationMs = Math.max(300, realDuration * 900);
        charsPerMs = Math.max(0.03, remaining / durationMs);
      },
      onIdle: () => {
        if (reqId !== state.requestCounter) return;
        if (streamEnded && revealedLen < fullStreamText.length) {
          unlockSmoothReveal();
        }
      },
    };

    if (state.ttsEnabled) {
      audioQueue.beginStream();
    } else {
      ensureRevealLoop();
    }

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({
          sessionId: state.sessionId,
          message: cleanText,
          voice: voiceSelectEl.value || "pf_dora",
          tts_enabled: state.ttsEnabled,
        }),
        signal: abortController.signal,
      });

      if (!response.ok || !response.body) {
        throw new Error(`Falha na comunicação (${response.status})`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      const onEvent = (eventName, data) => {
        if (reqId !== state.requestCounter) return;

        switch (eventName) {
          case "status": {
            setStatus((data && data.message) || "Processando...");
            break;
          }
          case "diag": {
            if (data) {
              if (data.estagio) {
                updateStageBadge(data.estagio);
              }
              updateDiagnosticPanel(data);
            }
            break;
          }
          case "token": {
            const delta = data && typeof data.delta === "string" ? data.delta : "";
            if (delta) {
              fullStreamText += delta;
              targetLen = fullStreamText.length;
              if (statusBarEl.textContent === "Analisando sua mensagem...") {
                setStatus("Respondendo...");
              }
              ensureRevealLoop();
            }
            break;
          }
          case "audio": {
            if (state.ttsEnabled && data && data.data) {
              sawAudioChunk = true;
              audioQueue.enqueue(data);
            }
            break;
          }
          case "replace": {
            if (data && typeof data.resposta === "string") {
              fullStreamText = data.resposta;
              if (revealedLen > fullStreamText.length) {
                revealedLen = fullStreamText.length;
              }
              if (freeRevealUnlocked) {
                targetLen = fullStreamText.length;
              }
              applyBotDisplay(fullStreamText.slice(0, revealedLen), !streamEnded);
            }
            break;
          }
          case "done": {
            finishedCleanly = true;
            streamEnded = true;
            const finalText =
              data && typeof data.resposta === "string" && data.resposta
                ? data.resposta
                : fullStreamText;
            fullStreamText = finalText;
            if (data && data.estagio_atual) {
              updateStageBadge(data.estagio_atual);
              updateDiagnosticPanel({
                ...state.lastDiag,
                estagio: data.estagio_atual,
                nome_usuario: data.nome_usuario ?? state.lastDiag.nome_usuario,
                setor_usuario: data.setor_usuario ?? state.lastDiag.setor_usuario,
                matriz_entregue: data.matriz_entregue ?? state.lastDiag.matriz_entregue,
              });
            }
            audioQueue.endStream();
            if (!state.ttsEnabled || !sawAudioChunk || (!audioQueue.isPlaying && audioQueue.pending.size === 0)) {
              unlockSmoothReveal();
            } else {
              setStatus("Falando...");
            }
            break;
          }
          case "error": {
            finishedCleanly = true;
            streamEnded = true;
            clearRevealTimers();
            const errMsg = (data && data.message) || "Ocorreu um erro ao processar sua resposta.";
            if (!fullStreamText) {
              botMsg.row.remove();
            } else {
              botMsg.update(fullStreamText, false);
            }
            appendMessage("system-error", errMsg, false);
            setStatus(errMsg, true);
            audioQueue.endStream();
            break;
          }
          default:
            break;
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          if (block.trim()) {
            handleSseBlock(block, { onEvent });
          }
        }
      }

      buffer += decoder.decode();
      if (buffer.trim()) {
        handleSseBlock(buffer, { onEvent });
      }

      if (!finishedCleanly && reqId === state.requestCounter) {
        streamEnded = true;
        fullStreamText = fullStreamText || "Resposta finalizada.";
        unlockSmoothReveal();
        audioQueue.endStream();
        if (!audioQueue.isPlaying) {
          setStatus("");
        }
      }
    } catch (err) {
      if (err && err.name === "AbortError") {
        clearRevealTimers();
        return;
      }
      clearRevealTimers();
      if (!fullStreamText) {
        botMsg.row.remove();
      } else {
        botMsg.update(fullStreamText, false);
      }
      const message = "Não foi possível obter resposta do servidor. Tente novamente.";
      appendMessage("system-error", message, false);
      setStatus(message, true);
      audioQueue.stop();
    } finally {
      if (reqId === state.requestCounter) {
        state.streamAbortController = null;
        setBusy(false);
      }
    }
  }

  /**
   * Envia um áudio (gravado ou anexado) para POST /api/stt e dispara o chat em seguida.
   */
  async function transcribeAndSendAudio(blob, filename) {
    if (!blob || blob.size === 0) {
      setStatus("Áudio vazio. Tente gravar novamente.", true);
      return;
    }

    audioQueue.stop();
    setBusy(true);
    setStatus("Transcrevendo áudio...");

    try {
      const formData = new FormData();
      formData.append("file", blob, filename || "audio.webm");

      const res = await fetch("/api/stt", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        let detail = `Erro na transcrição (${res.status})`;
        try {
          const errData = await res.json();
          if (errData && errData.detail) detail = errData.detail;
        } catch (_) {
          // Ignore non-JSON error body
        }
        throw new Error(detail);
      }

      const data = await res.json();
      const transcript = (data && data.text ? data.text : "").trim();

      if (!transcript) {
        setStatus("Não foi possível entender o áudio. Tente falar mais perto do microfone.", true);
        setBusy(false);
        return;
      }

      setBusy(false);
      await sendChatMessage(transcript);
    } catch (err) {
      const msg = (err && err.message) || "Erro ao transcrever o áudio.";
      appendMessage("system-error", msg, false);
      setStatus(msg, true);
      setBusy(false);
    }
  }

  function formatTimer(seconds) {
    const mins = String(Math.floor(seconds / 60)).padStart(2, "0");
    const secs = String(seconds % 60).padStart(2, "0");
    return `${mins}:${secs}`;
  }

  function stopRecordingCleanup() {
    if (state.timerInterval) {
      clearInterval(state.timerInterval);
      state.timerInterval = null;
    }
    state.isRecording = false;
    micBtnEl.classList.remove("recording");
    micBtnEl.setAttribute("aria-label", "Gravar áudio pelo microfone");
    micBtnEl.title = "Clique para gravar áudio";
    recordingTimerEl.hidden = true;
    recordingTimerEl.textContent = "00:00";

    if (state.mediaStream) {
      for (const track of state.mediaStream.getTracks()) {
        track.stop();
      }
      state.mediaStream = null;
    }
  }

  async function toggleMicRecording() {
    if (state.isRecording && state.mediaRecorder) {
      state.mediaRecorder.stop();
      return;
    }

    if (state.isBusy) return;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus("Seu navegador não suporta captura de microfone. Use texto ou anexe um áudio.", true);
      return;
    }

    audioQueue.stop();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      state.mediaStream = stream;
      state.recordedChunks = [];

      const mimeOptions = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
      const supportedMime = mimeOptions.find(
        (m) => typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(m)
      );
      const recorder = supportedMime
        ? new MediaRecorder(stream, { mimeType: supportedMime, audioBitsPerSecond: 128000 })
        : new MediaRecorder(stream);

      state.mediaRecorder = recorder;
      state.isRecording = true;
      state.recordingSeconds = 0;

      micBtnEl.classList.add("recording");
      micBtnEl.setAttribute("aria-label", "Parar gravação");
      micBtnEl.title = "Clique para parar e enviar";
      recordingTimerEl.textContent = "00:00";
      recordingTimerEl.hidden = false;
      setStatus("Gravando áudio... Clique no microfone para parar.");

      state.timerInterval = setInterval(() => {
        state.recordingSeconds += 1;
        recordingTimerEl.textContent = formatTimer(state.recordingSeconds);
      }, 1000);

      recorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          state.recordedChunks.push(event.data);
        }
      };

      recorder.onstop = async () => {
        const mime = recorder.mimeType || "audio/webm";
        const ext = mime.includes("mp4") ? "mp4" : mime.includes("ogg") ? "ogg" : "webm";
        const blob = new Blob(state.recordedChunks, { type: mime });
        state.recordedChunks = [];
        state.mediaRecorder = null;
        stopRecordingCleanup();
        await transcribeAndSendAudio(blob, `gravacao.${ext}`);
      };

      recorder.start();
    } catch (_) {
      stopRecordingCleanup();
      setStatus("Permissão de microfone negada ou indisponível.", true);
    }
  }

  function updateSessionUI(sessionId) {
    state.sessionId = sessionId;
    try {
      localStorage.setItem("totem_session_id", sessionId);
    } catch (_) {}
    if (sessionBadgeNameEl) {
      sessionBadgeNameEl.textContent = sessionId;
    }
    if (metaSessionEl) {
      metaSessionEl.textContent = sessionId;
    }
  }

  function openSessionModal(initialValue = "") {
    if (!sessionModalEl) return;
    const val = initialValue || createSessionId();
    if (sessionInputEl) {
      sessionInputEl.value = val;
    }
    sessionModalEl.removeAttribute("hidden");
    setTimeout(() => {
      if (sessionInputEl) {
        sessionInputEl.focus();
        sessionInputEl.select();
      }
    }, 50);
  }

  function closeSessionModal() {
    if (!sessionModalEl) return;
    sessionModalEl.setAttribute("hidden", "true");
  }

  async function resetConversation(targetSessionId = null) {
    if (state.isRecording && state.mediaRecorder) {
      state.mediaRecorder.onstop = null;
      try {
        state.mediaRecorder.stop();
      } catch (_) {
        // Ignore stop errors
      }
      state.mediaRecorder = null;
      stopRecordingCleanup();
    }

    if (state.streamAbortController) {
      state.streamAbortController.abort();
      state.streamAbortController = null;
    }

    state.requestCounter += 1;
    audioQueue.stop();
    setBusy(false);

    const oldSessionId = state.sessionId;
    const nextSessionId = (targetSessionId && targetSessionId.trim()) ? targetSessionId.trim() : createSessionId();
    state.messages = [];
    state.matrixItems = null;
    try {
      localStorage.removeItem(`totem_cache_${oldSessionId}`);
      localStorage.removeItem(`totem_cache_${nextSessionId}`);
    } catch (_) {}
    updateSessionUI(nextSessionId);

    try {
      await fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sessionId: oldSessionId }),
      });
    } catch (_) {
      // Keep UI reset resilient even on transient network error
    }

    updateStageBadge("0_chegada");
    updateDiagnosticPanel({ estagio: "0_chegada", turns_in_stage: 0 });
    clearMatrixPanel();
    setStatus("");
    textInputEl.value = "";
    showWelcomeMessage();
    saveSessionCache();
    textInputEl.focus();
  }

  // Event bindings
  chatFormEl.addEventListener("submit", (event) => {
    event.preventDefault();
    const val = textInputEl.value;
    const trimmed = val.trim();
    if (!trimmed || state.isBusy) return;

    // Comando rápido para inspecionar flags e gerenciar sessão
    if (trimmed.toLowerCase() === "/flag" || trimmed.toLowerCase() === "/session" || trimmed.toLowerCase() === "/sessao") {
      textInputEl.value = "";
      appendMessage("user", trimmed, false);
      const isConf = state.lastDiag && state.lastDiag.ideia_confirmada ? "Sim" : "Não";
      const isMvp = state.lastDiag && state.lastDiag.mvp_definido ? "Sim" : "Não";
      const isMatriz = state.lastDiag && state.lastDiag.matriz_entregue ? "Sim" : "Não";
      const stg = (state.lastDiag && state.lastDiag.estagio) || "0_chegada";
      const turns = (state.lastDiag && state.lastDiag.turns_in_stage) ?? 0;
      const flagInfo = `🏷️ **Sessão Atual**: \`${state.sessionId}\`\n\n- **Estágio**: \`${stg}\`\n- **Ideia confirmada**: ${isConf}\n- **MVP definido**: ${isMvp}\n- **Matriz entregue**: ${isMatriz}\n- **Turnos no estágio**: ${turns}\n\n*Abrindo modal de sessão...*`;
      appendMessage("assistant", flagInfo, false);
      setTimeout(() => openSessionModal(state.sessionId), 450);
      return;
    }

    textInputEl.value = "";
    sendChatMessage(val);
  });

  micBtnEl.addEventListener("click", () => {
    toggleMicRecording();
  });

  uploadAudioBtnEl.addEventListener("click", () => {
    if (state.isBusy) return;
    audioFileInputEl.click();
  });

  audioFileInputEl.addEventListener("change", async () => {
    const file = audioFileInputEl.files && audioFileInputEl.files[0];
    audioFileInputEl.value = "";
    if (!file) return;
    await transcribeAndSendAudio(file, file.name);
  });

  ttsToggleEl.addEventListener("click", () => {
    state.ttsEnabled = !state.ttsEnabled;
    updateTtsToggleUI();
    if (!state.ttsEnabled) {
      audioQueue.stop();
    }
  });

  if (diagToggleEl) {
    diagToggleEl.addEventListener("click", () => {
      toggleDiagPanel();
    });
  }

  if (diagCloseBtnEl) {
    diagCloseBtnEl.addEventListener("click", () => {
      toggleDiagPanel(false);
    });
  }

  if (matrixToggleEl) {
    matrixToggleEl.addEventListener("click", () => {
      toggleMatrixPanel();
    });
  }

  if (matrixCloseBtnEl) {
    matrixCloseBtnEl.addEventListener("click", () => {
      toggleMatrixPanel(false);
    });
  }

  if (matrixCopyBtnEl) {
    matrixCopyBtnEl.addEventListener("click", async () => {
      if (!state.matrixRawText) return;
      try {
        await navigator.clipboard.writeText(state.matrixRawText);
        const orig = matrixCopyBtnEl.textContent;
        matrixCopyBtnEl.textContent = "Copiado!";
        setTimeout(() => {
          matrixCopyBtnEl.textContent = orig;
        }, 1800);
      } catch (_) {
        setStatus("Não foi possível copiar automaticamente.", true);
      }
    });
  }

  // Modal de Criação / Gerenciamento de Sessão
  if (sessionBadgeEl) {
    sessionBadgeEl.addEventListener("click", () => {
      openSessionModal(state.sessionId);
    });
  }

  if (sessionFormEl) {
    sessionFormEl.addEventListener("submit", (e) => {
      e.preventDefault();
      const raw = sessionInputEl.value.trim();
      const sanitized = raw.replace(/\s+/g, "-") || createSessionId();
      closeSessionModal();
      resetConversation(sanitized);
    });
  }

  if (btnRandomSessionEl) {
    btnRandomSessionEl.addEventListener("click", () => {
      if (sessionInputEl) {
        sessionInputEl.value = createSessionId();
        sessionInputEl.focus();
        sessionInputEl.select();
      }
    });
  }

  if (btnCancelSessionEl) {
    btnCancelSessionEl.addEventListener("click", () => {
      closeSessionModal();
    });
  }

  if (modalCloseBtnEl) {
    modalCloseBtnEl.addEventListener("click", () => {
      closeSessionModal();
    });
  }

  if (sessionModalEl) {
    sessionModalEl.addEventListener("click", (e) => {
      if (e.target === sessionModalEl) {
        closeSessionModal();
      }
    });
  }

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      if (sessionModalEl && !sessionModalEl.hasAttribute("hidden")) {
        closeSessionModal();
      }
      if (state.diagOpen) toggleDiagPanel(false);
      if (state.matrixOpen) toggleMatrixPanel(false);
    }
  });

  stopAudioBtnEl.addEventListener("click", () => {
    audioQueue.stop();
    setStatus("");
  });

  resetBtnEl.addEventListener("click", () => {
    openSessionModal();
  });

  // Init
  updateSessionUI(state.sessionId);
  const cachedSession = loadSessionCache(state.sessionId);
  if (cachedSession && Array.isArray(cachedSession.messages) && cachedSession.messages.length > 0) {
    state.messages = cachedSession.messages;
    chatMessagesEl.textContent = "";
    for (const msg of cachedSession.messages) {
      appendMessage(msg.role, msg.text, false, true);
    }
    const cachedDiag = cachedSession.diag || { estagio: "0_chegada", turns_in_stage: 0 };
    updateStageBadge(cachedDiag.estagio || "0_chegada");
    updateDiagnosticPanel(cachedDiag);
    if (cachedSession.matrixItems && cachedSession.matrixItems.length > 0) {
      renderMatrixPanel(cachedSession.matrixItems, cachedSession.matrixRawText || "", false);
    }
  } else {
    updateStageBadge("0_chegada");
    updateDiagnosticPanel({ estagio: "0_chegada", turns_in_stage: 0 });
    showWelcomeMessage();
  }
  updateTtsToggleUI();
  loadAudioStatus();
})();
