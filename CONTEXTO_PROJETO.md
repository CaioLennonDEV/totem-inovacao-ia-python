# Contexto do Projeto — Totem Corporativo de Inovação v2

Resumo técnico consolidado para continuidade em novos chats vinculados ao workspace `c:\Users\caiolfv\Documents\IA de Ideias`.

---

## 1. Arquitetura Atual (`main.py` e `test_cli.py`)
- **`main.py`**: backend FastAPI (`/webhook` e `/webhook/55a7c905-d6d0-475d-958a-7ed1a584da9c`) com função compartilhada `processar_turno(session_id, user_message) -> Tuple[DiagnosticoOutput, str]`.
- **`test_cli.py`**: cliente CLI local que chama diretamente `main.processar_turno(session_id, user_input)` e exibe `[Diagnóstico Interno]` + resposta do assistente.
- **Memória (`MemoryBufferWindow`, `window_size=12`)**: armazena histórico e snapshot persistido em RAM (`nome_usuario`, `setor_usuario`, `ideia_dor`, `quem_sofre`, `ideia_lapidada`, `ideia_confirmada`, `solucao_mvp`, `mvp_definido`, `pontos_cegos_auditados`, `max_stage`, `last_stage`, `turns_in_stage`, `matriz_entregue`).

### Fluxo de Estágios (Juiz + Agentes, < 3 min)
1. **`0_chegada`**: coleta nome, setor e a ideia/dor inicial. Possui `modo_brainstorm` ativo quando o colaborador diz estar sem ideia e regra anti-repetição de saudação (`saudacao_extra` quando `history_count >= 4`).
2. **`1_entender`**: identifica qual problema a ideia resolve (`ideia_dor`) e quem sente a dor (`quem_sofre`).
3. **`2_lapidar`**: reescreve a ideia em 1 frase simples ("Então a ideia é...") — simplificando ideias mirabolantes (`MIRABOLANTES`) — e pede confirmação (`ideia_confirmada: true`). Pulado via atalho quando a ideia já chega clara e simples.
4. **`3_mvp`**: alinha onde e como testar pequeno na semana com o que já existe (custo zero, sem burocracia de governança). Bloqueia concordância vaga (`VAGUE_PHRASES`), soluções mirabolantes e inclui `REGRA EXTRA (MVP)`.
5. **`4_cartao_final`** (`SYSTEM_PROMPT_ARQUITETO`): entrega o cartão de 4 itens (*Ideia / Dor mapeada*, *Quem sofre*, *Solução identificada (MVP)*, *Pontos cegos auditados*) e encerramento com **Inovador(a)** / **Memora**.
6. **`5_encerramento`** (`SYSTEM_PROMPT_FECHAMENTO`): agradece e oferece reiniciar para nova ideia (`NEW_IDEA_PHRASES`).

---

## 2. Provedores Configurados (`.env`)
Alternáveis via `LLM_PROVIDER`:
- **`litellm` (ativo atualmente)**: `chamar_litellm` (`/v1/chat/completions`, header `x-litellm-api-key`, `reasoning_effort`, fallback sem `response_format` em `400`, timeout `180s`/`300s`). Configurado em `http://10.1.3.141:4000` com `gemma4-26b-cpu` (`ollama_chat/gemma4:12b`: qualidade 10/10, ~100–132s/turno na CPU). Aceita `LLM_PROVIDER=litellm` (ou alias `LLM`). Outros modelos no proxy: `lfm3-omni-2b-cpu` / `qwen3.5-0.8b-cpu` (repetitivos), `claude-*` (`HTTP 401`), `tev1-*` (`HTTP 400`).
- **`groq` (desativado no `.env`)**: `GROQ_API_KEY` comentada e cliente Groq não instanciado quando `LLM_PROVIDER != "groq"`.
- **`ollama`**: `chamar_ollama` (`/api/chat`, `think: False`, `format: "json"` para o Juiz). Testado localmente na CPU com `lfm3:latest` (1.7B, ~25–30s/turno, qualidade insuficiente) e `bonsai-2:9b` (9.4B, >120s na CPU).

---

## 3. Melhorias Já Aplicadas em `main.py`
- Identidade sticky (`nome_usuario`, `setor_usuario`) com fallback `_extrair_identidade_fallback()` para apresentações curtas (`"Oi, Marcos da recepção"`, `"Juliana, faturamento"`) e snapshot diagnóstico persistido entre turnos.
- `_is_valid()` rejeitando `INVALID_VALUES` e `INVALID_PREFIXES` (frases negativas como `"nenhuma..."`, `"ainda não..."`).
- `sanitizar_saida_geral()` cortando continuações alucinadas (`\nAssistente:`, `\nVocê:`, `\nUsuário:`).
- `sanitizar_resposta_mentor()` garantindo rigorosamente `1 '?'` por turno do Mentor e proibindo empilhar sub-perguntas com `'e'`, `'ou'` ou vírgulas.
- `COMPORTAMENTO_ESTAGIO` separado por estágio (bloqueando perguntas do Estágio 1 no Estágio 3, evitando repetição de frase de abertura no Estágio 4 e proibindo `"quem na sua área"`), injeção de `Sua pergunta anterior (NÃO repita)` e `REGRA EXTRA (ESTÁGIO 4)`.
- Correção da trava `turns_in_stage` do Estágio 1 (`and not is_confusion`), salto direto `1 → 3` quando não há ideia mirabolante, guarda contra falso Estágio 2, `Modo: RECAPITULAÇÃO` para `"esqueci"` / `"me perdi"`, e ativação de brainstorm também para `"não faço ideia"` / `"não tenho ideia"`.
- Blindagem do Juiz para não copiar sugestões do assistente em `solucao_do_usuario`, proibição de ferramentas/marcas no brainstorm e na Matriz (`Google Drive`, `Excel`, `WhatsApp`, `Teams`, `Slack`, etc.), regra de custo zero na Matriz (sem `"A validar com TI/Compras"`) e exigência de lista numerada na Matriz.
- Injeção de `Quem Sofre`, `Restrições/Governança` e `Pontos Cegos Auditados` no `prompt_mentor`, teto anti-loop seguro no Estágio 4, aumento de `max_tokens=2048` na Matriz (`gpt-oss-*`) e remoção do rótulo `(máximo 2 frases)` no `SYSTEM_PROMPT_FECHAMENTO`.
- Dicionário editável `PORTAIS_INTERNOS` (`Memora`, `EPA`, `Conecta`) mantido em `main.py` porém desativado por padrão (`USAR_PORTAIS_INTERNOS=false`).
- Camada de áudio open-source (`audio_service.py`): transcrição PT-BR (`SYSTRAN/faster-whisper` `base` `int8` + `imageio-ffmpeg`) e voz generativa PT-BR (`thewh1teagle/kokoro-onnx` `pf_dora`/`pm_alex` com fallback automático para `edge-tts`).
- Streaming SSE real (`main.py` → `POST /api/chat/stream`) emitindo eventos `status`, `diag`, `token` e `audio` frase a frase via `SentenceBuffer`, além dos endpoints `/`, `/api/stt`, `/api/tts`, `/api/reset` e `/api/audio/status`.
- Interface web simples sem build step (`static/index.html`, `static/style.css`, `static/app.js`) com gravação de microfone (`MediaRecorder`), anexo de áudio, texto token a token e fila sincronizada `AudioQueue`.
- `19/19` testes offline passando no script de regressão (`verify_fixes.py`).

---

## 4. Próximos Pontos de Melhoria (Backlog)
1. **Persistência em disco (produção):** migrar `MemoryBufferWindow` de RAM para SQLite/JSON/CSV e gravar de fato as ideias concluídas no "Banco de Inovação da Unimed".
