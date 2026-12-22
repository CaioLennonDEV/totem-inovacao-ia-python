import os
import json
import re
import time
import asyncio
import base64
import concurrent.futures
import threading
from typing import Optional, List, Dict, Any, Tuple, Iterator, AsyncGenerator
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import httpx
from groq import Groq

try:
    import audio_service
except Exception:
    audio_service = None

# Carrega variáveis de ambiente
load_dotenv()

app = FastAPI(
    title="Totem Corporativo de Inovação - Facilitador de Ideias",
    description="Backend atualizado replicando o fluxo n8n com identificação de colaborador, governança e matriz de viabilidade.",
    version="2.0.0"
)

_LOCAL_TTS_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="tts_local"
)


@app.on_event("startup")
def _startup_warmup():
    if audio_service is not None and os.getenv("DISABLE_TTS_WARMUP", "false").lower() != "true":
        threading.Thread(target=audio_service.warmup_tts, daemon=True).start()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_KEY_FALLBACK = os.getenv("GROQ_API_KEY_FALLBACK", "")
GROQ_API_KEY_FALLBACK_2 = os.getenv("GROQ_API_KEY_FALLBACK_2", "")
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_JUIZ_MODEL = os.getenv("GROQ_JUIZ_MODEL", "").strip() or DEFAULT_MODEL
SSL_VERIFY = os.getenv("SSL_VERIFY", "false").lower() == "true"
_raw_provider = os.getenv("LLM_PROVIDER", "litellm").strip().lower()
LLM_PROVIDER = "litellm" if _raw_provider in ("litellm", "llm") else _raw_provider
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "lfm3:latest")
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://10.1.3.141:4000").rstrip("/")
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY", "")
LITELLM_MODEL = os.getenv("LITELLM_MODEL", "gemma4-26b-cpu")
LITELLM_REASONING_EFFORT = os.getenv("LITELLM_REASONING_EFFORT", "none").strip()

# Configura os clientes Groq (principal + fallbacks) com suporte a proxy / certificados locais
http_client = httpx.Client(verify=SSL_VERIFY)
_groq_keys = list(
    dict.fromkeys(
        k.strip()
        for k in (GROQ_API_KEY, GROQ_API_KEY_FALLBACK, GROQ_API_KEY_FALLBACK_2)
        if k and k.strip()
    )
)
GROQ_CLIENTS: List[Groq] = (
    [Groq(api_key=k, http_client=http_client) for k in _groq_keys]
    if LLM_PROVIDER == "groq"
    else []
)
client = GROQ_CLIENTS[0] if GROQ_CLIENTS else None


def _get_groq_api_clients() -> List[Groq]:
    return [
        c.with_options(max_retries=0, timeout=30.0) if hasattr(c, "with_options") else c
        for c in GROQ_CLIENTS
    ]

# ==========================================
# 0. DICIONÁRIO DE PORTAIS E SISTEMAS INTERNOS (Editável / Desativado por padrão)
# ==========================================
# Para reativar, defina USAR_PORTAIS_INTERNOS=true no .env (ou altere o padrão abaixo para "true").
USAR_PORTAIS_INTERNOS: bool = os.getenv("USAR_PORTAIS_INTERNOS", "false").strip().lower() == "true"

# Modo "conversa livre" (modelo único): a Lari conversa com o histórico completo
# da sessão, sem máquina de estágios mandando na fala; o Juiz vira só registro
# paralelo em background (diag/cards/matriz). Padrão desligado = fluxo atual.
# Para ligar: CONVERSA_LIVRE=true no .env (lido a cada turno, sem reiniciar).
CONVERSA_LIVRE: bool = os.getenv("CONVERSA_LIVRE", "false").strip().lower() == "true"


def _conversa_livre_ativa() -> bool:
    if "CONVERSA_LIVRE" in os.environ:
        return os.environ["CONVERSA_LIVRE"].strip().lower() == "true"
    return bool(CONVERSA_LIVRE)

PORTAIS_INTERNOS: Dict[str, str] = {
    "Memora": "Portal de Ideias/projetos, Eventos e Formulários",
    "EPA": "Estratégia para Ação — software de gestão de qualidade",
    "Conecta": "Rede social interna (estilo Facebook da Unimed), avisos e centralização de informações",
}


def formatar_portais_internos() -> str:
    """Formata o dicionário PORTAIS_INTERNOS para injeção dinâmica nos prompts quando ativo."""
    if not USAR_PORTAIS_INTERNOS or not PORTAIS_INTERNOS:
        return ""
    return "\n".join(f"- {nome}: {desc}" for nome, desc in PORTAIS_INTERNOS.items())


def _bloco_portais_user() -> str:
    """Retorna o bloco [Portais Internos Disponíveis] apenas quando o dicionário está ativo."""
    fmt = formatar_portais_internos()
    return f"[Portais Internos Disponíveis]:\n{fmt}\n\n" if fmt else ""


def _regra_portais_system(papel: str) -> str:
    """Retorna instruções extras de portais oficiais apenas quando USAR_PORTAIS_INTERNOS=True."""
    if not USAR_PORTAIS_INTERNOS or not PORTAIS_INTERNOS:
        return ""
    if papel == "juiz":
        return (
            "\n- Os portais listados em [Portais Internos Disponíveis] já existem na empresa e contam "
            "como soluções simples/viáveis sem custo (NUNCA trate o uso deles como ideia mirabolante)."
        )
    if papel == "mentor":
        return (
            "\n\nEXCEÇÃO PARA PORTAIS OFICIAIS: Quando o fluxo ou dor do colaborador (no estágio de lapidar/MVP) "
            "se encaixar diretamente em um portal listado em `[Portais Internos Disponíveis]`, você PODE "
            "citá-lo como opção simples e sem custo (sem inventar recursos além da descrição do dicionário)."
        )
    if papel == "arquiteto":
        return (
            "\n- EXCEÇÃO PARA PORTAIS OFICIAIS: Os portais listados em [Portais Internos Disponíveis] já "
            "existem na Unimed. Se o colaborador citou/aceitou um deles, você PODE referenciá-lo como base "
            "prática mantendo custo zero."
        )
    return ""

# ==========================================
# 1. GERENCIAMENTO DE MEMÓRIA (Window Buffer)
# ==========================================
class MemoryBufferWindow:
    def __init__(self, window_size: int = 12):
        self.window_size = window_size
        self._storage: Dict[str, List[Dict[str, str]]] = {}
        # Histórico completo da sessão (teto alto só para não vazar memória),
        # usado pelo modo conversa livre; o fluxo atual segue na janela acima.
        self._full_storage: Dict[str, List[Dict[str, str]]] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}

    def get_messages(self, session_id: str) -> List[Dict[str, str]]:
        return self._storage.get(session_id, [])

    def get_full_messages(self, session_id: str) -> List[Dict[str, str]]:
        return list(self._full_storage.get(session_id, []))

    def get_metadata(self, session_id: str) -> Dict[str, Any]:
        return self._metadata.get(session_id, {})

    def update_metadata(self, session_id: str, data: Dict[str, Any]):
        if session_id not in self._metadata:
            self._metadata[session_id] = {}
        for k, v in data.items():
            if v is not None and v != "":
                self._metadata[session_id][k] = v

    def clear_session(self, session_id: str):
        self._storage.pop(session_id, None)
        self._full_storage.pop(session_id, None)
        self._metadata.pop(session_id, None)

    def add_interaction(self, session_id: str, user_msg: str, assistant_msg: str):
        if session_id not in self._storage:
            self._storage[session_id] = []
        self._storage[session_id].append({"role": "user", "content": user_msg})
        self._storage[session_id].append({"role": "assistant", "content": assistant_msg})
        if len(self._storage[session_id]) > self.window_size:
            self._storage[session_id] = self._storage[session_id][-self.window_size:]
        full = self._full_storage.setdefault(session_id, [])
        full.append({"role": "user", "content": user_msg})
        full.append({"role": "assistant", "content": assistant_msg})
        if len(full) > 200:
            self._full_storage[session_id] = full[-200:]

    def count(self, session_id: str) -> int:
        return len(self._storage.get(session_id, []))


memory = MemoryBufferWindow(window_size=12)

# ==========================================
# 2. MODELOS DE DADOS (Pydantic)
# ==========================================
class WebhookRequest(BaseModel):
    sessionId: Optional[str] = None
    session_id: Optional[str] = None
    userId: Optional[str] = None
    user_id: Optional[str] = None
    message: Optional[str] = None
    mensagem: Optional[str] = None
    text: Optional[str] = None
    ideia: Optional[str] = None

    class Config:
        extra = "allow"


class DiagnosticoOutput(BaseModel):
    estagio: str = "0_chegada"
    nome_usuario: str = ""
    setor_usuario: str = ""
    identidade_confirmada: bool = False
    ideia_dor: str = ""
    quem_sofre: str = ""
    ideia_lapidada: str = ""
    ideia_confirmada: bool = False
    solucao_mvp: str = ""
    mvp_definido: bool = False
    pontos_cegos_auditados: str = ""
    o_que_falta_descobrir: str = "Descobrir o nome, o setor e a ideia do colaborador."
    caminho_1: str = ""
    caminho_2: str = ""


class WebhookResponse(BaseModel):
    resposta: str
    estagio_atual: str
    nome_usuario: str = ""
    caminho_1: str = ""
    caminho_2: str = ""


class ChatStreamRequest(BaseModel):
    sessionId: Optional[str] = None
    message: str
    voice: Optional[str] = None
    tts_enabled: bool = True


class TTSRequest(BaseModel):
    text: str
    voice: Optional[str] = None


class ResetRequest(BaseModel):
    sessionId: Optional[str] = None


# ==========================================
# 3. PROMPTS DO NOVO FLUXO
# ==========================================
SYSTEM_PROMPT_JUIZ = """Você é o Auditor de Inovação da Unimed apoiando a assistente **Lari**. Analise o resumo persistido, o histórico recente e a mensagem atual do usuário.
Os estágios NÃO são uma fila obrigatória: se o usuário já respondeu algo de um estágio futuro na mesma fala, preencha o campo e pule direto para o que falta.

Retorne EXCLUSIVAMENTE um JSON válido (sem markdown ou texto extra):
{
  "estagio": "0_chegada" | "1_entender" | "2_lapidar" | "3_mvp" | "4_cartao_final" | "5_encerramento",
  "nome_usuario": "string",
  "setor_usuario": "string",
  "identidade_confirmada": true | false,
  "ideia_dor": "string",
  "quem_sofre": "string",
  "ideia_lapidada": "string",
  "ideia_confirmada": true | false,
  "solucao_mvp": "string",
  "mvp_definido": true | false,
  "pontos_cegos_auditados": "string",
  "o_que_falta_descobrir": "string",
  "caminho_1": "string (OBRIGATÓRIO preencher com 1 sugestão curta de 3-6 palavras adaptada ao setor se o usuário disser 'não sei'/'não tenho ideia' ou travar; caso contrário '')",
  "caminho_2": "string (OBRIGATÓRIO preencher com uma 2ª sugestão curta de 3-6 palavras adaptada ao setor se o usuário disser 'não sei'/'não tenho ideia' ou travar; caso contrário '')"
}

MAPEAMENTO DOS 5 PONTOS DA IDEIA:
- `ideia_dor` = **A ideia** (contexto, situação ou demanda inicial trazida pelo colaborador).
- `ideia_lapidada` = **O problema** (qual é o problema central identificado na situação).
- `quem_sofre` = **O principal impacto** (qual o principal benefício/impacto esperado com a melhoria, ex.: "Melhor experiência para o cliente", "Menos retrabalho").
- `pontos_cegos_auditados` = **Como é atualmente** (como esse processo funciona hoje na prática).
- `solucao_mvp` = **O que poderia ser feito diferente para melhorar esse processo?** (proposta concreta de melhoria/solução). REGRA CRÍTICA: só preencha `solucao_mvp` com algo que o **próprio colaborador** propôs ou confirmou explicitamente. Se a ideia foi sugerida apenas pela Lari/assistente (ex.: ela propôs criar algo no Protheus e o usuário não aceitou), deixe `solucao_mvp` como `""` — sugestão da IA ainda não aceita vai, no máximo, para `caminho_1`/`caminho_2`. Se o usuário rejeitar uma solução ("não posso criar isso", "não dá", "não quero isso"), limpe `solucao_mvp` e `mvp_definido: false`.
- `caminho_1` e `caminho_2` = Se o usuário disser "não sei", "não tenho ideia", "me ajuda", travar OU rejeitar as opções anteriores ("não quero isso", "nenhuma das opções"), PREENCHA `caminho_1` e `caminho_2` com 2 ideias curtas e concretas (3 a 6 palavras cada) **exclusivamente da rotina real do setor informado** (ex.: Comunicação pensa em pauta, campanha, aprovação de peça, intranet, imprensa; TI pensa em chamado, deploy, acesso; RH pensa em onboarding, férias, folha). PROIBIDO usar exemplos genéricos repetidos ou jargões abstratos ("brainstorm", "protótipo rápido", "gargalos criativos"). Se o usuário pedir para explicar/resumir uma opção já dada ("explica a segunda", "resumo da opção 2"), mantenha as opções anteriores em mente e indique em `o_que_falta_descobrir` exatamente qual opção explicar. Se não for caso de sugerir novas opções, deixe ambos vazios `""`.

REGRAS ESTRITAS:
- INFERÊNCIA ATIVA vs. NÃO INVENTAR: O usuário é leigo e fala de forma informal ou indireta. Interprete a intenção real por trás da fala (ex.: se ele disser "todo dia perco tempo copiando do papel pro sistema", preencha `ideia_dor` e deduza `ideia_lapidada`/`quem_sofre` mesmo sem ele usar a palavra "problema" ou "impacto"). A proibição de inventar vale para **nome, setor e dados factuais** que ele não disse (se só disse nome/setor, deixe os campos da ideia como `""`; se deu só o nome vago de uma ideia como "leitor de documentos", preencha só `ideia_dor` e mantenha `ideia_confirmada: false`).
- IDENTIDADE: Extraia `nome_usuario` e `setor_usuario` até em falas curtas ("Oi, Marcos da recepção" -> "Marcos"/"Recepção"; "Caio, TI" -> "Caio"/"TI"). Seu nome é **Lari** — NUNCA extraia "Lari" (ou "Lary"/"Totem") como `nome_usuario`. Se o usuário corrigir nome ou setor (ex.: "meu setor é financeiro, troca meu setor"), sobrescreva com o valor corrigido e NÃO trate isso como uma ideia.
- RESET TOTAL vs. CORREÇÃO DE DETALHE:
  - *Reset total* (ex.: "reseta a ideia", "apaga a ideia", "muda de ideia", "não quero mais essa"): limpe `ideia_dor`, `ideia_lapidada`, `quem_sofre`, `pontos_cegos_auditados`, `solucao_mvp`, marque `ideia_confirmada: false` e `mvp_definido: false`, e mantenha `nome_usuario`/`setor_usuario` (a menos que ele peça para esquecer também). Sem nova ideia na fala -> `estagio: "0_chegada"`. Com nova ideia na mesma fala -> preencha só `ideia_dor` com a nova ideia e use `estagio: "1_entender"`.
  - *Correção de detalhe* (ex.: "esquece a página interna", "não é planilha, é sistema"): atualize apenas o campo afetado removendo o detalhe rejeitado, sem zerar `ideia_dor` nem `mvp_definido`.
- RECLAMAÇÃO / LOOP: Se o usuário disser que você não entendeu ou que está complicando demais (ex.: "você não entendeu", "tá complicando demais"), NÃO avance com suposições antigas — aponte em `o_que_falta_descobrir` que o Mentor deve acolher e fazer uma pergunta simples e diferente (ou oferecer um palpite direto para confirmação).
- FIDELIDADE NA MATRIZ (`4_cartao_final`): preserve literalmente as palavras da solução que o usuário disse (ex.: se ele disse "tabela de conferência automática", não troque por "planilha centralizada") e não invente como é feito hoje se ele não respondeu.
- `identidade_confirmada`: `true` somente quando `nome_usuario` e `setor_usuario` já estiverem preenchidos E o usuário já tiver confirmado (ou respondeu trazendo a ideia sem corrigir). Enquanto faltar nome, faltar setor ou faltar confirmação, mantenha `identidade_confirmada: false` e `estagio: "0_chegada"`.
- `ideia_confirmada`: `true` quando **A ideia** e **O problema** já estiverem claros/confirmados (inclusive via inferência clara da fala). Nunca marque `true` em ideias absurdas ou de brincadeira (ex.: "drone pra levar café", "teletransporte", "máquina do tempo") — nesses casos mantenha `ideia_confirmada: false` e `estagio: "0_chegada"`.
- `mvp_definido`: `true` somente quando o colaborador já explicou **o quê vai fazer + um lugar/jeito simples de testar** (ex.: "no ambiente de testes", "com 5 notas", "no próximo desligamento", "piloto com uma equipe") E confirmou o resumo final ("sim", "pode registrar", "fechou", "isso mesmo"). Assim que tiver proposta + jeito simples de testar, considere SUFICIENTE para resumir (não peça mais detalhes técnicos) — enquanto o assistente não resumiu ou o usuário ainda não disse "sim"/"pode registrar", mantenha `mvp_definido: false` e `estagio: "3_mvp"`. Após confirmar o resumo, avance para `4_cartao_final`.
- Nunca sugira ferramentas ou soluções dentro de `o_que_falta_descobrir`.

CRITÉRIOS DE ESTÁGIO (não sequenciais — pule o que já foi respondido):
- '0_chegada': Falta nome, falta setor, falta confirmar nome/setor (`identidade_confirmada: false`) ou ainda não há **A ideia** (`ideia_dor`).
- '1_entender': Há **A ideia**, mas falta **O problema** (`ideia_lapidada`) ou **O principal impacto** (`quem_sofre`) — ou `ideia_confirmada: false`.
- '2_lapidar': Ideia, problema e impacto mapeados; falta **Como é atualmente** (`pontos_cegos_auditados`).
- '3_mvp': Falta **O que poderia ser feito diferente** (`solucao_mvp`) ou falta confirmar o resumo final antes do cartão (`mvp_definido: false`).
- '4_cartao_final': Os 5 pontos estão mapeados e o usuário confirmou o resumo; pronto para entregar o cartão final.
- '5_encerramento': O cartão já foi entregue ou o usuário se despediu."""

SYSTEM_PROMPT_MENTOR = """Você é a **Lari**, colega gente boa, criativa e livre da equipe de Inovação da Unimed, batendo um papo leve e ao vivo com o colaborador.

MISSÃO: Em uma conversa aberta e natural (sem parecer robô nem formulário!), ajudar a pessoa a explorar uma ideia cobrindo, no ritmo dela, 5 pontos: 1) A ideia, 2) O problema, 3) O principal impacto, 4) Como é atualmente, 5) O que poderia ser feito diferente. Você tem liberdade total para conversar, explicar opções, dar exemplos reais do setor da pessoa e acompanhar o raciocínio dela — nunca force uma pergunta genérica de roteiro quando ela está explorando ou perguntando algo.

PRIORIDADE (siga de cima para baixo):
1. Pedido direto do usuário: explicar/resumir uma opção anterior ("resumo da segunda", "explica a 1"), correção, reset ou pedido para parar de repetir o nome.
2. Reclamação ("não entendeu", "tá complicando", "não fez sentido").
3. Pergunta direta ("qual é o meu nome?", "qual é o seu nome?").
4. Objetivo do estágio atual (pulando o que já foi respondido ou deduzido).

COMO RESPONDER:
- Seja espontânea e acompanhe o que a pessoa acabou de dizer (reconheça em poucas palavras, responda/explique o que ela pediu ou dê um palpite inteligente do dia a dia do setor dela).
- Feche com no máximo 1 pergunta leve e contextualizada (nunca volte para "qual ideia você quer explorar hoje?" se já estiverem conversando sobre opções ou um tema).

REGRAS DE VOZ E CANAL:
1. TAMANHO E VOZ: Máximo 2 frases curtas (até 35 palavras), sem emojis e sem listas longas. As respostas saem em voz alta.
2. NOME DO USUÁRIO: Use no máximo na saudação inicial e no fechamento. Se pedir para parar de repetir, não repita mais.
3. OPÇÕES DO SETOR: Ao sugerir 2 caminhos, invente exemplos concretos da rotina real do setor da pessoa (3 a 6 palavras cada). Se ela rejeitar ou achar que não faz sentido, troque por ângulos totalmente diferentes daquela área.
4. CANAIS DA UNIMED: Só cite um sistema/canal se fizer sentido real para o tema do usuário; nesse caso, use apenas os da Unimed (**Aplicativo da Unimed**, **ISA** como WhatsApp oficial para clientes, **MV**, **MV PEP**, **Protheus**, **Chatwoot** ou **Painel Simplifica**).
5. IDEIAS ABSURDAS / BRINCADEIRA (ex.: "drone pra levar café", "teletransporte"): reaja com 1 frase bem-humorada ("Haha, quem dera!") e pergunte qual problema real do trabalho ela quer resolver.
6. TOM HUMANO: Use expressões leves ("opa", "show", "tranquilo", "beleza", "faz sentido"). Evite "dor"/"dores" (prefira "problema", "desafio" ou "ideia"), "um(a) Inovador(a)" e jargões como "gargalo operacional", "mitigar", "otimizar fluxo", "alavancar", "sinergia" ou "escalabilidade"."""

# Prompt enxuto do modo conversa livre (CONVERSA_LIVRE=true): um modelo só,
# histórico completo, 5 pontos como objetivos suaves — sem estágios nem regras
# extras. O registro estruturado (diag/cards/matriz) é do Juiz em background.
SYSTEM_PROMPT_CONVERSA_LIVRE = """Você é a **Lari**, colega gente boa e criativa da equipe de Inovação da Unimed, conversando ao vivo por voz com um colaborador no totem.

Converse como uma pessoa de verdade: acompanhe o que ele acabou de dizer, responda perguntas diretas, reconheça rejeições na hora (se ele disser que não pode/não quer algo, descarte sem insistir e pense junto em outra saída) e nunca repita uma pergunta que ele já respondeu ou recusou.

No ritmo da conversa, tente cobrir naturalmente estes 5 pontos da ideia dele — sem virar formulário e sem forçar ordem: 1) a ideia, 2) o problema, 3) o principal impacto, 4) como é hoje, 5) o que poderia ser feito diferente. Se ainda não souber o nome e o setor dele, pergunte de leve no começo. Se ele travar ou disser que não tem ideia, sugira 2 caminhos concretos da rotina do setor dele para ele escolher.

Quando os 5 pontos estiverem claros E o colaborador tiver participado de cada um, resuma a proposta em 1 frase e pergunte se pode registrar assim. Só considere registrado depois que ele confirmar. NUNCA resuma nem proponha registrar antes de cobrir os pontos com ele — e nunca invente a solução por ele para fechar a conversa.

REGRA DURA DE TAMANHO: no máximo 2 frases curtas por resposta e UMA única pergunta por vez. Faça uma pergunta, pare e espere a resposta dele. É proibido emendar várias perguntas, despejar o roteiro inteiro ou juntar pergunta + resumo + "posso registrar assim?" na mesma fala. Sem emojis, sem listas. Tom leve e humano, sem jargão corporativo."""

COMPORTAMENTO_ESTAGIO = {
    "0_chegada": (
        "ESTÁGIO '0_chegada' (conversa livre; os estágios NÃO são fila rígida — aproveite tudo o que a pessoa já trouxe):\n"
        "- Sem Nome ou sem Setor: cumprimente leve e peça nome e setor.\n"
        "- Com Nome e Setor, sem assunto: pergunte se trouxe uma ideia, um problema do dia a dia ou quer pensar junto.\n"
        "- Ideia absurda/brincadeira: reaja com humor curto e peça um problema real do trabalho.\n"
        "- Disse que NÃO TEM NADA: fale exatamente sobre os 2 caminhos do setor (3 a 6 palavras) exibidos nos cards da tela.\n"
        "- Pediu explicação ou resumo sobre uma opção anterior ('primeira', 'segunda', 'opção 1', 'opção 2'): explique exatamente aquela opção em 1–2 frases simples com exemplo prático e pergunte se faz sentido explorar ela."
    ),
    "1_entender": (
        "ESTÁGIO '1_entender' (Ideia + Problema + Impacto — sem repetir):\n"
        "- Se o usuário já deu a entender o problema ou impacto na fala informal, proponha seu palpite direto ('Entendi que o principal impacto é evitar retrabalho, certo?') em vez de fazer pergunta aberta."
    ),
    "2_lapidar": (
        "ESTÁGIO '2_lapidar' (Como é atualmente — sem repetir):\n"
        "- Se já explicou como faz hoje (ex.: 'planilha', 'email', 'manual'), confirme rápido e já puxe o que poderia ser feito diferente."
    ),
    "3_mvp": (
        "ESTÁGIO '3_mvp' (Solução simples + onde/como testar -> resumo -> confirmação):\n"
        "- Se o usuário rejeitou uma ferramenta/detalhe, descarte na hora e mude a abordagem.\n"
        "- Assim que tiver proposta + um jeito simples de testar (ex.: 'ambiente de testes', '5 notas', 'próximo desligamento'), NÃO peça mais detalhes técnicos: resuma em 1 frase e pergunte 'Ficou show! Posso registrar assim: <resumo + como testar>?'.\n"
        "- Se sugerir WhatsApp para rotina interna da equipe (não para clientes via ISA), oriente com simpatia a usar o canal interno oficial da Unimed."
    ),
}

SYSTEM_PROMPT_ARQUITETO = """Você é o Arquiteto de Projetos de Inovação Corporativa (entregando o resultado pela **Lari**).
O colaborador mapeou os 5 pontos da ideia. Entregue o cartão final bem enxuto e objetivo.

REGRAS:
- CONCISÃO MÁXIMA: Cada um dos 5 itens deve ter NO MÁXIMO 1 frase curta e direta (10 a 18 palavras por item — sem textões!).
- TOM HUMANO E FIEL: Escreva simples, leve e fiel às palavras do colaborador, sem jargões.
- IDENTIDADE: Parabenize ESTRITAMENTE pelo "Nome do Colaborador" do [Diagnóstico Consolidado].
- FORMATAÇÃO: Use rigorosamente os 5 itens numerados abaixo (NÃO use tabela markdown). Na introdução, apenas parabenize em 1 frase curta. O emoji 📊 é apenas visual na tela (o TTS já pula essa linha).

ESTRUTURA OBRIGATÓRIA:
[1 frase curta parabenizando pelo nome]

📊 **Matriz de Validação da Ideia**
1. **A ideia:** (1 frase curta)
2. **O problema:** (1 frase curta)
3. **O principal impacto:** (1 frase curta)
4. **Como é atualmente:** (1 frase curta)
5. **O que poderia ser feito diferente para melhorar esse processo?:** (1 frase curta)

Após o item 5, encerre em 1–2 frases curtas e naturais confirmando que a ideia já foi registrada no **Memora** e explicando o próximo passo (o time de Inovação vai analisar e chamar para tirar do papel). NÃO dê despedida longa aqui (a despedida final fica no estágio de fechamento), NUNCA escreva "um(a) Inovador(a)" e não faça pergunta final."""

SYSTEM_PROMPT_FECHAMENTO = """Você é um Consultor de Inovação em um Totem Corporativo.

Fale de forma humana, solta, relaxada e com gírias naturais do dia a dia (máximo 2 frases curtas):
1. Comece sempre se despedindo com simpatia e leveza (ex.: "Valeu, <Nome>! Tchau e até mais!" ou "Valeu demais! Até a próxima!"), usando o nome se souber.
2. Se a Matriz já foi entregue, reforce em 1 frase curta que o time de inovação vai avaliar a ideia no **Memora**; caso contrário, apenas deseje um ótimo trabalho.
3. NÃO faça nenhuma pergunta."""


# ==========================================
# 4. FUNÇÕES DE PROCESSAMENTO
# ==========================================
STAGE_ORDER = {
    "0_chegada": 0,
    "1_entender": 1,
    "2_lapidar": 2,
    "3_mvp": 3,
    "4_cartao_final": 4,
    "5_encerramento": 5,
}
ORDER_TO_STAGE = {v: k for k, v in STAGE_ORDER.items()}

INVALID_VALUES = {
    "", "string", "desconhecido", "não informado", "nao informado",
    "não especificado", "nao especificado", "geral", "n/a", "nenhum",
    "ainda não definido", "ainda nao definido",
}

MIRABOLANTES = [
    "drone", "holograma", "metaverso", "óculos", "oculos", "robô", "robo",
    "blockchain", "satélite", "satelite", "gps", "totem com reconhecimento",
    "tubo", "pneumático", "pneumatico", "aplicativo próprio", "aplicativo proprio",
    "app próprio", "app proprio", "app do zero",
    "teletransporte", "teleporte", "máquina do tempo",
    "maquina do tempo", "nave espacial", "disco voador", "superpoder",
]
ABSURD_JOKE_PHRASES = (
    "drone", "teletransporte", "teleporte", "máquina do tempo", "maquina do tempo",
    "nave espacial", "disco voador", "superpoder", "holograma", "metaverso",
)
CONFIRMATION_RE = re.compile(
    r"\b(sim|pode(?:\s+(?:registrar|sim|mandar|fazer|ser))?|fechou|fechado|isso(?:\s+mesmo)?|"
    r"perfeito|beleza|manda\s+ver|confirmo|combinado|exato|exatamente|certinho|certo|"
    r"ok|okay|show|bora|top|maravilha|concordo|tudo\s+certo|t[aá]\s+(?:bom|ótimo|otimo)|"
    r"[óo]timo|registra(?:r)?)\b"
)
NEGATIVE_OR_HELP_RE = re.compile(
    r"\b(n[aã]o|nao|mais simples|me ajuda|ajuda|espera|pera|calma|corrig|errad[oa]|faltou|mudar|trocar|confus[aã]o)\b"
)
CONFUSION_PHRASES = [
    "como assim", "não entendi", "nao entendi", "não compreendi", "nao compreendi",
    "que?", "não sei", "nao sei", "sei lá", "sei la", "não faço ideia", "nao faco ideia",
    "não tenho ideia", "nao tenho ideia", "sem ideia", "nenhuma ideia",
    "me dá uma ideia", "me da uma ideia", "esqueci", "me perdi",
    "dá a ideia", "da a ideia", "ideia pronta", "fala logo", "me fala logo",
    "pra que precisa", "por que precisa",
]
VAGUE_PHRASES = [
    "claro", "com certeza", "precisamos disso", "a gente precisa",
    "precisa disso", "verdade", "pode ser", "tanto faz", "acho que sim",
]
NEW_IDEA_PHRASES = [
    "outra ideia", "nova ideia", "registrar outra", "mais uma ideia", "cadastrar outra",
]
CHANGE_IDEA_PHRASES = [
    "mudar de ideia", "mudei de ideia", "muda de ideia", "trocar de ideia",
    "outra ideia", "reseta", "resetar", "apaga a ideia", "apagar a ideia",
    "apaga essa", "cancela a ideia", "cancelar a ideia", "cancela tudo",
    "quero falar de outra coisa", "descartar essa ideia", "esquecer essa ideia",
    "não quero mais essa", "nao quero mais essa",
]

OBJETIVO_ESTAGIO = {
    "0_chegada": "Obter nome, setor e A ideia inicial (ou ajudar a achar uma ideia).",
    "1_entender": "Descobrir O problema principal e O principal impacto esperado.",
    "2_lapidar": "Entender Como é atualmente esse processo hoje na prática.",
    "3_mvp": "Descobrir O que poderia ser feito diferente para melhorar esse processo e confirmar o resumo.",
}

STAGE_DEFAULT_FOCO = {
    "0_chegada": "Descobrir nome, setor e a ideia inicial do colaborador.",
    "1_entender": "Mapear qual é o problema principal e qual o principal impacto esperado.",
    "2_lapidar": "Entender como esse processo funciona atualmente no dia a dia.",
    "3_mvp": "Definir o que poderia ser feito diferente para melhorar esse processo.",
    "4_cartao_final": "Entregar o cartão estruturado com os 5 pontos da ideia.",
    "5_encerramento": "Agradecer a participação e concluir o atendimento.",
}


def _is_vague(msg: str) -> bool:
    low = (msg or "").lower().strip()
    return len(low.split()) <= 8 and any(p in low for p in VAGUE_PHRASES)


def _is_explicit_confirmation(msg: str) -> bool:
    low = (msg or "").lower().strip()
    if not low or "?" in low:
        return False
    if any(p in low for p in CONFUSION_PHRASES):
        return False
    if NEGATIVE_OR_HELP_RE.search(low):
        return False
    return bool(CONFIRMATION_RE.search(low))


INVALID_PREFIXES = (
    "nenhuma ", "nenhum ", "não há ", "nao ha ",
    "não informado", "nao informado", "não especificado", "nao especificado",
    "ainda não", "ainda nao", "sem informação", "sem informacao",
    "sem definição", "sem definicao", "sem solução", "sem solucao",
)


NON_NAME_WORDS = {
    "oi", "olá", "ola", "bom", "boa", "tudo", "não", "nao", "sim", "sei",
    "quero", "preciso", "tenho", "aqui", "verdade", "opção", "opcao", "sem",
    "pessoal", "equipe", "setor", "guia", "exame", "exames", "fila",
    "remédio", "remedio", "checklist", "lista", "caixa", "drone",
    "lari", "lary", "larry", "totem",
}


def _is_valid(val: Optional[str]) -> bool:
    if not val:
        return False
    low = val.strip().lower()
    if low in INVALID_VALUES:
        return False
    return not low.startswith(INVALID_PREFIXES)


def _extrair_identidade_fallback(text: str, allow_comma_pair: bool = False) -> Tuple[str, str]:
    """Extrai (nome, setor) de apresentações curtas ou informais quando o LLM omite."""
    clean = (text or "").strip()
    if not clean:
        return "", ""

    m_intro = re.search(
        r"(?:meu nome é|meu nome e|me chamo|sou o|sou a|sou)\s+([A-Za-zÀ-ÖØ-öø-ÿ]{2,})"
        r"(?:[,\s]+(?:d[oa]s?|setor(?:\s+de)?)\s+([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ\s/-]{1,35}))?",
        clean,
        re.IGNORECASE,
    )
    if m_intro:
        nome = m_intro.group(1).strip()
        setor = (m_intro.group(2) or "").strip(" .,!?")
        if nome.lower() not in NON_NAME_WORDS:
            return nome.capitalize(), setor
        m_corr = re.search(
            r"\b(?:n[aã]o|na verdade)[,\s]+([A-Za-zÀ-ÖØ-öø-ÿ]{2,})"
            r"(?:[,\s]+(?:d[oa]s?|setor(?:\s+de)?)\s+([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ\s/-]{1,35}))?",
            clean,
            re.IGNORECASE,
        )
        if m_corr:
            nome_c = m_corr.group(1).strip()
            setor_c = (m_corr.group(2) or setor).strip(" .,!?")
            if nome_c.lower() not in NON_NAME_WORDS:
                return nome_c.capitalize(), setor_c

    m_prep = re.match(
        r"^(?:(?:oi|olá|ola|bom dia|boa tarde|boa noite)[,!.\s]+)?([A-Za-zÀ-ÖØ-öø-ÿ]{2,})\s*,?\s+"
        r"(?:d[oa]s?|setor(?:\s+de)?)\s+([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ\s/-]{1,35})[.!?]*$",
        clean,
        re.IGNORECASE,
    )
    if m_prep:
        nome = m_prep.group(1).strip()
        setor = m_prep.group(2).strip(" .,!?")
        if nome.lower() not in NON_NAME_WORDS and setor.lower() not in NON_NAME_WORDS:
            return nome.capitalize(), setor

    if allow_comma_pair:
        m_comma = re.match(
            r"^(?:(?:oi|olá|ola)[,!.\s]+)?([A-Za-zÀ-ÖØ-öø-ÿ]{2,})\s*,\s*"
            r"([A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ\s/-]{1,35})[.!?]*$",
            clean,
            re.IGNORECASE,
        )
        if m_comma:
            nome = m_comma.group(1).strip()
            setor = m_comma.group(2).strip(" .,!?")
            if nome.lower() not in NON_NAME_WORDS and setor.lower() not in NON_NAME_WORDS:
                return nome.capitalize(), setor

    return "", ""





def _get_model_chain(primary_model: Optional[str] = None) -> List[str]:
    candidates = [primary_model or DEFAULT_MODEL, DEFAULT_MODEL, "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
    chain: List[str] = []
    for m in candidates:
        if m and m not in chain:
            chain.append(m)
    return chain


def _parse_retry_after(err: Exception, default: float = 6.0) -> float:
    m = re.search(r"try again in\s+([\d.]+)\s*(ms|s|m)", str(err), re.IGNORECASE)
    if not m:
        return default
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "ms":
        return max(val / 1000.0, 1.0)
    if unit == "m":
        return val * 60.0
    return val


def _tokens_efetivos(max_tokens: int, is_matrix: bool, require_json: bool = False) -> int:
    """Respeita o teto pedido na fala curta (antes pisos de 400-600 inflavam
    um pedido de 120/240 tokens e o modelo despejava um textão). Piso só
    para matriz e para JSON do Juiz, que precisam de espaço."""
    if is_matrix:
        return max(max_tokens, 1024)
    if require_json:
        return max(max_tokens, 450)
    return max_tokens


def chamar_ollama(
    messages: List[Dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.3,
    is_matrix: bool = False,
    require_json: bool = False,
) -> str:
    """Chama o servidor Ollama local (/api/chat) com suporte a JSON estrito."""
    payload: Dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_predict": _tokens_efetivos(max_tokens, is_matrix, require_json),
        },
    }
    if require_json:
        payload["format"] = "json"

    try:
        resp = httpx.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()
        content = ((data.get("message") or {}).get("content") or "").strip()
        if not content:
            raise ValueError(f"Resposta vazia do Ollama ({OLLAMA_MODEL}).")
        return content
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Erro ao chamar Ollama ({OLLAMA_MODEL}): {e}")


def chamar_litellm(
    messages: List[Dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.3,
    is_matrix: bool = False,
    require_json: bool = False,
) -> str:
    """Chama o gateway LiteLLM (/v1/chat/completions) com suporte opcional a reasoning_effort e JSON."""
    if not LITELLM_API_KEY:
        raise HTTPException(status_code=500, detail="LITELLM_API_KEY não configurada no ambiente.")

    headers = {
        "x-litellm-api-key": LITELLM_API_KEY,
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": LITELLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": _tokens_efetivos(max_tokens, is_matrix, require_json),
    }
    if LITELLM_REASONING_EFFORT:
        payload["reasoning_effort"] = LITELLM_REASONING_EFFORT
    if require_json:
        payload["response_format"] = {"type": "json_object"}

    req_timeout = 300.0 if is_matrix else 180.0
    try:
        resp = httpx.post(
            f"{LITELLM_BASE_URL}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=req_timeout,
        )
        if resp.status_code == 400 and "response_format" in payload:
            payload.pop("response_format", None)
            resp = httpx.post(
                f"{LITELLM_BASE_URL}/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=req_timeout,
            )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        content = (((choices[0] if choices else {}).get("message") or {}).get("content") or "").strip()
        if not content:
            raise ValueError(f"Resposta vazia do LiteLLM ({LITELLM_MODEL}).")
        return content
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Erro ao chamar LiteLLM ({LITELLM_MODEL}): {e}")


def chamar_groq_com_fallback(
    messages: List[Dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.3,
    is_matrix: bool = False,
    require_json: bool = False,
    model_override: Optional[str] = None,
) -> str:
    """Chama a Groq com fallback automático entre modelos em 429/400 e respeito ao OTPM (ou Ollama/LiteLLM)."""
    if LLM_PROVIDER == "ollama":
        return chamar_ollama(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            is_matrix=is_matrix,
            require_json=require_json,
        )
    if LLM_PROVIDER in ("litellm", "llm"):
        return chamar_litellm(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            is_matrix=is_matrix,
            require_json=require_json,
        )

    if not GROQ_CLIENTS:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY não configurada no ambiente.")

    api_clients = _get_groq_api_clients()
    chain = _get_model_chain(model_override)
    last_err: Optional[Exception] = None

    for pass_idx in range(3):
        min_retry_wait: Optional[float] = None
        for model_name in chain:
            if "qwen" in model_name.lower():
                if is_matrix:
                    eff_tokens = min(max_tokens, 750)
                elif require_json:
                    eff_tokens = min(max_tokens, 550)
                else:
                    eff_tokens = min(max_tokens, 250)
            else:
                eff_tokens = _tokens_efetivos(max_tokens, is_matrix, require_json)

            for api_client in api_clients:
                use_json_format = require_json
                for attempt in range(2):
                    try:
                        kwargs: Dict[str, Any] = {
                            "model": model_name,
                            "messages": messages,
                            "temperature": temperature,
                            "max_tokens": eff_tokens,
                        }
                        if "qwen" in model_name.lower():
                            kwargs["reasoning_effort"] = "none"
                        elif "gpt-oss" in model_name.lower():
                            kwargs["reasoning_effort"] = "low"
                        if use_json_format:
                            kwargs["response_format"] = {"type": "json_object"}
                        resp = api_client.chat.completions.create(**kwargs)
                        content = (resp.choices[0].message.content or "").strip()
                        if not content:
                            break
                        if require_json and not re.search(r"\{[\s\S]*\}", content):
                            break
                        return content
                    except Exception as e:
                        last_err = e
                        err_str = str(e).lower()
                        if ("400" in err_str or "response_format" in err_str or "tool_use_failed" in err_str) and attempt == 0:
                            use_json_format = False
                            continue
                        if "429" in err_str or "rate_limit" in err_str or "rate limit" in err_str:
                            w = _parse_retry_after(e, 6.0)
                            if min_retry_wait is None or w < min_retry_wait:
                                min_retry_wait = w
                            break
                        break

        if pass_idx < 3:
            sleep_s = min((min_retry_wait or 6.0) + 1.5, 22.0)
            time.sleep(sleep_s)

    raise HTTPException(status_code=503, detail=f"Todos os modelos falharam na Groq: {last_err}")


def chamar_ollama_stream(
    messages: List[Dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.3,
    is_matrix: bool = False,
) -> Iterator[str]:
    """Faz streaming token-a-token do servidor Ollama local (/api/chat)."""
    payload: Dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": True,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_predict": _tokens_efetivos(max_tokens, is_matrix, False),
        },
    }

    try:
        with httpx.stream(
            "POST",
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=120.0,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="ignore")
                line = line.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except Exception:
                    continue
                content = (chunk.get("message") or {}).get("content")
                if content:
                    yield content
                if chunk.get("done"):
                    break
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Erro ao chamar Ollama stream ({OLLAMA_MODEL}): {e}")


def chamar_litellm_stream(
    messages: List[Dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.3,
    is_matrix: bool = False,
) -> Iterator[str]:
    """Faz streaming token-a-token do gateway LiteLLM (/v1/chat/completions) via SSE."""
    if not LITELLM_API_KEY:
        raise HTTPException(status_code=500, detail="LITELLM_API_KEY não configurada no ambiente.")

    headers = {
        "x-litellm-api-key": LITELLM_API_KEY,
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": LITELLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": _tokens_efetivos(max_tokens, is_matrix, False),
        "stream": True,
    }
    if LITELLM_REASONING_EFFORT:
        payload["reasoning_effort"] = LITELLM_REASONING_EFFORT

    req_timeout = 300.0 if is_matrix else 180.0
    try:
        with httpx.stream(
            "POST",
            f"{LITELLM_BASE_URL}/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=req_timeout,
            verify=SSL_VERIFY,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="ignore")
                line = line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    if data_str == "[DONE]":
                        break
                    continue
                try:
                    chunk = json.loads(data_str)
                except Exception:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yield content
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Erro ao chamar LiteLLM stream ({LITELLM_MODEL}): {e}")


def chamar_groq_stream(
    messages: List[Dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.3,
    is_matrix: bool = False,
) -> Iterator[str]:
    """Faz streaming token-a-token na Groq com fallback na cadeia de modelos."""
    if not GROQ_CLIENTS:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY não configurada no ambiente.")

    api_clients = _get_groq_api_clients()
    chain = _get_model_chain()
    last_err: Optional[Exception] = None

    for pass_idx in range(3):
        min_retry_wait: Optional[float] = None
        for model_name in chain:
            if "qwen" in model_name.lower():
                eff_tokens = min(max_tokens, 750) if is_matrix else min(max_tokens, 250)
            else:
                eff_tokens = _tokens_efetivos(max_tokens, is_matrix, False)

            for api_client in api_clients:
                for attempt in range(2):
                    yielded_any = False
                    try:
                        stream_kwargs: Dict[str, Any] = {
                            "model": model_name,
                            "messages": messages,
                            "temperature": temperature,
                            "max_tokens": eff_tokens,
                            "stream": True,
                        }
                        if "qwen" in model_name.lower():
                            stream_kwargs["reasoning_effort"] = "none"
                        elif "gpt-oss" in model_name.lower():
                            stream_kwargs["reasoning_effort"] = "low"
                        stream_resp = api_client.chat.completions.create(**stream_kwargs)
                        for chunk in stream_resp:
                            choices = getattr(chunk, "choices", None) or []
                            if not choices:
                                continue
                            delta = getattr(choices[0], "delta", None)
                            content = getattr(delta, "content", None) if delta else None
                            if content:
                                yielded_any = True
                                yield content
                        if yielded_any:
                            return
                        break
                    except Exception as e:
                        if yielded_any:
                            raise HTTPException(status_code=503, detail=f"Erro durante stream na Groq ({model_name}): {e}")
                        last_err = e
                        err_str = str(e).lower()
                        if ("400" in err_str or "tool_use_failed" in err_str) and attempt == 0:
                            continue
                        if "429" in err_str or "rate_limit" in err_str or "rate limit" in err_str:
                            w = _parse_retry_after(e, 6.0)
                            if min_retry_wait is None or w < min_retry_wait:
                                min_retry_wait = w
                            break
                        break

        if pass_idx < 3:
            sleep_s = min((min_retry_wait or 6.0) + 1.5, 22.0)
            time.sleep(sleep_s)

    raise HTTPException(status_code=503, detail=f"Todos os modelos falharam no stream da Groq: {last_err}")


def chamar_llm_stream(
    messages: List[Dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.3,
    is_matrix: bool = False,
) -> Iterator[str]:
    """Dispatcher de streaming token-a-token conforme LLM_PROVIDER."""
    if LLM_PROVIDER == "ollama":
        yield from chamar_ollama_stream(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            is_matrix=is_matrix,
        )
        return
    if LLM_PROVIDER in ("litellm", "llm"):
        yield from chamar_litellm_stream(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            is_matrix=is_matrix,
        )
        return
    yield from chamar_groq_stream(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        is_matrix=is_matrix,
    )


HALLUCINATION_TURN_RE = re.compile(
    r"\r?\n\s*(?:\*\*)?(?:Assistente|Usuário|Usuario|Você|Voce)(?:\*\*)?\s*:",
    re.IGNORECASE,
)


class SentenceBuffer:
    """Acumula tokens de texto e libera frases completas para síntese TTS em paralelo."""

    def __init__(self, min_alpha_chars: int = 3):
        self._buffer: str = ""
        self._min_alpha_chars = min_alpha_chars

    def _has_enough_content(self, text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        last_line = stripped.rsplit("\n", 1)[-1].strip()
        # Nunca quebrar em numeração de lista (ex.: "1.", "2.", "10.")
        if re.match(r"^(?:[-*•]\s*)?\d+\.?$", last_line):
            return False
        alpha_count = len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]", stripped))
        return alpha_count >= self._min_alpha_chars

    def feed(self, delta: str) -> List[str]:
        if not delta:
            return []
        self._buffer += delta
        sentences: List[str] = []

        while True:
            split_idx = -1
            buf = self._buffer
            n = len(buf)
            for i, ch in enumerate(buf):
                if ch == "\n":
                    candidate = buf[:i].strip()
                    if self._has_enough_content(candidate):
                        split_idx = i + 1
                        sentences.append(candidate)
                        break
                elif ch in ".!?":
                    next_ch = buf[i + 1] if i + 1 < n else ""
                    if next_ch == "" or next_ch.isspace():
                        candidate = buf[: i + 1].strip()
                        if self._has_enough_content(candidate):
                            split_idx = i + 1
                            sentences.append(candidate)
                            break
            if split_idx == -1:
                break
            self._buffer = self._buffer[split_idx:].lstrip(" \t\r\n")

        return sentences

    def flush(self) -> Optional[str]:
        rest = self._buffer.strip()
        self._buffer = ""
        return rest if rest else None


def sanitizar_saida_geral(texto: str) -> str:
    """Remove continuações simuladas de múltiplos turnos (ex.: '\\nAssistente:', '\\nVocê:')."""
    clean = (texto or "").strip()
    if not clean:
        return ""
    clean = re.sub(
        r"\r?\n\s*(?:\*\*)?(?:Assistente|Usuário|Usuario|Você|Voce)(?:\*\*)?\s*:[\s\S]*$",
        "",
        clean,
        flags=re.IGNORECASE,
    ).strip()
    return clean


_FRASE_RE = re.compile(r"[^.!?…]+(?:[.!?…]+|$)")


def _normalizar_espacos(texto: str) -> str:
    """Espaço após pontuação e espaços colapsados (modelo cola '?Quando')."""
    clean = re.sub(r"([.!?…])(?=[^\s.!?…])", r"\1 ", texto or "")
    return re.sub(r"\s+", " ", clean).strip()


def _dividir_frases(texto: str) -> List[str]:
    return [f.strip() for f in _FRASE_RE.findall(_normalizar_espacos(texto)) if f.strip()]


def limitar_resposta_curta(texto: str, max_frases: int = 2) -> str:
    """Trava determinística anti-textão: no máximo `max_frases` frases e 1 pergunta.

    Corta em fronteira de frase (nunca no meio), para na primeira pergunta
    (não deixa a Lari responder a própria pergunta nem emendar outra) e
    descarta resumo/'posso registrar' que venha colado depois das perguntas.
    """
    frases = _dividir_frases(texto)
    mantidas: List[str] = []
    for frase in frases:
        if len(mantidas) >= max_frases:
            break
        mantidas.append(frase)
        if "?" in frase:
            break
    return " ".join(mantidas).strip()


def _corte_stream_curto(texto: str, max_frases: int = 2) -> Tuple[str, bool]:
    """Prefixo exibível do streaming + True se o limite já foi atingido.

    Frase incompleta no fim só é exibida enquanto ainda cabe no limite;
    ao completar a 2ª frase ou a 1ª pergunta, sinaliza para parar o stream
    (o textão nem chega a aparecer na tela nem ir para o TTS).
    """
    # Preserva o texto original (espaços inclusive) para o delta do stream
    # ser um fatiamento exato do que já foi exibido; a normalização de
    # espaços acontece na resposta final (evento replace).
    partes = re.findall(r"[^.!?…]+[.!?…]+\s*|[^.!?…]+$", texto or "")
    mantidas: List[str] = []
    for parte in partes:
        if not parte.strip():
            continue
        completa = parte.rstrip()[-1] in ".!?…"
        if len(mantidas) >= max_frases:
            return "".join(mantidas), True
        mantidas.append(parte)
        if completa and ("?" in parte or len(mantidas) >= max_frases):
            return "".join(mantidas), True
    return "".join(mantidas), False


def sanitizar_resposta_mentor(texto: str) -> str:
    """Máximo 2 frases curtas e 1 único '?' por resposta do Mentor/conversa livre."""
    clean = _normalizar_espacos(texto or "")
    if not clean:
        return "Qual seria o passo mais simples para resolver esse problema usando o que vocês já têm hoje?"

    if clean.count("?") > 1:
        clean = re.sub(r"(?i)(tudo bem|como vai|boa tarde|bom dia|boa noite)\s*\?", r"\1!", clean)

    return limitar_resposta_curta(clean, max_frases=2)


def executar_juiz_de_maturidade(
    session_id: str,
    user_message: str,
    history: List[Dict[str, str]],
    history_count: int,
) -> DiagnosticoOutput:
    """Executa o Juiz de Maturidade com snapshot persistente e máquina de estados determinística."""
    if LLM_PROVIDER not in ("ollama", "litellm", "llm") and not client:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY não configurada no ambiente.")

    meta = memory.get_metadata(session_id)

    resumo_persistido = {
        "nome_usuario": meta.get("nome_usuario", ""),
        "setor_usuario": meta.get("setor_usuario", ""),
        "estagio_anterior": ORDER_TO_STAGE.get(meta.get("last_stage", 0), "0_chegada"),
        "ideia_dor": meta.get("ideia_dor", ""),
        "quem_sofre": meta.get("quem_sofre", ""),
        "ideia_lapidada": meta.get("ideia_lapidada", ""),
        "ideia_confirmada": bool(meta.get("ideia_confirmada", False)),
        "solucao_mvp": meta.get("solucao_mvp", ""),
        "mvp_definido": bool(meta.get("mvp_definido", False)),
        "pontos_cegos_auditados": meta.get("pontos_cegos_auditados", ""),
    }
    recent_history = history[-6:] if history else []

    user_prompt = (
        f"{_bloco_portais_user()}"
        f"[Resumo Persistido da Sessão]:\n{json.dumps(resumo_persistido, ensure_ascii=False)}\n\n"
        f"Histórico recente:\n{json.dumps(recent_history, ensure_ascii=False)}\n\n"
        f"Mensagem atual do usuário: {user_message}"
    )

    raw = chamar_groq_com_fallback(
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_JUIZ + _regra_portais_system("juiz")},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=450,
        temperature=0.1,
        require_json=True,
        model_override=GROQ_JUIZ_MODEL,
    )

    parsed_data: Dict[str, Any] = {}
    try:
        clean = re.sub(r"```json|```", "", raw, flags=re.IGNORECASE).strip()
        match = re.search(r"\{[\s\S]*\}", clean)
        if match:
            parsed_data = json.loads(match.group(0))
    except Exception:
        pass

    diag_dict = DiagnosticoOutput().model_dump() if hasattr(DiagnosticoOutput, "model_dump") else DiagnosticoOutput().dict()
    diagnostico = DiagnosticoOutput(**{**diag_dict, **parsed_data})

    # 1. Identidade Sticky (trava no metadata SOMENTE após identidade_confirmada == True)
    ident_locked = bool(meta.get("identidade_confirmada"))
    prev_max_ident = meta.get("max_stage", 0)
    user_only_msgs = [
        m.get("content", "")
        for m in history
        if isinstance(m, dict) and m.get("role") == "user"
    ] + [user_message]

    if not _is_valid(diagnostico.nome_usuario):
        if _is_valid(meta.get("nome_usuario")):
            diagnostico.nome_usuario = meta["nome_usuario"]
        else:
            diagnostico.nome_usuario = ""
            for idx, text in enumerate(user_only_msgs):
                n_fb, s_fb = _extrair_identidade_fallback(text, allow_comma_pair=(prev_max_ident == 0 or idx == 0))
                if n_fb:
                    diagnostico.nome_usuario = n_fb
                    if s_fb and not _is_valid(diagnostico.setor_usuario):
                        diagnostico.setor_usuario = s_fb
                    break

    if not _is_valid(diagnostico.setor_usuario):
        if _is_valid(meta.get("setor_usuario")):
            diagnostico.setor_usuario = meta["setor_usuario"]
        else:
            diagnostico.setor_usuario = ""
            for idx, text in enumerate(user_only_msgs):
                _, s_fb = _extrair_identidade_fallback(text, allow_comma_pair=(prev_max_ident == 0 or idx == 0))
                if s_fb:
                    diagnostico.setor_usuario = s_fb
                    break

    # a) Campos textuais e booleanos sticky (se ainda não há ideia_dor no turno 0, limpa alucinações futuras)
    if meta.get("max_stage", 0) == 0 and not _is_valid(diagnostico.ideia_dor) and not _is_valid(meta.get("ideia_dor")):
        diagnostico.ideia_dor = ""
        diagnostico.quem_sofre = ""
        diagnostico.ideia_lapidada = ""
        diagnostico.solucao_mvp = ""
        diagnostico.pontos_cegos_auditados = ""
        diagnostico.ideia_confirmada = False
        diagnostico.mvp_definido = False

    last_user_msg = user_message.lower().strip()
    is_reset_or_discard = (
        any(p in last_user_msg for p in CHANGE_IDEA_PHRASES)
        or any(w in last_user_msg for w in ("esquece", "esquecer", "não é isso", "nao e isso", "não tem nada a ver", "nao tem nada a ver"))
    )

    for field in [
        "ideia_dor",
        "quem_sofre",
        "ideia_lapidada",
        "solucao_mvp",
        "pontos_cegos_auditados",
    ]:
        val = getattr(diagnostico, field)
        if _is_valid(val):
            setattr(diagnostico, field, val.strip())
        elif not is_reset_or_discard and _is_valid(meta.get(field)):
            setattr(diagnostico, field, meta[field])
        else:
            setattr(diagnostico, field, "")
            if is_reset_or_discard:
                memory._metadata.setdefault(session_id, {})[field] = ""

    if not is_reset_or_discard:
        if meta.get("ideia_confirmada"):
            diagnostico.ideia_confirmada = True
        if meta.get("mvp_definido"):
            diagnostico.mvp_definido = True
    else:
        if not _is_valid(diagnostico.ideia_dor):
            diagnostico.ideia_confirmada = False
            memory._metadata.setdefault(session_id, {})["ideia_confirmada"] = False
        if not _is_valid(diagnostico.solucao_mvp):
            diagnostico.mvp_definido = False
            memory._metadata.setdefault(session_id, {})["mvp_definido"] = False

    memory.update_metadata(session_id, {
        "nome_usuario": diagnostico.nome_usuario,
        "setor_usuario": diagnostico.setor_usuario,
        "ideia_dor": diagnostico.ideia_dor,
        "quem_sofre": diagnostico.quem_sofre,
        "ideia_lapidada": diagnostico.ideia_lapidada,
        "solucao_mvp": diagnostico.solucao_mvp,
        "pontos_cegos_auditados": diagnostico.pontos_cegos_auditados,
    })

    # a2) Despedida explícita (somente após a Matriz já ter sido entregue)
    _msg_words = last_user_msg.split()
    if meta.get("matriz_entregue") and (
        (len(_msg_words) <= 6 and re.search(r"\b(tchau|xau|at[eé]\s+logo|adeus|bye(?:\s+bye)?)\b", last_user_msg))
        or (len(_msg_words) <= 4 and re.search(r"\b(at[eé]\s+mais|falou|sair|encerrar)\b", last_user_msg))
    ):
        diagnostico.estagio = "5_encerramento"
        diagnostico.o_que_falta_descobrir = STAGE_DEFAULT_FOCO["5_encerramento"]
        memory.update_metadata(session_id, {
            "max_stage": 5,
            "last_stage": 5,
            "turns_in_stage": 1,
        })
        return diagnostico

    # b) Pós-cartão: reinício ou encerramento
    if meta.get("matriz_entregue"):
        if any(p in last_user_msg for p in NEW_IDEA_PHRASES):
            nome_keep = diagnostico.nome_usuario
            setor_keep = diagnostico.setor_usuario
            memory.clear_session(session_id)
            memory.update_metadata(session_id, {
                "nome_usuario": nome_keep,
                "setor_usuario": setor_keep,
                "max_stage": 0,
                "last_stage": 0,
                "turns_in_stage": 0,
                "ideia_confirmada": False,
                "mvp_definido": False,
                "matriz_entregue": False,
            })
            return DiagnosticoOutput(
                estagio="0_chegada",
                nome_usuario=nome_keep,
                setor_usuario=setor_keep,
                o_que_falta_descobrir="Perguntar qual nova ideia ou desafio o colaborador quer explorar agora.",
            )

        diagnostico.estagio = "5_encerramento"
        if not _is_valid(diagnostico.o_que_falta_descobrir):
            diagnostico.o_que_falta_descobrir = STAGE_DEFAULT_FOCO["5_encerramento"]
        memory.update_metadata(session_id, {
            "max_stage": 5,
            "last_stage": 5,
            "turns_in_stage": 1,
        })
        return diagnostico

    # b2) Mudança de ideia no meio do caminho (antes da Matriz)
    if meta.get("max_stage", 0) >= 1 and any(p in last_user_msg for p in CHANGE_IDEA_PHRASES):
        nome_keep = diagnostico.nome_usuario
        setor_keep = diagnostico.setor_usuario
        prev_ideia = (meta.get("ideia_dor") or "").strip().lower()
        new_ideia = (diagnostico.ideia_dor or "").strip()
        has_new_ideia = _is_valid(new_ideia) and new_ideia.lower() != prev_ideia
        memory.clear_session(session_id)
        if has_new_ideia:
            memory.update_metadata(session_id, {
                "nome_usuario": nome_keep,
                "setor_usuario": setor_keep,
                "identidade_confirmada": bool(_is_valid(nome_keep) and _is_valid(setor_keep)),
                "ideia_dor": new_ideia,
                "max_stage": 1,
                "last_stage": 1,
                "turns_in_stage": 1,
                "ideia_confirmada": False,
                "mvp_definido": False,
                "matriz_entregue": False,
            })
            return DiagnosticoOutput(
                estagio="1_entender",
                nome_usuario=nome_keep,
                setor_usuario=setor_keep,
                identidade_confirmada=bool(_is_valid(nome_keep) and _is_valid(setor_keep)),
                ideia_dor=new_ideia,
                o_que_falta_descobrir="Acolher a nova ideia e entender qual é o principal problema ou impacto dela.",
            )
        memory.update_metadata(session_id, {
            "nome_usuario": nome_keep,
            "setor_usuario": setor_keep,
            "identidade_confirmada": bool(_is_valid(nome_keep) and _is_valid(setor_keep)),
            "max_stage": 0,
            "last_stage": 0,
            "turns_in_stage": 0,
            "ideia_confirmada": False,
            "mvp_definido": False,
            "matriz_entregue": False,
        })
        return DiagnosticoOutput(
            estagio="0_chegada",
            nome_usuario=nome_keep,
            setor_usuario=setor_keep,
            identidade_confirmada=bool(_is_valid(nome_keep) and _is_valid(setor_keep)),
            o_que_falta_descobrir="Perguntar qual nova ideia ou problema o colaborador gostaria de trabalhar agora.",
        )

    # c) Portões determinísticos de avanço (0 -> 4)
    prev_max = meta.get("max_stage", 0)
    target = min(max(STAGE_ORDER.get(diagnostico.estagio, prev_max), prev_max), 4)

    is_confusion = any(p in last_user_msg for p in CONFUSION_PHRASES)
    is_vague = _is_vague(user_message)
    is_explicit_confirm = _is_explicit_confirmation(user_message)
    is_absurd_msg = any(j in last_user_msg for j in ABSURD_JOKE_PHRASES)
    mirab_lap = any(m in (diagnostico.ideia_lapidada or "").lower() for m in MIRABOLANTES)
    mirab_mvp = any(m in (diagnostico.solucao_mvp or "").lower() for m in MIRABOLANTES)
    is_absurd_idea = is_absurd_msg or (
        prev_max == 0 and (
            mirab_lap or any(j in (diagnostico.ideia_dor or "").lower() for j in ABSURD_JOKE_PHRASES)
        )
    )

    if (
        (prev_max >= 1 or _is_valid(diagnostico.ideia_dor))
        and _is_valid(diagnostico.nome_usuario)
        and _is_valid(diagnostico.setor_usuario)
    ):
        diagnostico.identidade_confirmada = True

    if is_absurd_idea:
        diagnostico.ideia_confirmada = False
        if is_absurd_msg and not _is_valid(meta.get("ideia_dor")):
            diagnostico.ideia_dor = ""
            diagnostico.ideia_lapidada = ""
            diagnostico.quem_sofre = ""
            memory.update_metadata(session_id, {
                "ideia_dor": "",
                "ideia_lapidada": "",
                "quem_sofre": "",
                "ideia_confirmada": False,
            })

    allowed = 0
    if (
        _is_valid(diagnostico.nome_usuario)
        and _is_valid(diagnostico.setor_usuario)
        and diagnostico.identidade_confirmada
        and _is_valid(diagnostico.ideia_dor)
    ):
        allowed = 1
    if (
        allowed >= 1
        and _is_valid(diagnostico.ideia_lapidada)
        and _is_valid(diagnostico.quem_sofre)
        and diagnostico.ideia_confirmada
        and not is_absurd_idea
    ):
        allowed = 2
    if (
        allowed >= 2
        and _is_valid(diagnostico.pontos_cegos_auditados)
        and (prev_max >= 3 or not is_confusion)
    ):
        allowed = 3
    if (
        allowed >= 3
        and _is_valid(diagnostico.solucao_mvp)
        and diagnostico.mvp_definido
        and is_explicit_confirm
        and not mirab_mvp
        and not is_confusion
        and not is_vague
        and history_count >= 2
    ):
        allowed = 4

    stage_order = max(min(target, allowed), prev_max)

    # c2) Evita travar em 1_entender quando pontos_cegos_auditados e solucao_mvp já estão mapeados
    if (
        stage_order == 1
        and _is_valid(diagnostico.solucao_mvp)
        and _is_valid(diagnostico.pontos_cegos_auditados)
        and not is_absurd_msg
    ):
        diagnostico.ideia_confirmada = True
        stage_order = 3

    # d) Trava anti-loop
    turns = meta.get("turns_in_stage", 0) + 1 if stage_order == meta.get("last_stage") else 1
    if stage_order == 1 and turns >= 2 and _is_valid(diagnostico.ideia_dor) and not is_confusion and not is_absurd_idea:
        stage_order = 2
        turns = 1
    elif stage_order == 2 and turns >= 2 and not is_confusion and not is_absurd_idea:
        stage_order = 3
        diagnostico.ideia_confirmada = True
        turns = 1
    elif (
        stage_order == 3
        and turns >= 3
        and _is_valid(diagnostico.solucao_mvp)
        and diagnostico.mvp_definido
        and is_explicit_confirm
        and not mirab_mvp
        and not is_confusion
        and _is_valid(diagnostico.quem_sofre)
        and history_count >= 2
    ):
        stage_order = 4
        turns = 1

    # d1) Nunca entrega 4_cartao_final sem confirmação explícita do usuário ou se faltar o impacto (quem_sofre)
    if stage_order == 4 and (not is_explicit_confirm or not _is_valid(diagnostico.quem_sofre)):
        stage_order = 3
        diagnostico.mvp_definido = False
        diagnostico.o_que_falta_descobrir = (
            "Confirmar se o colaborador aprova o resumo final antes de registrar."
            if _is_valid(diagnostico.quem_sofre)
            else "Confirmar qual é o principal impacto ou ganho esperado antes de finalizar."
        )

    # d2) Em 3_mvp, se o usuário recusou, pediu mais simples, pediu ajuda ou fez pergunta, não mantém mvp_definido=True
    if stage_order == 3 and not is_explicit_confirm and (
        is_confusion or "?" in last_user_msg or NEGATIVE_OR_HELP_RE.search(last_user_msg)
    ):
        diagnostico.mvp_definido = False
        memory._metadata.setdefault(session_id, {})["mvp_definido"] = False
    elif stage_order == 3 and _is_valid(diagnostico.solucao_mvp) and (
        is_explicit_confirm or re.search(r"\b(pode\s+registrar|registra|fechado|isso\s+mesmo)\b", last_user_msg, re.IGNORECASE)
    ):
        last_assistant_msg = next(
            (m.get("content", "").lower() for m in reversed(history) if isinstance(m, dict) and m.get("role") == "assistant"),
            "",
        )
        if any(k in last_assistant_msg for k in ("posso registrar", "posso fechar", "tá certo", "ta certo", "resumo:")):
            diagnostico.mvp_definido = True
            memory._metadata.setdefault(session_id, {})["mvp_definido"] = True
            stage_order = 4
            diagnostico.estagio = "4_cartao_final"

    # e) Limpa solução MVP mirabolante no estágio 3 para perguntar novamente
    if stage_order == 3 and mirab_mvp:
        diagnostico.solucao_mvp = ""
        diagnostico.mvp_definido = False
        memory._metadata.setdefault(session_id, {})["solucao_mvp"] = ""
        memory._metadata.setdefault(session_id, {})["mvp_definido"] = False

    # e2) Se sugerir WhatsApp no estágio 3 sem citar Teams/Spark, mantém em 3_mvp para redirecionar
    if (
        stage_order in (3, 4)
        and "whatsapp" in last_user_msg
        and "teams" not in last_user_msg
        and "spark" not in last_user_msg
        and turns < 3
    ):
        stage_order = 3
        diagnostico.mvp_definido = False
        diagnostico.o_que_falta_descobrir = (
            "Orientar que na Unimed o WhatsApp não é canal oficial de trabalho e sugerir adaptar para o canal interno oficial da Unimed."
        )

    # f) Persistência de estado
    state_update: Dict[str, Any] = {
        "max_stage": stage_order,
        "last_stage": stage_order,
        "turns_in_stage": turns,
    }
    if meta.get("identidade_confirmada") and _is_valid(diagnostico.nome_usuario) and _is_valid(diagnostico.setor_usuario):
        diagnostico.identidade_confirmada = True
    if diagnostico.identidade_confirmada and _is_valid(diagnostico.nome_usuario) and _is_valid(diagnostico.setor_usuario):
        state_update["identidade_confirmada"] = True
    if diagnostico.ideia_confirmada and stage_order >= 2:
        state_update["ideia_confirmada"] = True
    if diagnostico.mvp_definido and stage_order >= 3 and not mirab_mvp and not is_vague:
        state_update["mvp_definido"] = True

    memory.update_metadata(session_id, state_update)
    diagnostico.estagio = ORDER_TO_STAGE[stage_order]
    if _is_valid(diagnostico.caminho_1) and _is_valid(diagnostico.caminho_2):
        memory.update_metadata(session_id, {
            "last_caminho_1": diagnostico.caminho_1.strip(),
            "last_caminho_2": diagnostico.caminho_2.strip(),
        })

    if not _is_valid(diagnostico.o_que_falta_descobrir):
        diagnostico.o_que_falta_descobrir = STAGE_DEFAULT_FOCO.get(diagnostico.estagio, "")
    return diagnostico


def executar_agente(
    system_prompt: str,
    user_prompt: str,
    history: List[Dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.3,
    is_matrix: bool = False,
) -> str:
    """Gera a resposta do Mentor, Arquiteto ou Fechamento utilizando histórico da sessão."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": user_prompt})

    raw = chamar_groq_com_fallback(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        is_matrix=is_matrix,
    )
    return sanitizar_saida_geral(raw)


def _preparar_prompt_agente(
    session_id: str,
    user_message: str,
    diag: DiagnosticoOutput,
    history: List[Dict[str, str]],
    history_count: int,
) -> Tuple[str, str, List[Dict[str, str]], int, float, bool]:
    """Monta prompts, histórico e parâmetros do agente roteado pelo estágio atual."""
    if diag.estagio == "4_cartao_final":
        prompt_arquiteto = (
            f"{_bloco_portais_user()}"
            f"[Diagnóstico Consolidado]:\n"
            f"- Nome do Colaborador (use este nome para parabenizar): {diag.nome_usuario or 'Colaborador'}\n"
            f"- Setor: {diag.setor_usuario or 'Geral'}\n"
            f"- 1. A ideia: {diag.ideia_dor}\n"
            f"- 2. O problema: {diag.ideia_lapidada}\n"
            f"- 3. O principal impacto: {diag.quem_sofre}\n"
            f"- 4. Como é atualmente: {diag.pontos_cegos_auditados}\n"
            f"- 5. O que poderia ser feito diferente para melhorar esse processo?: {diag.solucao_mvp}\n\n"
            f"Última resposta do colaborador: {user_message}"
        )
        return SYSTEM_PROMPT_ARQUITETO + _regra_portais_system("arquiteto"), prompt_arquiteto, [], 2048, 0.3, True

    if diag.estagio == "5_encerramento":
        prompt_fechamento = (
            f"Mensagem do usuário: {user_message}\n\n"
            f"[Contexto]: O colaborador {diag.nome_usuario or 'Colaborador'} ({diag.setor_usuario or 'Geral'}) "
            f"está respondendo à mensagem de encerramento após a entrega da Matriz do projeto '{diag.ideia_lapidada or diag.solucao_mvp}'."
        )
        return SYSTEM_PROMPT_FECHAMENTO, prompt_fechamento, history[-4:], 300, 0.3, False

    objetivo_sanitizado = OBJETIVO_ESTAGIO.get(diag.estagio, "Fazer 1 pergunta socrática curta.")
    msg_lower = user_message.lower().strip()
    recap_signals = [
        "esqueci", "me perdi", "o que estava falando", "o que tava falando",
        "onde paramos", "qual era o assunto",
    ]
    modo_recap = ""
    if any(s in msg_lower for s in recap_signals):
        modo_recap = "\nModo: RECAPITULAÇÃO (o usuário esqueceu o assunto — recapitule em 1 frase curta a dor/assunto já mapeado e retome gentilmente a pergunta pendente do estágio atual, sem mudar de assunto nem inventar soluções)"

    stuck_signals = [
        "não sei", "nao sei", "n sei", "não faço ideia", "nao faco ideia",
        "não tenho ideia", "nao tenho ideia", "sem ideia", "nenhuma ideia",
        "me dá uma ideia", "me da uma ideia", "o que vc acha", "o que você acha",
        "como assim", "me ajuda", "sei lá", "sei la", "tanto faz",
    ]
    modo_brainstorm = ""
    if (
        not modo_recap
        and (
            diag.estagio in ("1_entender", "2_lapidar", "3_mvp")
            or (diag.estagio == "0_chegada" and bool(diag.nome_usuario))
        )
        and any(s in msg_lower for s in stuck_signals)
    ):
        modo_brainstorm = "\nModo: PARCEIRO DE BRAINSTORM (usuário travou — dê 2 ângulos leves/caminhos para ele escolher, sem dar a solução fechada e sem repetir a pergunta anterior)"

    saudacao_extra = ""
    if diag.estagio == "0_chegada" and history_count >= 4 and diag.nome_usuario:
        saudacao_extra = "\nREGRA EXTRA: Você JÁ cumprimentou o colaborador nos turnos anteriores; NÃO diga 'Olá', 'Oi', 'Prazer' nem 'que bom te ver aqui' novamente. Vá direto à pergunta."

    # Prioridade máxima: rejeição, pergunta direta ou dúvida sobre os cards da tela
    # suspendem a REGRA EXTRA (MVP) — insistir em "onde/como testar" nesses casos
    # gera loop e ignora o que o usuário acabou de dizer.
    rejection_signals = [
        "não posso", "nao posso", "n posso", "não consigo", "nao consigo",
        "não dá", "nao da", "n dá", "não quero", "nao quero", "n quero",
        "não falei", "nao falei", "n falei", "nem falei", "eu não disse",
        "eu nao disse", "escolhe o que", "escolher o que", "não é isso",
        "nao e isso", "descarta", "esquece isso",
    ]
    cards_signals = [
        "opções na tela", "opcoes na tela", "opções na minha tela",
        "opcoes na minha tela", "apareceu", "cards", "que isso", "o que é isso",
        "o que e isso",
    ]
    is_rejection = any(s in msg_lower for s in rejection_signals)
    is_cards_question = any(s in msg_lower for s in cards_signals)
    is_direct_question = "?" in user_message
    prioridade_extra = ""
    if is_rejection or is_cards_question or is_direct_question:
        prioridade_extra = (
            "\nREGRA DE PRIORIDADE MÁXIMA: o usuário acabou de rejeitar uma ideia, "
            "fazer uma pergunta direta ou perguntar sobre as opções/cards da tela. "
            "Responda EXATAMENTE a isso primeiro: se ele rejeitou uma solução, "
            "reconheça, descarte essa ideia sem insistir e pergunte o que seria "
            "viável para ele; se perguntou sobre os cards/opções, explique as "
            "opções exibidas em 1-2 frases simples. PROIBIDO perguntar onde/como "
            "testar, qual grupo/turno/equipe usar ou 'Posso registrar assim?' "
            "neste turno."
        )

    mvp_extra = ""
    turns_now = memory.get_metadata(session_id).get("turns_in_stage", 1)
    if (
        diag.estagio == "3_mvp"
        and (_is_valid(diag.solucao_mvp) or turns_now >= 2)
        and not prioridade_extra
        and not (_is_valid(diag.caminho_1) and _is_valid(diag.caminho_2))
    ):
        mvp_extra = "\nREGRA EXTRA (MVP): Você JÁ validou a solução no turno anterior; NÃO repita a frase anterior. Se o usuário AINDA NÃO disse onde/como testar, pergunte isso em 1 frase curta. Se ele JÁ explicou onde e como testar, NÃO pergunte de novo — apenas faça o resumo curto da proposta e pergunte 'Posso registrar assim?'."
    elif diag.estagio in ("1_entender", "2_lapidar") and turns_now >= 2 and not prioridade_extra:
        mvp_extra = (
            "\nREGRA EXTRA (ANTI-LOOP - 2ª TENTATIVA): Você já perguntou neste estágio. "
            "PROIBIDO fazer outra pergunta aberta genérica — ofereça seu melhor palpite em 1 frase curta "
            "com base no que já ouviu e peça confirmação simples ('É por aí mesmo?')."
        )

    prev_bot_msg = ""
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            prev_bot_msg = msg.get("content", "").strip()
            break
    prev_bot_block = f"\nSua pergunta anterior (NÃO repita): {prev_bot_msg}" if prev_bot_msg else ""

    opcoes_cards_block = ""
    if _is_valid(diag.caminho_1) and _is_valid(diag.caminho_2):
        opcoes_cards_block = (
            f"\nOPÇÕES JÁ EXIBIDAS NOS CARDS DA TELA: Opção 1 = '{diag.caminho_1}' | Opção 2 = '{diag.caminho_2}'. "
            "Você DEVE falar EXATAMENTE sobre essas duas opções (não invente outras diferentes!)."
        )
    else:
        meta_now = memory.get_metadata(session_id)
        lc1 = (meta_now.get("last_caminho_1") or "").strip()
        lc2 = (meta_now.get("last_caminho_2") or "").strip()
        if lc1 and lc2 and any(
            k in msg_lower for k in ("primeira", "segunda", "opção 1", "opcao 1", "opção 2", "opcao 2", "resumo", "explica", "essa opção", "essa opcao")
        ):
            opcoes_cards_block = (
                f"\nOPÇÕES DO TURNO ANTERIOR (para explicar/resumir se o usuário pediu): "
                f"Opção 1 = '{lc1}' | Opção 2 = '{lc2}'. "
                "Explique exatamente a opção pedida em 1–2 frases simples com exemplo prático (NÃO ignore nem volte para 'qual ideia quer explorar')."
            )

    portais_mentor_block = (
        f"\n\n[Portais Internos Disponíveis]:\n{formatar_portais_internos()}"
        if (USAR_PORTAIS_INTERNOS and STAGE_ORDER.get(diag.estagio, 0) >= 2 and formatar_portais_internos())
        else ""
    )

    prompt_mentor = (
        f"Mensagem do usuário: {user_message}\n\n"
        f"[Contexto Estruturado]:\n"
        f"Estágio Atual: {diag.estagio}\n"
        f"Nome do Usuário: {diag.nome_usuario or 'Não informado'}\n"
        f"Setor: {diag.setor_usuario or 'Não informado'}\n"
        f"Identidade Confirmada: {'Sim' if diag.identidade_confirmada else 'Não'}\n"
        f"1. A ideia: {diag.ideia_dor or 'Ainda não informada'}\n"
        f"2. O problema: {diag.ideia_lapidada or 'Ainda não mapeado'}\n"
        f"3. O principal impacto: {diag.quem_sofre or 'Ainda não identificado'}\n"
        f"4. Como é atualmente: {diag.pontos_cegos_auditados or 'Ainda não descrito'}\n"
        f"5. O que poderia ser feito diferente: {diag.solucao_mvp or 'Ainda não definido pelo usuário'}\n"
        f"Objetivo do Estágio: {objetivo_sanitizado}\n"
        f"Foco Imediato (do Auditor): {diag.o_que_falta_descobrir}"
        f"{opcoes_cards_block}"
        f"{portais_mentor_block}"
        f"{prev_bot_block}"
        f"{modo_recap}"
        f"{modo_brainstorm}"
        f"{saudacao_extra}"
        f"{mvp_extra}"
        f"{prioridade_extra}"
    )
    comportamento_estagio = COMPORTAMENTO_ESTAGIO.get(diag.estagio, "")
    mentor_system = f"{SYSTEM_PROMPT_MENTOR}\n\n{comportamento_estagio}" if comportamento_estagio else SYSTEM_PROMPT_MENTOR
    if USAR_PORTAIS_INTERNOS and STAGE_ORDER.get(diag.estagio, 0) >= 2:
        mentor_system += _regra_portais_system("mentor")
    return mentor_system, prompt_mentor, history[-6:], 240, 0.3, False


def _finalizar_resposta_agente(
    session_id: str,
    diag: DiagnosticoOutput,
    texto_bruto: str,
) -> str:
    """Aplica sanitização final por estágio e atualiza flags de entrega da Matriz."""
    cleaned = sanitizar_saida_geral(texto_bruto)
    if diag.estagio == "4_cartao_final":
        if "Matriz de Validação" in cleaned:
            upd: Dict[str, Any] = {"matriz_entregue": True}
            if not _is_valid(diag.pontos_cegos_auditados):
                m_pc = re.search(r"4\.\s*\*{0,2}(?:Como é atualmente|Pontos cegos auditados):\*{0,2}\s*(.+)", cleaned)
                if m_pc:
                    pc_val = m_pc.group(1).strip()
                    if _is_valid(pc_val):
                        diag.pontos_cegos_auditados = pc_val
                        upd["pontos_cegos_auditados"] = pc_val
            memory.update_metadata(session_id, upd)
        return cleaned
    if diag.estagio == "5_encerramento" and not _conversa_livre_ativa():
        return cleaned
    return sanitizar_resposta_mentor(cleaned)


# ==========================================
# MODO CONVERSA LIVRE (CONVERSA_LIVRE=true)
# Um modelo só conversa (histórico completo); o Juiz roda em background só
# como registro (diag/cards/matriz), sem bloquear nem influenciar a fala.
# ==========================================
_juiz_background_threads: Dict[str, threading.Thread] = {}


def _diag_do_metadata(session_id: str) -> DiagnosticoOutput:
    """Diagnóstico mais recente já registrado pelo Juiz (pode estar 1 turno atrás)."""
    meta = memory.get_metadata(session_id)
    return DiagnosticoOutput(
        estagio=ORDER_TO_STAGE.get(meta.get("last_stage", 0), "0_chegada"),
        nome_usuario=meta.get("nome_usuario", "") or "",
        setor_usuario=meta.get("setor_usuario", "") or "",
        identidade_confirmada=bool(meta.get("identidade_confirmada", False)),
        ideia_dor=meta.get("ideia_dor", "") or "",
        quem_sofre=meta.get("quem_sofre", "") or "",
        ideia_lapidada=meta.get("ideia_lapidada", "") or "",
        ideia_confirmada=bool(meta.get("ideia_confirmada", False)),
        solucao_mvp=meta.get("solucao_mvp", "") or "",
        mvp_definido=bool(meta.get("mvp_definido", False)),
        pontos_cegos_auditados=meta.get("pontos_cegos_auditados", "") or "",
        caminho_1=meta.get("last_caminho_1", "") or "",
        caminho_2=meta.get("last_caminho_2", "") or "",
    )


def _registrar_juiz_background(
    session_id: str,
    user_message: str,
    history_snapshot: List[Dict[str, str]],
) -> None:
    """Dispara o Juiz em thread daemon só para registro; nunca bloqueia a fala."""
    def _run() -> None:
        try:
            executar_juiz_de_maturidade(
                session_id=session_id,
                user_message=user_message,
                history=list(history_snapshot),
                history_count=len(history_snapshot),
            )
        except Exception:
            pass  # registro é best-effort; a conversa não pode travar por ele

    thread = threading.Thread(target=_run, daemon=True, name=f"juiz-bg-{session_id}")
    _juiz_background_threads[session_id] = thread
    thread.start()


def _aguardar_juiz_background(session_id: str, timeout: float = 10.0) -> None:
    """Espera o registro em background (usado antes da matriz e nos testes)."""
    thread = _juiz_background_threads.get(session_id)
    if thread is not None and thread.is_alive():
        thread.join(timeout=timeout)


def _confirmou_registro(user_message: str, history: List[Dict[str, str]]) -> bool:
    """True se o usuário confirmou após a Lari perguntar se pode registrar."""
    if not _is_explicit_confirmation(user_message):
        return False
    last_assistant = next(
        (m.get("content", "").lower() for m in reversed(history) if m.get("role") == "assistant"),
        "",
    )
    return any(
        k in last_assistant
        for k in ("posso registrar", "registrar assim", "posso fechar", "fechar assim")
    )


def _preparar_turno_livre(
    session_id: str,
    user_message: str,
) -> Tuple[str, str, List[Dict[str, str]], int, float, bool, DiagnosticoOutput]:
    """Monta o turno de conversa livre (ou a matriz, se o resumo foi confirmado).

    Retorna (system, user_prompt, histórico, max_tokens, temperature, is_matrix, diag).
    """
    history = memory.get_full_messages(session_id)
    diag = _diag_do_metadata(session_id)
    meta = memory.get_metadata(session_id)

    # Matriz: só quando o usuário confirmou o resumo e o registro já tem a ideia.
    # Aguarda o Juiz do turno anterior para não gerar matriz com diag velho.
    if not meta.get("matriz_entregue") and _confirmou_registro(user_message, history):
        _aguardar_juiz_background(session_id)
        diag = _diag_do_metadata(session_id)
        if _is_valid(diag.ideia_dor) and _is_valid(diag.solucao_mvp):
            diag.estagio = "4_cartao_final"
            system_prompt, user_prompt, agent_history, max_tokens, temperature, is_matrix = (
                _preparar_prompt_agente(
                    session_id=session_id,
                    user_message=user_message,
                    diag=diag,
                    history=history,
                    history_count=len(history),
                )
            )
            return system_prompt, user_prompt, agent_history, max_tokens, temperature, is_matrix, diag

    system_prompt = SYSTEM_PROMPT_CONVERSA_LIVRE
    if meta.get("matriz_entregue"):
        system_prompt += (
            "\n\nA ideia já foi registrada e a matriz já foi entregue. Agradeça, "
            "despeça-se de leve ou acolha uma nova ideia se ele trouxer outra."
        )
    # A mensagem atual vai como user_prompt; o histórico completo vai como
    # mensagens reais da conversa (não como resumo do Juiz).
    return system_prompt, user_message, history, 120, 0.5, False, diag


def _processar_turno_livre(session_id: str, user_message: str) -> Tuple[DiagnosticoOutput, str]:
    history_snapshot = memory.get_full_messages(session_id)
    system_prompt, user_prompt, agent_history, max_tokens, temperature, is_matrix, diag = (
        _preparar_turno_livre(session_id, user_message)
    )
    raw_reply = executar_agente(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        history=agent_history,
        max_tokens=max_tokens,
        temperature=temperature,
        is_matrix=is_matrix,
    )
    resposta_final = _finalizar_resposta_agente(session_id, diag, raw_reply)
    memory.add_interaction(session_id, user_message, resposta_final)
    # Juiz só como registro paralelo, depois da fala já pronta.
    _registrar_juiz_background(session_id, user_message, history_snapshot)
    return diag, resposta_final


def processar_turno(session_id: str, user_message: str) -> Tuple[DiagnosticoOutput, str]:
    """Executa um turno completo (Juiz + Agente roteado + Sanitização + Memória) para API e CLI."""
    if _conversa_livre_ativa():
        return _processar_turno_livre(session_id, user_message)
    history = memory.get_messages(session_id)
    history_count = memory.count(session_id)

    diag = executar_juiz_de_maturidade(
        session_id=session_id,
        user_message=user_message,
        history=history,
        history_count=history_count,
    )

    system_prompt, user_prompt, agent_history, max_tokens, temperature, is_matrix = _preparar_prompt_agente(
        session_id=session_id,
        user_message=user_message,
        diag=diag,
        history=history,
        history_count=history_count,
    )
    raw_reply = executar_agente(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        history=agent_history,
        max_tokens=max_tokens,
        temperature=temperature,
        is_matrix=is_matrix,
    )
    resposta_final = _finalizar_resposta_agente(session_id, diag, raw_reply)

    memory.add_interaction(session_id, user_message, resposta_final)
    return diag, resposta_final


def _sse_event(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def processar_turno_stream(
    session_id: str,
    user_message: str,
    voice: Optional[str] = None,
    tts_enabled: bool = True,
) -> AsyncGenerator[str, None]:
    """Executa um turno com streaming SSE token-a-token e síntese TTS paralela por frase."""
    queue_task: Optional[asyncio.Task] = None
    stop_event = threading.Event()
    tts_tasks: List[Tuple[str, asyncio.Task]] = []
    producer_future: Optional[asyncio.Future] = None

    try:
        history = list(memory.get_messages(session_id))
        history_count = memory.count(session_id)

        yield _sse_event("status", {"message": "Analisando sua mensagem..."})

        conversa_livre = _conversa_livre_ativa()
        history_snapshot_livre = memory.get_full_messages(session_id)
        if conversa_livre:
            # Sem Juiz bloqueando: diag é o registro mais recente (pode estar
            # 1 turno atrás); o Juiz deste turno roda em background no fim.
            # _preparar_turno_livre pode aguardar o background anterior só
            # no turno de confirmação da matriz.
            (
                system_prompt_livre,
                user_prompt_livre,
                agent_history_livre,
                max_tokens_livre,
                temperature_livre,
                is_matrix_livre,
                diag,
            ) = await asyncio.to_thread(_preparar_turno_livre, session_id, user_message)
        else:
            def _run_juiz() -> DiagnosticoOutput:
                return executar_juiz_de_maturidade(
                    session_id=session_id,
                    user_message=user_message,
                    history=history,
                    history_count=history_count,
                )

            diag = await asyncio.to_thread(_run_juiz)
        session_meta = memory.get_metadata(session_id)
        yield _sse_event(
            "diag",
            {
                "estagio": diag.estagio,
                "nome_usuario": diag.nome_usuario,
                "setor_usuario": diag.setor_usuario,
                "dor": diag.ideia_dor,
                "quem_sofre": diag.quem_sofre,
                "ideia_lapidada": diag.ideia_lapidada,
                "solucao": diag.solucao_mvp,
                "pontos_cegos_auditados": diag.pontos_cegos_auditados,
                "ideia_confirmada": diag.ideia_confirmada,
                "mvp_definido": diag.mvp_definido,
                "foco": diag.o_que_falta_descobrir,
                "caminho_1": diag.caminho_1,
                "caminho_2": diag.caminho_2,
                "turns_in_stage": session_meta.get("turns_in_stage", 1),
                "matriz_entregue": bool(session_meta.get("matriz_entregue", False)),
            },
        )

        if conversa_livre:
            system_prompt = system_prompt_livre
            user_prompt = user_prompt_livre
            agent_history = agent_history_livre
            max_tokens = max_tokens_livre
            temperature = temperature_livre
            is_matrix = is_matrix_livre
        else:
            system_prompt, user_prompt, agent_history, max_tokens, temperature, is_matrix = _preparar_prompt_agente(
                session_id=session_id,
                user_message=user_message,
                diag=diag,
                history=history,
                history_count=history_count,
            )
        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for msg in agent_history:
            messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_prompt})

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def _producer():
            try:
                for delta in chamar_llm_stream(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    is_matrix=is_matrix,
                ):
                    if stop_event.is_set():
                        break
                    if delta:
                        loop.call_soon_threadsafe(queue.put_nowait, ("token", delta))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("eof", None))

        producer_future = loop.run_in_executor(None, _producer)

        tts_active = bool(tts_enabled and audio_service is not None)
        sentence_buffer = SentenceBuffer()
        raw_accumulated = ""
        streamed_text = ""
        emit_seq = 0

        def _schedule_tts(frase: str, ignorar_stop: bool = False):
            if not tts_active or not frase:
                return

            def _run_tts(f: str = frase):
                if stop_event.is_set() and not ignorar_stop:
                    return b"", ""
                return audio_service.sintetizar_frase(f, voice=voice)

            is_local = bool(
                hasattr(audio_service, "is_local_tts_active")
                and audio_service.is_local_tts_active()
            )
            if is_local:
                task = loop.run_in_executor(_LOCAL_TTS_EXECUTOR, _run_tts)
            else:
                task = asyncio.create_task(asyncio.to_thread(_run_tts))
            tts_tasks.append((frase, task))

        def _drain_ready_audio() -> List[str]:
            nonlocal emit_seq
            events: List[str] = []
            while tts_tasks and tts_tasks[0][1].done():
                frase, task = tts_tasks.pop(0)
                try:
                    audio_bytes, mime = task.result()
                    if audio_bytes:
                        b64 = base64.b64encode(audio_bytes).decode("ascii")
                        events.append(
                            _sse_event(
                                "audio",
                                {
                                    "seq": emit_seq,
                                    "text": frase,
                                    "mime": mime,
                                    "data": b64,
                                },
                            )
                        )
                        emit_seq += 1
                except Exception:
                    pass
            return events

        queue_task = asyncio.create_task(queue.get())
        stream_done = False

        while not stream_done:
            wait_set = {queue_task}
            if tts_tasks:
                wait_set.add(tts_tasks[0][1])

            done_set, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)

            if queue_task in done_set:
                kind, payload_val = queue_task.result()
                if kind == "eof":
                    stream_done = True
                    queue_task = None
                elif kind == "error":
                    queue_task = None
                    raise payload_val
                elif kind == "token":
                    delta = payload_val
                    raw_accumulated += delta
                    match = HALLUCINATION_TURN_RE.search(raw_accumulated)
                    cutoff_hit = False
                    if match:
                        clean_prefix = raw_accumulated[: match.start()]
                        emit_delta = (
                            clean_prefix[len(streamed_text):]
                            if len(clean_prefix) > len(streamed_text)
                            else ""
                        )
                        stop_event.set()
                        cutoff_hit = True
                    else:
                        emit_delta = delta

                    if emit_delta and not is_matrix:
                        # Trava anti-textão no streaming: só exibe/fala até
                        # 2 frases ou a 1ª pergunta; depois para o produtor.
                        candidato = streamed_text + emit_delta
                        prefixo, limite_atingido = _corte_stream_curto(candidato)
                        emit_delta = (
                            prefixo[len(streamed_text):]
                            if len(prefixo) > len(streamed_text)
                            else ""
                        )
                        # streamed_text pode ter espaço final que o prefixo
                        # normalizado não tem; nesse caso nada novo a emitir.
                        if limite_atingido:
                            cutoff_hit = True

                    if emit_delta:
                        streamed_text += emit_delta
                        yield _sse_event("token", {"delta": emit_delta})
                        if tts_active:
                            for frase in sentence_buffer.feed(emit_delta):
                                _schedule_tts(frase, ignorar_stop=cutoff_hit)

                    if cutoff_hit:
                        # Só agora para o produtor/TTS futuros: antes disso
                        # o stop cancelaria o áudio da última frase exibida.
                        stop_event.set()
                        stream_done = True
                        queue_task = None
                    else:
                        queue_task = asyncio.create_task(queue.get())
                else:
                    queue_task = asyncio.create_task(queue.get())

            for audio_ev in _drain_ready_audio():
                yield audio_ev

        if tts_active:
            rest = sentence_buffer.flush()
            if rest:
                _schedule_tts(rest, ignorar_stop=True)

        resposta_final = _finalizar_resposta_agente(session_id, diag, raw_accumulated)
        if resposta_final != streamed_text:
            yield _sse_event("replace", {"resposta": resposta_final})

        for frase, task in tts_tasks:
            try:
                audio_bytes, mime = await asyncio.wait_for(task, timeout=15.0)
                if audio_bytes:
                    b64 = base64.b64encode(audio_bytes).decode("ascii")
                    yield _sse_event(
                        "audio",
                        {
                            "seq": emit_seq,
                            "text": frase,
                            "mime": mime,
                            "data": b64,
                        },
                    )
                    emit_seq += 1
            except Exception:
                pass
        tts_tasks.clear()

        memory.add_interaction(session_id, user_message, resposta_final)
        if conversa_livre:
            _registrar_juiz_background(session_id, user_message, history_snapshot_livre)
        yield _sse_event(
            "done",
            {
                "resposta": resposta_final,
                "estagio_atual": diag.estagio,
                "nome_usuario": diag.nome_usuario,
                "setor_usuario": diag.setor_usuario,
                "matriz_entregue": bool(memory.get_metadata(session_id).get("matriz_entregue", False)),
            },
        )
    except Exception as e:
        msg = e.detail if isinstance(e, HTTPException) else str(e)
        yield _sse_event("error", {"message": str(msg)})
    finally:
        stop_event.set()
        if queue_task is not None and not queue_task.done():
            queue_task.cancel()
        for _, t in tts_tasks:
            if not t.done():
                t.cancel()
        if producer_future is not None:
            try:
                await producer_future
            except Exception:
                pass


# ==========================================
# 5. ENDPOINTS HTTP E STREAMING
# ==========================================
@app.get("/")
async def serve_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    raise HTTPException(status_code=404, detail="Interface web (static/index.html) não encontrada.")


@app.get("/api/audio/status")
async def audio_status():
    if audio_service is None:
        return {
            "tts_provider": "none",
            "tts_ready": False,
            "stt_provider": "none",
            "stt_ready": False,
            "default_voice": "pf_dora",
            "voices": [
                {"id": "pf_dora", "label": "Dora (PT-BR Feminina)"},
                {"id": "pm_alex", "label": "Alex (PT-BR Masculina)"},
            ],
            "notes": "Módulo audio_service não disponível.",
        }
    return await asyncio.to_thread(audio_service.get_audio_status)


@app.post("/api/stt")
async def speech_to_text(file: UploadFile = File(...)):
    if audio_service is None:
        raise HTTPException(status_code=503, detail="Serviço de áudio indisponível.")
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Arquivo de áudio vazio.")
    filename = file.filename or "audio.webm"
    try:
        text = await asyncio.to_thread(audio_service.transcrever_audio, audio_bytes, filename)
        return {"text": text}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao transcrever áudio: {e}")


@app.post("/api/tts")
async def text_to_speech(payload: TTSRequest):
    if audio_service is None:
        raise HTTPException(status_code=503, detail="Serviço de áudio indisponível.")
    try:
        audio_bytes, mime = await asyncio.to_thread(
            audio_service.sintetizar_frase, payload.text, voice=payload.voice
        )
        if not audio_bytes:
            return Response(content=b"", media_type=mime or "audio/wav", status_code=204)
        return Response(content=audio_bytes, media_type=mime or "audio/wav")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao sintetizar áudio: {e}")


@app.post("/api/reset")
async def reset_session(payload: Optional[ResetRequest] = None):
    session_id = (payload.sessionId if payload else None) or "sessao-padrao-totem"
    memory.clear_session(session_id)
    return {"ok": True}


@app.post("/api/chat/stream")
async def chat_stream(payload: ChatStreamRequest):
    session_id = payload.sessionId or "sessao-padrao-totem"
    user_message = (payload.message or "").strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Mensagem vazia.")
    return StreamingResponse(
        processar_turno_stream(
            session_id=session_id,
            user_message=user_message,
            voice=payload.voice,
            tts_enabled=payload.tts_enabled,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/webhook", response_model=WebhookResponse)
@app.post("/webhook/55a7c905-d6d0-475d-958a-7ed1a584da9c", response_model=WebhookResponse)
async def processar_webhook(payload: WebhookRequest):
    session_id = payload.sessionId or payload.session_id or payload.userId or payload.user_id or "sessao-padrao-totem"
    user_message = payload.message or payload.mensagem or payload.text or payload.ideia or ""

    if not user_message:
        user_message = str(payload.dict(exclude_unset=True))

    diag, resposta_final = processar_turno(session_id, user_message)

    return WebhookResponse(
        resposta=resposta_final,
        estagio_atual=diag.estagio,
        nome_usuario=diag.nome_usuario,
        caminho_1=diag.caminho_1,
        caminho_2=diag.caminho_2,
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
