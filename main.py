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
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
SSL_VERIFY = os.getenv("SSL_VERIFY", "false").lower() == "true"
_raw_provider = os.getenv("LLM_PROVIDER", "litellm").strip().lower()
LLM_PROVIDER = "litellm" if _raw_provider in ("litellm", "llm") else _raw_provider
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "lfm3:latest")
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://10.1.3.141:4000").rstrip("/")
LITELLM_API_KEY = os.getenv("LITELLM_API_KEY", "")
LITELLM_MODEL = os.getenv("LITELLM_MODEL", "qwen3.5-0.8b-cpu")
LITELLM_REASONING_EFFORT = os.getenv("LITELLM_REASONING_EFFORT", "none").strip()

# Configura o cliente Groq com suporte a proxy / certificados locais (apenas quando LLM_PROVIDER == "groq")
http_client = httpx.Client(verify=SSL_VERIFY)
client = Groq(api_key=GROQ_API_KEY, http_client=http_client) if (LLM_PROVIDER == "groq" and GROQ_API_KEY) else None

# ==========================================
# 0. DICIONÁRIO DE PORTAIS E SISTEMAS INTERNOS (Editável / Desativado por padrão)
# ==========================================
# Para reativar, defina USAR_PORTAIS_INTERNOS=true no .env (ou altere o padrão abaixo para "true").
USAR_PORTAIS_INTERNOS: bool = os.getenv("USAR_PORTAIS_INTERNOS", "false").strip().lower() == "true"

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
        self._metadata: Dict[str, Dict[str, Any]] = {}

    def get_messages(self, session_id: str) -> List[Dict[str, str]]:
        return self._storage.get(session_id, [])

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
        self._metadata.pop(session_id, None)

    def add_interaction(self, session_id: str, user_msg: str, assistant_msg: str):
        if session_id not in self._storage:
            self._storage[session_id] = []
        self._storage[session_id].append({"role": "user", "content": user_msg})
        self._storage[session_id].append({"role": "assistant", "content": assistant_msg})
        if len(self._storage[session_id]) > self.window_size:
            self._storage[session_id] = self._storage[session_id][-self.window_size:]

    def count(self, session_id: str) -> int:
        return len(self._storage.get(session_id, []))


memory = MemoryBufferWindow(window_size=12)

# ==========================================
# 2. MODELOS DE DADOS (Pydantic)
# ==========================================
class WebhookRequest(BaseModel):
    sessionId: Optional[str] = None
    userId: Optional[str] = None
    message: Optional[str] = None
    text: Optional[str] = None
    ideia: Optional[str] = None

    class Config:
        extra = "allow"


class DiagnosticoOutput(BaseModel):
    estagio: str = "0_chegada"
    nome_usuario: str = ""
    setor_usuario: str = ""
    ideia_dor: str = ""
    quem_sofre: str = ""
    ideia_lapidada: str = ""
    ideia_confirmada: bool = False
    solucao_mvp: str = ""
    mvp_definido: bool = False
    pontos_cegos_auditados: str = ""
    o_que_falta_descobrir: str = "Descobrir o nome, o setor e a ideia do colaborador."


class WebhookResponse(BaseModel):
    resposta: str
    estagio_atual: str
    nome_usuario: str = ""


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
SYSTEM_PROMPT_JUIZ = """Você é um Auditor Sênior de Inovação Corporativa. Analise o resumo persistido, o histórico recente e a mensagem atual do usuário.

Retorne EXCLUSIVAMENTE um JSON válido (sem markdown ou texto extra):
{
  "estagio": "0_chegada" | "1_entender" | "2_lapidar" | "3_mvp" | "4_cartao_final" | "5_encerramento",
  "nome_usuario": "string",
  "setor_usuario": "string",
  "ideia_dor": "string",
  "quem_sofre": "string",
  "ideia_lapidada": "string",
  "ideia_confirmada": true | false,
  "solucao_mvp": "string",
  "mvp_definido": true | false,
  "pontos_cegos_auditados": "string",
  "o_que_falta_descobrir": "string"
}

REGRAS ESTRITAS:
- PROIBIDO INVENTAR CAMPOS: Se o usuário só disse nome/setor e ainda não trouxe ideia nem dor, deixe `ideia_dor`, `quem_sofre`, `ideia_lapidada`, `solucao_mvp` e `pontos_cegos_auditados` como `""` (vazio) e os booleanos como `false`. Jamais invente exemplos de MVP ou usuários.
- Extraia `nome_usuario` e `setor_usuario` até em falas curtas ("Oi, Marcos da recepção" -> "Marcos"/"Recepção"; "Juliana, faturamento" -> "Juliana"/"Faturamento").
- `ideia_dor`: a ideia e/ou problema na fala do usuário.
- `ideia_lapidada`: a versão em 1 frase simples que o assistente propôs e o usuário confirmou. ATALHO: se a ideia do próprio usuário já chegou clara e simples, preencha você mesmo `ideia_lapidada` em 1 frase e marque `ideia_confirmada` como `true`.
- `ideia_confirmada`: `true` somente se o usuário concordou ("é isso", "sim", "isso mesmo") ou se a ideia já chegou clara e simples.
- `solucao_mvp`: ONDE e COMO testar pequeno usando o que já existe, somente como proposto ou aceito pelo colaborador; NUNCA copie sugestões feitas pelo assistente que ele não aceitou.
- `mvp_definido`: `true` somente quando o usuário disse objetivamente ONDE o MVP roda e COMO testar. Nunca marque `true` em concordância vaga ("claro", "precisamos disso"), "não sei" ou dúvida.
- `pontos_cegos_auditados`: o que mudou/foi simplificado da ideia original até aqui (ex.: "Ideia inicial previa sistema novo -> simplificada para ..."); deixe vazio se nada mudou ainda.
- Nunca sugira ferramentas ou soluções dentro de `o_que_falta_descobrir`.
- ATALHO GERAL: Se o usuário trouxe tudo de uma vez, classifique direto no estágio mais avançado cujos critérios já estejam atendidos.

CRITÉRIOS DE ESTÁGIO:
- '0_chegada': Falta nome/setor ou ainda não há ideia nem dor concreta.
- '1_entender': Há ideia/dor, mas falta saber qual problema resolve (`ideia_dor`) ou quem sente isso (`quem_sofre`).
- '2_lapidar': Dor e público claros; falta o bot lapidar a ideia em 1 frase simples e o usuário confirmar (`ideia_confirmada: true`).
- '3_mvp': Ideia simples confirmada; falta alinhar ONDE e COMO testar pequeno com o que já existe (custo zero).
- '4_cartao_final': O usuário definiu objetivamente onde o MVP roda e como testar; pronto para entregar o cartão final.
- '5_encerramento': O cartão já foi entregue e o usuário respondeu à mensagem de encerramento."""

SYSTEM_PROMPT_MENTOR = """Você é um Facilitador Socrático de Inovação em um Totem Corporativo.

MISSÃO: Ajudar o colaborador a formular a ideia e sair em menos de 3 minutos com um MVP simples, sem custo.

REGRAS:
1. TAMANHO: Máximo 2 a 3 frases curtas (até 45 palavras).
2. APENAS 1 PERGUNTA: Use só UM '?' e UMA pergunta simples. Jamais empilhe sub-perguntas com 'e', 'ou' ou vírgulas (ex.: "quem sofre ou quanto tempo leva?") — única exceção na chegada para pedir nome, setor e ideia juntos. Nunca escreva "tudo bem?" antes da pergunta (use "tudo bem!" ou "prazer!"). Não repita o que já foi respondido.
3. RESPONDA DÚVIDAS PRÁTICAS: Se o usuário perguntar "como funciona?", "como eu faria isso?" ou pedir exemplo, responda primeiro em 1 frase curta e prática (usando apenas o que ele já citou ou um exemplo simples de rotina) ANTES de fazer a sua pergunta.
4. BRAINSTORM SEM SPOILERS: Se travar ("não sei", "sem ideia", "me ajuda"), dê 2 direções genéricas curtas — NUNCA cite softwares ou marcas (e-mail, WhatsApp, Teams, Slack, planilha, app) — e pergunte qual faz sentido.
5. FIDELIDADE: Fale apenas do que o usuário trouxe; não invente ferramentas, custos ou cenários.
6. SIMPLES E SEM BUROCRACIA: Nada de custo ou ideias mirabolantes: sempre puxe para o simples, que dá pra testar já com o que existe (inclusive combinados simples de rotina/processo, sem precisar de ferramenta nova). NUNCA sugira "fluxo automático" complexo.
7. CANAIS E SISTEMAS DA UNIMED: Na Unimed, os canais oficiais de comunicação interna são o **Teams** e o **Spark** (o WhatsApp NÃO é bem-vindo como ferramenta de trabalho interna). Se o colaborador sugerir usar WhatsApp para comunicação ou listas da equipe, oriente com simpatia em 1 frase que o WhatsApp não é recomendado para trabalho na Unimed e sugira adaptar para um grupo/canal no **Teams** ou um aviso/notificação no **Spark**, perguntando qual prefere. Quando o colaborador citar sistemas reais da operação (ex.: **MV**, **MV PEP**, **Protheus**, **Chatwoot**, **Painel Simplifica**), acolha naturalmente sem tratar como invenção, sempre puxando o teste da semana para algo simples e imediato (sem depender de grande desenvolvimento).
8. TOM HUMANO E PALAVRAS COMUNS: Fale como um colega batendo papo (respostas saem em voz alta). Use palavras comuns e português natural ("o que tem te incomodado", nunca "qual tem te incomodado") e evite jargões ("gargalo operacional", "mitigar", "implementar", "otimizar fluxo", "mapear dor", "mapeando"). Use o nome da pessoa naturalmente."""

COMPORTAMENTO_ESTAGIO = {
    "0_chegada": (
        "ESTÁGIO '0_chegada':\n"
        "- Sem Nome/Setor: cumprimente em 1 frase simples (sem '?') e, por exceção, peça numa única pergunta simples o nome, o setor e a ideia que a pessoa trouxe.\n"
        "- Com Nome/Setor, sem ideia: cumprimente pelo nome (ex.: 'Prazer, Caio!' — nunca diga 'sou do setor...') e pergunte em palavras simples qual ideia ela trouxe ou o que anda travando no dia a dia do setor.\n"
        "- Se disser que não tem ideia: dê 2 direções genéricas (algo repetitivo que toma tempo todo dia vs. informação difícil de achar na rotina) e pergunte qual faz mais sentido.\n"
        "- Nos turnos seguintes, não cumprimente de novo."
    ),
    "1_entender": (
        "ESTÁGIO '1_entender':\n"
        "NUNCA volte a cumprimentar. Pergunte apenas o que faltar: qual problema essa ideia resolve no dia a dia OU quem sente isso mais de perto (use 'qual equipe ou setor')."
    ),
    "2_lapidar": (
        "ESTÁGIO '2_lapidar':\n"
        "Escreva exatamente no formato: 'Então a ideia é: <1 frase simples e clara>.' e pergunte se é isso mesmo. "
        "Se a ideia original for mirabolante, cara ou depender de sistema complexo, reescreva já na versão mais simples possível que mantém a essência e pergunte se faz sentido. "
        "Se o usuário corrigiu a frase anterior, reescreva incorporando o ajuste."
    ),
    "3_mvp": (
        "ESTÁGIO '3_mvp':\n"
        "No 1º turno, valide a ideia em 1 frase curta e pergunte ONDE e COMO dá para fazer um primeiro teste pequeno esta semana, usando o que a área já tem (sem custo) ou um combinado simples de rotina. "
        "Se o usuário sugerir WhatsApp para rotina interna da equipe, explique em 1 frase curta que na Unimed o WhatsApp não é bem-vindo como ferramenta de trabalho e sugira fazer isso num grupo no Teams ou num aviso/alerta no Spark, perguntando qual faz mais sentido. "
        "Se o usuário já explicou onde/como testar em canal adequado mas ainda não disse como medir se deu certo, pergunte qual será o sinal simples de sucesso no fim da semana. "
        "Se o usuário der concordância vaga ('claro', 'precisamos disso') sem dizer ONDE, insista apenas em ONDE isso vai rodar. "
        "Se travar, dê 2 caminhos (usar algo que a área já usa hoje vs. um combinado rápido de rotina) sem citar marcas. "
        "Nada de governança, custos ou TI. Nos turnos seguintes, não repita a frase de abertura. "
        "JAMAIS pergunte 'quem na sua área' ou 'quem na sua equipe'; use sempre 'qual equipe ou setor...'."
    ),
}

SYSTEM_PROMPT_ARQUITETO = """Você é o Arquiteto de Projetos de Inovação Corporativa.
O colaborador definiu a ideia e o MVP simples. Entregue o cartão final estruturado.

REGRAS:
- TOM HUMANO E PALAVRAS COMUNS: Escreva simples e próximo, sem jargões ("mitigar", "acurácia", "otimizar fluxo", "implementar").
- IDENTIDADE: Parabenize ESTRITAMENTE pelo "Nome do Colaborador" do [Diagnóstico Consolidado] (nunca por outro nome citado na conversa).
- SEM INVENÇÕES: JAMAIS cite softwares, marcas ou meios não ditos pelo colaborador ('Google Drive', 'Google Sheets', 'Excel', 'planilha', 'WhatsApp', 'Teams', 'Slack', 'Power BI', 'caderno', 'papel e caneta', 'e-mail', 'aplicativo', 'automático').
- SEM CUSTO OU GOVERNANÇA: Não crie itens ou cobranças de custo, LGPD ou governança.
- FORMATAÇÃO: Use rigorosamente a lista numerada de 1 a 4 (NÃO use tabela markdown). Na introdução, apenas parabenize em 1–2 frases leves (sem frases soltas como "Aqui está a sua matriz:").

ESTRUTURA OBRIGATÓRIA:
[1–2 frases parabenizando pelo nome]

📊 **Matriz de Validação da Ideia**
1. **Ideia / Dor mapeada:** (ideia lapidada em 1 frase + problema real que resolve)
2. **Quem sofre:** (quem sente a dor ou ganha com a solução)
3. **Solução identificada (MVP):** (onde e como testar pequeno esta semana, sem custo, com o que já existe, e como saber que deu certo)
4. **Pontos cegos auditados:** (o que foi simplificado ou ajustado na conversa; se nada mudou, escreva "A ideia já chegou simples e direta")

Após o item 4, encerre dizendo que a ideia já foi registrada, que ele(a) já pode se considerar um(a) **Inovador(a)** e que o time de inovação vai avaliá-la dentro do **Memora** em alguns dias — sem fazer pergunta final nem perguntar se quer registrar outra ideia ou encerrar."""

SYSTEM_PROMPT_FECHAMENTO = """Você é um Consultor de Inovação em um Totem Corporativo. A Matriz já foi entregue e a ideia registrada.

Fale de forma humana, leve e com palavras comuns do dia a dia:
1. Agradeça a participação em até 2 frases curtas (sem exibir rótulos de limite).
2. Reforce que o time de inovação vai avaliar a ideia dentro do **Memora** em alguns dias e que ele(a) já é um(a) dos Inovadores da empresa.
3. Encerre com simpatia desejando um ótimo trabalho (NÃO pergunte se quer contar outra ideia ou finalizar)."""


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
    "drone", "holograma", "3d", "metaverso", "óculos", "oculos", "robô", "robo",
    "blockchain", "satélite", "satelite", "gps", "totem com reconhecimento",
    "tubo", "pneumático", "pneumatico", "aplicativo próprio", "aplicativo proprio",
    "app próprio", "app proprio", "app do zero", "inteligência artificial",
    "inteligencia artificial",
]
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
    "mudar de ideia", "mudei de ideia", "trocar de ideia", "outra ideia",
    "quero falar de outra coisa", "descartar essa ideia", "esquecer essa ideia",
    "não quero mais essa", "nao quero mais essa",
]

OBJETIVO_ESTAGIO = {
    "0_chegada": "Obter nome, setor e a ideia ou dor inicial (ou ajudar a achar uma ideia).",
    "1_entender": "Descobrir qual problema a ideia resolve e quem sente essa dor.",
    "2_lapidar": "Reescrever a ideia em 1 frase simples e pedir confirmação ('É isso?').",
    "3_mvp": "Definir ONDE e COMO testar pequeno esta semana (ou combinado de rotina), sem custo, e o sinal de sucesso.",
}

STAGE_DEFAULT_FOCO = {
    "0_chegada": "Descobrir nome, setor e a ideia ou dor do colaborador.",
    "1_entender": "Entender qual problema a ideia resolve e qual equipe sente essa dor.",
    "2_lapidar": "Confirmar se a ideia resumida em 1 frase faz sentido para o colaborador.",
    "3_mvp": "Definir onde e como testar pequeno esta semana, sem custo, e como medir se funcionou.",
    "4_cartao_final": "Entregar a Matriz de Validação da Ideia.",
    "5_encerramento": "Agradecer a participação e concluir o atendimento.",
}


def _is_vague(msg: str) -> bool:
    low = (msg or "").lower().strip()
    return len(low.split()) <= 8 and any(p in low for p in VAGUE_PHRASES)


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





def _get_model_chain() -> List[str]:
    candidates = [DEFAULT_MODEL, "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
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
            "num_predict": max(max_tokens, 1024) if is_matrix else max(max_tokens, 400),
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
        "max_tokens": max(max_tokens, 1024) if is_matrix else max(max_tokens, 500),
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

    if not client:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY não configurada no ambiente.")

    api_client = client.with_options(max_retries=0, timeout=30.0) if hasattr(client, "with_options") else client
    chain = _get_model_chain()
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
                eff_tokens = max(max_tokens, 2048) if is_matrix else max(max_tokens, 600)

            for attempt in range(2):
                try:
                    resp = api_client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=eff_tokens,
                    )
                    content = (resp.choices[0].message.content or "").strip()
                    if not content:
                        break
                    if require_json and not re.search(r"\{[\s\S]*\}", content):
                        break
                    return content
                except Exception as e:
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

        if pass_idx < 2:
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
            "num_predict": max(max_tokens, 1024) if is_matrix else max(max_tokens, 400),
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
        "max_tokens": max(max_tokens, 1024) if is_matrix else max(max_tokens, 500),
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
    if not client:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY não configurada no ambiente.")

    api_client = client.with_options(max_retries=0, timeout=30.0) if hasattr(client, "with_options") else client
    chain = _get_model_chain()
    last_err: Optional[Exception] = None

    for pass_idx in range(3):
        min_retry_wait: Optional[float] = None
        for model_name in chain:
            if "qwen" in model_name.lower():
                eff_tokens = min(max_tokens, 750) if is_matrix else min(max_tokens, 250)
            else:
                eff_tokens = max(max_tokens, 2048) if is_matrix else max(max_tokens, 600)

            for attempt in range(2):
                yielded_any = False
                try:
                    stream_resp = api_client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=eff_tokens,
                        stream=True,
                    )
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

        if pass_idx < 2:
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


def sanitizar_resposta_mentor(texto: str) -> str:
    """Garante rigorosamente 1 único '?' por resposta do Mentor."""
    clean = (texto or "").strip()
    if not clean:
        return "Qual seria o passo mais simples para aliviar essa dor usando o que vocês já têm hoje?"

    if clean.count("?") > 1:
        clean = re.sub(r"(?i)(tudo bem|como vai|boa tarde|bom dia|boa noite)\s*\?", r"\1!", clean)

    if clean.count("?") > 1:
        last_q = clean.rfind("?")
        prefix = clean[:last_q].replace("?", ".")
        clean = prefix + clean[last_q:]

    if clean.count("?") == 0:
        if not clean.endswith((".", "!")):
            clean += "."
        clean += " Qual seria o passo mais simples para aliviar essa dor usando o que vocês já têm hoje?"

    return clean


def executar_juiz_de_maturidade(user_message: str, history: List[Dict[str, str]], history_count: int) -> DiagnosticoOutput:
    """Executa o Juiz de Maturidade com snapshot persistente e máquina de estados determinística."""
    if LLM_PROVIDER not in ("ollama", "litellm", "llm") and not client:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY não configurada no ambiente.")

    session_id = getattr(memory, "_current_session", "default")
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
        max_tokens=600,
        temperature=0.1,
        require_json=True,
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

    # 1. Identidade Sticky (uma vez válida no metadata, nunca sobrescrever com chutes do LLM)
    prev_max_ident = meta.get("max_stage", 0)
    user_only_msgs = [
        m.get("content", "")
        for m in history
        if isinstance(m, dict) and m.get("role") == "user"
    ] + [user_message]

    if _is_valid(meta.get("nome_usuario")):
        diagnostico.nome_usuario = meta["nome_usuario"]
    elif not _is_valid(diagnostico.nome_usuario):
        diagnostico.nome_usuario = ""
        for idx, text in enumerate(user_only_msgs):
            n_fb, s_fb = _extrair_identidade_fallback(text, allow_comma_pair=(prev_max_ident == 0 or idx == 0))
            if n_fb:
                diagnostico.nome_usuario = n_fb
                if s_fb and not _is_valid(diagnostico.setor_usuario):
                    diagnostico.setor_usuario = s_fb
                break

    if _is_valid(meta.get("setor_usuario")):
        diagnostico.setor_usuario = meta["setor_usuario"]
    elif not _is_valid(diagnostico.setor_usuario):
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
        elif _is_valid(meta.get(field)):
            setattr(diagnostico, field, meta[field])
        else:
            setattr(diagnostico, field, "")

    if meta.get("ideia_confirmada"):
        diagnostico.ideia_confirmada = True
    if meta.get("mvp_definido"):
        diagnostico.mvp_definido = True

    memory.update_metadata(session_id, {
        "nome_usuario": diagnostico.nome_usuario,
        "setor_usuario": diagnostico.setor_usuario,
        "ideia_dor": diagnostico.ideia_dor,
        "quem_sofre": diagnostico.quem_sofre,
        "ideia_lapidada": diagnostico.ideia_lapidada,
        "solucao_mvp": diagnostico.solucao_mvp,
        "pontos_cegos_auditados": diagnostico.pontos_cegos_auditados,
    })

    last_user_msg = user_message.lower().strip()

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
    if meta.get("max_stage", 0) >= 2 and any(p in last_user_msg for p in CHANGE_IDEA_PHRASES):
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
            o_que_falta_descobrir="Perguntar qual nova ideia ou problema o colaborador gostaria de trabalhar agora.",
        )

    # c) Portões determinísticos de avanço (0 -> 4)
    prev_max = meta.get("max_stage", 0)
    target = min(max(STAGE_ORDER.get(diagnostico.estagio, prev_max), prev_max), 4)

    is_confusion = any(p in last_user_msg for p in CONFUSION_PHRASES)
    is_vague = _is_vague(user_message)
    mirab_lap = any(m in (diagnostico.ideia_lapidada or "").lower() for m in MIRABOLANTES)
    mirab_mvp = any(m in (diagnostico.solucao_mvp or "").lower() for m in MIRABOLANTES)

    allowed = 0
    if _is_valid(diagnostico.nome_usuario) and _is_valid(diagnostico.ideia_dor):
        allowed = 1
    if allowed >= 1 and _is_valid(diagnostico.quem_sofre):
        allowed = 2
    if (
        allowed >= 2
        and _is_valid(diagnostico.ideia_lapidada)
        and diagnostico.ideia_confirmada
        and not mirab_lap
        and (prev_max >= 3 or not is_confusion)
    ):
        allowed = 3
    if (
        allowed >= 3
        and _is_valid(diagnostico.solucao_mvp)
        and diagnostico.mvp_definido
        and not mirab_mvp
        and not is_confusion
        and not is_vague
        and history_count >= 2
    ):
        allowed = 4

    stage_order = min(target, allowed)

    # d) Trava anti-loop
    turns = meta.get("turns_in_stage", 0) + 1 if stage_order == meta.get("last_stage") else 1
    if stage_order == 1 and turns >= 3 and _is_valid(diagnostico.ideia_dor) and not is_confusion:
        stage_order = 2
        turns = 1
    elif stage_order == 2 and turns >= 3 and _is_valid(diagnostico.ideia_lapidada) and not mirab_lap and not is_confusion:
        stage_order = 3
        diagnostico.ideia_confirmada = True
        turns = 1
    elif (
        stage_order == 3
        and turns >= 3
        and _is_valid(diagnostico.solucao_mvp)
        and not mirab_mvp
        and not is_confusion
        and history_count >= 2
    ):
        stage_order = 4
        turns = 1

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
            "Orientar que na Unimed o WhatsApp não é canal oficial de trabalho e sugerir adaptar para Teams ou Spark."
        )

    # f) Persistência de estado
    state_update: Dict[str, Any] = {
        "max_stage": stage_order,
        "last_stage": stage_order,
        "turns_in_stage": turns,
    }
    if diagnostico.ideia_confirmada and stage_order >= 2:
        state_update["ideia_confirmada"] = True
    if diagnostico.mvp_definido and stage_order >= 3 and not mirab_mvp and not is_vague:
        state_update["mvp_definido"] = True

    memory.update_metadata(session_id, state_update)
    diagnostico.estagio = ORDER_TO_STAGE[stage_order]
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
            f"- Ideia / Dor mapeada: {diag.ideia_dor}\n"
            f"- Ideia lapidada: {diag.ideia_lapidada}\n"
            f"- Quem sofre: {diag.quem_sofre}\n"
            f"- Solução identificada (MVP): {diag.solucao_mvp}\n"
            f"- Pontos cegos auditados: {diag.pontos_cegos_auditados}\n\n"
            f"Última resposta do colaborador sobre o MVP: {user_message}"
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

    mvp_extra = ""
    if diag.estagio == "3_mvp" and (
        _is_valid(diag.solucao_mvp)
        or memory.get_metadata(session_id).get("turns_in_stage", 1) >= 2
    ):
        mvp_extra = "\nREGRA EXTRA (MVP): Você JÁ validou a solução no turno anterior; NÃO repita a frase de abertura/validação anterior. Reconheça brevemente o que o colaborador respondeu e pergunte apenas ONDE e COMO o time vai testar pequeno na prática (sem cobrar governança ou custos)."

    prev_bot_msg = ""
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            prev_bot_msg = msg.get("content", "").strip()
            break
    prev_bot_block = f"\nSua pergunta anterior (NÃO repita): {prev_bot_msg}" if prev_bot_msg else ""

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
        f"Ideia / Dor Mapeada: {diag.ideia_dor or 'Ainda não informada'}\n"
        f"Quem Sofre: {diag.quem_sofre or 'Ainda não identificado'}\n"
        f"Ideia Lapidada: {diag.ideia_lapidada or 'Ainda não formulada'}\n"
        f"Solução MVP: {diag.solucao_mvp or 'Ainda não definida pelo usuário'}\n"
        f"Pontos Cegos Auditados: {diag.pontos_cegos_auditados or 'Nenhum ajuste registrado ainda'}\n"
        f"Objetivo do Estágio: {objetivo_sanitizado}"
        f"{portais_mentor_block}"
        f"{prev_bot_block}"
        f"{modo_recap}"
        f"{modo_brainstorm}"
        f"{saudacao_extra}"
        f"{mvp_extra}"
    )
    comportamento_estagio = COMPORTAMENTO_ESTAGIO.get(diag.estagio, "")
    mentor_system = f"{SYSTEM_PROMPT_MENTOR}\n\n{comportamento_estagio}" if comportamento_estagio else SYSTEM_PROMPT_MENTOR
    if USAR_PORTAIS_INTERNOS and STAGE_ORDER.get(diag.estagio, 0) >= 2:
        mentor_system += _regra_portais_system("mentor")
    return mentor_system, prompt_mentor, history[-4:], 240, 0.3, False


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
                m_pc = re.search(r"4\.\s*\*{0,2}Pontos cegos auditados:\*{0,2}\s*(.+)", cleaned)
                if m_pc:
                    pc_val = m_pc.group(1).strip()
                    if _is_valid(pc_val):
                        diag.pontos_cegos_auditados = pc_val
                        upd["pontos_cegos_auditados"] = pc_val
            memory.update_metadata(session_id, upd)
        return cleaned
    if diag.estagio == "5_encerramento":
        return cleaned
    return sanitizar_resposta_mentor(cleaned)


def processar_turno(session_id: str, user_message: str) -> Tuple[DiagnosticoOutput, str]:
    """Executa um turno completo (Juiz + Agente roteado + Sanitização + Memória) para API e CLI."""
    memory._current_session = session_id
    history = memory.get_messages(session_id)
    history_count = memory.count(session_id)

    diag = executar_juiz_de_maturidade(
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
        memory._current_session = session_id
        history = list(memory.get_messages(session_id))
        history_count = memory.count(session_id)

        yield _sse_event("status", {"message": "Analisando sua mensagem..."})

        def _run_juiz() -> DiagnosticoOutput:
            memory._current_session = session_id
            return executar_juiz_de_maturidade(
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
                "turns_in_stage": session_meta.get("turns_in_stage", 1),
                "matriz_entregue": bool(session_meta.get("matriz_entregue", False)),
            },
        )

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

        def _schedule_tts(frase: str):
            if not tts_active or not frase:
                return

            def _run_tts(f: str = frase):
                if stop_event.is_set():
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

                    if emit_delta:
                        streamed_text += emit_delta
                        yield _sse_event("token", {"delta": emit_delta})
                        if tts_active:
                            for frase in sentence_buffer.feed(emit_delta):
                                _schedule_tts(frase)

                    if cutoff_hit:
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
                _schedule_tts(rest)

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
    session_id = payload.sessionId or payload.userId or "sessao-padrao-totem"
    user_message = payload.message or payload.text or payload.ideia

    if not user_message:
        user_message = str(payload.dict(exclude_unset=True))

    diag, resposta_final = processar_turno(session_id, user_message)

    return WebhookResponse(
        resposta=resposta_final,
        estagio_atual=diag.estagio,
        nome_usuario=diag.nome_usuario,
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
