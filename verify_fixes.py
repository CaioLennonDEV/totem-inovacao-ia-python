"""Suíte de testes de regressão offline para main.py e audio_service.py (sem chamadas de rede)."""
import base64
import json
import os
from fastapi.testclient import TestClient
import audio_service
import main


def _ensure_dummy_client():
    if main.LLM_PROVIDER not in ("ollama", "litellm", "llm") and main.client is None:
        main.client = object()


class MockLLM:
    """Stub determinístico para main.chamar_groq_com_fallback que captura chamadas."""

    def __init__(self):
        self.calls = []
        self.juiz_queue = []
        self.agent_reply = "Pergunta padrão?"

    def queue_juiz(self, **overrides):
        base = {
            "estagio": "0_chegada",
            "nome_usuario": "",
            "setor_usuario": "",
            "ideia_dor": "",
            "quem_sofre": "",
            "ideia_lapidada": "",
            "ideia_confirmada": False,
            "solucao_mvp": "",
            "mvp_definido": False,
            "pontos_cegos_auditados": "",
            "o_que_falta_descobrir": "Investigar critério pendente.",
        }
        base.update(overrides)
        self.juiz_queue.append(json.dumps(base, ensure_ascii=False))

    def __call__(self, messages, max_tokens=512, temperature=0.3, is_matrix=False, require_json=False, **kwargs):
        self.calls.append({
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "is_matrix": is_matrix,
            "require_json": require_json,
        })
        if require_json:
            if not self.juiz_queue:
                raise AssertionError("Fila do Juiz vazia no MockLLM.")
            return self.juiz_queue.pop(0)
        return self.agent_reply


def test_01_identidade_sticky_e_chegada():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t01"
    main.memory.clear_session(sid)

    # Turno 1: só apresentação (sem ideia/dor), mesmo se Juiz alucinar lapidada/MVP -> limpa e mantém 0_chegada
    mock.queue_juiz(
        estagio="1_entender",
        nome_usuario="Carla",
        setor_usuario="RH",
        ideia_dor="",
        ideia_lapidada="Ideia simples: O MVP roda em 1 mês",
        solucao_mvp="Teste pequeno com 5 usuários",
    )
    diag, _ = main.processar_turno(sid, "Oi, sou a Carla do RH")
    assert diag.estagio == "0_chegada", f"Esperado 0_chegada, veio {diag.estagio}"
    assert diag.nome_usuario == "Carla"
    assert diag.setor_usuario == "RH"
    assert diag.ideia_lapidada == "" and diag.solucao_mvp == ""

    # Turno 2: Juiz retorna vazio -> identidade sticky mantém Carla / RH
    mock.queue_juiz(estagio="0_chegada", nome_usuario="", setor_usuario="")
    diag, _ = main.processar_turno(sid, "Ainda pensando")
    assert diag.nome_usuario == "Carla"
    assert diag.setor_usuario == "RH"

    # Turno 3: history_count == 4 -> saudacao_extra ativo
    mock.queue_juiz(estagio="0_chegada", nome_usuario="", setor_usuario="")
    diag, _ = main.processar_turno(sid, "Deixa eu ver")
    mentor_prompt = mock.calls[-1]["messages"][-1]["content"]
    assert "REGRA EXTRA: Você JÁ cumprimentou" in mentor_prompt


def test_02_caso_carla_esqueci_entender_recap():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t02"
    main.memory.clear_session(sid)

    mock.queue_juiz(estagio="0_chegada", nome_usuario="Carla", setor_usuario="RH")
    main.processar_turno(sid, "Oi, sou a Carla do RH")

    mock.queue_juiz(
        estagio="1_entender",
        ideia_dor="pessoal sempre esquece de assinar o ponto",
    )
    diag, _ = main.processar_turno(sid, "pessoal sempre esquece de assinar o ponto")
    assert diag.estagio == "1_entender"

    mock.queue_juiz(
        estagio="1_entender",
        ideia_dor="pessoal sempre esquece de assinar o ponto",
    )
    diag, _ = main.processar_turno(sid, "ih esqueci o que tava falando")
    assert diag.estagio == "1_entender", f"Esperado 1_entender, veio {diag.estagio}"
    mentor_prompt = mock.calls[-1]["messages"][-1]["content"]
    assert "RECAPITULAÇÃO" in mentor_prompt
    assert "Modo: PARCEIRO DE BRAINSTORM" not in mentor_prompt


def test_03_sem_ideia_chegada_brainstorm():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t03"
    main.memory.clear_session(sid)

    mock.queue_juiz(estagio="0_chegada", nome_usuario="Carla", setor_usuario="RH")
    diag, _ = main.processar_turno(sid, "não tenho ideia")
    assert diag.estagio == "0_chegada", f"Esperado 0_chegada, veio {diag.estagio}"
    mentor_prompt = mock.calls[-1]["messages"][-1]["content"]
    assert "Modo: PARCEIRO DE BRAINSTORM" in mentor_prompt


def test_04_portoes_de_estagio():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t04"
    main.memory.clear_session(sid)

    # Juiz tenta 3_mvp sem quem_sofre -> trava em 1_entender
    mock.queue_juiz(
        estagio="3_mvp",
        nome_usuario="Carla",
        setor_usuario="RH",
        ideia_dor="aviso de ponto",
        quem_sofre="",
        ideia_lapidada="aviso diário de ponto",
        ideia_confirmada=True,
    )
    diag, _ = main.processar_turno(sid, "queria um aviso de ponto")
    assert diag.estagio == "1_entender", f"Esperado 1_entender, veio {diag.estagio}"

    # Com quem_sofre preenchido mas ideia_confirmada=False -> trava em 2_lapidar
    mock.queue_juiz(
        estagio="3_mvp",
        quem_sofre="equipe de RH",
        ideia_lapidada="aviso diário de ponto",
        ideia_confirmada=False,
    )
    diag, _ = main.processar_turno(sid, "o pessoal do RH perde tempo")
    assert diag.estagio == "2_lapidar", f"Esperado 2_lapidar, veio {diag.estagio}"


def test_05_atalho_chegou_claro_para_mvp():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t05"
    main.memory.clear_session(sid)

    # 1ª mensagem já traz dor + quem_sofre + ideia_lapidada + confirmada -> vai direto para 3_mvp, nunca 4 no 1º turno
    mock.queue_juiz(
        estagio="4_cartao_final",
        nome_usuario="Caio",
        setor_usuario="Inovação",
        ideia_dor="dificuldade de achar histórico de tarefas",
        quem_sofre="time de inovação",
        ideia_lapidada="registro simples das tarefas do dia",
        ideia_confirmada=True,
        pontos_cegos_auditados="anotações soltas em papel e mensagens",
        solucao_mvp="registrar tarefas no dia a dia",
        mvp_definido=True,
    )
    diag, _ = main.processar_turno(sid, "sou Caio da Inovação e queria registrar tarefas do time")
    assert diag.estagio == "3_mvp", f"Esperado 3_mvp no 1º turno, veio {diag.estagio}"


def test_06_lapidar_e_confirmacao():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t06"
    main.memory.clear_session(sid)

    # Fica em 1_entender enquanto ideia_confirmada=False (portão atual exige confirmação p/ 2_lapidar)
    mock.queue_juiz(
        estagio="2_lapidar",
        nome_usuario="Ana",
        setor_usuario="Financeiro",
        ideia_dor="atraso nos boletos",
        quem_sofre="financeiro",
        ideia_lapidada="aviso simples antes do vencimento",
        ideia_confirmada=False,
    )
    diag, _ = main.processar_turno(sid, "o financeiro sofre com atraso de boletos")
    assert diag.estagio == "1_entender", f"Esperado 1_entender, veio {diag.estagio}"

    # Usuário confirma e já se sabe como é atualmente -> avança para 3_mvp
    mock.queue_juiz(
        estagio="3_mvp",
        ideia_lapidada="aviso simples antes do vencimento",
        ideia_confirmada=True,
        pontos_cegos_auditados="conferência manual em planilha no fim do mês",
    )
    diag, _ = main.processar_turno(sid, "é isso")
    assert diag.estagio == "3_mvp", f"Esperado 3_mvp após confirmação, veio {diag.estagio}"


def test_07_mirabolante_limpa_mvp():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t07"
    main.memory.clear_session(sid)

    mock.queue_juiz(
        estagio="2_lapidar",
        nome_usuario="Joao",
        setor_usuario="Logística",
        ideia_dor="demora na entrega de documentos",
        quem_sofre="recepção e logística",
        ideia_lapidada="organizar entregas do dia",
        ideia_confirmada=True,
    )
    diag, _ = main.processar_turno(sid, "sou Joao da logística, quero organizar entregas")
    assert diag.estagio == "3_mvp" or diag.estagio == "2_lapidar"

    # Turno seguinte propondo aplicativo próprio com IA -> fica em 3_mvp e limpa solucao_mvp
    mock.queue_juiz(
        estagio="4_cartao_final",
        ideia_confirmada=True,
        solucao_mvp="aplicativo próprio com IA",
        mvp_definido=True,
    )
    diag, _ = main.processar_turno(sid, "vamos fazer um aplicativo próprio com IA")
    assert diag.estagio == "3_mvp", f"Esperado 3_mvp, veio {diag.estagio}"
    assert diag.solucao_mvp == "", f"Esperado solucao_mvp limpa, veio {diag.solucao_mvp!r}"
    assert diag.mvp_definido is False


def test_07b_anti_loop_no_mvp():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t07b"
    main.memory.clear_session(sid)

    mock.queue_juiz(
        estagio="3_mvp",
        nome_usuario="Carla",
        setor_usuario="RH",
        ideia_dor="pessoal esquece o ponto",
        quem_sofre="RH",
        ideia_lapidada="lembrete diário de ponto",
        ideia_confirmada=True,
        pontos_cegos_auditados="lembrete verbal da chefia",
        solucao_mvp="aviso no mural da copa",
        mvp_definido=False,
    )
    diag, _ = main.processar_turno(sid, "vamos testar com um aviso no mural da copa")
    assert diag.estagio == "3_mvp"

    mock.queue_juiz(
        estagio="3_mvp",
        solucao_mvp="aviso no mural da copa",
        mvp_definido=False,
    )
    diag, _ = main.processar_turno(sid, "o RH coloca no mural segunda de manhã")
    assert diag.estagio == "3_mvp"

    # 3º turno em 3_mvp sem confirmação explícita -> NÃO avança sozinho (regra atual anti-registro sem aceite)
    mock.queue_juiz(
        estagio="3_mvp",
        solucao_mvp="aviso no mural da copa",
        mvp_definido=False,
    )
    diag, _ = main.processar_turno(sid, "rodamos por 3 dias nesta semana")
    assert diag.estagio == "3_mvp", f"Sem confirmação deveria segurar em 3_mvp, veio {diag.estagio}"

    # Confirmando explicitamente -> avança para 4_cartao_final
    mock.agent_reply = "📊 **Matriz de Validação da Ideia**\n1. **Ideia / Dor mapeada:** ponto"
    mock.queue_juiz(
        estagio="4_cartao_final",
        solucao_mvp="aviso no mural da copa",
        mvp_definido=True,
    )
    diag, _ = main.processar_turno(sid, "sim, pode registrar assim")
    assert diag.estagio == "4_cartao_final", f"Esperado 4_cartao_final após confirmação, veio {diag.estagio}"


def test_08_concordancia_vaga_no_mvp():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t08"
    main.memory.clear_session(sid)

    # Turno 1: entra em 3_mvp
    mock.queue_juiz(
        estagio="3_mvp",
        nome_usuario="Caio",
        setor_usuario="Inovação",
        ideia_dor="perder histórico das tarefas",
        quem_sofre="equipe de inovação",
        ideia_lapidada="registro simples das tarefas",
        ideia_confirmada=True,
        pontos_cegos_auditados="histórico perdido em mensagens soltas",
    )
    diag, _ = main.processar_turno(sid, "sou Caio da Inovação, quero registrar histórico")
    assert diag.estagio == "3_mvp"

    # Turno 2: resposta vaga ("claro, a gente precisa disso") mesmo se Juiz marcar mvp_definido=True -> fica em 3_mvp
    mock.queue_juiz(
        estagio="4_cartao_final",
        solucao_mvp="recursos já existentes",
        mvp_definido=True,
    )
    diag, _ = main.processar_turno(sid, "claro, a gente precisa disso")
    assert diag.estagio == "3_mvp", f"Esperado segurar em 3_mvp na fala vaga, veio {diag.estagio}"

    # Turno 3: resposta objetiva dizendo onde e como -> avança para 4_cartao_final
    mock.agent_reply = "📊 **Matriz de Validação da Ideia**\n1. **Ideia / Dor mapeada:** histórico"
    mock.queue_juiz(
        estagio="4_cartao_final",
        solucao_mvp="lista compartilhada na pasta da equipe durante 1 semana",
        mvp_definido=True,
    )
    diag, _ = main.processar_turno(sid, "sim, pode registrar: vamos usar a lista da pasta compartilhada da área por uma semana")
    assert diag.estagio == "4_cartao_final", f"Esperado 4_cartao_final após resposta objetiva, veio {diag.estagio}"


def test_09_cartao_final_encerramento_e_reinicio():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t09"
    main.memory.clear_session(sid)

    mock.queue_juiz(
        estagio="3_mvp",
        nome_usuario="Carla",
        setor_usuario="RH",
        ideia_dor="pessoal esquece o ponto",
        quem_sofre="RH",
        ideia_lapidada="aviso rápido no mural",
        ideia_confirmada=True,
        pontos_cegos_auditados="recado verbal no corredor",
        solucao_mvp="quadro na entrada do setor",
        mvp_definido=False,
    )
    main.processar_turno(sid, "quadro na entrada do setor")

    # Entrega do Cartão Final: max_tokens=2048, is_matrix=True, history=[]
    mock.agent_reply = "📊 **Matriz de Validação da Ideia**\n1. **Ideia / Dor mapeada:** ponto"
    mock.queue_juiz(
        estagio="4_cartao_final",
        solucao_mvp="quadro na entrada do setor durante 5 dias",
        mvp_definido=True,
    )
    diag, _ = main.processar_turno(sid, "sim, pode registrar: vamos testar 5 dias no quadro da entrada")
    assert diag.estagio == "4_cartao_final"
    arquiteto_call = mock.calls[-1]
    assert arquiteto_call["max_tokens"] == 2048
    assert arquiteto_call["is_matrix"] is True
    assert len(arquiteto_call["messages"]) == 2  # system + user (history=[])
    assert main.memory.get_metadata(sid).get("matriz_entregue") is True

    # Turno seguinte -> 5_encerramento
    mock.agent_reply = "Obrigado! O time avalia no Memora em alguns dias. Quer registrar outra ideia?"
    mock.queue_juiz(estagio="5_encerramento")
    diag, _ = main.processar_turno(sid, "podemos encerrar por aqui")
    assert diag.estagio == "5_encerramento"

    # Nova ideia -> reinicia mantendo nome e setor
    mock.agent_reply = "Claro Carla! Qual nova ideia do RH você trouxe?"
    mock.queue_juiz(estagio="5_encerramento")
    diag, _ = main.processar_turno(sid, "quero registrar outra ideia")
    assert diag.estagio == "0_chegada"
    assert diag.nome_usuario == "Carla"
    assert diag.setor_usuario == "RH"
    assert main.memory.get_metadata(sid).get("matriz_entregue") is False


def test_10_sanitizacao_e_is_valid():
    assert main._is_valid("") is False
    assert main._is_valid("Nenhuma informação") is False
    assert main._is_valid("ainda não definido") is False
    assert main._is_valid("aviso no grupo interno") is True

    limpo = main.sanitizar_saida_geral("Olá!\nAssistente: alucinado\nVocê: oi")
    assert limpo == "Olá!"

    uma_q = main.sanitizar_resposta_mentor("Tudo bem? Qual setor? Qual dor?")
    assert uma_q.count("?") == 1
    assert "Tudo bem!" in uma_q

    # Resposta sem pergunta é válida (ex.: fechamento/resumo); sanitizador só limita a no máximo 1 "?"
    sem_q = main.sanitizar_resposta_mentor("Entendi perfeitamente")
    assert sem_q.count("?") == 0
    assert main.sanitizar_resposta_mentor("").count("?") == 1


def test_11_prompts_regras_fidelidade():
    # Prompts atuais são os dos 5 pontos (ideia/problema/impacto/como é atualmente/solução)
    for token in (
        "NÃO use tabela markdown", "TOM HUMANO E FIEL",
        "Como é atualmente", "Matriz de Validação", "Memora",
        "fiel às palavras do colaborador",
    ):
        assert token in main.SYSTEM_PROMPT_ARQUITETO, f"Faltando '{token}' em SYSTEM_PROMPT_ARQUITETO"
    assert "Governança" not in main.SYSTEM_PROMPT_ARQUITETO

    assert "NÃO faça nenhuma pergunta" in main.SYSTEM_PROMPT_FECHAMENTO
    assert "Memora" in main.SYSTEM_PROMPT_FECHAMENTO

    for token in ("TOM HUMANO", "jargões como", "WhatsApp oficial"):
        assert token in main.SYSTEM_PROMPT_MENTOR, f"Faltando '{token}' em SYSTEM_PROMPT_MENTOR"

    # Juiz não pode gravar em solucao_mvp ideia que só a IA sugeriu
    assert "só preencha `solucao_mvp` com algo que o **próprio colaborador**" in main.SYSTEM_PROMPT_JUIZ


def test_12_extracao_identidade_laconica():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock

    # Caso 1: "Oi, Marcos da recepção" com Juiz retornando vazio
    sid = "t12a"
    main.memory.clear_session(sid)
    mock.queue_juiz(estagio="0_chegada", nome_usuario="", setor_usuario="")
    diag, _ = main.processar_turno(sid, "Oi, Marcos da recepção")
    assert diag.nome_usuario == "Marcos", f"Esperado Marcos, veio {diag.nome_usuario!r}"
    assert diag.setor_usuario.lower() == "recepção", f"Esperado recepção, veio {diag.setor_usuario!r}"

    # Caso 2: "Juliana, faturamento"
    sid = "t12b"
    main.memory.clear_session(sid)
    mock.queue_juiz(estagio="0_chegada", nome_usuario="", setor_usuario="")
    diag, _ = main.processar_turno(sid, "Juliana, faturamento")
    assert diag.nome_usuario == "Juliana", f"Esperado Juliana, veio {diag.nome_usuario!r}"
    assert diag.setor_usuario.lower() == "faturamento", f"Esperado faturamento, veio {diag.setor_usuario!r}"

    # Caso 3: "Rafael da farmácia"
    sid = "t12c"
    main.memory.clear_session(sid)
    mock.queue_juiz(estagio="0_chegada", nome_usuario="", setor_usuario="")
    diag, _ = main.processar_turno(sid, "Rafael da farmácia")
    assert diag.nome_usuario == "Rafael", f"Esperado Rafael, veio {diag.nome_usuario!r}"
    assert diag.setor_usuario.lower() == "farmácia", f"Esperado farmácia, veio {diag.setor_usuario!r}"

    # Caso 4: frases negativas / curtas não devem gerar falso positivo
    assert main._extrair_identidade_fallback("não sei, sei lá", allow_comma_pair=True) == ("", "")
    assert main._extrair_identidade_fallback("verdade, caro demais", allow_comma_pair=True) == ("", "")


def test_13_brainstorm_no_mvp():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t13"
    main.memory.clear_session(sid)

    # Primeiro entra em 3_mvp
    mock.queue_juiz(
        estagio="3_mvp",
        nome_usuario="Juliana",
        setor_usuario="faturamento",
        ideia_dor="guia atrasa",
        quem_sofre="faturamento",
        ideia_lapidada="conferência rápida de guias",
        ideia_confirmada=True,
        pontos_cegos_auditados="conferência manual guia a guia",
    )
    diag, _ = main.processar_turno(sid, "é isso mesmo, conferência rápida de guias")
    assert diag.estagio == "3_mvp"

    for idx, msg in enumerate(["não sei", "não faço ideia"], start=1):
        mock.queue_juiz(estagio="3_mvp")
        diag, _ = main.processar_turno(sid, msg)
        assert diag.estagio == "3_mvp", f"Esperado manter 3_mvp no caso {idx}, veio {diag.estagio}"
        mentor_prompt = mock.calls[-1]["messages"][-1]["content"]
        assert "Modo: PARCEIRO DE BRAINSTORM" in mentor_prompt, f"Brainstorm falhou no caso {idx}: {msg}"


def test_14_mvp_sem_repetir_abertura_e_linguagem_equipe():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t14"
    main.memory.clear_session(sid)

    # Turno 1 em 3_mvp (solucao_mvp vazia) -> sem REGRA EXTRA (MVP)
    mock.queue_juiz(
        estagio="3_mvp",
        nome_usuario="Rafael",
        setor_usuario="Farmácia",
        ideia_dor="remédio vence",
        quem_sofre="farmácia",
        ideia_lapidada="lista no mural",
        ideia_confirmada=True,
        pontos_cegos_auditados="controle em caderno",
        solucao_mvp="",
    )
    main.processar_turno(sid, "lista no mural")
    p1 = mock.calls[-1]["messages"][-1]["content"]
    assert "REGRA EXTRA (MVP)" not in p1

    # Turno 2 em 3_mvp -> ativa REGRA EXTRA (MVP)
    mock.queue_juiz(
        estagio="3_mvp",
        solucao_mvp="painel na farmácia",
        mvp_definido=False,
    )
    main.processar_turno(sid, "no painel da farmácia")
    p2 = mock.calls[-1]["messages"][-1]["content"]
    assert "REGRA EXTRA (MVP)" in p2

    assert "Posso registrar assim" in main.COMPORTAMENTO_ESTAGIO["3_mvp"]


def test_15_provider_litellm():
    assert main.LLM_PROVIDER in ("litellm", "groq", "ollama"), f"Provedor inesperado: {main.LLM_PROVIDER!r}"
    assert main.LITELLM_BASE_URL == "http://10.1.3.141:4000"
    if main.LLM_PROVIDER != "groq":
        assert main.client is None, "Groq deveria estar desativado quando LLM_PROVIDER != 'groq'"


def test_16_dicionario_portais_internos():
    for key in ("Memora", "EPA", "Conecta"):
        assert key in main.PORTAIS_INTERNOS, f"Faltando {key} em PORTAIS_INTERNOS"
    assert main.USAR_PORTAIS_INTERNOS is False, "Dicionário deveria estar desativado por padrão"
    assert main.formatar_portais_internos() == ""

    # Com USAR_PORTAIS_INTERNOS=False, nenhum prompt em 0_chegada deve mencionar Memora/EPA/Conecta ou Portais
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid_off = "t16-off"
    main.memory.clear_session(sid_off)
    mock.queue_juiz(estagio="0_chegada", nome_usuario="Caio", setor_usuario="Inovação")
    main.processar_turno(sid_off, "Não sei o que está travando")
    for c in mock.calls:
        full_txt = "\n".join(m["content"] for m in c["messages"])
        for forbidden in ("[Portais Internos Disponíveis]", "Memora", "EPA", "Conecta"):
            assert forbidden not in full_txt, f"Menção indevida '{forbidden}' com dicionário desativado"

    # Ao reativar temporariamente, verifica injeção em 2_lapidar/3_mvp e no Arquiteto (4_cartao_final)
    orig_flag = main.USAR_PORTAIS_INTERNOS
    backup = dict(main.PORTAIS_INTERNOS)
    try:
        main.USAR_PORTAIS_INTERNOS = True
        main.PORTAIS_INTERNOS["TestePortal"] = "Fluxo de teste"
        fmt = main.formatar_portais_internos()
        assert "- TestePortal: Fluxo de teste" in fmt

        sid = "t16-on"
        main.memory.clear_session(sid)
        mock.queue_juiz(
            estagio="2_lapidar",
            nome_usuario="Camila",
            setor_usuario="Suporte",
            ideia_dor="avisos espalhados",
            quem_sofre="suporte",
            ideia_lapidada="centralizar avisos no Conecta",
            ideia_confirmada=True,
        )
        diag, _ = main.processar_turno(sid, "centralizar avisos no Conecta")
        assert diag.estagio == "2_lapidar"
        juiz_prompt = mock.calls[-2]["messages"][-1]["content"]
        mentor_prompt = mock.calls[-1]["messages"][-1]["content"]
        for p in (juiz_prompt, mentor_prompt):
            assert "[Portais Internos Disponíveis]:" in p
            assert "Memora" in p and "EPA" in p and "Conecta" in p

        # Avança para 4_cartao_final e verifica injeção no Arquiteto
        mock.agent_reply = "📊 **Matriz de Validação da Ideia**\n1. **Ideia / Dor mapeada:** avisos"
        mock.queue_juiz(
            estagio="4_cartao_final",
            ideia_confirmada=True,
            pontos_cegos_auditados="avisos por e-mail solto",
            solucao_mvp="publicar no canal do Conecta esta semana",
            mvp_definido=True,
        )
        diag, _ = main.processar_turno(sid, "sim, pode registrar: vamos testar esta semana no Conecta")
        assert diag.estagio == "4_cartao_final"
        arquiteto_prompt = mock.calls[-1]["messages"][-1]["content"]
        assert "[Portais Internos Disponíveis]:" in arquiteto_prompt
        assert "Memora" in arquiteto_prompt and "EPA" in arquiteto_prompt and "Conecta" in arquiteto_prompt
    finally:
        main.USAR_PORTAIS_INTERNOS = orig_flag
        main.PORTAIS_INTERNOS.clear()
        main.PORTAIS_INTERNOS.update(backup)


def _parse_sse_response(raw_text: str):
    events = []
    for block in raw_text.replace("\r\n", "\n").split("\n\n"):
        block = block.strip()
        if not block:
            continue
        event_name = "message"
        data_lines = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_17_tts_limpeza_e_sentence_buffer():
    assert audio_service.limpar_texto_para_tts("") == ""
    sujo = (
        "📊 **Matriz de Validação**\n"
        "# Título Principal\n"
        "- Item com `codigo` e [portal Conecta](https://unimed.coop.br/conecta)\n"
        "🚀 Visite https://exemplo.local para *detalhes*."
    )
    limpo = audio_service.limpar_texto_para_tts(sujo)
    assert "📊" not in limpo and "🚀" not in limpo
    assert "**" not in limpo and "`" not in limpo and "#" not in limpo
    assert "https://" not in limpo
    assert "Matriz de Validação" in limpo
    assert "portal Conecta" in limpo
    assert "detalhes." in limpo

    # SentenceBuffer básico
    sb = main.SentenceBuffer()
    frases = []
    for tok in ["Olá, ", "Carla", "!", " Qual", " é", " o", " setor?"]:
        frases.extend(sb.feed(tok))
    rest = sb.flush()
    if rest:
        frases.append(rest)
    assert frases == ["Olá, Carla!", "Qual é o setor?"], f"Frases inesperadas: {frases}"
    assert sb.flush() is None

    # Proteção contra quebrar em numeração da Matriz ("1.", "2.", etc.)
    sb_matrix = main.SentenceBuffer()
    matrix_chunks = [
        "📊 **Matriz de Validação**\n",
        "1", ".", " **Problema & Dor Real:** ", "fila grande.\n",
        "2", ".", " **Público-Alvo:** ", "recepção.",
    ]
    matrix_frases = []
    for ch in matrix_chunks:
        matrix_frases.extend(sb_matrix.feed(ch))
    rest_m = sb_matrix.flush()
    if rest_m:
        matrix_frases.append(rest_m)

    assert not any(f.strip() in ("1", "1.", "2", "2.") for f in matrix_frases), (
        f"Quebrou indevidamente em número da lista: {matrix_frases}"
    )
    assert any("1. **Problema & Dor Real:** fila grande." in f for f in matrix_frases), matrix_frases
    assert any("2. **Público-Alvo:** recepção." in f for f in matrix_frases), matrix_frases


def test_18_streaming_sse_e_endpoints():
    mock_juiz = MockLLM()
    mock_juiz.queue_juiz(estagio="0_chegada", nome_usuario="Carla", setor_usuario="RH")

    orig_groq = main.chamar_groq_com_fallback
    orig_stream = main.chamar_llm_stream
    orig_audio_mod = main.audio_service
    orig_tts = audio_service.sintetizar_frase

    tts_calls = []

    def fake_stream(messages, max_tokens=512, temperature=0.3, is_matrix=False):
        for chunk in ["Prazer, ", "Carla! ", "Qual desafio ", "do RH ", "você quer explorar?"]:
            yield chunk

    def fake_tts(texto, voice=None, speed=None):
        tts_calls.append((texto, voice))
        return b"RIFF\x00\x00\x00\x00WAVEfmt ", "audio/wav"

    sid = "t18-stream"
    main.memory.clear_session(sid)

    try:
        main.chamar_groq_com_fallback = mock_juiz
        main.chamar_llm_stream = fake_stream
        main.audio_service = audio_service
        audio_service.sintetizar_frase = fake_tts

        client = TestClient(main.app)

        # GET /
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "Totem de Inovação" in r_idx.text
        assert 'id="mic-btn"' in r_idx.text
        assert 'id="diag-toggle"' in r_idx.text
        assert 'id="diag-panel"' in r_idx.text

        # GET /api/audio/status
        r_status = client.get("/api/audio/status")
        assert r_status.status_code == 200
        status_json = r_status.json()
        for k in ("tts_provider", "tts_ready", "stt_provider", "stt_ready", "default_voice", "voices"):
            assert k in status_json, f"Chave ausente em /api/audio/status: {k}"
        assert isinstance(status_json["voices"], list) and len(status_json["voices"]) >= 2

        # POST /api/chat/stream
        r_stream = client.post(
            "/api/chat/stream",
            json={
                "sessionId": sid,
                "message": "Oi, sou a Carla do RH",
                "voice": "pf_dora",
                "tts_enabled": True,
            },
        )
        assert r_stream.status_code == 200
        events = _parse_sse_response(r_stream.text)
        names = [ev[0] for ev in events]

        assert names[0] == "status", f"Primeiro evento deveria ser status: {names}"
        assert "diag" in names and "token" in names and "audio" in names and names[-1] == "done", names
        assert names.index("diag") < names.index("token") < names.index("done"), names

        diag_payload = next(p for n, p in events if n == "diag")
        assert diag_payload["estagio"] == "0_chegada"
        assert diag_payload["nome_usuario"] == "Carla"
        assert diag_payload["setor_usuario"] == "RH"
        for k in ("foco", "quem_sofre", "ideia_lapidada", "pontos_cegos_auditados", "ideia_confirmada", "mvp_definido", "turns_in_stage", "matriz_entregue"):
            assert k in diag_payload, f"Chave ausente no evento diag: {k}"

        tokens_text = "".join(p["delta"] for n, p in events if n == "token")
        assert tokens_text == "Prazer, Carla! Qual desafio do RH você quer explorar?"

        audio_events = [p for n, p in events if n == "audio"]
        assert len(audio_events) >= 2, f"Esperado >= 2 chunks de áudio, veio {len(audio_events)}"
        assert [a["seq"] for a in audio_events] == list(range(len(audio_events)))
        for a in audio_events:
            assert a["mime"] == "audio/wav"
            assert base64.b64decode(a["data"]) == b"RIFF\x00\x00\x00\x00WAVEfmt "

        done_payload = events[-1][1]
        assert done_payload["estagio_atual"] == "0_chegada"
        assert done_payload["resposta"] == tokens_text
        assert len(tts_calls) == len(audio_events)

        # Verifica gravação na memória
        msgs = main.memory.get_messages(sid)
        assert len(msgs) == 2
        assert msgs[0] == {"role": "user", "content": "Oi, sou a Carla do RH"}
        assert msgs[1] == {"role": "assistant", "content": tokens_text}

        # POST /api/reset
        r_reset = client.post("/api/reset", json={"sessionId": sid})
        assert r_reset.status_code == 200
        assert r_reset.json() == {"ok": True}
        assert main.memory.count(sid) == 0
    finally:
        main.chamar_groq_com_fallback = orig_groq
        main.chamar_llm_stream = orig_stream
        main.audio_service = orig_audio_mod
        audio_service.sintetizar_frase = orig_tts
        main.memory.clear_session(sid)


def test_19_stt_endpoint():
    orig_audio_mod = main.audio_service
    orig_stt = audio_service.transcrever_audio
    captured = []

    def fake_stt(audio_bytes: bytes, filename: str = "audio.webm") -> str:
        captured.append((audio_bytes, filename))
        return "Olá, sou a Carla do RH"

    try:
        main.audio_service = audio_service
        audio_service.transcrever_audio = fake_stt
        client = TestClient(main.app)

        r_ok = client.post(
            "/api/stt",
            files={"file": ("gravacao.webm", b"fake-webm-payload", "audio/webm")},
        )
        assert r_ok.status_code == 200, r_ok.text
        assert r_ok.json() == {"text": "Olá, sou a Carla do RH"}
        assert captured == [(b"fake-webm-payload", "gravacao.webm")]

        r_empty = client.post(
            "/api/stt",
            files={"file": ("vazio.webm", b"", "audio/webm")},
        )
        assert r_empty.status_code == 400
    finally:
        main.audio_service = orig_audio_mod
        audio_service.transcrever_audio = orig_stt


def test_20_rejeicao_e_cards_suspendem_mvp_extra():
    # Regressão da sessão totem-ca4201cd (Caio/Financeiro): rejeição da ideia
    # da própria IA e pergunta sobre os cards não podem disparar a pergunta
    # "onde/como testar" da REGRA EXTRA (MVP).
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t20"
    main.memory.clear_session(sid)
    base = dict(
        estagio="3_mvp",
        nome_usuario="Caio",
        setor_usuario="Financeiro",
        ideia_dor="informações espalhadas",
        quem_sofre="equipe do financeiro",
        ideia_lapidada="centralizar informações",
        ideia_confirmada=True,
        pontos_cegos_auditados="cada um guarda do seu jeito",
        solucao_mvp="banco de dados simples no Protheus",
    )
    mock.queue_juiz(**base)
    main.processar_turno(sid, "mas eu n posso criar isso no photeus")
    p = mock.calls[-1]["messages"][-1]["content"]
    assert "REGRA EXTRA (MVP)" not in p, "Rejeição não pode ativar REGRA EXTRA (MVP)"
    assert "REGRA DE PRIORIDADE MÁXIMA" in p

    mock.queue_juiz(**base)
    main.processar_turno(sid, "apareceu duas opções na minha tela, que isso?")
    p = mock.calls[-1]["messages"][-1]["content"]
    assert "REGRA EXTRA (MVP)" not in p, "Pergunta sobre cards não pode ativar REGRA EXTRA (MVP)"
    assert "REGRA DE PRIORIDADE MÁXIMA" in p

    # Juiz: solução só sugerida pela IA não pode ser gravada em solucao_mvp
    assert "só preencha `solucao_mvp` com algo que o **próprio colaborador**" in main.SYSTEM_PROMPT_JUIZ


def test_21_conversa_livre_modelo_unico():
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t21"
    main.memory.clear_session(sid)
    juiz_base = dict(
        estagio="3_mvp",
        nome_usuario="Caio",
        setor_usuario="Financeiro",
        ideia_dor="informações espalhadas",
        quem_sofre="equipe do financeiro",
        ideia_lapidada="centralizar informações",
        ideia_confirmada=True,
        pontos_cegos_auditados="cada um guarda do seu jeito",
        solucao_mvp="lista compartilhada da equipe",
    )
    prev_env = os.environ.get("CONVERSA_LIVRE")
    try:
        # Flag ligada: um modelo só, histórico completo, sem regras de estágio.
        os.environ["CONVERSA_LIVRE"] = "true"
        assert main._conversa_livre_ativa() is True
        mock.agent_reply = "Boa, Caio! Me conta mais dessa ideia."
        mock.queue_juiz(**juiz_base)
        main.processar_turno(sid, "Oi, sou o Caio do Financeiro e as informações ficam espalhadas")
        main._aguardar_juiz_background(sid)
        fala = mock.calls[0]["messages"]
        assert fala[0]["content"] == main.SYSTEM_PROMPT_CONVERSA_LIVRE
        texto_fala = "\n".join(m["content"] for m in fala)
        assert "REGRA EXTRA (MVP)" not in texto_fala
        assert "Objetivo do Estágio" not in texto_fala
        assert "Estágio Atual" not in texto_fala
        # Juiz rodou depois, em background, só como registro.
        assert len(mock.calls) == 2 and mock.calls[1]["require_json"] is True
        assert main.memory.get_metadata(sid).get("nome_usuario") == "Caio"

        # Rejeição: nenhuma instrução do sistema força pergunta de teste.
        mock.agent_reply = "Tranquilo, esquece o Protheus. O que seria viável pra você?"
        mock.queue_juiz(**juiz_base)
        _, resposta = main.processar_turno(sid, "mas eu n posso criar isso no photeus")
        main._aguardar_juiz_background(sid)
        fala2 = mock.calls[-2]["messages"]
        # Histórico completo vai como mensagens reais da conversa.
        assert any("informações ficam espalhadas" in m["content"] for m in fala2)
        assert any("Me conta mais dessa ideia" in m["content"] for m in fala2)
        texto_fala2 = "\n".join(m["content"] for m in fala2)
        assert "REGRA EXTRA (MVP)" not in texto_fala2
        assert "onde/como testar" not in texto_fala2
        assert "grupo ou turno" not in resposta.lower()

        # Confirmação do resumo gera a matriz a partir do registro do Juiz.
        mock.agent_reply = "Fechou! Posso registrar assim: lista compartilhada da equipe?"
        mock.queue_juiz(**juiz_base)
        main.processar_turno(sid, "acho que uma lista compartilhada da equipe resolve")
        main._aguardar_juiz_background(sid)
        mock.agent_reply = "📊 **Matriz de Validação da Ideia**\n1. **A ideia:** informações espalhadas"
        mock.queue_juiz(**juiz_base)
        diag, resposta = main.processar_turno(sid, "sim, pode registrar assim")
        main._aguardar_juiz_background(sid)
        assert diag.estagio == "4_cartao_final", diag.estagio
        assert "Matriz de Validação" in resposta
        assert main.memory.get_metadata(sid).get("matriz_entregue") is True

        # Flag desligada: comportamento atual (Juiz antes, objetivo de estágio).
        os.environ["CONVERSA_LIVRE"] = "false"
        assert main._conversa_livre_ativa() is False
        sid_off = "t21-off"
        main.memory.clear_session(sid_off)
        mock.agent_reply = "Pergunta padrão?"
        mock.queue_juiz(**juiz_base)
        main.processar_turno(sid_off, "lista compartilhada da equipe")
        # 1ª chamada é o Juiz (JSON), 2ª é o Mentor com objetivo de estágio.
        assert mock.calls[-2]["require_json"] is True
        mentor = "\n".join(m["content"] for m in mock.calls[-1]["messages"])
        assert "Objetivo do Estágio" in mentor
        assert main.SYSTEM_PROMPT_CONVERSA_LIVRE not in mentor
    finally:
        if prev_env is None:
            os.environ.pop("CONVERSA_LIVRE", None)
        else:
            os.environ["CONVERSA_LIVRE"] = prev_env


def test_22_textao_conversa_livre_cortado():
    # Regressão da foto do Caio: textão com ~8 perguntas coladas, resumo e
    # "Posso registrar assim?" numa fala só, ainda no começo da conversa.
    textao = (
        "Entendo, Caio. Isso faz com que o RH perca tempo e que os novos "
        "colaboradores não se sintam bem acolhidos. Como costuma ser o processo "
        "hoje, passo a passo?Quando isso acontece, o que costuma acontecer com "
        "o novo colaborador? Ele fica desorientado? E quanto aos profissionais "
        "que são retirados, como isso afeta o trabalho deles?Como vocês "
        "organizam a integração hoje? Se pudesse mudar algo, o que você "
        "gostaria de ver diferente no processo?Resumo: Criar um programa de "
        "integração mais enxuto. Posso registrar assim?"
    )
    saida = main.sanitizar_resposta_mentor(textao)
    assert saida.count("?") <= 1, saida
    assert len(main._dividir_frases(saida)) <= 2, saida
    assert "registrar" not in saida.lower(), saida
    assert "?Q" not in saida and "  " not in saida, saida

    # Corte do streaming atinge o limite sem exibir o resto.
    prefixo, limite = main._corte_stream_curto(textao)
    assert limite is True and prefixo.count("?") <= 1, prefixo
    assert len(main._dividir_frases(prefixo)) <= 2, prefixo

    # Teto de tokens da fala curta é respeitado (sem piso inflando).
    assert main._tokens_efetivos(120, is_matrix=False) == 120
    assert main._tokens_efetivos(120, is_matrix=True) >= 1024
    assert main._tokens_efetivos(450, is_matrix=False, require_json=True) >= 450
    assert "UMA única pergunta por vez" in main.SYSTEM_PROMPT_CONVERSA_LIVRE

    # E2E conversa livre com mock textão: saída final curta.
    mock = MockLLM()
    main.chamar_groq_com_fallback = mock
    sid = "t22"
    main.memory.clear_session(sid)
    prev_env = os.environ.get("CONVERSA_LIVRE")
    try:
        os.environ["CONVERSA_LIVRE"] = "true"
        mock.agent_reply = textao
        mock.queue_juiz(estagio="1_entender", nome_usuario="Caio", setor_usuario="RH")
        _, resposta = main.processar_turno(
            sid, "Sou o Caio do RH, a integração de novos colaboradores é lenta"
        )
        main._aguardar_juiz_background(sid)
        assert resposta.count("?") <= 1, resposta
        assert len(main._dividir_frases(resposta)) <= 2, resposta
        assert "registrar" not in resposta.lower(), resposta
        # max_tokens pedido à Lari livre é curto.
        assert mock.calls[0]["max_tokens"] <= 120, mock.calls[0]["max_tokens"]
    finally:
        if prev_env is None:
            os.environ.pop("CONVERSA_LIVRE", None)
        else:
            os.environ["CONVERSA_LIVRE"] = prev_env


def run_all():
    _ensure_dummy_client()
    tests = [
        test_01_identidade_sticky_e_chegada,
        test_02_caso_carla_esqueci_entender_recap,
        test_03_sem_ideia_chegada_brainstorm,
        test_04_portoes_de_estagio,
        test_05_atalho_chegou_claro_para_mvp,
        test_06_lapidar_e_confirmacao,
        test_07_mirabolante_limpa_mvp,
        test_07b_anti_loop_no_mvp,
        test_08_concordancia_vaga_no_mvp,
        test_09_cartao_final_encerramento_e_reinicio,
        test_10_sanitizacao_e_is_valid,
        test_11_prompts_regras_fidelidade,
        test_12_extracao_identidade_laconica,
        test_13_brainstorm_no_mvp,
        test_14_mvp_sem_repetir_abertura_e_linguagem_equipe,
        test_15_provider_litellm,
        test_16_dicionario_portais_internos,
        test_17_tts_limpeza_e_sentence_buffer,
        test_18_streaming_sse_e_endpoints,
        test_19_stt_endpoint,
        test_20_rejeicao_e_cards_suspendem_mvp_extra,
        test_21_conversa_livre_modelo_unico,
        test_22_textao_conversa_livre_cortado,
    ]
    orig_fn = main.chamar_groq_com_fallback
    try:
        for fn in tests:
            fn()
            print(f"[OK] {fn.__name__}")
        print(f"\nResumo: {len(tests)}/{len(tests)} testes passaram.")
    finally:
        main.chamar_groq_com_fallback = orig_fn


if __name__ == "__main__":
    run_all()
