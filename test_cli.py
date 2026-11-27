"""
Script interativo para testar o novo fluxo v2 diretamente no terminal.
"""
import os
import importlib
from dotenv import load_dotenv

load_dotenv()

import main

def run_cli():
    print("=" * 65)
    print("🤖 Totem Corporativo de Inovação v2 - Modo Teste CLI")
    print("Digite 'sair' para encerrar ou 'reset' para limpar a sessão.")
    print("=" * 65)

    session_id = "teste-terminal-v2"

    while True:
        try:
            user_input = input("\nVocê: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["sair", "exit", "quit"]:
                break
            if user_input.lower() == "reset":
                importlib.reload(main)
                main.memory.clear_session(session_id)
                print("🔄 Sessão reiniciada e código recarregado com sucesso.")
                continue

            # 1. Processa o turno unificado (mesmo pipeline do endpoint /webhook)
            diag, resposta = main.processar_turno(session_id, user_input)

            print(f"\n[Diagnóstico Interno]")
            print(f" • Estágio: {diag.estagio}")
            if diag.nome_usuario:
                print(f" • Colaborador: {diag.nome_usuario}")
            if diag.setor_usuario:
                print(f" • Setor: {diag.setor_usuario}")
            if diag.problema_raiz_identificado:
                print(f" • Dor mapeada: {diag.problema_raiz_identificado}")
            if diag.solucao_do_usuario:
                print(f" • Solução identificada: {diag.solucao_do_usuario}")
            if diag.restricoes_governanca:
                print(f" • Restrições/Governança: {diag.restricoes_governanca}")
            print(f" • Foco: {diag.o_que_falta_descobrir}")

            print(f"\nAssistente: {resposta}")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Erro: {e}")

if __name__ == "__main__":
    run_cli()
