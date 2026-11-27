# Totem Corporativo de Inovação v2 - De n8n para Python (FastAPI + Groq)

Conversão fiel do novo fluxo corporativo n8n com identificação de colaboradores, desconstrução de restrições corporativas e geração da Matriz de Viabilidade.

## Principais Novidades do Novo Fluxo (v2)

1. **Identificação do Colaborador**:
   - Mapeamento e persistência de `nome_usuario` e `setor_usuario`.
   - Extração inteligente via LLM com fallback por Regex (`"meu nome é"`, `"me chamo"`, `"sou o/a"`).
   - O facilitador chama o colaborador pelo nome com naturalidade.

2. **Novo Estágio 2 (`2_desconstrucao_restricoes`)**:
   - Em vez de apenas aprofundar a dor, agora confronta o colaborador com restrições corporativas: segurança da informação, normas corporativas, custos, ruído ou regulamentações internas.

3. **Novo Formato da Entrega Final (`4_plano_de_acao`)**:
   - O Arquiteto entrega a **Matriz Completa de Validação & Viabilidade de Inovação**:
     1. Problema & Dor Real
     2. Público-Alvo
     3. Governança & Riscos
     4. Solução do Colaborador
     5. Custo Provável & Viabilidade
     6. Diferencial & Teste de 1 Dia (MVP)

4. **Memória de Contexto**:
   - Janela de contexto aumentada para **10 mensagens** (`contextWindowLength: 10`).

5. **Retorno do Webhook**:
   - Agora inclui `nome_usuario`:
     ```json
     {
       "resposta": "...",
       "estagio_atual": "...",
       "nome_usuario": "..."
     }
     ```

---

## Como Rodar

### 1. Testar Interativamente pelo Terminal:
```bash
python test_cli.py
```

### 2. Iniciar a API Webhook (FastAPI):
```bash
python main.py
```
Disponível em `http://localhost:8000/webhook` (documentação interativa em `http://localhost:8000/docs`).
