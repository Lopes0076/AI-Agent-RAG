# AA_Project - Agentes Autónomos 2026/2027

Projeto desenvolvido no âmbito da unidade curricular de Agentes Autónomos do ISCTE.

O objetivo do projeto consiste no desenvolvimento de um agente conversacional capaz de pesquisar informação na Internet, manter o contexto de uma conversa, guardar informações sobre o utilizador e consultar documentos através de RAG.

## 1. Instalação

Criar um ambiente virtual na pasta do projeto:

    python -m venv .venv

Ativar o ambiente virtual:

Windows:

    .\.venv\Scripts\Activate.ps1

macOS/Linux:

    source .venv/bin/activate

Instalar as dependências necessárias:

    python -m pip install -r requirements.txt

## 2. Configuração

O ficheiro .env deve conter as seguintes variáveis:

OLLAMA_BASE_URL - Endereço da gateway do ISCTE.

OLLAMA_API_KEY - Chave de acesso à gateway.

OLLAMA_MODEL - qwen3:8b

OLLAMA_EMBEDDING_MODEL - nomic-embed-text:latest

TAVILY_API_KEY - Chave de acesso à API Tavily.

Para aceder à gateway fora da rede do ISCTE, poderá ser necessário estabelecer ligação à VPN da instituição.

## 3. Ingestão de documentos

Para carregar e indexar os documentos presentes na pasta documents, executar:

    python -c "from agent import ingest; print(ingest('documents'))"

Sempre que forem adicionados, alterados ou removidos documentos, deverá ser executado novamente este comando para atualizar a base de conhecimento.

## 4. Execução

Para iniciar o agente, executar:

    python main.py

O utilizador pode interagir com o agente diretamente através do terminal.

Comandos disponíveis:

reset - Limpa a memória permanente e o histórico de todas as sessões, mantendo os documentos indexados.

exit - Termina a execução do agente.

## 5. Sessões e armazenamento

Por defeito, os dados do agente são guardados na pasta agent_data e é utilizada a sessão default.

É possível alterar estas configurações através das seguintes variáveis de ambiente:

AGENT_STORAGE_DIR - Diretório onde são guardados os dados do agente.

AGENT_SESSION_ID - Identificador da sessão de conversação.

Os históricos são independentes entre sessões, enquanto a memória permanente do utilizador e a base de conhecimento são partilhadas dentro do mesmo diretório de armazenamento.