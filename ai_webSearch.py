
import os
from langchain_core.tools import tool
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition


# 1. Configuração do modelo
load_dotenv()

base_url = os.environ["OLLAMA_BASE_URL"]
api_key = os.environ["OLLAMA_API_KEY"]
model = os.environ["OLLAMA_MODEL"]

llm = ChatOllama(
    model=model,
    base_url=base_url,
    client_kwargs={
        "headers": {
            "Authorization": f"Bearer {api_key}"
        }
    }
)


# 2. Configuração das ferramentas
search_tool = TavilySearch(max_results=3)


@tool
def web_search(query: str) -> dict:
    """Search the Internet for current or external information."""
    return search_tool.invoke({"query": query})


tools = [web_search]

llm_with_tools = llm.bind_tools(tools)


# 3. Instruções do agente
system_prompt = SystemMessage(
    content=(
        "You are a helpful AI assistant. "
        "Use the Tavily search tool only when you need "
        "current, recent, or external information. "
        "Do not use web search for simple mathematics, "
        "greetings, or general knowledge questions. "
        "If the user asks about current weather, news, "
        "or recent events, use web search. "
        "Do not explain your tool usage decisions unless asked. "
        "Always answer in the same language as the user."
    )
)


# 4. Nó do chatbot
# 4. Nó do chatbot
def chatbot_node(state: MessagesState):
    response = llm_with_tools.invoke(
        [system_prompt] + state["messages"]
    )

    return {"messages": [response]}


# 5. Construção do grafo
graph_builder = StateGraph(MessagesState)

graph_builder.add_node("chatbot", chatbot_node)
graph_builder.add_node("tools", ToolNode(tools))

graph_builder.add_edge(START, "chatbot")

graph_builder.add_conditional_edges(
    "chatbot",
    tools_condition
)

graph_builder.add_edge("tools", "chatbot")

graph = graph_builder.compile()


# 6. Conversa com histórico
messages = []

while True:
    message = input("You: ")

    if message.lower() == "exit":
        print("Chatbot: Adeus, qualquer dúvida é só chamar!")
        break

    messages.append(
        HumanMessage(content=message)
    )

    result = graph.invoke({
        "messages": messages
    })

    messages = result["messages"]

    print("Chatbot:", messages[-1].content)
