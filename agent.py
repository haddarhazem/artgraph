"""Agent ReAct construit avec LangGraph ; ses outils viennent du serveur MCP.

    START -> agent -> (outil demandé ?) -> outils -> agent -> ... -> END
"""
import asyncio
import gc
import os
import sys
from contextlib import asynccontextmanager

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from graphrag import RACINE
from llm import QwenLocal

CONSIGNE = SystemMessage(
    "Tu es un guide de musée. Utilise toujours un outil avant de répondre. "
    "Si la question cite un fichier image, appelle d'abord identifier_image, "
    "puis rechercher avec le nom de l'œuvre reconnue. "
    "Réponds en français, en une ou deux phrases, uniquement à partir des résultats des outils.")


def construire_agent(llm, outils):
    libre = llm.bind_tools(outils)
    force = llm.bind_tools(outils, tool_choice="required")

    def agent(etat: MessagesState):  # Reason : le LLM répond ou choisit un outil
        # Premier tour : un outil est obligatoire, sinon ce petit modèle répond de mémoire et invente.
        premier = isinstance(etat["messages"][-1], HumanMessage)
        llm = force if premier else libre
        return {"messages": [llm.invoke([CONSIGNE, *etat["messages"]])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(outils))  # Act : exécution via MCP
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")  # Observe : le résultat revient au LLM
    return g.compile()


@asynccontextmanager
async def ouvrir_agent():
    client = MultiServerMCPClient({"artgraph": {
        "transport": "stdio", "command": sys.executable,
        "args": [str(RACINE / "mcp_server.py")], "env": dict(os.environ)}})
    async with client.session("artgraph") as session:
        yield construire_agent(QwenLocal(), await load_mcp_tools(session))
    gc.collect()  # Windows : ferme les tubes du serveur avant la fin de la boucle asyncio
    await asyncio.sleep(0.1)


async def demander(agent, question, verbeux=True):
    """Pose une question ; renvoie (réponse, outils appelés)."""
    etat = await agent.ainvoke({"messages": [HumanMessage(question)]}, {"recursion_limit": 10})
    outils = [a for m in etat["messages"] for a in getattr(m, "tool_calls", [])]
    if verbeux:
        for a in outils:
            print(f"  [outil] {a['name']}({a['args']})")
    return etat["messages"][-1].content, [a["name"] for a in outils]


async def main():
    async with ouvrir_agent() as agent:
        questions = sys.argv[1:]
        while True:
            q = questions.pop(0) if questions else input("\nQuestion (vide pour quitter) : ").strip()
            if not q:
                break
            print("Réponse :", (await demander(agent, q))[0])
            if len(sys.argv) > 1 and not questions:
                break


if __name__ == "__main__":
    asyncio.run(main())
