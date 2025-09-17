import os
import re
import pathlib
from typing import List, Dict, TypedDict, Optional
from dotenv import load_dotenv

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langgraph.graph import StateGraph, START, END
from IPython.display import display, Image

# Carrega variáveis de ambiente
load_dotenv()

class AgentState(TypedDict, total = False):
    """Define o estado do agente durante o processamento"""
    pergunta: str
    triagem: dict
    resposta: Optional[str]
    citacoes: List[dict]
    rag_sucesso: bool
    acao_final: str

class AssistentePoliticas:
    """Implementa o assistente de políticas internas"""
    
    def __init__(self):
        """Inicializa o assistente com modelos e configurações necessárias"""
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash-lite",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.0
        )
        
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )

        # Palavras-chave que indicam necessidade de abrir ticket
        self.KEYWORDS_ABRIR_TICKET = [
            "aprovação", "exceção", "liberação", 
            "abrir ticket", "abrir chamado", "acesso especial"
        ]
        
        # Inicializa o processamento de documentos
        self._inicializar_documentos()
        self._configurar_rag()
        self._configurar_workflow()

    def _inicializar_documentos(self):
        """Inicializa e processa os documentos para busca"""
        # Cria documento de exemplo
        with open("sample_doc.txt", "w") as f:
            f.write(
                "Este é um documento de exemplo com políticas da empresa.\n"
                "Os funcionários podem solicitar reembolso de internet para trabalho remoto.\n"
                "Cursos da Alura podem ser reembolsados com aprovação prévia do gestor."
            )

        # Carrega e divide o documento
        loader = TextLoader("sample_doc.txt")
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        )
        self.chunks = text_splitter.split_documents(documents)
        
        # Cria base de vetores
        self.vectorstore = Chroma.from_documents(
            self.chunks, 
            self.embeddings
        )

    def _triagem(self, pergunta: str) -> dict:
        """Realiza a triagem inicial da pergunta"""
        return {
            "decisao": "AUTO_RESOLVER",
            "urgencia": "NORMAL",
            "campos_faltantes": []
        }

    def _configurar_rag(self):
        """Configura o sistema RAG (Retrieval Augmented Generation)"""
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"score_threshold": 0.3, "k": 4}
        )

        # Template do prompt
        self.prompt_rag = ChatPromptTemplate.from_messages([
            ("system",
             "Você é um Assistente de Políticas Internas (RH/IT) da empresa Carraro Desenvolvimento. "
             "Responda SOMENTE com base no contexto fornecido. "
             "Se não houver base suficiente, responda apenas 'Não sei'."),
            ("human", "Pergunta: {input}\nContexto:\n{context}")
        ])

        self.document_chain = create_stuff_documents_chain(
            self.llm, 
            self.prompt_rag
        )

    def _clean_text(self, s: str) -> str:
        """Remove espaços extras e normaliza o texto"""
        return re.sub(r"\s+", " ", s or "").strip()

    def _extrair_trecho(self, texto: str, query: str, janela: int = 240) -> str:
        """Extrai um trecho relevante do texto baseado na query"""
        txt = self._clean_text(texto)
        termos = [t.lower() for t in re.findall(r"\w+", query or "") if len(t) >= 4]
        pos = -1
        for t in termos:
            pos = txt.lower().find(t)
            if pos != -1: break
        if pos == -1: pos = 0
        ini, fim = max(0, pos - janela//2), min(len(txt), pos + janela//2)
        return txt[ini:fim]

    def _formatar_citacoes(self, docs_rel: List, query: str) -> List[Dict]:
        """Formata as citações dos documentos relevantes"""
        cites, seen = [], set()
        for d in docs_rel:
            src = pathlib.Path(d.metadata.get("source","")).name
            page = int(d.metadata.get("page", 0)) + 1
            key = (src, page)
            if key in seen:
                continue
            seen.add(key)
            cites.append({
                "documento": src,
                "pagina": page,
                "trecho": self._extrair_trecho(d.page_content, query)
            })
        return cites[:3]

    def _perguntar_politica_rag(self, pergunta: str) -> Dict:
        """Processa a pergunta usando RAG"""
        docs_relacionados = self.retriever.invoke(pergunta)
        
        if not docs_relacionados:
            return {
                "answer": "Não sei.",
                "citacoes": [],
                "contexto_encontrado": False
            }
        
        answer = self.document_chain.invoke({
            "input": pergunta,
            "context": docs_relacionados
        })
        
        txt = (answer or "").strip()
        
        if txt.rstrip(".!?") == "Não sei":
            return {
                "answer": "Não sei.",
                "citacoes": [],
                "contexto_encontrado": False
            }
        
        return {
            "answer": txt,
            "citacoes": self._formatar_citacoes(docs_relacionados, pergunta),
            "contexto_encontrado": True
        }

    def _node_triagem(self, state: AgentState) -> AgentState:
        """Nó de workflow: Realiza triagem"""
        print("Executando nó de triagem...")
        return {"triagem": self._triagem(state["pergunta"])}

    def _node_auto_resolver(self, state: AgentState) -> AgentState:
        """Nó de workflow: Tenta resolver automaticamente"""
        print("Executando nó de auto_resolver...")
        resposta_rag = self._perguntar_politica_rag(state["pergunta"])
        
        update: AgentState = {
            "resposta": resposta_rag["answer"],
            "citacoes": resposta_rag.get("citacoes", []),
            "rag_sucesso": resposta_rag["contexto_encontrado"],
        }
        
        if resposta_rag["contexto_encontrado"]:
            update["acao_final"] = "AUTO_RESOLVER"
            
        return update

    def _node_pedir_info(self, state: AgentState) -> AgentState:
        """Nó de workflow: Solicita informações adicionais"""
        print("Executando nó de pedir_info...")
        faltantes = state["triagem"].get("campos_faltantes", [])
        detalhe = ", ".join(faltantes) if faltantes else "Tema e contexto específico"
        
        return {
            "resposta": f"Para avançar, preciso que detalhe: {detalhe}",
            "citacoes": [],
            "acao_final": "PEDIR_INFO"
        }

    def _node_abrir_chamado(self, state: AgentState) -> AgentState:
        """Nó de workflow: Abre um chamado"""
        print("Executando nó de abrir_chamado...")
        triagem = state["triagem"]
        
        return {
            "resposta": f"Abrindo chamado com urgência {triagem['urgencia']}. Descrição: {state['pergunta'][:140]}",
            "citacoes": [],
            "acao_final": "ABRIR_CHAMADO"
        }

    def _decidir_pos_triagem(self, state: AgentState) -> str:
        """Decide o próximo passo após a triagem"""
        print("Decidindo após a triagem...")
        decisao = state["triagem"]["decisao"]
        
        if decisao == "AUTO_RESOLVER": return "auto"
        if decisao == "PEDIR_INFO": return "info"
        if decisao == "ABRIR_CHAMADO": return "chamado"

    def _decidir_pos_auto_resolver(self, state: AgentState) -> str:
        """Decide o próximo passo após tentar resolver automaticamente"""
        print("Decidindo após o auto_resolver...")
        
        if state.get("rag_sucesso"):
            print("RAG com sucesso, finalizando o fluxo.")
            return "ok"
        
        state_da_pergunta = (state["pergunta"] or "").lower()
        
        if any(k in state_da_pergunta for k in self.KEYWORDS_ABRIR_TICKET):
            print("RAG falhou, mas foram encontradas keywords de abertura de ticket. Abrindo...")
            return "chamado"
        
        print("RAG falhou, sem keywords, vou pedir mais informações...")
        return "info"

    def _configurar_workflow(self):
        """Configura o fluxo de trabalho do assistente"""
        workflow = StateGraph(AgentState)

        # Adiciona os nós
        workflow.add_node("triagem", self._node_triagem)
        workflow.add_node("auto_resolver", self._node_auto_resolver)
        workflow.add_node("pedir_info", self._node_pedir_info)
        workflow.add_node("abrir_chamado", self._node_abrir_chamado)

        # Configura as transições
        workflow.add_edge(START, "triagem")
        workflow.add_conditional_edges(
            "triagem",
            self._decidir_pos_triagem,
            {
                "auto": "auto_resolver",
                "info": "pedir_info",
                "chamado": "abrir_chamado"
            }
        )

        workflow.add_conditional_edges(
            "auto_resolver",
            self._decidir_pos_auto_resolver,
            {
                "info": "pedir_info",
                "chamado": "abrir_chamado",
                "ok": END
            }
        )

        workflow.add_edge("pedir_info", END)
        workflow.add_edge("abrir_chamado", END)

        self.grafo = workflow.compile()

    def processar_pergunta(self, pergunta: str) -> Dict:
        """Processa uma pergunta e retorna a resposta"""
        return self.grafo.invoke({"pergunta": pergunta})

def main():
    """Função principal para demonstração"""
    assistente = AssistentePoliticas()
    
    # Perguntas de teste
    testes = [
        "Posso reembolsar a internet?",
        "Quero mais 5 dias de trabalho remoto. Como faço?",
        "Posso reembolsar cursos ou treinamentos da Alura?",
        "É possível reembolsar certificações do Google Cloud?",
        "Posso obter o Google Gemini de graça?",
        "Qual é a palavra-chave da aula de hoje?",
        "Quantas capivaras tem no Rio Pinheiros?"
    ]

    # Processa cada pergunta
    for msg_test in testes:
        resposta_final = assistente.processar_pergunta(msg_test)
        
        triag = resposta_final.get("triagem", {})
        print(f"PERGUNTA: {msg_test}")
        print(f"DECISÃO: {triag.get('decisao')} | URGÊNCIA: {triag.get('urgencia')} | AÇÃO FINAL: {resposta_final.get('acao_final')}")
        print(f"RESPOSTA: {resposta_final.get('resposta')}")
        
        if resposta_final.get("citacoes"):
            print("CITAÇÕES:")
            for citacao in resposta_final.get("citacoes"):
                print(f" - Documento: {citacao['documento']}, Página: {citacao['pagina']}")
                print(f"   Trecho: {citacao['trecho']}")
        
        print("-" * 40)

if __name__ == "__main__":
    main()
