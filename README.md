# Assistente de Políticas Internas (RH/IT)

Este é um sistema de assistente virtual especializado em políticas internas da empresa, utilizando RAG (Retrieval Augmented Generation) e um fluxo de trabalho baseado em grafos para processamento de perguntas.

## Funcionalidades

- Processamento de perguntas sobre políticas internas
- Sistema de triagem automática
- Respostas baseadas em documentação existente
- Abertura automática de chamados quando necessário
- Citações com referências aos documentos originais

## Requisitos

- Python 3.8+
- Dependências principais:
  - langchain
  - langchain-google-genai
  - chromadb
  - langgraph

## Configuração

1. Clone o repositório
2. Crie um ambiente virtual:
```bash
python -m venv venv
```
3. Ative o ambiente virtual:
   - Windows: `venv\Scripts\activate`
   - Linux/Mac: `source venv/bin/activate`
4. Instale as dependências:
```bash
pip install langchain langchain-google-genai chromadb langgraph
```
5. Configure sua chave API do Google AI no arquivo `.env`:
```
GOOGLE_API_KEY="sua-chave-aqui"
```

## Estrutura do Projeto

- `app2.py`: Arquivo principal contendo a lógica do assistente
- `.env`: Arquivo de configuração com as chaves de API
- `sample_doc.txt`: Documento de exemplo para teste

## Fluxo de Trabalho

1. **Triagem**: Avalia a pergunta inicial
2. **Auto-resolver**: Tenta responder com base na documentação
3. **Pedir Informações**: Solicita detalhes adicionais se necessário
4. **Abrir Chamado**: Cria um ticket para questões que precisam de intervenção humana

## Como Usar

1. Execute o script principal:
```bash
python app2.py
```

2. O sistema processará as perguntas de teste definidas e mostrará:
   - Decisão de triagem
   - Nível de urgência
   - Ação final tomada
   - Resposta gerada
   - Citações relevantes (quando disponíveis)

## Exemplos de Uso

```python
# Exemplo de pergunta
resposta = grafo.invoke({"pergunta": "Posso reembolsar a internet?"})

# A resposta incluirá:
# - Decisão da triagem
# - Resposta baseada na documentação
# - Citações relevantes
```
