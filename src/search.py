import os
from dotenv import load_dotenv
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

load_dotenv()

def get_env_var(key, default=None):
    """Obtém variável de ambiente, tratando strings vazias como None"""
    value = os.getenv(key, default)
    return None if value == "" else (value if value is not None else default)

# PostgreSQL - valores padrão
POSTGRES_USER = get_env_var("POSTGRES_USER") or "postgres"
POSTGRES_PASSWORD = get_env_var("POSTGRES_PASSWORD") or "postgres"
POSTGRES_DB = get_env_var("POSTGRES_DB") or "rag"
POSTGRES_HOST = get_env_var("POSTGRES_HOST") or "localhost"
POSTGRES_PORT = get_env_var("POSTGRES_PORT") or "5432"

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

def get_embeddings():
    """
    Retorna o modelo de embeddings baseado nas variáveis disponíveis no .env
    Prioriza OpenAI se ambas as chaves estiverem disponíveis
    """
    openai_key = get_env_var("OPENAI_API_KEY")
    google_key = get_env_var("GOOGLE_API_KEY")
    
    # Usar OpenAI se a chave estiver disponível
    if openai_key:
        embedding_model = get_env_var("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"
        return OpenAIEmbeddings(
            model=embedding_model,
            openai_api_key=openai_key
        )
    
    # Usar Google se a chave estiver disponível
    if google_key:
        embedding_model = get_env_var("GOOGLE_EMBEDDING_MODEL") or "models/embedding-001"
        return GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            google_api_key=google_key
        )
    
    # Se nenhuma chave estiver disponível, lançar erro
    raise ValueError(
        "Nenhuma API key de embeddings encontrada no .env.\n"
        "Configure OPENAI_API_KEY e OPENAI_EMBEDDING_MODEL ou "
        "GOOGLE_API_KEY e GOOGLE_EMBEDDING_MODEL"
    )

def get_llm():
    """
    Retorna o modelo LLM baseado nas variáveis disponíveis no .env
    Prioriza OpenAI se ambas as chaves estiverem disponíveis
    """
    openai_key = get_env_var("OPENAI_API_KEY")
    google_key = get_env_var("GOOGLE_API_KEY")
    
    # Usar OpenAI se a chave estiver disponível
    if openai_key:
        llm_model = get_env_var("OPENAI_LLM_MODEL") or "gpt-4o-mini"
        return ChatOpenAI(
            model=llm_model,
            openai_api_key=openai_key,
            temperature=0
        )
    
    # Usar Google se a chave estiver disponível
    if google_key:
        llm_model = get_env_var("GOOGLE_LLM_MODEL") or "gemini-2.5-flash-lite"
        return ChatGoogleGenerativeAI(
            model=llm_model,
            google_api_key=google_key,
            temperature=0
        )
    
    # Se nenhuma chave estiver disponível, lançar erro
    raise ValueError(
        "Nenhuma API key de LLM encontrada no .env.\n"
        "Configure OPENAI_API_KEY ou GOOGLE_API_KEY"
    )

def get_vector_store():
    """Retorna a conexão com o banco vetorial"""
    embeddings = get_embeddings()
    connection_string = (
        f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
        f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    )
    return PGVector(
        embeddings=embeddings,
        connection=connection_string,
        use_jsonb=True,
    )

def search_prompt(question):
    """
    Busca os chunks mais relevantes e gera resposta usando LLM
    
    Args:
        question: Pergunta do usuário
        
    Returns:
        Resposta baseada no contexto do PDF
    """
    try:
        # Obter banco vetorial
        vector_store = get_vector_store()
        
        # Buscar os 10 resultados mais relevantes
        results = vector_store.similarity_search_with_score(question, k=10)
        
        if not results:
            return "Não encontrei informações relevantes no banco de dados. Verifique se a ingestão foi executada."
        
        # Concatenar o contexto dos resultados
        contexto = "\n\n".join([doc.page_content for doc, score in results])
        
        # Montar o prompt
        prompt = PROMPT_TEMPLATE.format(
            contexto=contexto,
            pergunta=question
        )
        
        # Obter LLM e gerar resposta
        llm = get_llm()
        response = llm.invoke(prompt)
        
        # Extrair o conteúdo da resposta
        if hasattr(response, 'content'):
            return response.content
        else:
            return str(response)
            
    except Exception as e:
        return f"Erro ao processar pergunta: {str(e)}"