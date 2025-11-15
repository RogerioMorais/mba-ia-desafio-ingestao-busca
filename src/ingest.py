import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres import PGVector
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from openai import RateLimitError
from google.api_core.exceptions import ResourceExhausted

load_dotenv()

def get_env_var(key, default=None):
    """Obtém variável de ambiente, tratando strings vazias como None"""
    value = os.getenv(key, default)
    return None if value == "" else (value if value is not None else default)

# Variáveis do PDF
PDF_PATH = get_env_var("PDF_PATH") or "document.pdf"

# Variáveis do PostgreSQL
POSTGRES_USER = get_env_var("POSTGRES_USER") or "postgres"
POSTGRES_PASSWORD = get_env_var("POSTGRES_PASSWORD") or "postgres"
POSTGRES_DB = get_env_var("POSTGRES_DB") or "rag"
POSTGRES_HOST = get_env_var("POSTGRES_HOST") or "localhost"
POSTGRES_PORT = get_env_var("POSTGRES_PORT") or "5432"

def get_embeddings(force_provider=None):
    """
    Retorna o modelo de embeddings baseado nas variáveis disponíveis no .env
    
    Args:
        force_provider: 'openai' ou 'google' para forçar um provider específico
    """
    openai_key = get_env_var("OPENAI_API_KEY")
    google_key = get_env_var("GOOGLE_API_KEY")
    
    # Verificar se há um provider forçado via variável de ambiente
    preferred_provider = force_provider or get_env_var("EMBEDDING_PROVIDER")
    
    # Se Google foi especificado ou forçado, usar Google primeiro
    if preferred_provider == "google" and google_key:
        embedding_model = get_env_var("GOOGLE_EMBEDDING_MODEL") or "models/embedding-001"
        print(f"Usando Google embeddings com modelo: {embedding_model}")
        return GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            google_api_key=google_key
        )
    
    # Tentar OpenAI primeiro (padrão)
    if openai_key:
        embedding_model = get_env_var("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"
        print(f"Usando OpenAI embeddings com modelo: {embedding_model}")
        return OpenAIEmbeddings(
            model=embedding_model,
            openai_api_key=openai_key
        )
    
    # Se OpenAI não estiver disponível, tentar Google
    if google_key:
        embedding_model = get_env_var("GOOGLE_EMBEDDING_MODEL") or "models/embedding-001"
        print(f"Usando Google embeddings com modelo: {embedding_model}")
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

def ingest_pdf():
    """Carrega o PDF, divide em chunks e armazena no PostgreSQL com pgVector"""
    # Validar se o arquivo PDF existe
    pdf_file = Path(PDF_PATH)
    if not pdf_file.exists():
        raise FileNotFoundError(
            f"Arquivo PDF não encontrado: {PDF_PATH}\n"
            f"Verifique se o arquivo existe no diretório atual ou ajuste PDF_PATH no .env"
        )
    
    if not pdf_file.is_file():
        raise ValueError(f"O caminho especificado não é um arquivo: {PDF_PATH}")
    
    print(f"Carregando PDF: {PDF_PATH}")
    
    # Carregar PDF
    loader = PyPDFLoader(str(pdf_file.absolute()))
    documents = loader.load()
    print(f"PDF carregado: {len(documents)} páginas")
    
    # Dividir em chunks de 1000 caracteres com overlap de 150
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Documento dividido em {len(chunks)} chunks")
    
    # Obter embeddings (com fallback automático)
    embeddings = None
    try:
        embeddings = get_embeddings()
    except ValueError as e:
        print(f"\nErro: {e}")
        raise
    
    # Conectar ao PostgreSQL
    connection_string = (
        f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
        f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    )
    
    print("Conectando ao banco de dados...")
    print(f"Host: {POSTGRES_HOST}:{POSTGRES_PORT}, Database: {POSTGRES_DB}")
    
    try:
        vector_store = PGVector(
            embeddings=embeddings,
            connection=connection_string,
            use_jsonb=True,
        )
        
        # Armazenar chunks no banco
        print("Armazenando chunks no banco de dados...")
        vector_store.add_documents(chunks)
        
        print("Ingestão concluída com sucesso!")
    except (RateLimitError, ResourceExhausted, GoogleGenerativeAIError) as e:
        # Erro de quota - tentar fallback para outro provider
        is_openai_error = isinstance(e, RateLimitError)
        is_google_error = isinstance(e, (ResourceExhausted, GoogleGenerativeAIError))
        provider_name = "OpenAI" if is_openai_error else "Google"
        
        print(f"\n⚠️  Erro de quota da {provider_name}")
        
        if is_openai_error:
            print("   Mensagem: Você excedeu sua quota/créditos da OpenAI.")
            print("   Solução: Adicione créditos em https://platform.openai.com/account/billing")
        else:
            print("   Mensagem: Quota do tier gratuito do Google esgotada (limit: 0).")
            print("   Solução: Atualize para um plano pago em https://ai.google.dev/pricing")
            print("            ou aguarde a renovação da quota diária.")
        
        # Tentar fallback para outro provider
        openai_key = get_env_var("OPENAI_API_KEY")
        google_key = get_env_var("GOOGLE_API_KEY")
        
        # Se o erro foi da OpenAI, tentar Google
        if is_openai_error and google_key:
            print("\n🔄 Tentando usar Google embeddings como fallback...")
            try:
                embedding_model = get_env_var("GOOGLE_EMBEDDING_MODEL") or "models/embedding-001"
                embeddings = GoogleGenerativeAIEmbeddings(
                    model=embedding_model,
                    google_api_key=google_key
                )
                print(f"✅ Usando Google embeddings com modelo: {embedding_model}")
                
                # Recriar vector store com Google embeddings
                vector_store = PGVector(
                    embeddings=embeddings,
                    connection=connection_string,
                    use_jsonb=True,
                )
                
                print("Armazenando chunks no banco de dados com Google embeddings...")
                vector_store.add_documents(chunks)
                
                print("✅ Ingestão concluída com sucesso usando Google embeddings!")
                return
            except (ResourceExhausted, GoogleGenerativeAIError) as google_quota_error:
                print(f"\n❌ Google também está sem quota.")
                print("\n" + "="*70)
                print("🚫 PROBLEMA: Ambas as APIs estão sem quota/créditos")
                print("="*70)
                print("\n📋 SOLUÇÕES POSSÍVEIS:")
                print("\n1. Adicionar créditos à OpenAI:")
                print("   - Acesse: https://platform.openai.com/account/billing")
                print("   - Adicione créditos à sua conta")
                print("\n2. Atualizar plano do Google:")
                print("   - Acesse: https://ai.google.dev/pricing")
                print("   - Atualize para um plano pago (não apenas tier gratuito)")
                print("\n3. Aguardar renovação:")
                print("   - Google: Quota diária renova automaticamente")
                print("   - OpenAI: Adicione créditos manualmente")
                print("\n4. Usar embeddings locais (requer configuração adicional)")
                print("="*70)
                raise
            except Exception as google_error:
                print(f"\n❌ Erro ao usar Google embeddings: {google_error}")
                raise
        
        # Se o erro foi do Google, tentar OpenAI
        elif is_google_error and openai_key:
            print("\n🔄 Tentando usar OpenAI embeddings como fallback...")
            try:
                embedding_model = get_env_var("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"
                embeddings = OpenAIEmbeddings(
                    model=embedding_model,
                    openai_api_key=openai_key
                )
                print(f"✅ Usando OpenAI embeddings com modelo: {embedding_model}")
                
                # Recriar vector store com OpenAI embeddings
                vector_store = PGVector(
                    embeddings=embeddings,
                    connection=connection_string,
                    use_jsonb=True,
                )
                
                print("Armazenando chunks no banco de dados com OpenAI embeddings...")
                vector_store.add_documents(chunks)
                
                print("✅ Ingestão concluída com sucesso usando OpenAI embeddings!")
                return
            except RateLimitError:
                print(f"\n❌ OpenAI também está sem quota.")
                print("\n" + "="*70)
                print("🚫 PROBLEMA: Ambas as APIs estão sem quota/créditos")
                print("="*70)
                print("\n📋 SOLUÇÕES POSSÍVEIS:")
                print("\n1. Adicionar créditos à OpenAI:")
                print("   - Acesse: https://platform.openai.com/account/billing")
                print("   - Adicione créditos à sua conta")
                print("\n2. Atualizar plano do Google:")
                print("   - Acesse: https://ai.google.dev/pricing")
                print("   - Atualize para um plano pago (não apenas tier gratuito)")
                print("\n3. Aguardar renovação:")
                print("   - Google: Quota diária renova automaticamente")
                print("   - OpenAI: Adicione créditos manualmente")
                print("\n4. Usar embeddings locais (requer configuração adicional)")
                print("="*70)
                raise
        
        # Nenhum fallback disponível
        print("\n" + "="*70)
        print("🚫 PROBLEMA: Nenhuma API key disponível para fallback")
        print("="*70)
        if is_openai_error:
            print("\n❌ OpenAI sem quota e Google API key não encontrada.")
            print("   Configure GOOGLE_API_KEY no .env ou adicione créditos à OpenAI.")
        else:
            print("\n❌ Google sem quota e OpenAI API key não encontrada.")
            print("   Configure OPENAI_API_KEY no .env ou atualize o plano do Google.")
        print("="*70)
        raise
    except Exception as e:
        error_msg = str(e)
        if "connection" in error_msg.lower() or "connect" in error_msg.lower():
            print(f"\n❌ Erro ao conectar ao banco de dados:")
            print(f"Verifique se o Docker está rodando: docker compose ps")
            print(f"Verifique se o banco está acessível em {POSTGRES_HOST}:{POSTGRES_PORT}")
        else:
            print(f"\n❌ Erro inesperado: {error_msg}")
        raise

if __name__ == "__main__":
    ingest_pdf()