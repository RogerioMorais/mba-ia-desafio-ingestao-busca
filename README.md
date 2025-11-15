# Desafio MBA Engenharia de Software com IA - Full Cycle

## Ingestão e Busca Semântica com LangChain e Postgres

Sistema de busca semântica que permite ingerir documentos PDF e fazer perguntas sobre o conteúdo usando embeddings vetoriais e LLMs.

**Repositório:** [https://github.com/RogerioMorais/mba-ia-desafio-ingestao-busca](https://github.com/RogerioMorais/mba-ia-desafio-ingestao-busca)

## Tecnologias

- **Python 3.10+**
- **LangChain** - Framework para aplicações LLM
- **PostgreSQL + pgVector** - Banco de dados vetorial
- **Docker & Docker Compose** - Execução do banco de dados
- **OpenAI** ou **Google Gemini** - Embeddings e LLM

## Pré-requisitos

1. Python 3.10 ou superior
2. Docker e Docker Compose instalados
3. API Key da OpenAI ou Google Gemini

## Instalação

### 1. Clone o repositório

```bash
git clone https://github.com/RogerioMorais/mba-ia-desafio-ingestao-busca.git
cd mba-ia-desafio-ingestao-busca
```

### 2. Crie e ative um ambiente virtual

```bash
python3 -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate
```

### 3. Instale as dependências

```bash
pip install -r requirements.txt
```

### 4. Configure as variáveis de ambiente

Copie o arquivo `.env.example` para `.env`:

```bash
cp .env.example .env
```

Edite o arquivo `.env` e adicione suas API keys:

```env
# OpenAI Configuration
OPENAI_API_KEY=sua_chave_openai_aqui
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_LLM_MODEL=gpt-4o-mini

# Google Gemini Configuration (alternativa)
GOOGLE_API_KEY=sua_chave_google_aqui
GOOGLE_EMBEDDING_MODEL=models/embedding-001
GOOGLE_LLM_MODEL=gemini-2.5-flash-lite

# PDF Path
PDF_PATH=document.pdf

# PostgreSQL Configuration (opcional - já tem valores padrão)
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_DB=rag
POSTGRES_HOST=localhost
POSTGRES_PORT=5432

# Provider Preference (opcional)
# Use 'openai' ou 'google' para forçar um provider específico
EMBEDDING_PROVIDER=openai
LLM_PROVIDER=openai
```

**Nota:** Você precisa de pelo menos uma API key (OpenAI ou Google). O sistema tentará usar OpenAI primeiro, e fará fallback automático para Google se necessário.

### 5. Suba o banco de dados

```bash
docker compose up -d
```

Aguarde alguns segundos para o banco inicializar e a extensão pgVector ser criada.

Verifique se o container está rodando:

```bash
docker compose ps
```

## Uso

### 1. Ingestão do PDF

Execute o script de ingestão para processar o PDF e armazenar no banco:

```bash
python src/ingest.py
```

Este script irá:
- Carregar o PDF especificado em `PDF_PATH`
- Dividir o documento em chunks de 1000 caracteres com overlap de 150
- Gerar embeddings para cada chunk usando OpenAI ou Google
- Armazenar os vetores no PostgreSQL com pgVector

**Exemplo de saída:**
```
Carregando PDF: document.pdf
PDF carregado: 34 páginas
Documento dividido em 67 chunks
Usando OpenAI embeddings com modelo: text-embedding-3-small
Conectando ao banco de dados...
Armazenando chunks no banco de dados...
Ingestão concluída com sucesso!
```

### 2. Chat via CLI

Execute o script de chat para fazer perguntas:

```bash
python src/chat.py
```

**Exemplo de uso:**

```
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento foi de 10 milhões de reais.
```

**Perguntas fora do contexto:**

```
PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

Digite `sair` ou `exit` para encerrar o chat.

## Estrutura do Projeto

```
├── docker-compose.yml      # Configuração do PostgreSQL com pgVector
├── requirements.txt         # Dependências Python
├── .env.example            # Template de variáveis de ambiente
├── .env                    # Variáveis de ambiente (não versionado)
├── document.pdf            # PDF para ingestão
├── src/
│   ├── ingest.py           # Script de ingestão do PDF
│   ├── search.py            # Funções de busca e geração de resposta
│   └── chat.py              # CLI para interação com usuário
└── README.md                # Este arquivo
```

## Configuração dos Modelos

### OpenAI

- **Embeddings**: `text-embedding-3-small` (configurável via `OPENAI_EMBEDDING_MODEL`)
- **LLM**: `gpt-4o-mini` (configurável via `OPENAI_LLM_MODEL`)

**Contratar créditos:** [https://platform.openai.com/account/billing](https://platform.openai.com/account/billing)

### Google Gemini

- **Embeddings**: `models/embedding-001` (configurável via `GOOGLE_EMBEDDING_MODEL`)
- **LLM**: `gemini-2.5-flash-lite` (configurável via `GOOGLE_LLM_MODEL`)

**Ver preços e planos:** [https://ai.google.dev/pricing](https://ai.google.dev/pricing)

## Solução de Problemas

### Erro de Quota/Créditos

Se você receber erros de quota (429), significa que sua conta não tem créditos suficientes:

**Para OpenAI:**
- Erro: `429 - You exceeded your current quota`
- Solução: Adicione créditos em [https://platform.openai.com/account/billing](https://platform.openai.com/account/billing)

**Para Google:**
- Erro: `429 - Quota exceeded for metric: free_tier_requests, limit: 0`
- Solução: Atualize para um plano pago em [https://ai.google.dev/pricing](https://ai.google.dev/pricing) ou aguarde a renovação da quota diária

O sistema tentará fazer fallback automático para o outro provider se disponível.

### Erro de conexão com o banco

Certifique-se de que o Docker está rodando e o container está ativo:

```bash
docker compose ps
```

Se o container não estiver rodando, inicie-o:

```bash
docker compose up -d
```

### Erro ao carregar PDF

Verifique se o arquivo `document.pdf` existe no diretório raiz ou ajuste o caminho em `PDF_PATH` no `.env`.

### Erro de API Key

Verifique se o arquivo `.env` existe e contém as chaves corretas. O arquivo `.env` não deve ser versionado (está no `.gitignore`).

## Funcionalidades

- ✅ Ingestão automática de PDFs
- ✅ Divisão inteligente em chunks com overlap
- ✅ Suporte a múltiplos providers (OpenAI e Google)
- ✅ Fallback automático entre providers
- ✅ Busca semântica vetorial
- ✅ Respostas baseadas apenas no contexto do PDF
- ✅ Tratamento de perguntas fora do contexto
- ✅ Mensagens de erro claras e informativas

## Desenvolvido por

Rogerio Morais

## Licença

Este projeto foi desenvolvido como parte do desafio do MBA Engenharia de Software com IA - Full Cycle.
