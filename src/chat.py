from search import search_prompt

def main():
    print("=" * 60)
    print("Sistema de Busca Semântica - Chat CLI")
    print("=" * 60)
    print("Digite 'sair' ou 'exit' para encerrar o chat.\n")
    
    while True:
        try:
            # Solicitar pergunta do usuário
            pergunta = input("PERGUNTA: ").strip()
            
            # Verificar se deseja sair
            if pergunta.lower() in ['sair', 'exit', 'quit']:
                print("\nEncerrando chat. Até logo!")
                break
            
            # Verificar se a pergunta não está vazia
            if not pergunta:
                print("Por favor, digite uma pergunta válida.\n")
                continue
            
            # Buscar e gerar resposta
            print("\nProcessando...")
            resposta = search_prompt(pergunta)
            
            # Exibir resposta
            print(f"\nRESPOSTA: {resposta}\n")
            print("-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nEncerrando chat. Até logo!")
            break
        except Exception as e:
            print(f"\nErro: {str(e)}\n")
            print("-" * 60 + "\n")

if __name__ == "__main__":
    main()