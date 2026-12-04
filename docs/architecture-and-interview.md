# Arquitetura e perguntas de entrevista

## Componentes

- **Preparação de dados:** valida colunas, classes e duplicatas antes do split estratificado.
- **Classificação:** TF-IDF com n-gramas alimenta Dummy, Naive Bayes, Logistic Regression e Linear SVM. O Macro F1 é usado para comparar classes com o mesmo peso.
- **Busca:** TF-IDF recupera FAQs locais, retorna a fonte selecionada ou se abstém. FastEmbed com MiniLM multilíngue é uma alternativa experimental avaliada offline.
- **Geração:** a rota `POST /api/assistant` recebe a mensagem e até oito mensagens de contexto. O servidor busca trechos relevantes e envia pergunta, histórico e evidências ao Gemini. A chave fica no ambiente do backend.
- **Política de atendimento:** regras locais interrompem o fluxo generativo para urgências reconhecidas e respondem a pedidos de agendamento como simulação. Elas não confirmam uma consulta real.
- **API e interface:** FastAPI valida entradas, serve a interface e conecta navegador, recuperação local e provedor hospedado; MLflow registra experimentos de ML localmente.

## Decisões e limites

O baseline lexical é rápido, barato e fácil de entender. Embeddings foram incluídos como comparação, mas ficaram abaixo de TF-IDF no holdout sintético atual. Os conjuntos são pequenos e artificiais, por isso as métricas servem para verificar o pipeline e orientar estudo, não para prever desempenho real.

A simulação de agendamento não salva informações nem cria um compromisso. O encaminhamento de urgência usa regras demonstrativas e não faz triagem clínica. O RAG fornece contexto e fontes, mas não garante que toda resposta generativa esteja correta; por isso a interface identifica fontes e o prompt limita afirmações sobre a clínica.

## Perguntas prováveis

**Por que começar com TF-IDF e modelos lineares?**

Queria estabelecer um baseline simples e reproduzível antes de aumentar a complexidade. Assim posso verificar os dados e comparar modelos com custo baixo.

**Por que Macro F1?**

Ele calcula o F1 de cada classe e tira a média simples. Isso impede que uma classe mais frequente esconda resultados fracos nas outras.

**O que você concluiu da comparação com embeddings?**

No holdout sintético de dez perguntas, TF-IDF teve Recall@1 de 0,875 e embeddings tiveram 0,625. Mantive TF-IDF como padrão neste projeto. A amostra é pequena demais para concluir que TF-IDF sempre será melhor.

**O classificador está pronto para conversas reais?**

Não. Há 96 exemplos sintéticos e apenas 15 no teste. Eu precisaria de dados representativos, uma divisão independente maior e análise de erros antes de fazer essa afirmação.

**Como você avaliaria uma nova versão?**

Eu ampliaria os exemplos revisados por pessoas, manteria um conjunto de teste separado e compararia Macro F1, resultados por classe e matriz de confusão. Para a busca, acompanharia Recall@k, MRR e abstinência.

**Como trata uma pergunta sem resposta cadastrada?**

A busca não envia evidências quando a pontuação fica abaixo do limiar. A instrução do sistema orienta o Gemini a dizer que a informação específica da clínica não está disponível, em vez de inventar horário ou preço.

**Onde o modelo roda?**

O modelo é servido pelo provedor. O navegador chama nossa API; o backend faz a chamada ao Gemini usando uma chave de servidor. Assim, o cliente não instala o modelo e não recebe a chave.

**O que acontece se a API do modelo falhar?**

A API converte indisponibilidade, limite de uso, credencial recusada e timeout em mensagens controladas. O histórico é mantido apenas na sessão do navegador e enviado ao backend a cada turno; não há banco de conversas.

**O que faria antes de usar em uma clínica?**

Substituiria os dados sintéticos por dados autorizados e revisados, validaria segurança e privacidade com especialistas, mediria erros de urgência e integraria sistemas reais somente com controles apropriados.

**Qual resultado você pode afirmar hoje?**

Somente os resultados reproduzidos neste conjunto sintético pequeno. Eles verificam a execução do pipeline, não a qualidade em uso real.
