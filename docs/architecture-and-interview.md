# Arquitetura e perguntas de entrevista

## Componentes

- **Preparação de dados:** valida colunas, classes e duplicatas antes do split estratificado.
- **Classificação:** TF-IDF com n-gramas alimenta Dummy, Naive Bayes, Logistic Regression e Linear SVM. O Macro F1 é usado para comparar classes com o mesmo peso.
- **Busca:** TF-IDF recupera FAQs locais, retorna a fonte selecionada ou se abstém. FastEmbed com MiniLM multilíngue é uma alternativa experimental avaliada offline.
- **Fluxo de atendimento:** regras locais selecionam busca, simulação de agendamento ou encaminhamento de urgência. As decisões podem ser inspecionadas sem depender de um serviço externo.
- **API e interface:** FastAPI valida entradas e serve a interface estática; MLflow registra experimentos localmente.

## Decisões e limites

O baseline lexical é rápido, barato e fácil de entender. Embeddings foram incluídos como comparação, mas ficaram abaixo de TF-IDF no holdout sintético atual. Os conjuntos são pequenos e artificiais, por isso as métricas servem para verificar o pipeline e orientar estudo, não para prever desempenho real.

A simulação de agendamento não salva informações nem cria um compromisso. O encaminhamento de urgência não faz triagem clínica. As respostas vêm de uma base demonstrativa curta.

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

A busca se abstém quando a pontuação fica abaixo do limiar e informa que não encontrou informação suficiente, em vez de inventar conteúdo.

**O que faria antes de usar em uma clínica?**

Substituiria os dados sintéticos por dados autorizados e revisados, validaria segurança e privacidade com especialistas, mediria erros de urgência e integraria sistemas reais somente com controles apropriados.

**Qual resultado você pode afirmar hoje?**

Somente os resultados reproduzidos neste conjunto sintético pequeno. Eles verificam a execução do pipeline, não a qualidade em uso real.
