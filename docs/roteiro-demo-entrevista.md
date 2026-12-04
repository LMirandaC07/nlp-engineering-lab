# Roteiro de demonstração para entrevista

Apresentação de cerca de cinco minutos. Use a interface local; as respostas e os dados são demonstrações sintéticas.

## Abertura

> Este projeto é um laboratório de Processamento de Linguagem Natural em português. Ele compara modelos de classificação, recupera respostas de uma pequena base local e usa regras explícitas para encaminhar pedidos. Não é um sistema clínico e não marca consultas reais.

## Demonstração

1. No **Assistente**, pergunte sobre os horários. Mostre a resposta com a fonte `horarios-gerais`.
2. Peça para agendar uma consulta. Mostre que a tela identifica a ação como simulação.
3. Pergunte sobre dificuldade para respirar. Mostre o encaminhamento local de urgência.
4. Pergunte sobre a capital da Mongólia. Mostre a abstinência por falta de informação na base.
5. No **Classificador**, envie “Quero marcar uma consulta para meu cachorro”. Mostre a intenção `agendamento` e explique que os scores do SVM são margens, não probabilidades calibradas.

## Arquitetura em uma frase

> A API FastAPI expõe o classificador e o fluxo local; TF-IDF compara a pergunta com as FAQs, e regras explícitas escolhem busca, simulação ou encaminhamento.

## Perguntas prováveis

**Por que TF-IDF?**

> É um baseline simples, rápido e fácil de inspecionar. Comparei seu resultado com embeddings para medir se a alternativa ajudava neste conjunto.

**O que os resultados mostram?**

> No holdout sintético atual, TF-IDF teve Recall@1 de 0,875 e embeddings de 0,625. O conjunto é pequeno demais para afirmar que isso se repetiria em outros dados.

**Por que o Macro F1 do SVM é baixo?**

> O teste tem apenas 15 mensagens. O SVM foi escolhido pela validação, mas teve Macro F1 de 0,296 no teste. Essa diferença mostra a instabilidade do conjunto e que não devo alegar generalização.

**Como lida com perguntas sem resposta?**

> A busca retorna abstinência quando não encontra evidência acima do limiar, em vez de inventar uma resposta.

**O que faria antes de usar com pessoas?**

> Coletaria dados representativos com autorização, criaria uma avaliação independente, revisaria segurança e privacidade com especialistas e mediria erros por tipo de intenção.

## Antes da entrevista

- Inicie a API e confirme que a tela mostra **API conectada**.
- Não use dados pessoais; os cenários sintéticos já demonstram os fluxos principais.
- Apoie suas respostas em resultados e artefatos do repositório, deixando claros os limites do protótipo.
