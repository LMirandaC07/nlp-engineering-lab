# NLP Engineering Lab

Laboratório local de **Processamento de Linguagem Natural e Machine Learning**, com interface em português. O projeto combina classificação de intenções, busca de FAQs, regras explícitas de atendimento, avaliação e API. As mensagens e respostas veterinárias são sintéticas e servem apenas para demonstração.

## Funcionalidades

- Validação e limpeza de um conjunto sintético com 96 mensagens e oito intenções.
- Comparação de Dummy, Naive Bayes, Logistic Regression e Linear SVM com TF-IDF.
- Métricas de classificação, matriz de confusão e exemplos de erro; treinamento reproduzível com seed fixa.
- Rastreamento local opcional dos experimentos com MLflow.
- API FastAPI com endpoints de classificação, busca e fluxo local de atendimento.
- Busca de FAQs por TF-IDF, com identificação da fonte e abstinência quando não há evidência suficiente.
- Comparação experimental da busca TF-IDF com embeddings multilíngues FastEmbed/ONNX.
- Avaliação offline da classificação, busca e roteamento local.
- Interface web servida pelo próprio FastAPI; não precisa de Node.js.

## Executar no Windows

Requer Python 3.11 ou superior.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m nlp_lab.train
python -m nlp_lab.eval_retrieval
python -m nlp_lab.eval_agent
pytest
uvicorn nlp_lab.api:app --reload
```

Abra `http://127.0.0.1:8000/` para usar a interface ou `http://127.0.0.1:8000/docs` para explorar a API.

O VS Code possui tarefas de instalação, treinamento, avaliação e inicialização da API. Consulte o [guia local](docs/guia-local-ide.md) para configurar o editor e repetir a demonstração.

## Arquitetura

```text
CSV sintético → validação e deduplicação → split estratificado
              → TF-IDF + classificadores → métricas, MLflow e artefatos → FastAPI /predict

Pergunta → regras locais → FAQ TF-IDF com fonte
                         → simulação de agendamento
                         → encaminhamento de urgência
```

Veja [arquitetura e perguntas de entrevista](docs/architecture-and-interview.md), o [relatório técnico](docs/technical-report.md) e o [roteiro de demonstração](docs/roteiro-demo-entrevista.md).

## Resultados e limites

No teste de 15 mensagens, o Linear SVM obteve Macro F1 de 0,296; foi selecionado usando validação, onde obteve 0,650. Naive Bayes obteve 0,404 no teste. O conjunto é muito pequeno, sintético e instável; esses números não demonstram generalização.

No holdout sintético de dez consultas, TF-IDF obteve Recall@1 de 0,875 e acurácia de abstinência de 1,00. FastEmbed/MiniLM obteve 0,625 e 1,00, respectivamente. TF-IDF permanece como padrão neste protótipo; essa comparação pequena não estabelece superioridade geral.

O agente local encaminha urgências, busca uma resposta cadastrada ou simula um pedido de agendamento. Ele não diagnostica, não recomenda tratamento e não marca consultas reais. Consulte os detalhes em `artifacts/` e os limites no [resumo do projeto](docs/resumo-do-projeto.md).

## Segurança e dados

Não inclua dados pessoais. O projeto funciona localmente sem credenciais e não envia mensagens a serviços externos. Os dados de demonstração são fictícios.

Licença MIT — consulte [LICENSE](LICENSE).
