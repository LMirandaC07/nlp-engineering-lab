# Resumo do projeto — NLP Engineering Lab

Laboratório local de NLP e Machine Learning em português. O domínio veterinário é fictício: não há atendimento profissional, diagnóstico ou agendamento real.

## O que foi construído

- Classificador de intenções com TF-IDF e comparação de quatro modelos.
- Base sintética validada, métricas e análise de erros.
- Busca local de FAQs com fonte citada e abstinência quando não encontra informação suficiente.
- Comparação experimental entre TF-IDF e embeddings multilíngues.
- Fluxo determinístico para busca, simulação de agendamento e encaminhamento de urgência.
- API FastAPI, interface local e registro opcional de experimentos com MLflow.

## Resultados e limites

O classificador foi escolhido pela validação; sua pontuação no teste pequeno foi inferior à do Naive Bayes. A busca TF-IDF superou embeddings no holdout sintético atual. Esses resultados são instáveis e não provam desempenho em dados reais.

O agendamento é apenas uma simulação. O encaminhamento de urgência não avalia o estado de um animal. As respostas refletem somente o conteúdo de uma base demonstrativa curta.

## Como executar

Na raiz do projeto:

```powershell
python -m nlp_lab.eval_retrieval
python -m nlp_lab.eval_agent
pytest -q
uvicorn nlp_lab.api:app --reload
```

Abra `http://127.0.0.1:8000/`. Consulte o [guia local](guia-local-ide.md), a [arquitetura](architecture-and-interview.md) e o [relatório técnico](technical-report.md).
