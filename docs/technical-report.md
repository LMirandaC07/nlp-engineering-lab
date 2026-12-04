# Relatório técnico

## Protocolo

O treinamento usa seed 42, remove duplicatas normalizadas, cria divisões estratificadas de treino, validação e teste, e ajusta TF-IDF dentro do pipeline. O conjunto tem 96 exemplos, então cada divisão é pequena e as métricas têm alta incerteza.

## Classificação

Na execução registrada, o Linear SVM foi selecionado pela validação (Macro F1 0,650). No teste de 15 mensagens, obteve Macro F1 0,296. Naive Bayes obteve 0,404 no mesmo teste. A diferença ilustra a instabilidade do split pequeno; não escolhi novamente com base no teste. Os resultados detalhados estão em `artifacts/comparison.csv` e `artifacts/metrics.json`.

## Busca de FAQs

O conjunto de desenvolvimento tem seis consultas e o holdout sintético tem dez, incluindo duas fora do domínio. No holdout, TF-IDF obteve acurácia de caso 0,90, Recall@1 0,875, Recall@3 1,00, MRR@3 0,9375 e acurácia de abstinência 1,00. FastEmbed/MiniLM obteve 0,70, 0,625, 0,875, 0,729 e 1,00, respectivamente. Os detalhes estão em `artifacts/retrieval_metrics.json` e `artifacts/retrieval_holdout_embeddings.json`.

## Fluxo local

O avaliador determinístico cobre sete exemplos sintéticos. Os resultados observados estão em `artifacts/agent_metrics.json`; esses casos foram consultados durante o desenvolvimento e não formam um teste independente. A latência é somente local.

## Limitações e próximo protocolo

Nenhuma métrica atual demonstra generalização para conversas reais. O próximo passo de avaliação é criar exemplos mais diversos revisados por pessoas, manter o teste separado dos ajustes, avaliar por classe e medir os erros de urgência individualmente.
