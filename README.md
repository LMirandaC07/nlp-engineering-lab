# NLP Engineering Lab

Aplicação demonstrativa de NLP e IA generativa em português. O site é servido por uma API FastAPI; o backend pode rodar localmente durante o desenvolvimento ou em um servidor hospedado. As mensagens do chat são enviadas pelo backend ao Gemini, e o navegador nunca recebe a chave da API. A resposta usa trechos recuperados de uma base local de conhecimento (RAG).

## O que o projeto demonstra

- Classificação de intenções com TF-IDF, comparação de modelos e métricas por classe.
- Recuperação de conhecimento com fontes e avaliação offline.
- Chat com Gemini no backend, histórico curto de conversa e recuperação de contexto local.
- Regras determinísticas para encaminhamento demonstrativo de urgência e simulação de agendamento.
- API FastAPI, interface web, tratamento de erros e configuração por variáveis de ambiente.
- Experimentos locais de classificação e recuperação registrados com MLflow.

O conteúdo da clínica é sintético. A aplicação não faz diagnóstico, não substitui atendimento profissional e não agenda consultas reais.

## Rodar para desenvolvimento no Windows

Requer Python 3.11 ou superior e uma chave Gemini configurada somente no backend.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Abra `.env` e coloque sua chave em `GEMINI_API_KEY`. Não compartilhe esse arquivo nem o envie ao GitHub. Depois:

```powershell
python -m nlp_lab.train
uvicorn nlp_lab.api:app --reload
```

Abra `http://127.0.0.1:8000/`. Mesmo nesse modo, a inferência do Gemini acontece no backend e usa internet; não baixa nem executa o modelo no navegador.

## Arquitetura para publicar o site

```text
Navegador → site estático servido pela API
          → POST /api/assistant (mensagem + histórico curto)
          → guardrails locais e busca TF-IDF na base
          → Gemini API chamada pelo backend
          → resposta + fontes → navegador
```

Para oferecer o site publicamente, publique o container FastAPI em um host e configure `GEMINI_API_KEY` como segredo/variável de ambiente desse serviço. Não coloque a chave em `frontend/`, no JavaScript, no HTML nem no repositório. `GEMINI_MODEL` e `GEMINI_TIMEOUT_SECONDS` são opcionais. O endpoint `/health` informa se a IA está configurada sem expor a credencial.

O repositório fica pronto para essa arquitetura, mas isso não significa que já exista um deploy público: ainda é preciso escolher/conectar uma hospedagem e cadastrar nela o segredo. A cota gratuita do provedor e os limites do host podem variar.

Consulte [os controles e limites de segurança](docs/security.md), inclusive a configuração de rate limit e as proteções necessárias na hospedagem.

## Machine Learning e avaliação

```powershell
python -m nlp_lab.train
python -m nlp_lab.eval_retrieval
python -m nlp_lab.eval_agent
pytest
```

O conjunto do classificador tem 96 exemplos sintéticos; seu resultado de teste não representa desempenho em produção. Os testes offline cobrem a lógica local. A qualidade das respostas generativas precisa de avaliações próprias e revisão humana antes de qualquer uso real.

Veja [arquitetura e perguntas de entrevista](docs/architecture-and-interview.md), [guia local](docs/guia-local-ide.md), [relatório técnico](docs/technical-report.md) e [roteiro de demonstração](docs/roteiro-demo-entrevista.md).

Licença MIT — consulte [LICENSE](LICENSE).
