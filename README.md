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

### Publicar no Render

O arquivo `render.yaml` configura um Web Service Docker no plano gratuito, a rota de health check e o deploy automático depois que o CI passar. Para criar o serviço, conecte este repositório ao Render como um Blueprint e defina `GEMINI_API_KEY` nos segredos do serviço. A chave nunca deve ser colocada no repositório nem no frontend. O deploy só fica público depois de conectar a conta e cadastrar esse segredo.

No plano gratuito, o serviço pode levar cerca de um minuto para acordar depois de 15 minutos sem tráfego. Consulte os [limites atuais do Render](https://render.com/docs/free). A cota do Gemini é independente e depende da conta e do modelo.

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
