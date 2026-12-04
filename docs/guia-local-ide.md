# Guia local — abrir, executar e estudar

## VS Code no Windows

1. Abra a pasta que contém `pyproject.toml` e `src/`.
2. Selecione o interpretador `.venv\Scripts\python.exe`.
3. Use **Terminal → Run Task** e escolha instalar dependências, treinar modelos, avaliar recuperação, avaliar o agente, executar testes ou iniciar a API.
4. Abra `http://127.0.0.1:8000/` para usar a interface e `/docs` para explorar a API.

Para configurar em outro computador:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
python -m nlp_lab.train
uvicorn nlp_lab.api:app --reload
```

Coloque sua chave em `GEMINI_API_KEY` no `.env`. O `.env` é ignorado pelo Git. Em hospedagem, cadastre a chave como segredo do backend. Não cole a chave no navegador nem em arquivos versionados. O endpoint `/api/assistant/status` mostra se a integração está configurada.

## Teste rápido pela interface

1. Pergunte “Quais são os horários da clínica?”. Com a chave configurada, a resposta do Gemini deve citar `horarios-gerais` e avisar que a base não contém expediente real.
2. Pergunte “Quero agendar uma consulta”. A interface deve informar que nenhuma consulta foi marcada.
3. Pergunte sobre dificuldade para respirar. O fluxo deve encaminhar para atendimento veterinário de urgência.
4. Pergunte “Qual é a capital da Mongólia?”. O Gemini pode responder a pergunta geral, mas não deve inventar informações específicas da clínica quando a busca não encontrar fontes.
5. No **Classificador**, envie “Quero marcar uma consulta para meu cachorro”. A previsão esperada é `agendamento`.

## Reproduzir e estudar

1. Leia o [Data Card](data-card.md) e confira por que os exemplos são sintéticos.
2. Rode `python -m nlp_lab.train` e compare `artifacts/comparison.csv` com `artifacts/metrics.json`.
3. Rode `python -m nlp_lab.eval_retrieval` e examine os rankings em `artifacts/retrieval_metrics.json`.
4. Rode `python -m nlp_lab.eval_agent` e examine as decisões em `artifacts/agent_metrics.json`.
5. Faça uma alteração pequena, como acrescentar uma consulta de avaliação, e compare o resultado.

Diferencie o que foi implementado, o que foi executado e o que ainda é uma possibilidade. Veja o [roteiro de demonstração](roteiro-demo-entrevista.md) para praticar a apresentação.
