# Segurança

## Controles incluídos

- A chave do Gemini é lida somente pelo backend, via variável de ambiente ou `.env` local ignorado pelo Git.
- A interface nunca recebe a chave; o status público mostra apenas provedor, modelo e se a integração está configurada.
- Entradas têm limites por campo; o chat aceita até oito turnos e limita o histórico total a 6.000 caracteres.
- O corpo HTTP tem limite de 32 KiB, inclusive para requisições em blocos sem `Content-Length`; o middleware interrompe a leitura ao ultrapassar o limite. O host/reverse proxy também deve impor limites de tamanho e tempo de leitura.
- O chat tem limite em memória de 10 solicitações por minuto por endereço e 60 por minuto no processo, configuráveis pelas variáveis `ASSISTANT_RATE_LIMIT_PER_MINUTE` e `ASSISTANT_GLOBAL_RATE_LIMIT_PER_MINUTE`.
- Respostas da API não são armazenadas em cache; erros de validação não repetem a mensagem enviada; o aplicativo não grava o conteúdo das conversas em logs ou banco de dados.
- A API envia CSP, `X-Content-Type-Options`, `X-Frame-Options`, política de referência e permissões. `APP_ENV=production` oculta a documentação OpenAPI e ativa HSTS.
- Dependabot verifica semanalmente atualizações do Python e GitHub Actions; CI tem permissão somente de leitura.

## Limites restantes

O limitador fica na memória de cada processo e usa o endereço visto pela aplicação. Reiniciar o serviço zera os contadores; múltiplas instâncias não compartilham estado. Para uso público contínuo, configure limites no provedor de hospedagem, gateway ou WAF e monitore a cota da API do Gemini.

A chave do modelo é um segredo de servidor, mas não autentica visitantes. O site de demonstração continua aberto; não envie dados pessoais ou sensíveis. As instruções do modelo e a recuperação de contexto reduzem erros e prompt injection, mas não garantem respostas corretas. O conjunto veterinário é fictício e não deve orientar decisões clínicas.

Leia também o [guia de execução](guia-local-ide.md) para configurar a chave sem colocá-la no navegador ou no Git.
