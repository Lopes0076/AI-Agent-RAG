# AA_Project
AA_Project 25/26


Melhoria da integração com a ferramenta Tavily

Problema identificado

Durante os testes à integração do modelo Llama 3.1 com a ferramenta Tavily, verificou-se que o modelo apresentava dificuldades na geração dos argumentos necessários à execução da ferramenta.

O modelo enviava parâmetros opcionais com tipos de dados incorretos, nomeadamente valores como "None" em formato de string, em vez dos tipos esperados pela ferramenta. Este comportamento provocava erros de validação e impedia a realização da pesquisa na Internet.

Verificou-se também que, perante estes erros, o modelo podia gerar respostas com informações e fontes não verificadas.

Solução implementada:

Para ultrapassar esta limitação, foi criada uma ferramenta personalizada denominada web_search, utilizando o decorador @tool do LangChain.

Esta ferramenta funciona como um intermediário (wrapper) entre o LLM e a ferramenta Tavily, expondo ao modelo apenas o parâmetro obrigatório query. Os restantes parâmetros são geridos diretamente pelo código, reduzindo a complexidade da chamada à ferramenta.

Resultados obtidos

Após a implementação desta alteração, os testes realizados confirmaram:

A eliminação dos erros de validação anteriormente identificados;

A execução bem-sucedida da pesquisa através da API Tavily;

A recuperação de resultados e respetivos endereços URL;

A integração dos resultados na resposta final do agente.

Limitações atuais

Apesar da melhoria na execução da ferramenta, o modelo ainda pode interpretar incorretamente os resultados obtidos, nomeadamente quanto à atualidade das informações e à associação entre as afirmações e as respetivas fontes.

Estas limitações deverão ser mitigadas através do aperfeiçoamento da System Prompt e da configuração dos parâmetros de pesquisa.