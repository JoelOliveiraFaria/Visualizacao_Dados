"""Sistema agêntico (LangGraph): do pedido em linguagem natural a uma figura auditada.

COMO LER ESTA PASTA (por esta ordem):

  1. pipeline.py        ponto de entrada: o comando e o que cada nó cumpre do enunciado
  2. graph.py           o grafo: liga os nós e decide o próximo passo (sem lógica de visualização)
  3. state.py           o "caderno" partilhado que os nós leem e escrevem

UM FICHEIRO POR PAPEL (a ordem em que correm no grafo):

  parser.py             interpreta o pedido numa especificação validada          (usa LLM)
  analyst.py            mede volume e cardinalidade dos dados                    (sem LLM)
  selector.py           escolhe a geometria: regras + LLM opcional               (LLM opcional)
  describer.py          nó describe: título e legenda a partir das estatísticas  (LLM opcional, tem fallback)
  generator.py          escreve/reescreve o código matplotlib                    (usa LLM)
  auditor.py            reprova código com geometria ou cor erradas              (sem LLM)
    color_auditor.py      regras de cor: contínuo vs categórico, arco-íris...
    judge.py              juiz LLM opcional para o que as regras não cobrem      (LLM opcional)
  executor.py           corre o código num subprocesso com timeout               (sem LLM)
  critic.py             um LLM com visão critica a imagem final                  (LLM opcional)

OUTROS:

  trends.py             estatística de tendências e associações (Parte II)       (sem LLM)
  simple_cycle.py       versão mínima do ciclo (gerar -> auditar cor -> executar), para aprender a ideia

Cada nó é criado por uma função `make_<papel>_node(...)` que recebe o LLM por argumento: assim os
testes usam um LLM falso e nunca chamam a rede.
"""
