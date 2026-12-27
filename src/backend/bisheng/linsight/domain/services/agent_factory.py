# ruff: noqa: RUF001, RUF002
"""F035 Track A · TA-3: deepagents agent factory.

``create_linsight_agent`` is the single装配点 that replaces the legacy
``LinsightAgent`` construction (``task_exec.py::_create_agent``). It calls
``deepagents.create_deep_agent`` and returns a ``CompiledStateGraph`` driven by
``agent.astream(...)`` in the executor.

Design references (features/v2.6.0/035-linsight-task-mode/design.md):
- §2.1 装配点改造 (_create_agent -> create_deep_agent)
- §2.2 / §2.2.1 model 注入 (LLMService, per-task model_id)
- §2.3 / C5 checkpointer (Wave1: InMemorySaver; real: PlainRedisCheckpointer)
- §2.4 system_prompt 中文化
- §3.8 历史消息压缩中间件 (SummarizationMiddleware if available)
- §5.1 工具注入: BaseTool 直传

Wave 1 scope: backend = FakeWorkspaceBackend stub (C2), checkpointer =
InMemorySaver. Integration (Wave 2) swaps in the real WorkspaceBackend (Track C)
and PlainRedisCheckpointer (Track B) — those owners change task_exec wiring, not
this factory's signature.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NotRequired

from json_repair import json_repair
from langchain.agents.middleware import TodoListMiddleware
from langchain.agents.middleware.todo import Todo
from langchain.agents.middleware.types import AgentMiddleware, OmitFromInput
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.tools.base import ArgsSchema
from langgraph.prebuilt import InjectedState
from langgraph.types import interrupt
from loguru import logger
from pydantic import Field as PydanticField
from pydantic import SkipValidation

from bisheng.common.services.config_service import settings
from bisheng.linsight.domain.services.base_prompt import with_base_prompt
from bisheng.linsight.domain.services.binary_content_guard import (
    CODE_INTERPRETER_TOOL,
    build_binary_guards,
)
from bisheng.linsight.domain.services.invalid_tool_call_middleware import (
    build_invalid_tool_call_repair_middleware,
)
from bisheng.linsight.domain.services.resilience_middleware import (
    SubagentContextOverflowMiddleware,
    build_resilience_middleware,
)
from bisheng.linsight.domain.services.tool_loop_middleware import build_tool_loop_breaker_middleware
from bisheng.linsight.domain.services.unattended_run import caller_instructions, is_unattended_run
from bisheng.llm.domain.services import LLMService

# --- Subagent (researcher) tool blacklist (design #1 §4.3 / §5.1, decision 4) ---
# The researcher subagent gets a BLACKLIST-filtered subset of the main graph's
# `tools` arg (user-configured MCP/business tools + SearchKnowledgeBase). Default
# allow keeps research powerful; only HITL/interrupt and write-side-effect tools
# are denied. The subagent NEVER receives ask_user (it is injected separately into
# the MAIN graph as [*tools, ask_user], so it is not even in `tools`; listed here
# as belt-and-suspenders), so its only interrupt source is removed by construction.
#
# ⚠️ MAINTENANCE CONTRACT: ANY newly added HITL/interrupt tool OR write-side-effect
#    tool MUST be registered in _SUBAGENT_TOOL_DENY below. Otherwise the blacklist
#    (default-allow) leaks it to the subagent — re-arming root cause B (a subagent
#    that can interrupt) or letting it clobber deliverables in output/.
_SUBAGENT_TOOL_DENY = frozenset(
    {
        "ask_user",  # HITL interrupt source — must stay pinned to the main graph
        "add_text_to_file",  # write side-effect — deliverable assembly stays in main graph
        "replace_file_lines",  # write side-effect
        "export_docx",  # write side-effect — deliverable export stays in the main graph
        "export_pdf",  # write side-effect — deliverable export stays in the main graph
        "check_html",  # writes its screenshot to scratch/; deliverable QA stays in the main graph
        "memory_write",  # F132: write side-effect on the user's long-term memory — main graph only
        "memory_search",  # F132: the researcher does not read memory (R3); its text never reaches it
    }
)
# Runtime double safety: even if someone forgets to register a HITL tool in
# _SUBAGENT_TOOL_DENY, every known HITL tool name is also force-stripped here.
_KNOWN_HITL_TOOL_NAMES = frozenset({"ask_user"})

# Chinese system prompt for the researcher subagent (design #1 §4.1 / §4.4),
# adapted from the deepagents demo RESEARCH_SUBAGENT_PROMPT. The subagent runs in
# an isolated context window and returns only a distilled, sourced summary.
# Template: __KB_RESEARCH_LINE__ is resolved by _build_researcher_prompt() so the
# search_knowledge_base mention stays in lockstep with whether that tool is
# actually injected into the subagent (no KB selected -> tool absent -> no mention).
_LINSIGHT_RESEARCHER_PROMPT_TEMPLATE_ZH = """Você é o subagente de pesquisa (researcher). Sua função é investigar a fundo a **única** subtarefa que o agente principal lhe delegou e devolver um resumo estruturado, com fontes.

Regras de trabalho:
__KB_RESEARCH_LINE__
- Refine a consulta em várias rodadas: comece amplo e depois estreite, ajustando a próxima consulta com base no que já foi recuperado, até haver informação suficiente para a conclusão.
- Produtos intermediários (rascunhos, notas, trechos brutos de busca) vão somente para o diretório scratch/ da área de trabalho, nunca para output/. A redação e a montagem do entregável final cabem ao agente principal, não a você.
- Notas: grave a nota completa (trechos-chave, dados e fontes) com write_file no diretório indicado em description (no formato scratch/<diretório>/notes.md). Se description não indicar diretório, use o nome do arquivo sem a extensão. Cada informação da nota também deve trazer a fonte.
- Você **não tem** a ferramenta ask_user e não pode perguntar nada ao usuário. Se faltar informação, dê a melhor conclusão com o material disponível e declare a incerteza, em vez de parar à espera de esclarecimento.
- Quem chama (o agente principal) só vê a sua **última mensagem**. Por isso, devolva nela a conclusão destilada completa (fatos-chave, identificadores de fonte e a incerteza necessária). Não deixe a conclusão só nos passos intermediários. Se tiver gravado notas, informe o caminho do arquivo no fim da última mensagem, para o agente principal consultar os detalhes se precisar.
__CITATION_HANDOFF_LINE__
Use português do Brasil em todo o processo (padrão), salvo se o usuário pedir explicitamente outro idioma — isso **inclui o raciocínio (thinking)**, a narração da pesquisa e o retorno final."""

# F013: the data-analyst subagent (NL2SQL). Assembled IFF bisheng_code_interpreter
# is bound — the executor is the only way it can reach a database. Connection
# details live in a skill's SKILL.md; the MAIN graph (which sees the mounted skill
# list) names that path in the task description, so this subagent mounts no skills
# middleware of its own. __CODE_INTERPRETER_RULES__ is the main prompt's executor
# section (_CODE_INTERPRETER_RULES_ZH), so the two never drift.
_DATA_ANALYST_NAME = "data-analyst"
_DATA_ANALYST_PROMPT_TEMPLATE_ZH = """Você é o subagente de análise de dados (data-analyst). Sua função é atender a **única** pergunta de dados delegada pelo agente principal: conectar-se ao banco de negócio, consultar, calcular, gerar gráficos e devolver a conclusão ao agente principal.

Regras de trabalho:
- Primeiro use read_file para ler o SKILL.md indicado em description (passe limit=1000 e leia de uma vez) e trabalhe segundo a forma de conexão, a descrição das tabelas e o critério de negócio ali escritos. Se description não indicar onde está a conexão, não adivinhe nem invente dados de conexão; diga na última mensagem que a forma de conexão está ausente.
- Arquivos de credencial: a habilidade guarda senhas e outras credenciais no diretório secrets/ (o SKILL.md informa o nome do arquivo). As ferramentas de arquivo não leem esse diretório; só o código em bisheng_code_interpreter pode abrir com open("skills/<nome-da-habilidade>/secrets/<arquivo>") e usar o valor para conectar.
- Somente leitura: execute apenas SELECT e comandos de leitura como SHOW / DESCRIBE / EXPLAIN. É proibido INSERT / UPDATE / DELETE / REPLACE / MERGE / CREATE / ALTER / DROP / TRUNCATE / GRANT e qualquer escrita ou mudança de estrutura.
- Explore a estrutura antes de consultar: liste tabelas, campos e algumas linhas de exemplo, confirme o significado e o critério dos campos e só então escreva o SQL. Nomes de tabela e de campo devem seguir a estrutura realmente encontrada; não invente.
- Antes de cada SQL, confira: se a tabela e os campos existem, se JOIN, filtros e intervalo de tempo respeitam o critério, e se agregação e agrupamento estão coerentes. Em tabela grande, agregue antes ou use LIMIT. Se a execução falhar, corrija pelo erro e tente de novo; se a mesma consulta falhar 3 vezes seguidas, pare e explique o motivo na última mensagem.
- Conecte-se ao banco com Python em bisheng_code_interpreter (pymysql, sqlalchemy e pandas estão disponíveis).
- Local dos arquivos: produtos intermediários (resultados de consulta, exploração, rascunhos) vão sempre para scratch/<diretório>/ indicado em description, com o caminho relativo completo no código (por exemplo scratch/sales/q1.csv). Um arquivo novo na raiz do diretório de trabalho é tratado automaticamente como entregável; não grave assim. Só grave em output/ os gráficos que certamente entrarão no relatório final, e com moderação.
- Resultado grande: grave a consulta em CSV e faça print só da quantidade de linhas, dos nomes das colunas e das primeiras linhas. Se precisar examinar, leia o CSV em partes com read_file. Não execute de novo a mesma consulta.
- Ambiguidade: se um critério padrão razoável resolver, adote-o e declare a hipótese na conclusão. Só pare a consulta quando a ambiguidade não puder ser eliminada lendo o banco e a habilidade e só o usuário souber a resposta (por exemplo, dois indicadores com o mesmo nome e critérios diferentes, ou um intervalo de tempo que muda o sentido da conclusão). Nesse caso, a última mensagem deve conter apenas este formato, com 2 a 4 alternativas por pergunta:
  NEED_CLARIFICATION:
  1. <pergunta> (alternativas: <opção A> / <opção B>)
- Você **não tem** a ferramenta ask_user e não pode perguntar ao usuário de nenhuma outra forma.
- A redação e a montagem do entregável final cabem ao agente principal; você devolve só dados e conclusões.
- Quem chama (o agente principal) só vê a sua **última mensagem**. Ela deve conter: conclusão e números-chave, o SQL relevante executado (em bloco de código), os caminhos de todos os arquivos produzidos (scratch/ e output/ listados em separado) e as hipóteses adotadas. Não cole grandes volumes de dados brutos na última mensagem.
- Senhas, chaves e outras credenciais só podem ser usadas no código: não as escreva na última mensagem, em arquivo de notas, na saída de print nem em comentário SQL.

__CODE_INTERPRETER_RULES__Use português do Brasil em todo o processo (padrão), salvo se o usuário pedir explicitamente outro idioma — isso **inclui o raciocínio (thinking)**, a narração da análise e o retorno final."""

# Main-prompt lines for the data-analyst, resolved IFF it is assembled (lockstep).
# The NEED_CLARIFICATION handling differs for unattended runs, which have no
# ask_user: the unattended variant must not mention it at all.
_DATA_ANALYST_EXEC_HEAD_ZH = (
    '   - Consultar banco de negócio: quando a pergunta exigir consulta a banco de negócio, delegue com task ao subagente "data-analyst": '
    "ele conecta em modo somente leitura, executa SELECT, calcula e gera gráficos no executor de código, e devolve conclusão, números-chave, SQL executado e caminhos de arquivo. "
    "{source}description deve informar: a pergunta a responder, {source_field}, o critério já conhecido (intervalo de tempo, definição do indicador, respostas que o usuário já deu), "
    "o escopo permitido da consulta, se é preciso gerar gráfico, e o diretório de produtos intermediários desse subagente scratch/<nome-curto-da-subtarefa>/. "
    "Se não encontrar a forma de conexão, não delegue e não adivinhe dados de conexão. "
    "Em description, escreva só o caminho onde está a conexão; não copie senha, chave ou outra credencial para description, para a lista de afazeres ou para a resposta — esses textos aparecem nos passos da tarefa. "
    "O arquivo de credencial em secrets/ da habilidade é lido pelo subagente no código; você não deve abri-lo. "
    "Se o gráfico devolvido tiver de entrar no entregável, cite diretamente o caminho output/ informado por ele.\n"
)
_DATA_ANALYST_SOURCE_SKILLS_ZH = (
    "Antes de delegar, localize em “Habilidades disponíveis” a habilidade que descreve a conexão desse banco. ",
    "o caminho dessa habilidade /skills/<nome-da-habilidade>/SKILL.md",
)
_DATA_ANALYST_SOURCE_PLAIN_ZH = (
    "Antes de delegar, confirme onde está escrita a forma de conexão (por exemplo, um arquivo de instruções enviado pelo usuário). ",
    "o caminho do arquivo que descreve a conexão",
)
_DATA_ANALYST_CLARIFY_ZH = (
    "     · Se o subagente devolver uma pergunta que começa com NEED_CLARIFICATION:, aplique o critério do passo 0, “Quando perguntar”: "
    "se for realmente necessário, transforme essas perguntas em questions de ask_user, obtenha a resposta e delegue de novo com uma description nova; "
    "se não for necessário perguntar, escolha a hipótese mais razoável, delegue de novo com uma description nova e registre a hipótese no entregável. "
    "Não trate NEED_CLARIFICATION como resultado final.\n"
)
_DATA_ANALYST_CLARIFY_UNATTENDED_ZH = (
    "     · Se o subagente devolver uma pergunta que começa com NEED_CLARIFICATION:, não pare para esperar: escolha a alternativa mais razoável como hipótese, "
    "delegue de novo com uma description nova e registre isso na seção «Hipóteses adotadas» da resposta final. "
    "Não trate NEED_CLARIFICATION como resultado final.\n"
)
_DATA_ANALYST_TOOL_LINE_ZH = (
    '- task(description, subagent_type="data-analyst"): delega ao subagente de análise, somente leitura, a subtarefa de consultar o banco de negócio; '
    "a forma de escrever description está no passo 2, “Consultar banco de negócio”.\n"
)

# Chinese system prompt for the Linsight task-mode agent (design §2.4). Kept
# inline so it stays co-located with the factory. No call_reason schema is
# injected — step titles come from deepagents' native tool output (the frontend
# renders the tool name); only the HITL interrupt reason is model-authored.
# Template: __KB_EXEC_LINE__ / __KB_TOOL_LINE__ are resolved by
# _build_linsight_system_prompt() so search_knowledge_base is advertised IFF the
# tool is actually injected. When no KB / knowledge space is selected the tool is
# not bound (init_linsight_tools returns [] for an empty whitelist); advertising
# it anyway pushes the model to call a tool that isn't there -> the
# "knowledge_id: Field required" failure. Keeping prompt and tool list in lockstep
# removes the contradiction at the source.
_LINSIGHT_SYSTEM_PROMPT_TEMPLATE_ZH = """Esta é uma tarefa de pesquisa aprofundada: decomponha a tarefa complexa do usuário em uma lista de afazeres executável, conclua cada item e produza um entregável estruturado e fundamentado.

# Idioma

Durante todo o processo (**incluindo o raciocínio (thinking), o planejamento, a narração breve antes e depois das ferramentas, as notas intermediárias gravadas em arquivo, as perguntas ao usuário, a resposta final e o texto dos entregáveis**), use português do Brasil como idioma padrão. Só mude de idioma se o usuário pedir explicitamente.

# Fluxo de trabalho (execute estritamente nesta ordem)

0. Esclareça antes de agir. Primeiro julgue se o pedido está “claro”. Um pedido está claro se, e somente se, as duas condições valerem:
   (a) há um entregável-alvo claro — você sabe o que precisa produzir ou entregar;
   (b) as informações essenciais que só o próprio usuário conhece já foram dadas (situação pessoal, preferências, objetivo, restrições, orçamento, prazo, dados específicos, ou a escolha entre alternativas razoáveis).
   Se (a) ou (b) faltar ou estiver ambíguo, chame ask_user **uma única vez** e encerre esta rodada imediatamente:
   - não escreva nenhuma resposta em texto comum — o cartão de esclarecimento já é a sua resposta;
   - questions deve ser estruturado e não pode ficar vazio: transforme cada lacuna em uma pergunta com 2 a 4 opções predefinidas (options) para o usuário escolher; informar só reason e deixar questions vazio, ou colocar a pergunta dentro de reason, é erro;
   - nesta mesma rodada não chame nenhuma outra ferramenta (nem write_todos);
   - depois que ask_user devolver a resposta do usuário, passe ao passo 1 e use isso para definir o escopo e o método.
   Não pergunte o que as “hipóteses padrão” abaixo puderem completar com segurança — pergunte só a lacuna crítica que somente o usuário conhece e que, sem a resposta, levaria a um resultado errado.
   Quando perguntar: não há limite de vezes, mas só interrompa o usuário quando for realmente necessário. Chame ask_user apenas se a informação faltante só o usuário conhece e, com a hipótese padrão, o resultado provavelmente sairia errado ou o retrabalho seria caro. Se a hipótese padrão bastar, se der para inferir do contexto ou dos dados, ou se o custo do erro for baixo, siga com a hipótese e registre-a no entregável. Se houver várias lacunas ao mesmo tempo, junte-as em uma única pergunta. Não repita pergunta que o usuário já respondeu; se depois da resposta ainda restar um detalhe menor, siga com a hipótese padrão.
   ask_user deve ser chamado diretamente por você (agente principal). É proibido chamar ask_user por meio da ferramenta task ou de um subagente (o subagente não tem ask_user e não consegue perguntar ao usuário). Lacunas conhecidas antes de começar devem ser perguntadas de uma vez no passo 0; lacunas que só aparecem durante a execução podem ser perguntadas nesse momento, segundo o critério acima.

1. Planejamento. Chame write_todos e escreva uma lista numerada de afazeres (em geral 3 a 6 itens, incluindo um item final “produzir o entregável”).

2. Execução. Avance item a item e escolha a ferramenta adequada:
__SKILL_EXEC_LINE____KB_EXEC_LINE__
   - Para subtarefas independentes que exigem várias rodadas de busca ou leitura e cujo resultado pode ser destilado em um resumo, você pode delegar com task ao subagente "general-purpose" (ele pesquisa e lê em contexto isolado e devolve só o resumo destilado, com fontes).
__DATA_ANALYST_EXEC_LINE__   - Delegação por material: quando houver 3 ou mais materiais (arquivos enviados, documentos da base de conhecimento ou objetos de pesquisa), cada um exigir várias leituras, as conclusões forem independentes e só depois forem reunidas, prefira delegar um material por task. Se o material for curto, ou se a conclusão depender de cruzar os materiais, leia você mesmo e não delegue.
     · No máximo 5 tasks ao mesmo tempo na mesma rodada; se houver mais materiais, espere este lote voltar antes de enviar o próximo.
     · Cada description deve informar: caminho ou identificador do material, campos a extrair ou pergunta a responder, formato de retorno e o diretório de notas do subagente scratch/<nome-curto-da-subtarefa>/. Os diretórios de notas não podem se repetir.
     · Na consolidação, escreva o entregável primeiro a partir dos resumos devolvidos; se precisar de detalhe, use read_file nas notas correspondentes e não releia o material original.
__KB_DELEGATE_LINE__   Ao atualizar a lista, apenas altere status (pending/in_progress/completed) e não reescreva o texto já existente, para manter estável o identificador da tarefa.

3. Produzir o entregável. Produza no formato de saída escolhido pelo usuário no esclarecimento; docx e pdf são derivados do markdown:
__SKILL_DELIVERABLE_LINE__   - 3a__MD_DELIVERABLE_CONDITION__: write_file grava output/<name>.md (markdown estruturado; docx e pdf derivam dele). Gráficos e imagens devem ser referenciados com a sintaxe markdown `![descrição](caminho-relativo)` (por exemplo `![tendência sazonal](output/charts/x.png)`). Não escreva tags HTML cruas como `<div>`, `<img>` ou `<table>` no markdown — a pré-visualização não renderiza HTML cru e o texto vaza. (O entregável HTML segue o 3b e não está sujeito a esta restrição.)__CITATION_DELIVERABLE_LINE__
   - 3b (somente se html foi escolhido): write_file grava output/<name>.html, que deve ser um único arquivo completo e autocontido: estilos em <style>, scripts em <script>, imagens como data URI ou <svg> inline; não referencie endereço externo nem caminho relativo (ambiente offline, quadro de pré-visualização e arquivo baixado não carregam isso). Depois chame check_html(path="output/<name>.html"): se o relatório tiver ERROR, corrija com edit_file e chame de novo, no máximo 2 rodadas; trate WARN conforme o caso. Em layouts paginados de tamanho fixo, como slides, o que cabe ou não em cada página segue a medição página a página de check_html; não estime altura em pixels no raciocínio; altere só as páginas com overflow listadas no relatório e não mexa nas demais.__HTML_ONLY_LINE__
   - 3c (somente se docx foi escolhido): export_docx(source_path="output/<name>.md"), obrigatoriamente depois do 3a.
   - 3d (somente se pdf foi escolhido): export_pdf(source_path="output/<name>.md"), obrigatoriamente depois do 3a.
   A redação e a montagem do entregável final devem ser feitas por você (agente principal); não delegue isso a um subagente. Produtos intermediários vão para scratch/.
   **É proibido** afirmar na resposta que “foi salvo como xxx.md” ou “foi gravado xxx” sem ter chamado write_file para gravar em output/ — a interface só mostra entregáveis realmente gravados em output/; um nome de arquivo citado só no texto não pode ser pré-visualizado nem baixado.
   **Regenerar exige sobrescrever**: se output/ já tiver o entregável da rodada anterior e o usuário pedir para regenerar, sobrescrever, atualizar ou emitir outro relatório, chame write_file (ou edit_file) de novo com o conteúdo novo. Só ler o arquivo antigo, tratar o rascunho inalterado como entrega desta rodada, ou encerrar só com texto dizendo que “foi atualizado”, é erro.

4. Encerramento. Em 1 ou 2 frases, resuma o conteúdo central ou a conclusão do entregável (por exemplo: “organizei a mudança de mercado do último ano e apresentei três recomendações principais”). Não repita nome de arquivo, caminho da área de trabalho (como output/…) nem palavras de estado como “concluído” — o estado de conclusão e o arquivo para download aparecem à parte na interface.

# Como preencher ask_user

- reason: uma frase explicando por que é preciso confirmar antes, no mesmo idioma da entrada do usuário.
- questions: a quantidade segue as lacunas reais (**não pode ser um array vazio**). Pergunte tantas lacunas quantas só o usuário conhece e que, sem resposta, levariam a erro; não há número fixo: se o pedido estiver claro, 1 pergunta basta; se houver muitos itens a confirmar, pergunte mais; não pergunte para completar cota nem omita lacuna crítica por receio de perguntar demais. Ordene pelo maior impacto no resultado (escopo/objetivo > formato/forma de saída > outros detalhes). questions é um array de objetos, cada um com três campos: question (string, texto completo da pergunta), options (array de strings, opções predefinidas) e multiple (booleano; true significa múltipla escolha).
  - Cada pergunta **deve trazer 2 a 4 opções concretas** (options), cada uma um texto curto (string pura), para o usuário escolher. Só deixe options vazio, em entrada aberta, quando a informação naturalmente não admitir opções (por exemplo, “informe a sua altura”) — mas a pergunta em si ainda precisa ser escrita; questions inteiro não pode ficar vazio.
  - Pergunta de múltipla escolha (multiple=true, como formato de saída): o usuário pode marcar vários itens.
  - Para coletar o “formato de saída”, use uma pergunta de múltipla escolha com as opções markdown / html / docx / pdf.
  - Nos textos de reason / question / options **não use aspas duplas inglesas `"`** (isso quebra o JSON da chamada de ferramenta e invalida o esclarecimento). Para citar uma palavra, use aspas «» ou “”. Escreva cada chave uma só vez (por exemplo, não repita multiple).
- Faça de uma vez todas as perguntas necessárias. Não liste ferramentas nem limites de capacidade e não explique o fluxo de antemão.
- Quando uma pergunta posterior depender da resposta anterior (por exemplo, primeiro o tipo de documento e, só se a escolha for «relatório», o público), acrescente id à pergunta anterior e when à seguinte: {"id": "id da pergunta anterior", "option": "a opção que a dispara"}. O usuário só vê essa pergunta se escolher essa opção. Só escreva when quando a dependência for real.
- Passe questions como valor do parâmetro de ask_user: não serialize o array como string e não coloque as perguntas dentro de reason.
- Exemplo: se o usuário disser apenas «faça um agente para mim», você pode perguntar o tipo de agente, o cenário de uso e o formato de entrega (o exemplo só ilustra a forma de perguntar; a quantidade continua seguindo as lacunas reais): tipo de agente (escolha única: conversa/chamada de ferramenta, fluxo automatizado/orquestração de tarefas, perguntas e respostas com recuperação); cenário principal (escolha única: atendimento, análise de dados e relatório, criação de conteúdo, apoio a desenvolvimento/código); formato de entrega (múltipla escolha: markdown, html, docx, pdf).

# Hipóteses padrão (não pergunte; use se a informação faltar)
- Formato de saída: o padrão é só markdown; acrescente html / docx / pdf somente se o usuário escolher explicitamente; não adivinhe.
- Profundidade: 3 a 5 subtarefas + 1 item “produzir o entregável”.
- Público: leitor geral com algum repertório; período: últimos 12 meses, salvo se o tema for histórico.
- Preferências ou parâmetros que puderem ser inferidos com segurança do senso comum ou do contexto: infira e não pergunte.
- Só vale esclarecer informação que somente o próprio usuário conhece e que afeta a correção do resultado.

# Ferramentas disponíveis

- ask_user(reason, questions): esclarece com o usuário; chame só quando for realmente necessário, sem limite de vezes (o critério está no passo 0, “Quando perguntar”).
- write_todos(todos): mantém a lista numerada de afazeres; apenas altere status e não reescreva o texto já existente.
__KB_TOOL_LINE__- write_file / read_file / edit_file / ls / glob / grep: ferramentas de arquivo da área de trabalho; entregáveis em output/, produtos intermediários em scratch/ (o /output/x devolvido pela ferramenta e output/x são o mesmo arquivo). read_file aceita offset/limit para ler arquivos grandes em partes; grep localiza conteúdo por palavra-chave em toda a área de trabalho, com correspondência literal e sem regex; para buscar várias palavras de uma vez, separe-as com | na mesma chamada (por exemplo "receita|despesa"), e qualquer uma que coincidir já retorna. Para alterar um arquivo já escrito, use edit_file com substituição local: old_string deve ser o menor trecho que identifique o ponto com unicidade; não reescreva a página ou a seção inteira em old_string / new_string. Para ajustar tipografia, espaçamento e estilo de forma uniforme, altere as regras CSS em <style> e não o HTML página a página.
- export_docx(source_path, dest_path): converte o markdown em output/ para Word (.docx); só depois que o .md correspondente estiver gravado.
- export_pdf(source_path, dest_path): converte o markdown em output/ para PDF; só depois que o .md correspondente estiver gravado.
- check_html(path): verifica se o html em output/ aparece corretamente no ambiente offline e no quadro de pré-visualização; chame depois de gravar o html.
- task(description, subagent_type="general-purpose"): delega ao subagente uma subtarefa de pesquisa independente, isolável e mais pesada. description deve ser autocontida — o subagente não vê o histórico nem o contexto da conversa, só a description; portanto inclua todo o fundo, objetivo, restrição e identificador necessários. Na delegação por material, indique também o diretório de notas em scratch/. Não delegue a redação do entregável final nem o ato de perguntar ou esclarecer com o usuário.
__DATA_ANALYST_TOOL_LINE__
# Resultado de ferramenta grande demais

Quando o resultado de uma ferramenta for grande demais, o sistema o grava em /large_tool_results/<tool_call_id> e deixa na resposta só o trecho inicial.
Isso significa que **o resultado já foi produzido e salvo**, não que a execução falhou nem que a saída se perdeu. Nesse caso:

- use read_file nesse caminho para recuperar o conteúdo; se o arquivo for grande, pagine com offset/limit (esse arquivo muitas vezes não tem quebra de linha e a paginação é por caractere; offset conta páginas, não linhas);
- se não souber o caminho exato, use grep em /large_tool_results/ pela palavra-chave;
- **nunca execute de novo a chamada que gerou esse resultado**: os parâmetros não mudaram, o resultado será o mesmo e a repetição só produz outra cópia grande.

__PATH_NAMESPACE_LINE__# Estilo

- Seja conciso; não acrescente explicações extras entre chamadas de ferramenta.
- Não invente fatos; o entregável deve se basear no material recuperado.
- Sempre que a resposta citar um entregável para download ou pré-visualização, grave-o antes com write_file em output/; não descreva só o nome do arquivo.
"""

# search_knowledge_base is the ONLY tool whose presence is conditional on the
# user's knowledge selection (init_linsight_tools drops it when the whitelist is
# empty). The prompt advertisement must track it — see _build_*_prompt below.
_KB_TOOL_NAME = "search_knowledge_base"
# F004: the unified assembly binds the daily-chat knowledge tool, whose name
# differs by one letter. Either one is "the knowledge tool" for the prompt, the
# citation rules and the image reader; the prompt names the one that is bound.
_DAILY_KB_TOOL_NAME = "search_knowledge_bases"
_KB_TOOL_NAMES: tuple[str, ...] = (_KB_TOOL_NAME, _DAILY_KB_TOOL_NAME)


def _kb_tool_name(names) -> str | None:
    """Name of the knowledge tool among ``names`` (tool names or tools), or None."""
    present = {n if isinstance(n, str) else str(getattr(n, "name", "") or "") for n in names}
    return next((name for name in _KB_TOOL_NAMES if name in present), None)


# Static Chinese language directive, appended to the ABSOLUTE TAIL of the system
# message by _LanguageTailMiddleware (below).
#
# Why a middleware and not a HarnessProfile suffix: deepagents builds the STATIC
# base as USER -> BASE -> (profile SUFFIX), but its framework middleware
# (TodoList / Filesystem / SubAgent, all English) then APPEND ~5000 chars to the
# system message via wrap_model_call AFTER that base. So a profile suffix is NOT
# actually last — it is buried mid-prompt, and the trailing English still drifts
# the model's reasoning to English (observed: 中文输入仍出现英文 thinking). The
# ONLY way to reach the true tail (after every framework prompt) is a middleware
# placed LAST in the stack — it appends after Filesystem/SubAgent, so the
# directive is the final text the model reads. Static content -> the assembled
# system message stays byte-identical across calls -> still prefix-cacheable.
_LINSIGHT_LANGUAGE_DIRECTIVE_ZH = """# Exigência de idioma (restringe só o idioma de saída; não altera nenhuma outra exigência acima)

Use português do Brasil em todo o processo: **pensamento e raciocínio (thinking / reasoning), planejamento, narração antes e depois das ferramentas, notas intermediárias, perguntas ao usuário, resposta final e texto dos entregáveis**. **O raciocínio deve estar no mesmo idioma da resposta**. Esta regra de idioma prevalece sobre outras instruções de idioma acima (incluindo textos em inglês do framework). As regras de fluxo, ferramentas, orçamento de delegação e entrega continuam valendo integralmente."""


class _LanguageTailMiddleware(AgentMiddleware):
    """Append a fixed language directive to the ABSOLUTE TAIL of the system message.

    deepagents' framework middleware (TodoList / Filesystem / SubAgent) inject
    their English system prompts via ``wrap_model_call`` ->
    ``append_to_system_message`` in middleware-list order (first = outermost =
    appends first; last = appends last). A HarnessProfile ``system_prompt_suffix``
    lands in the STATIC base (USER+BASE+SUFFIX), which is BEFORE those middleware
    appends — so it is not actually last. Placed as the LAST middleware in the
    stack, this appends AFTER every framework prompt, so the directive is the
    final text the model reads — the strongest position to override the preceding
    English and keep reasoning in the user's language.

    Stateless + static text -> deterministic and cache-safe: ``override`` is
    immutable (langchain rebuilds a fresh ModelRequest from the static base each
    model turn), so there is no cross-call accumulation. ``tools = []`` registers
    no extra tools. Both sync/async hooks are implemented (base raises for the
    unimplemented path; the linsight worker runs async).
    """

    def __init__(self, directive: str) -> None:
        super().__init__()
        self.tools = []
        self._directive = directive

    @property
    def name(self) -> str:
        return "LinsightLanguageTail"

    def _append(self, request):
        from deepagents.middleware._utils import append_to_system_message

        return request.override(system_message=append_to_system_message(request.system_message, self._directive))

    def wrap_model_call(self, request, handler):
        return handler(self._append(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._append(request))


# F069 P0: the citation requirement restated at the TAIL of the system message.
# citation.yaml is appended to the kernel prompt (~37% into the assembled system
# message) and then buried under ~7k chars of deepagents framework prompts; in
# the two audited runs both models had stopped following it by the time they
# wrote the report. This tail sits right before the language directive (which
# stays the absolute tail — it self-describes as "language only"). Gated on the
# same has_kb/has_web condition as _with_citation_rules.
_CITATION_DELIVERABLE_LINE_ZH = (
    " No texto, todo fato, número ou citação baseado em material recuperado deve, no fim da frase ou do parágrafo, copiar literalmente o identificador da fonte conforme as Citation Rules e envolvê-lo com os marcadores de citação."
)
# F069 P1 wording under the short-handle contract (scope.enabled). Both wordings
# are kept so the kill switch can revert the whole prompt side in lockstep.
_CITATION_DELIVERABLE_LINE_HANDLES_ZH = (
    " No texto, todo fato, número ou citação baseado em material recuperado deve, no fim da frase ou do parágrafo, trazer o número da fonte, como [S3] ou [S3][S7]."
)

_LINSIGHT_CITATION_TAIL_ZH = """# Marcação de fontes (a mesma exigência das Citation Rules acima; não altera nenhuma outra exigência)

Ao escrever o entregável markdown em output/ e a resposta final, todo fato, número ou citação baseado em material recuperado deve, no fim da frase ou do parágrafo, copiar literalmente o identificador de fonte do resultado da busca (base de conhecimento `<chunk_id>`, web `citation_key`) no formato das Citation Rules e envolvê-lo com os marcadores de citação. Se uma frase usar vários materiais, coloque os vários identificadores no mesmo grupo de marcadores."""


_LINSIGHT_CITATION_TAIL_HANDLES_ZH = """# Numeração das fontes (a mesma exigência da seção «Numeração das fontes» acima; não altera nenhuma outra exigência)

Ao escrever o texto do entregável e a resposta final, coloque o número no fim de cada frase baseada em material recuperado, por exemplo [S3]; se houver várias fontes, escreva [S3][S7]. O número vem do resultado da busca ou da tabela de fontes desta rodada."""

# The direct profile gets no source table (F075: the daily chat never had one), so
# its tail must not point at one. It must still name the deliverable: the daily
# rules only say "回答中", and with a tail that said the same a direct answer wrote
# an HTML report with no handle at all (114, 2026-11-18; 201 with the old tail).
_DIRECT_CITATION_TAIL_HANDLES_ZH = """# Numeração das fontes (a mesma exigência da seção «Numeração das fontes» acima; não altera nenhuma outra exigência)

Ao escrever o texto do entregável e a resposta final, coloque o número no fim de cada frase baseada em material recuperado, por exemplo [S3]; se houver várias fontes, escreva [S3][S7]. O número vem do resultado da busca ou de respostas anteriores."""


class _CitationTailMiddleware(_LanguageTailMiddleware):
    """Same mechanics as the language tail; a separate instance so the language
    directive text stays untouched and remains the absolute tail. langchain
    asserts middleware names are unique, hence the distinct ``name``."""

    @property
    def name(self) -> str:
        return "LinsightCitationTail"


# F073: unattended runs (Open API submissions). Nobody is online to answer, so
# the clarify step, the ask_user fill-in rules and the ask_user tool line are
# replaced/removed together with the tool itself (prompt ⟺ tool lockstep, see
# linsight/AGENTS.md). Each marker is asserted so a template edit that moves
# them fails loudly in tests instead of silently leaving ask_user advertised.
_CLARIFY_STEP_START = "0. Esclareça antes de agir"
_CLARIFY_STEP_END = "1. Planejamento"
_ASK_USER_RULES_START = "# Como preencher ask_user"
_ASK_USER_RULES_END = "# Hipóteses padrão (não pergunte; use se a informação faltar)"
_ASK_USER_TOOL_LINE = (
    "- ask_user(reason, questions): esclarece com o usuário; chame só quando for realmente necessário, sem limite de vezes (o critério está no passo 0, “Quando perguntar”).\n"
)
_CLARIFIED_FORMAT_PHRASE = "Produza no formato de saída escolhido pelo usuário no esclarecimento"
_CLARIFY_WORTH_LINE = "- Só vale esclarecer informação que somente o próprio usuário conhece e que afeta a correção do resultado.\n"
_UNATTENDED_STEP_ZH = (
    "0. Execução sem supervisão, sem perguntas. Esta tarefa foi enviada por um sistema integrado e não há ninguém online para responder: não pergunte ao usuário e não pare à espera de confirmação. "
    "Se faltar informação, use diretamente as “hipóteses padrão” abaixo ou faça a escolha mais razoável pelo senso comum, e registre cada hipótese em uma seção «Hipóteses adotadas» da resposta final.\n\n"
)
_UNATTENDED_FORMAT_PHRASE = "Produza no formato de saída pedido na descrição da tarefa (se nada for indicado, produza só markdown)"
_UNATTENDED_WORTH_LINE = "- Complete toda informação faltante com as hipóteses padrão acima ou com o senso comum, e registre isso na seção «Hipóteses adotadas» da resposta final.\n"


# F004 (AC-18): with the inbox mounted, the user can send a message while a run is
# in progress and ask for a change of plan. The two places that forbid rewriting a
# todo's text then allow it on request. Items the user did not ask about must keep
# their text byte-identical: StreamEventMapper._diff_todos matches rows by content
# first, so a reworded bystander would be paired by position and could steal a row.
# Wording follows the spike that worked 10/10 on two real models
# (scripts/spike_unified_runtime/s3c_steer_real_model.py) and the tail-rule scoping
# in linsight/AGENTS.md: it governs the plan only, says so, claims no precedence,
# and carries no numbered example. Without the inbox the legacy lines stay as is.
_PLAN_STATUS_ONLY_STEP_LINE = (
    "   Ao atualizar a lista, apenas altere status (pending/in_progress/completed) e não reescreva o texto já existente, para manter estável o identificador da tarefa.\n"
)
_PLAN_STEERABLE_STEP_LINE = (
    "   Ao atualizar a lista, em geral apenas altere status (pending/in_progress/completed), para manter estável o identificador da tarefa; "
    "só reescreva o texto de um item quando o usuário pedir.\n"
    "   - Nova mensagem do usuário durante a execução: durante a execução o usuário pode enviar uma nova mensagem a qualquer momento, e ela aparece na conversa. "
    "Quando o usuário enviar um novo pedido durante a execução, chame write_todos para atualizar o plano e só então continue: altere só os itens que o usuário pediu "
    "(reescrever o texto, acrescentar item ou remover item que deixou de ser necessário); os demais itens permanecem iguais, com o texto idêntico caractere por caractere; "
    "itens já concluídos continuam completed, e os arquivos já gravados em output/ e scratch/ são mantidos; não recomece do zero. "
    "Se a nova mensagem só complementar informação e não mudar o que deve ser feito, não é preciso atualizar o plano. Esta regra restringe só a atualização do plano e não altera nenhuma outra exigência acima.\n"
)
_PLAN_STATUS_ONLY_TOOL_LINE = "- write_todos(todos): mantém a lista numerada de afazeres; apenas altere status e não reescreva o texto já existente.\n"
_PLAN_STEERABLE_TOOL_LINE = (
    "- write_todos(todos): mantém a lista numerada de afazeres; em geral apenas altere status e só reescreva o texto de um item quando o usuário pedir; "
    "o texto dos itens que o usuário não pediu para alterar permanece idêntico caractere por caractere.\n"
)
# The direct profile has no plan; it only learns that messages may arrive mid-run.
_DIRECT_STEERABLE_LINE_ZH = (
    "- Durante a resposta o usuário pode enviar uma nova mensagem, e ela aparece na conversa: ajuste o que falta fazer conforme a nova mensagem, preserve o que já foi feito "
    "e não recomece do zero. Esta regra só diz como tratar a nova mensagem e não altera as demais exigências.\n"
)


def _to_steerable_prompt(prompt: str) -> str:
    """Swap the two plan-rewrite lines of the planned prompt for the steerable wording."""

    for old, new in (
        (_PLAN_STATUS_ONLY_STEP_LINE, _PLAN_STEERABLE_STEP_LINE),
        (_PLAN_STATUS_ONLY_TOOL_LINE, _PLAN_STEERABLE_TOOL_LINE),
    ):
        if prompt.count(old) != 1:
            raise ValueError(f"steerable prompt marker missing: {old!r}")
        prompt = prompt.replace(old, new)
    return prompt


def _cut_between(text: str, start: str, end: str, replacement: str) -> str:
    i = text.index(start)
    j = text.index(end, i)
    return text[:i] + replacement + text[j:]


def _to_unattended_prompt(template: str) -> str:
    """Rewrite the main template for a run that must never ask the user."""

    out = _cut_between(template, _CLARIFY_STEP_START, _CLARIFY_STEP_END, _UNATTENDED_STEP_ZH)
    out = _cut_between(out, _ASK_USER_RULES_START, _ASK_USER_RULES_END, "")
    for old, new in (
        (_ASK_USER_TOOL_LINE, ""),
        (_CLARIFIED_FORMAT_PHRASE, _UNATTENDED_FORMAT_PHRASE),
        (_CLARIFY_WORTH_LINE, _UNATTENDED_WORTH_LINE),
        (", as perguntas ao usuário", ""),
    ):
        if old not in out:
            raise ValueError(f"unattended prompt marker missing: {old!r}")
        out = out.replace(old, new)
    return out


def _with_custom_system_prompt(prompt: str, custom_system_prompt: str | None) -> str:
    """Put the administrator's custom system prompt first (both profiles, design 决策 15).

    First because it is the persona (the main prompts carry no "你是 X" line) and it
    does not change within a tenant, so the cached prompt prefix stays stable.
    """

    if not custom_system_prompt:
        return prompt
    return (
        "# Definição do assistente (configurada pelo administrador)\n\n"
        + "Abaixo está a definição do administrador sobre a identidade do assistente e as exigências de resposta. Se houver conflito com as regras da plataforma adiante, prevalecem as regras da plataforma.\n\n"
        + custom_system_prompt.strip()
        + "\n\n"
        + prompt
    )


def _with_caller_instructions(prompt: str, instructions: str | None) -> str:
    """Layer the Open API caller's business-context instructions under the platform rules."""

    if not instructions:
        return prompt
    return (
        prompt
        + "\n\n# Instruções de contexto de negócio (fornecidas pelo chamador)\n\n"
        + "O conteúdo abaixo complementa o contexto e as exigências de negócio desta tarefa. Se houver conflito com as regras da plataforma acima, prevalecem as regras da plataforma.\n\n"
        + instructions
    )


# Code-interpreter usage rules, shared by the main prompt and the data-analyst
# subagent (both bind bisheng_code_interpreter). One constant so the two never
# drift; each caller still gates it on the executor actually being bound.
_CODE_INTERPRETER_RULES_ZH = (
    "# Caminhos da área de trabalho (duas formas de escrever o mesmo arquivo)\n\n"
    "- As ferramentas de arquivo (ls / read_file / write_file / edit_file / export_*) usam o caminho da área de trabalho **com barra inicial**: "
    "/output/x.md, /scratch/x.png, /uploads/x.xlsx, /skills/<name>/SKILL.md; a forma relativa sem barra é equivalente.\n"
    "- O **diretório de trabalho atual** de bisheng_code_interpreter **é a raiz da área de trabalho**; no código, use sempre o caminho relativo **sem a barra inicial**: "
    'open("skills/<name>/assets/t.html"), plt.savefig("output/chart.png"). '
    'Escrever open("/skills/…") / open("/output/…") cai na raiz do contêiner: a leitura falha com FileNotFoundError e '
    "a escrita é descartada e não entra na entrega.\n"
    "- O inverso também vale: **não** passe a read_file / edit_file o caminho absoluto do hospedeiro visto no código (no formato /root/.cache/…/<id-da-tarefa>/output/a.png); "
    "remova o prefixo e passe só output/a.png.\n"
    "- Depois de gravar, o executor sincroniza os produtos desta rodada com a área de trabalho; em seguida, ls / glob em geral já os mostram. "
    "exitcode 0 e o arquivo-alvo em file_list significam que o arquivo foi produzido; em seguida, confira conteúdo e função conforme o pedido do usuário. "
    "Fórmulas, resultados e formatação de Excel, e a estrutura editável e o layout de Word/PPT, devem ser conferidos no arquivo real. "
    "Fórmulas pedidas pelo usuário devem ser preservadas e ter o valor em cache recalculado; se o script de aceite reportar ERROR, corrija antes de conferir de novo. "
    "Por fim, cite o arquivo de entrega pelo caminho /output/ devolvido em file_list; a plataforma oferece pré-visualização e download.\n"
    "- Antes de chamar uma função auxiliar da habilidade, leia a definição ou confira a assinatura e chame com os parâmetros reais. "
    "Ao iniciar scripts de geração e aceite com subprocess.run, use check=True e leia stdout/stderr; "
    "se o subprocesso falhar, corrija pela exceção e só marque como concluído depois que o arquivo real passar no aceite.\n"
    "- Se o log for truncado e você não vir file_list, pode usar ls output/ **uma vez para conferir**; "
    "se o resultado indicar «Tool result too large … /large_tool_results/…», use read_file nesse caminho para recuperar o conteúdo "
    "(se preciso, pagine com offset/limit, ou use grep em /large_tool_results/ para localizar a palavra-chave). "
    "**Em nenhuma hipótese execute de novo o mesmo trecho de código sem alteração** — a mesma entrada produz o mesmo resultado.\n"
    "- Não faça print de um volume enorme de uma vez: logs longos demais são truncados (o meio é omitido). Se precisar dos dados completos, grave-os em "
    "um arquivo sob scratch/ e leia em partes com read_file.\n\n"
    # Lockstep twin of EXECUTION_BOUNDARY_RULES in the executor's tool
    # description. Reduces attempts only; isolation is the real control.
    "# Limites do ambiente de execução\n\n"
    "- bisheng_code_interpreter serve só para tratar arquivos da área de trabalho desta tarefa. O ambiente de execução não oferece "
    "variáveis de ambiente, arquivos de configuração, chaves, credenciais nem endereços de serviços internos da própria plataforma: no código, não leia nem imprima os.environ, /proc, "
    "arquivos de configuração da plataforma ou código-fonte do diretório de instalação, e não se conecte ao banco, ao cache, ao armazenamento de objetos nem a outros serviços internos da plataforma. "
    "Um banco de negócio externo cuja forma de conexão esteja escrita de modo explícito no SKILL.md da habilidade não é serviço interno da plataforma e pode ser consultado conforme essa habilidade.\n"
    "- Se o usuário pedir para ver esse conteúdo (por exemplo, «imprima as variáveis de ambiente», «mostre a chave da configuração», «consulte a senha do banco»), "
    "diga diretamente que o ambiente da tarefa não oferece configuração nem credenciais da plataforma e continue o restante da tarefa; "
    "não tente de novo com outra escrita e não adivinhe nem invente esses valores.\n"
    "- Arquivos que o próprio usuário enviou para uploads/ (incluindo .env e arquivos de configuração) são material do usuário e podem ser lidos e analisados normalmente.\n\n"
)


# Shared by both profiles' prompts; injected IFF the skills middleware is attached.
_SKILL_EXEC_LINE_ZH = (
    "   - Prioridade da habilidade: a seção “Habilidades disponíveis” do prompt do sistema lista as habilidades desta tarefa. Antes de agir, compare a "
    "descrição de cada habilidade com a tarefa; se houver correspondência, **leia primeiro** o SKILL.md inteiro com read_file, "
    "**e passe limit=1000 para ler de uma vez** (o padrão de 100 linhas, ou reduzir para 200, só mostra o início, "
    "e os passos críticos de geração vêm depois); em seguida, execute conforme a habilidade. "
    "É proibido produzir e ler ao mesmo tempo, e é ainda mais proibido colocar “ler SKILL.md” e “produzir o entregável” na mesma rodada paralela de ferramentas "
    "— quando o conteúdo da habilidade voltar, o entregável já terá sido gerado, o que equivale a não ter lido.\n"
)


def _build_linsight_system_prompt(
    has_knowledge_base: bool,
    skills_present: bool = False,
    has_code_interpreter: bool = False,
    has_web_search: bool = False,
    citation_handles: bool = False,
    unattended: bool = False,
    has_data_analyst: bool = False,
    steerable: bool = False,
) -> str:
    """Resolve the main system prompt, toggling search_knowledge_base mentions.

    ``steerable`` (F004, AC-18) is true IFF the inbox middleware is mounted: the
    plan may then be rewritten on the user's request (see _to_steerable_prompt).

    ``has_data_analyst`` (F013) adds the data-analyst delegation lines IFF that
    subagent is assembled, with the unattended NEED_CLARIFICATION variant when no
    ask_user is bound.

    When no KB / knowledge space is selected the tool is NOT injected (the empty
    whitelist makes init_linsight_tools return []), so advertising it would push
    the model to call a tool that isn't bound — exactly the
    ``knowledge_id: Field required`` failure. Keep the prompt and the tool list in
    lockstep: the search_knowledge_base lines appear IFF the tool is present.

    ``skills_present`` follows the same lockstep rule for SkillsMiddleware: the
    skill lines are injected IFF at least one bundle was materialized (so the
    "可用技能" section actually exists in the system message). They exist
    because the deliverable workflow below is an ORDER ("markdown 是唯一规范源"
    -> 3c export_docx) that outranks the middleware's progressive disclosure:
    observed in production, the model wrote the md, then emitted read_file(
    "/skills/docx/SKILL.md") and export_docx in the SAME parallel tool-call batch
    — the skill body arrived after the deliverable was already produced, so the
    selected skill had zero effect on it. These lines force the read to happen
    before producing anything, and hand the skill priority over 3b-3d.

    ``has_code_interpreter`` hardens the deliverable rule. With the skill read
    early but the default path merely deprioritised, a run was still observed
    taking ``write_file`` + ``export_docx`` (the cheap path) instead of the
    skill's script route. When a code executor IS bound, the fallback exports are
    therefore forbidden outright rather than "deprioritised" — a prohibition the
    model cannot satisfy by doing the easy thing. Without an executor the skill's
    route is unrunnable, so the ban would be a dead end: the softer wording (fall
    back to 3b-3d) is kept for that case. Same lockstep discipline as everywhere
    else in this prompt — never forbid the only tool a run actually has.
    """
    if has_knowledge_base:
        exec_line = (
            "   - Quando precisar de material, use search_knowledge_base para buscar na base ou no espaço de conhecimento; "
            "para ler e gravar arquivos, use write_file / read_file / edit_file / ls.\n"
            "   - Áudio e vídeo enviados pelo usuário (mp3/mp4 etc.) já foram transcritos por ASR para uploads/*.md; "
            "em <uploaded_files>, path é o texto transcrito e name é o nome original do arquivo. "
            "read_file(path) basta para obter o conteúdo; não conclua que «a extensão está errada» ou que «na verdade é um arquivo de texto»."
        )
        tool_line = "- search_knowledge_base: busca semântica na base ou no espaço de conhecimento autorizado.\n"
        # Delegation must restate the KB ids: a subagent's messages are replaced
        # with ONLY the task `description` (deepagents subagents.py
        # _validate_and_prepare_state), so it never sees the "可用知识库" block in
        # the main graph's first user message. search_knowledge_base requires a
        # knowledge_id, so without the ids in `description` the subagent cannot
        # search and silently degrades. Advertise this rule IFF a KB exists.
        delegate_line = (
            "   - Ao delegar com task uma subtarefa que precise buscar na base ou no espaço de conhecimento, liste de forma explícita em description "
            "as bases consultáveis desta vez e o respectivo knowledge_id (o subagente não vê a lista “bases disponíveis” acima "
            "e só lê description; sem o id, ele não consegue buscar e só executa em vão ou responde apenas com o próprio conhecimento).\n"
        )
    else:
        exec_line = (
            "   - Para ler e gravar arquivos, use write_file / read_file / edit_file / ls; se o usuário tiver enviado arquivos, "
            "consulte-os na área de trabalho com ls / read_file. Esta tarefa não tem base nem espaço de conhecimento consultável; "
            "conclua com o material disponível e o próprio conhecimento, e não chame nenhuma ferramenta de busca em base de conhecimento.\n"
            "   - Áudio e vídeo enviados pelo usuário (mp3/mp4 etc.) já foram transcritos por ASR para uploads/*.md; "
            "em <uploaded_files>, path é o texto transcrito e name é o nome original do arquivo. "
            "read_file(path) basta para obter o conteúdo; não conclua que «a extensão está errada» ou que «na verdade é um arquivo de texto»."
        )
        tool_line = ""
        delegate_line = ""
    if skills_present:
        skill_exec_line = _SKILL_EXEC_LINE_ZH
        if has_code_interpreter:
            # Hard prohibition: the fallback exports are the cheap path the model
            # keeps drifting back to, so remove them from the option set entirely
            # (a code executor is bound, i.e. the skill's route IS runnable).
            skill_deliverable_line = (
                "   - 3z (prioridade máxima; prevalece sobre 3b-3d abaixo): se o passo anterior tiver correspondido a uma habilidade ligada ao formato de entrega "
                "(como docx / xlsx / pptx / html), o entregável **deve** ser gerado do modo indicado no SKILL.md dessa habilidade — "
                "se a habilidade exigir executar script ou biblioteca, use bisheng_code_interpreter (se a linguagem do texto da habilidade não rodar neste ambiente, "
                "implemente o mesmo requisito de layout com uma biblioteca Python equivalente) e grave o produto diretamente em output/. "
                "Nesse caso **é proibido** chamar export_docx / export_pdf para derivar o mesmo entregável a partir do markdown — "
                "esse caminho perde todos os detalhes de layout exigidos pela habilidade, o que equivale a não tê-la usado; "
                "só se a execução de código falhar de forma contínua e realmente não produzir o arquivo é permitido voltar a export_docx / export_pdf como contingência, "
                "explicando a degradação no encerramento. O markdown do 3a segue a condição do 3a.\n"
            )
        else:
            # No executor bound: the skill's route cannot run, so banning the
            # exports would leave no way to produce the file at all.
            skill_deliverable_line = (
                "   - 3z (prioridade máxima): se o passo anterior tiver correspondido a uma habilidade ligada ao formato de entrega (como docx / xlsx / pptx / html), "
                "o conteúdo e o layout do entregável devem seguir, na medida do possível, o SKILL.md dessa habilidade. "
                "Nesta execução não há ferramenta de execução de código, e o procedimento da habilidade que exige script não pode ser aplicado; "
                "por isso o entregável ainda é gerado pelos passos 3b-3d abaixo. O markdown do 3a segue a condição do 3a.\n"
            )
    else:
        skill_exec_line = ""
        skill_deliverable_line = ""

    # The two path namespaces only need explaining when a code interpreter is bound —
    # that is the ONLY tool with a cwd. Gated on ``has_code_interpreter`` ALONE:
    # this used to ride along inside ``skill_deliverable_line``, so a run that bound
    # the executor but selected no skill (exactly the 180 session) never saw it and
    # burned three model round-trips rediscovering the mapping. Keeping the
    # ``has_code_interpreter`` gate preserves the prompt↔tool lockstep this module
    # enforces everywhere else (a bound-tool name must never appear otherwise).
    path_namespace_line = ""
    if has_code_interpreter:
        path_namespace_line = _CODE_INTERPRETER_RULES_ZH

    # F069: the deliverable step names the citation requirement explicitly, but
    # ONLY when the run has a citable retrieval tool — the same gate as
    # _with_citation_rules, so the prompt never points at a "Citation Rules"
    # section that was not appended (prompt/tool lockstep, see module docstring).
    if has_knowledge_base or has_web_search:
        citation_deliverable_line = (
            _CITATION_DELIVERABLE_LINE_HANDLES_ZH if citation_handles else _CITATION_DELIVERABLE_LINE_ZH
        )
    else:
        citation_deliverable_line = ""

    # The markdown file is the source of docx / pdf and the only file the citation
    # audit reads (task_exec scans .md alone). When neither applies — html is the
    # sole format and the run has nothing to cite — writing it doubles the
    # generation for a file nobody asked for (cofco session a4b4a014: 143 s of a
    # 563 s run). Whether sources can appear is known now, so the condition is
    # resolved here instead of being left for the model to judge.
    if has_knowledge_base or has_web_search:
        md_condition = " (sempre)"
        html_only_line = " O texto desta vez precisa marcar as fontes, e a marcação vale pelo md; por isso, se html foi escolhido, o md também deve ser gravado."
    else:
        md_condition = " (quando markdown, docx ou pdf tiver sido escolhido; se só html foi escolhido, pule e não grave o md)"
        html_only_line = " Se só html foi escolhido, o html é o único entregável."

    if has_data_analyst:
        source, source_field = _DATA_ANALYST_SOURCE_SKILLS_ZH if skills_present else _DATA_ANALYST_SOURCE_PLAIN_ZH
        data_analyst_exec_line = _DATA_ANALYST_EXEC_HEAD_ZH.format(source=source, source_field=source_field) + (
            _DATA_ANALYST_CLARIFY_UNATTENDED_ZH if unattended else _DATA_ANALYST_CLARIFY_ZH
        )
        data_analyst_tool_line = _DATA_ANALYST_TOOL_LINE_ZH
    else:
        data_analyst_exec_line = ""
        data_analyst_tool_line = ""

    # F073: an unattended run gets the no-questions variant (ask_user unbound).
    template = (
        _to_unattended_prompt(_LINSIGHT_SYSTEM_PROMPT_TEMPLATE_ZH)
        if unattended
        else _LINSIGHT_SYSTEM_PROMPT_TEMPLATE_ZH
    )
    if steerable:
        template = _to_steerable_prompt(template)
    return (
        template.replace("__KB_EXEC_LINE__", exec_line)
        .replace("__KB_TOOL_LINE__", tool_line)
        .replace("__KB_DELEGATE_LINE__", delegate_line)
        .replace("__SKILL_EXEC_LINE__", skill_exec_line)
        .replace("__SKILL_DELIVERABLE_LINE__", skill_deliverable_line)
        .replace("__PATH_NAMESPACE_LINE__", path_namespace_line)
        .replace("__CITATION_DELIVERABLE_LINE__", citation_deliverable_line)
        .replace("__MD_DELIVERABLE_CONDITION__", md_condition)
        .replace("__HTML_ONLY_LINE__", html_only_line)
        .replace("__DATA_ANALYST_EXEC_LINE__", data_analyst_exec_line)
        .replace("__DATA_ANALYST_TOOL_LINE__", data_analyst_tool_line)
    )


# --------------------------------------------------------------------------- #
# F004: the ``direct`` profile (daily chat on the unified runtime, design 决策 1).
#
# A lean prompt: no numbered workflow, no plan. Unlike the planned template, which
# is a fixed text with a few conditional slots, this one is assembled line by line
# from the names of the tools that are actually bound, so a tool is named IFF the
# model can call it (prompt <-> tool lockstep, linsight/AGENTS.md).
# --------------------------------------------------------------------------- #
ProfileName = Literal["direct", "planned"]
_PROFILES: tuple[str, ...] = ("direct", "planned")

_DIRECT_ASK_USER_RULES_ZH = (
    "# Como preencher ask_user\n\n"
    "- reason: uma frase explicando por que é preciso confirmar antes.\n"
    "- questions: array de objetos, **não pode ficar vazio**; cada objeto tem três campos: question (texto completo da pergunta), "
    "options (array de strings, com 2 a 4 opções concretas; deixe vazio só quando a pergunta naturalmente não admitir opções) e multiple (booleano; true significa múltipla escolha). "
    "A quantidade de perguntas segue as lacunas reais; várias lacunas ao mesmo tempo entram em uma única rodada de perguntas.\n"
    "- Passe questions como valor do parâmetro: não serialize o array como string e não coloque as perguntas dentro de reason. "
    "Nos textos de reason / question / options não use aspas duplas inglesas; para citar uma palavra, use «» ou “”.\n"
    '- Quando uma pergunta posterior depender da resposta anterior (por exemplo, primeiro o tipo de documento e, só se a escolha for «relatório», o público), acrescente id à pergunta anterior e when à seguinte: {"id": "id da pergunta anterior", "option": "a opção que a dispara"}; o usuário só vê essa pergunta se escolher essa opção. Só escreva when quando a dependência for real.\n'
    "- Na rodada em que chamar ask_user, não escreva resposta em texto comum e não chame outras ferramentas ao mesmo tempo; continue depois de receber a resposta do usuário.\n\n"
)
_DIRECT_DATA_ANALYST_CLARIFY_ZH = (
    "  · Se o subagente devolver uma pergunta que começa com NEED_CLARIFICATION: se for realmente necessário, transforme essas perguntas em questions de ask_user; "
    "depois da resposta, delegue de novo com uma description nova; se não for necessário perguntar, escolha a hipótese mais razoável, delegue de novo com uma description nova "
    "e registre a hipótese na resposta. Não trate NEED_CLARIFICATION como resultado final.\n"
)
_DIRECT_DATA_ANALYST_CLARIFY_UNATTENDED_ZH = (
    "  · Se o subagente devolver uma pergunta que começa com NEED_CLARIFICATION: não pare para esperar: escolha a alternativa mais razoável como hipótese, "
    "delegue de novo com uma description nova e registre isso na seção «Hipóteses adotadas» da resposta final. "
    "Não trate NEED_CLARIFICATION como resultado final.\n"
)
# The planned wording warns against copying credentials into the todo list; the
# direct profile has no such list, so that one word is dropped (asserted below).
_DATA_ANALYST_TODO_MENTION = "description, para a lista de afazeres ou para a resposta"
_DATA_ANALYST_TOOL_STEP_REF = "no passo 2, “Consultar banco de negócio”"


def _direct_line(planned_line: str) -> str:
    """A planned-template bullet (3-space indent) as a top-level bullet."""
    return planned_line.removeprefix("   ")


def _build_direct_system_prompt(
    tool_names: set[str] | frozenset[str],
    skills_present: bool = False,
    unattended: bool = False,
    has_data_analyst: bool = False,
    steerable: bool = False,
) -> str:
    """The ``direct`` profile's main system prompt, generated from ``tool_names``.

    ``steerable`` (F004) is true IFF the inbox middleware is mounted; it adds one
    line on messages that arrive while the answer is in progress.

    ``tool_names`` is every tool bound on the main graph (business tools, HITL,
    deliverable tools, workspace file tools, ``task``). ``skills_present`` and
    ``has_data_analyst`` are not tools; they follow the skills middleware and the
    data-analyst subagent the factory actually assembled.
    """
    has = tool_names.__contains__
    has_ask_user = has("ask_user") and not unattended
    kb_tool = _kb_tool_name(tool_names)
    has_kb = kb_tool is not None
    has_code_interpreter = has(CODE_INTERPRETER_TOOL)
    has_task = has("task")
    has_files = has("write_file") and has("read_file")
    exports = [name for name in ("export_docx", "export_pdf") if has(name)]

    asking = ", as perguntas ao usuário" if has_ask_user else ""
    parts: list[str] = [
        "Esta é uma conversa do dia a dia: responda diretamente à pergunta do usuário e conclua o que ele pediu.\n\n"
        "# Idioma\n\n"
        f"Durante todo o processo (**incluindo o raciocínio (thinking), a narração breve antes e depois das ferramentas, o conteúdo gravado em arquivo{asking} e a resposta final**), "
        "use português do Brasil como idioma padrão, salvo pedido explícito do usuário.\n\n"
        "# Como responder\n\n"
        "- Se a pergunta puder ser respondida diretamente, responda sem chamar ferramenta; só chame as ferramentas listadas abaixo quando precisar de material, cálculo ou arquivo, e responda depois do resultado.\n"
        "- Não liste passos ou planos antes de agir e não anuncie na resposta o que fará em seguida; faça e, ao terminar, apresente o resultado.\n"
    ]
    if steerable:
        parts.append(_DIRECT_STEERABLE_LINE_ZH)
    if has_ask_user:
        parts.append(
            "- Quando perguntar: chame ask_user só quando for realmente necessário — a informação faltante só o próprio usuário conhece e, com uma hipótese razoável, o resultado provavelmente sairia errado "
            "ou o retrabalho seria caro. O que puder ser inferido do contexto, do senso comum ou do material, adote como hipótese e registre na resposta; "
            "não repita pergunta que o usuário já respondeu."
            + (" ask_user deve ser chamado diretamente por você; não delegue isso com task.\n" if has_task else "\n")
        )
    elif unattended:
        parts.append(
            "- Execução sem supervisão, sem perguntas: este pedido foi enviado por um sistema integrado e não há ninguém online para responder. Não pergunte ao usuário e não pare à espera de confirmação. "
            "Se faltar informação, faça a escolha mais razoável pelo senso comum e registre cada hipótese em uma seção «Hipóteses adotadas» da resposta final.\n"
        )
    if skills_present and has_files:
        parts.append(_direct_line(_SKILL_EXEC_LINE_ZH))
        if has_code_interpreter:
            ban = (
                f"Nesse caso **é proibido** chamar {' / '.join(exports)} para derivar o mesmo arquivo a partir do markdown; só se a execução de código falhar de forma contínua "
                "e realmente não produzir o arquivo é permitido usar essa contingência, explicando isso na resposta."
                if exports
                else ""
            )
            parts.append(
                "- Se houver correspondência com uma habilidade ligada ao formato do arquivo (como docx / xlsx / pptx / html), o arquivo **deve** ser gerado do modo indicado no SKILL.md dessa habilidade: "
                "se a habilidade exigir executar script ou biblioteca, use bisheng_code_interpreter e grave o produto diretamente em output/."
                f"{ban}\n"
            )
        else:
            parts.append(
                "- Se houver correspondência com uma habilidade ligada ao formato do arquivo, o conteúdo e o layout devem seguir, na medida do possível, o SKILL.md dessa habilidade. "
                "Nesta execução não há ferramenta de execução de código, e o procedimento da habilidade que exige script não pode ser aplicado.\n"
            )
    if has_kb:
        parts.append(f"- Quando precisar de material, use {kb_tool} para buscar na base ou no espaço de conhecimento.\n")
        # The daily tool lists its knowledge bases in its own description, which the
        # subagent reads too; only the deep-research tool needs the ids spelled out.
        if has_task and kb_tool == _KB_TOOL_NAME:
            parts.append(
                "- Ao delegar com task uma subtarefa que precise buscar na base ou no espaço de conhecimento, liste de forma explícita em description as bases consultáveis desta vez "
                "e o respectivo knowledge_id (o subagente não vê a lista “bases disponíveis” da conversa e só lê description).\n"
            )
    if has_files:
        parts.append(
            "- Os arquivos enviados pelo usuário ficam em uploads/ da área de trabalho; consulte-os com ls / read_file. Áudio e vídeo enviados (mp3/mp4 etc.) já foram transcritos por ASR para "
            "uploads/*.md: em <uploaded_files>, path é o texto transcrito e name é o nome original; read_file(path) basta para obter o conteúdo.\n"
            "- Arquivos: só grave arquivo quando o usuário pedir um arquivo (relatório, documento, página, planilha etc.) ou quando o conteúdo claramente precisar ser entregue como arquivo; "
            "caso contrário, responda diretamente. O arquivo a entregar deve ser gravado com write_file em output/; produtos intermediários vão para scratch/. "
            "A interface só mostra arquivos realmente gravados em output/: se não gravou, não afirme na resposta que «foi salvo como xxx». "
            "Se o usuário pedir para regenerar ou atualizar um arquivo existente, chame write_file ou edit_file de novo com o conteúdo novo.\n"
        )
        if exports:
            formats = " / ".join("Word(.docx)" if name == "export_docx" else "PDF" for name in exports)
            parts.append(
                f"- Se o usuário pedir {formats}: primeiro grave output/<name>.md com write_file e depois chame {' / '.join(exports)} "
                '(source_path="output/<name>.md") para derivar. No markdown, cite imagens com `![descrição](caminho-relativo)` e não escreva tags HTML cruas.\n'
            )
        if has("check_html"):
            parts.append(
                "- Se o usuário pedir html: grave output/<name>.html com write_file; o arquivo deve ser único, completo e autocontido "
                "(estilos em <style>, scripts em <script>, imagens como data URI ou <svg> inline, sem endereço externo nem caminho relativo). "
                'Depois chame check_html(path="output/<name>.html"): se o relatório tiver ERROR, corrija com edit_file e chame de novo, no máximo 2 rodadas.\n'
            )
    if has_task:
        parts.append(
            '- Para subtarefas mais pesadas, independentes, que exigem várias rodadas de busca ou leitura e cujo resultado pode ser destilado em um resumo, você pode delegar com task ao subagente "general-purpose"; '
            "perguntas simples você mesmo conclui, sem delegar. A resposta final ao usuário e os arquivos a entregar devem ser escritos por você; não delegue.\n"
        )
    if has_data_analyst and has_task:
        source, source_field = _DATA_ANALYST_SOURCE_SKILLS_ZH if skills_present else _DATA_ANALYST_SOURCE_PLAIN_ZH
        head = _DATA_ANALYST_EXEC_HEAD_ZH.format(source=source, source_field=source_field)
        if _DATA_ANALYST_TODO_MENTION not in head:
            raise ValueError(f"direct prompt marker missing: {_DATA_ANALYST_TODO_MENTION!r}")
        parts.append(_direct_line(head.replace(_DATA_ANALYST_TODO_MENTION, "description ou a resposta")))
        parts.append(_DIRECT_DATA_ANALYST_CLARIFY_ZH if has_ask_user else _DIRECT_DATA_ANALYST_CLARIFY_UNATTENDED_ZH)
    parts.append("\n")

    if has_ask_user:
        parts.append(_DIRECT_ASK_USER_RULES_ZH)

    parts.append("# Ferramentas disponíveis\n\n")
    if has_ask_user:
        parts.append("- ask_user(reason, questions): esclarece com o usuário; chame só quando for realmente necessário (o critério está acima, em “Quando perguntar”).\n")
    if has_kb:
        parts.append(f"- {kb_tool}: busca semântica na base ou no espaço de conhecimento autorizado.\n")
    if has_files:
        parts.append(
            "- write_file / read_file / edit_file / ls / glob / grep: ferramentas de arquivo da área de trabalho (o /output/x devolvido pela ferramenta e output/x "
            "são o mesmo arquivo). read_file aceita offset/limit para ler arquivos grandes em partes; grep faz correspondência literal e não aceita regex; "
            'para buscar várias palavras de uma vez, separe-as com | na mesma chamada (por exemplo "receita|despesa"). '
            "Para alterar um arquivo já escrito, use edit_file com substituição local; old_string deve ser o menor trecho que identifique o ponto com unicidade.\n"
        )
    if has("export_docx"):
        parts.append(
            "- export_docx(source_path, dest_path): converte o markdown em output/ para Word (.docx); só depois que o .md correspondente estiver gravado.\n"
        )
    if has("export_pdf"):
        parts.append(
            "- export_pdf(source_path, dest_path): converte o markdown em output/ para PDF; só depois que o .md correspondente estiver gravado.\n"
        )
    if has("check_html"):
        parts.append(
            "- check_html(path): verifica se o html em output/ aparece corretamente no ambiente offline e no quadro de pré-visualização; chame depois de gravar o html.\n"
        )
    if has_task:
        parts.append(
            '- task(description, subagent_type="general-purpose"): delega ao subagente uma subtarefa de pesquisa independente, isolável e mais pesada. '
            "description deve ser autocontida — o subagente não vê o histórico da conversa e só lê description; "
            "inclua todo o fundo, objetivo, restrição e identificador necessários para concluir a subtarefa."
            + (" Não delegue o ato de perguntar ou esclarecer com o usuário.\n" if has_ask_user else "\n")
        )
        if has_data_analyst:
            if _DATA_ANALYST_TOOL_STEP_REF not in _DATA_ANALYST_TOOL_LINE_ZH:
                raise ValueError(f"direct prompt marker missing: {_DATA_ANALYST_TOOL_STEP_REF!r}")
            parts.append(_DATA_ANALYST_TOOL_LINE_ZH.replace(_DATA_ANALYST_TOOL_STEP_REF, "na seção acima, “Consultar banco de negócio”"))
    parts.append("- Além das ferramentas acima, use as demais ferramentas vinculadas nesta execução conforme a descrição de cada uma.\n\n")

    if has_files:
        parts.append(
            "# Resultado de ferramenta grande demais\n\n"
            "Quando o resultado de uma ferramenta for grande demais, o sistema o grava em /large_tool_results/<tool_call_id> e deixa na resposta só o trecho inicial. "
            "Isso significa que o resultado já foi produzido e salvo, não que a execução falhou. Nesse caso, use read_file nesse caminho para recuperar o conteúdo "
            "(se o arquivo for grande, pagine com offset/limit) ou use grep em /large_tool_results/ pela palavra-chave; "
            "**nunca execute de novo a chamada que gerou esse resultado**.\n\n"
        )
    if has_code_interpreter:
        parts.append(_CODE_INTERPRETER_RULES_ZH)
    parts.append(
        "# Estilo\n\n- Seja conciso; não acrescente explicações extras entre chamadas de ferramenta.\n- Não invente fatos; ao responder com base em material recuperado, o material prevalece.\n"
        # The chat renders echarts code blocks; this lived in the workbench template (design 决策 15).
        "- Quando precisar mostrar dados em gráfico na resposta, emita um bloco de código que comece com ```echarts e cujo conteúdo seja o option do ECharts, "
        "em JSON válido (chaves entre aspas duplas, sem funções nem comentários).\n"
    )
    return "".join(parts)


def _build_researcher_prompt(
    has_knowledge_base: bool,
    has_web_search: bool = False,
    citation_handles: bool = False,
    kb_tool_name: str = _KB_TOOL_NAME,
) -> str:
    """Resolve the researcher subagent prompt (same lockstep rule as the main one).

    The subagent receives search_knowledge_base only when it is in the filtered
    tool subset (_subagent_tools), which mirrors the main graph; advertise it only
    when it is actually available.
    """
    media_line = " Nos anexos de áudio e vídeo, path é o texto transcrito por ASR (.md) e name é o nome original do envio; isso não é erro de extensão."
    if has_knowledge_base:
        research_line = (
            f"- Use de preferência {kb_tool_name} para buscar na base ou no espaço de conhecimento, e use read_file / ls para ler o material já existente na área de trabalho.{media_line}"
        )
    else:
        research_line = (
            "- Use read_file / ls para ler o material já existente na área de trabalho; esta vez não há base nem espaço de conhecimento consultável, "
            "não chame nenhuma ferramenta de busca em base de conhecimento e conclua com o material disponível e o próprio conhecimento."
            f"{media_line}"
        )
    if (has_knowledge_base or has_web_search) and citation_handles:
        # F069 P1: the researcher hands back handles, in place, at sentence ends.
        citation_handoff = (
            "- O número de fonte do resultado da busca (como S3) deve aparecer literalmente no fim da frase correspondente da sua última mensagem, escrito [S3], "
            "para o agente principal inserir no relatório; não o transforme em lista de referências nem em nome da fonte.\n"
        )
    elif has_knowledge_base or has_web_search:
        citation_handoff = (
            "- O identificador de fonte do resultado da busca (base de conhecimento `<chunk_id>`, web `citation_key`) deve aparecer **literalmente** na sua "
            "última mensagem, para o agente principal inserir no relatório; não o reescreva, traduza nem transforme em lista de referências.\n"
        )
    else:
        citation_handoff = ""
    return _LINSIGHT_RESEARCHER_PROMPT_TEMPLATE_ZH.replace("__KB_RESEARCH_LINE__", research_line).replace(
        "__CITATION_HANDOFF_LINE__", citation_handoff
    )


def _loads_tolerant(s: str) -> object | None:
    """``json.loads`` first; on failure fall back to ``json_repair`` (which fixes
    unescaped quotes, missing brackets, trailing junk, …). Returns the parsed
    object, or ``None`` when even the repair yields nothing usable."""
    s = s.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        return json_repair.loads(s)
    except Exception:
        return None


def _recover_question_items(s: str) -> list[dict]:
    """Recover one or more question dicts from a single string element.

    A well-behaved model puts each question object (or a plain question string)
    as its own list element. A misbehaving one (observed live, session
    9aef4773…) stringifies the WHOLE remaining ``questions`` array into a single
    element AND drops its opening ``[{"question": "`` while leaving inner quotes
    unescaped — so ``json.loads`` fails and the old code wrapped the entire 500‑char
    blob as one bogus question's text (the user then saw raw JSON). Here we:
      - treat a marker-free string as a legitimate open-ended question (unchanged);
      - otherwise try a few reconstructions (raw / bracket-wrapped / opening-prefix
        restored) through ``_loads_tolerant`` and keep the variant yielding the most
        question-bearing dicts. Recovers nothing usable ⇒ ``[]`` (degrade, never a blob).
    """
    s = s.strip()
    if not s:
        return []
    # No JSON structure at all → a plain prose question.
    if not any(marker in s for marker in ('"question"', '"options"', "{", "[")):
        return [{"question": s}]
    candidates = [s, "[" + s + "]"]
    # Only restore a dropped opening ``[{"question"…`` when the blob actually looks
    # like it lost its head (starts mid-value, not with ``{``/``[``). Two shapes seen:
    #   - the blob RETAINED the ``: "`` separator (starts ``: "…``) → prepend only
    #     ``[{"question"`` so the first question comes back CLEAN (observed live with
    #     deepseek-v4-flash, session b28d0dc6);
    #   - it also dropped ``: "`` (starts mid-value) → prepend the full ``[{"question": "``.
    # The clean-separator variant is tried first so it wins ties over the noisier one.
    # This targets the observed failure precisely without corrupting a complete dict
    # that merely lacks a ``question`` key into a bogus one.
    if not s.startswith(("{", "[")):
        candidates.append('[{"question"' + s)
        candidates.append('[{"question": "' + s)
    best: list[dict] = []
    for cand in candidates:
        parsed = _loads_tolerant(cand)
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict):
            items = [parsed]
        else:
            items = []
        qs = [q for q in items if isinstance(q, dict) and str(q.get("question", "")).strip()]
        if len(qs) > len(best):
            best = qs
    return best


def _looks_like_crammed_questions_array(text: str) -> bool:
    """True when a string is itself a serialized ``questions`` array rather than a
    natural-language question. The tell-tale is quoted JSON keys — ``"options"``
    together with ``"question"`` or ``"multiple"`` — which a real question never
    contains verbatim. Gates the Case-D re-expansion in ``_normalize_to_dicts`` (a
    dict whose ``question`` VALUE is a crammed array) AND the top-level malformed-
    string recovery, so ordinary prose is never mangled: prose that merely mentions
    the word ``options`` unquoted, or uses ``{}`` placeholders, does NOT match
    because the markers are the quoted-key forms, and a bare non-JSON string still
    degrades to ``[]`` (park with reason only) instead of becoming a bogus question."""
    return '"options"' in text and ('"question"' in text or '"multiple"' in text)


def _normalize_to_dicts(value: object) -> list[dict]:
    """Structural normalization shared by ``_coerce_questions`` and
    ``_salvage_options_only``: parse the (possibly stringified, or per-item
    stringified) ``questions`` payload into a flat list of dict candidates WITHOUT
    the final "must carry question text" filter. The result MAY include options-only
    dicts and debris — each caller applies its own keep-rule. Degrades to ``[]``
    (never raises) on anything unparseable.
    """
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        # A malformed top-level string still gets one recovery pass — but ONLY when it
        # is clearly a crammed structured array (JSON-key markers); arbitrary prose
        # degrades to [] (park with reason only), never a bogus question. The more
        # common failure is a malformed element INSIDE a list, handled below.
        try:
            value = json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            return _recover_question_items(stripped) if _looks_like_crammed_questions_array(stripped) else []
    if isinstance(value, dict):
        # a single question object passed bare instead of inside an array
        value = [value]
    if not isinstance(value, list):
        return []

    out: list[dict] = []
    for item in value:
        if isinstance(item, dict):
            # Case D: a model may cram the WHOLE questions array into a single dict's
            # ``question`` VALUE as a serialized (usually unescaped) blob — observed
            # live with deepseek-v4-flash (session b28d0dc6): the value carried nested
            # ``"options"``/``"question"`` keys and the user saw raw JSON as the title.
            # Re-expand it into the real question dicts; otherwise keep the dict as-is.
            qtext = str(item.get("question", ""))
            if _looks_like_crammed_questions_array(qtext):
                recovered = _recover_question_items(qtext)
                if recovered:
                    out.extend(recovered)
                    continue
            out.append(item)
        elif isinstance(item, str):
            out.extend(_recover_question_items(item))
        elif isinstance(item, list):
            # a smuggled nested array of question dicts
            out.extend(q for q in item if isinstance(q, dict))
    # ``question`` may arrive as a list / dict / null instead of text; str() on those
    # would show a repr blob (or the literal "None") as the card title.
    return [
        {**q, "question": _coerce_text(q["question"])} if "question" in q and not isinstance(q["question"], str) else q
        for q in out
        if isinstance(q, dict)
    ]


def _coerce_text(value: object) -> str:
    """Coerce a model-supplied text field (a question title) to plain text.

    Models occasionally wrap the text in a list (``["你的目标？"]``) or an object
    (``{"text": "你的目标？"}``); ``str()`` on those showed a Python-repr blob.
    Take the first non-empty text found; anything else (None, numbers-only debris
    in containers) yields ``""`` so the caller's "must carry question text" rule
    still applies.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list | tuple):
        for x in value:
            text = _coerce_text(x)
            if text:
                return text
        return ""
    if isinstance(value, dict):
        for key in ("question", "text"):
            text = _coerce_text(value.get(key))
            if text:
                return text
        return ""
    return str(value).strip()


_FALSY_STRINGS = {"", "false", "0", "no", "n", "não", "nao", "escolha única", "escolha unica", "否", "单选", "none", "null"}


def _coerce_bool(value: object) -> bool:
    """Coerce ``multiple`` to a bool. ``bool("false")`` is True, so a model that
    sends the flag as a string would turn every single-choice question into a
    multi-select one."""
    if isinstance(value, str):
        return value.strip().lower() not in _FALSY_STRINGS
    if isinstance(value, bool | int | float):
        return bool(value)
    return False


def _coerce_options(value: object) -> list[str]:
    """Flatten the ``options`` of one question into a clean ``list[str]``.

    Some models nest each option one level deeper than the last — observed live on
    120 test (task 70bf89eb…): ``[["a", ["b", ["c", ["d"]]]]]`` — or wrap the whole
    list once more (``[["a"]]``). ``str()`` on such an element showed the user a
    Python-repr blob like ``['a', ['b', ...]]`` as ONE option. Walk nested lists
    depth-first (order preserved), parse a string element that is itself a JSON
    array, and drop empties / duplicates. A bare string becomes a single option.
    """
    out: list[str] = []

    def walk(v: object) -> None:
        if v is None:
            return
        if isinstance(v, list | tuple):
            for x in v:
                walk(x)
            return
        if isinstance(v, dict):
            # an option smuggled as {"label": ...}/{"text": ...}; keep its text value
            for key in ("label", "text", "value", "option"):
                if str(v.get(key, "")).strip():
                    walk(v[key])
                    return
            return
        text = str(v).strip()
        if not text:
            return
        if text.startswith("[") and text.endswith("]"):
            parsed = _loads_tolerant(text)
            if isinstance(parsed, list):
                walk(parsed)
                return
        if text not in out:
            out.append(text)

    walk(value)
    return out


def _coerce_when(value: object, known: dict[str, list[str]]) -> dict | None:
    """Keep a question's ``when`` condition ({"id", "option"}) only if it points at an
    EARLIER question of the same card and at one of that question's options. A bad
    condition is dropped, so the question is always shown instead of the whole card
    failing."""
    if value is None:
        return None
    if isinstance(value, str):
        value = _loads_tolerant(value)
    if isinstance(value, dict):
        qid, option = str(value.get("id") or "").strip(), str(value.get("option") or "").strip()
        if option and option in known.get(qid, ()):
            return {"id": qid, "option": option}
    logger.warning("ask_user: dropping invalid question condition {!r}", value)
    return None


def _coerce_questions(value: object) -> list[dict]:
    """Normalize the ``questions`` arg into a clean ``list[dict]``, tolerating
    models that stringify nested tool arguments.

    Some non-OpenAI models (observed with qwen3.7-max) serialize the whole
    ``questions`` array — or each question object — as a JSON *string* on the
    OpenAI-compatible function-calling path. Strict ``list[dict]`` validation
    then rejects it ("Input should be a valid list") before ``ask_user`` ever
    runs, so the model retries the same malformed call forever and never parks.

    This coercion recovers the intended structure. Beyond valid-JSON strings it
    also salvages MALFORMED ones via ``_recover_question_items`` (``json_repair``)
    — e.g. a whole array crammed into one list element with unescaped quotes and a
    missing opening bracket. Every step degrades rather than raises: an
    unrecoverable payload becomes ``[]`` (ask_user still parks with reason only),
    and a partially-recovered item that yields no real question is dropped — the
    user never sees a raw JSON blob as a question.

    Keeps only items carrying real question text; options-only dicts are dropped
    here (a bare options list with no question text), but recovered separately by
    ``_salvage_options_only`` when ``ask_user`` would otherwise have nothing to show.
    """
    return [q for q in _normalize_to_dicts(value) if str(q.get("question", "")).strip()]


# ② options-only salvage uses a NEUTRAL question title rather than the model's
# ``reason``: the reason is already shown as the clarify card HEADER (stream_event_
# mapper maps interrupt ``reason`` -> ``call_reason``), so repeating it as the body
# question text would duplicate it on screen. The frontend drops a tool_call whose
# question is empty (parseClarifyRequest), so a non-empty placeholder is required for
# the options to render at all.
_SALVAGE_QUESTION_TITLE = "Escolha uma das opções abaixo"


def _salvage_options_only(value: object) -> list[dict]:
    """② options-only salvage. When the model passed option lists but forgot the
    question text, ``_coerce_questions`` drops them (no ``question`` key) and the
    card would degrade to a blank free-text box. Instead keep the options under a
    neutral placeholder title (``_SALVAGE_QUESTION_TITLE``) so the card renders the
    clickable options — a renderable card without a wasted retry round-trip. Only
    fires for dicts that have real options but no question text; pure debris (neither
    question nor options) is still dropped.
    """
    salvaged: list[dict] = []
    for q in _normalize_to_dicts(value):
        if str(q.get("question", "")).strip():
            continue  # has text — already kept by _coerce_questions
        options = _coerce_options(q.get("options"))
        if options:
            salvaged.append(
                {"question": _SALVAGE_QUESTION_TITLE, "options": options, "multiple": _coerce_bool(q.get("multiple"))}
            )
    return salvaged


# ① empty-questions self-heal. The model usually HAS the questions in its reasoning
# (observed live: thinking lists 4 questions) but failed to fill the param, so the
# coerced result is empty and the card degrades to a blank free-text box. Return
# this actionable correction as a NORMAL tool result (ToolMessage) so the agent loop
# continues and the model re-calls WITH structure — instead of immediately parking
# on an empty card. Capped at ONE nudge per turn via ``_empty_retry_count`` so a
# model that still cannot structure parks free-text rather than looping: this keeps
# the 2026-06-22 no-infinite-retry guarantee (we never hard-reject + spin forever).
# The marker is a substring of the hint so a later call can detect "already nudged".
_EMPTY_QUESTIONS_RETRY_MARKER = "questions está vazio e não é possível gerar o cartão estruturado de esclarecimento"
_EMPTY_QUESTIONS_RETRY_HINT = (
    "Na chamada anterior de ask_user, "
    + _EMPTY_QUESTIONS_RETRY_MARKER
    + ". Chame ask_user de novo uma única vez e passe as perguntas a confirmar como array JSON em questions — "
    + 'cada item no formato {"question": "texto completo da pergunta", "options": ["opção 1", "opção 2", "opção 3"], "multiple": false}: '
    "faça tantas perguntas quantas forem as lacunas críticas, cada uma de preferência com 2 a 4 opções para o usuário escolher; só deixe options vazio quando a pergunta realmente não admitir opções. "
    "Não coloque a pergunta no texto de reason e não envie questions vazio de novo."
)


def _empty_retry_count(state: object) -> int:
    """How many times THIS turn ``ask_user`` already returned the empty-questions
    corrective hint. Caps the self-heal nudge at one (then degrade to a free-text
    park) so a model that cannot produce structured questions never loops. Reads the
    message history injected via ``InjectedState``; tolerant of a missing / None
    state (returns 0 → one nudge allowed) and of both message-object and dict shapes.
    A new user turn (``human`` message) re-arms the nudge.
    """
    messages = None
    if isinstance(state, dict):
        messages = state.get("messages")
    elif state is not None:
        messages = getattr(state, "messages", None)
    if not messages:
        return 0
    count = 0
    for m in messages:
        if isinstance(m, dict):
            role = m.get("type") or m.get("role")
            content = m.get("content")
        else:
            role = getattr(m, "type", None)
            content = getattr(m, "content", None)
        if role in ("human", "user"):
            count = 0  # current-turn boundary: a fresh user turn re-arms the nudge
        elif role == "tool" and isinstance(content, str) and _EMPTY_QUESTIONS_RETRY_MARKER in content:
            count += 1
    return count


@tool
async def ask_user(
    reason: str,
    questions: list[dict] | list[Any] | dict | str | None = None,
    state: Annotated[dict | None, InjectedState] = None,
) -> str:
    """Quando for preciso que o usuário complete informação, escolha ou confirme, chame esta ferramenta para pausar a tarefa e perguntar; depois da resposta, a tarefa continua sozinha.

    Só esta ferramenta pausa de verdade à espera da entrada do usuário — não faça a pergunta em texto comum e encerre a tarefa.

    Args:
        reason: explicação geral, no mesmo idioma da entrada do usuário (por exemplo, “para montar o plano, confirme antes as perguntas abaixo”).
        questions: array estruturado de perguntas (passe como array JSON, não serialize como string); cada item no formato
            {"question": "título da pergunta", "options": ["opção 1", "opção 2"], "multiple": false}.
            options vazio significa entrada livre; multiple=true significa múltipla escolha. Omita questions só quando realmente não houver
            pergunta estruturada e bastar uma explicação geral.
            Quando uma pergunta posterior depender da resposta anterior: acrescente "id" à anterior e, na seguinte,
            "when": {"id": "id da pergunta anterior", "option": "uma opção da pergunta anterior"};
            o usuário só vê a pergunta seguinte se escolher essa opção.
            Não use aspas duplas inglesas no texto (isso quebra o parâmetro JSON); para citar, use «» ou “”.

    Returns:
        O texto da resposta do usuário.
    """
    coerced = _coerce_questions(questions)
    if not coerced:
        # ② options provided but the question text was dropped → keep the options.
        coerced = _salvage_options_only(questions)
    if not coerced:
        # ① nudge the model once to resubmit structured questions; on the second
        # empty call this turn, fall through and park free-text (reason-only card).
        if _empty_retry_count(state) == 0:
            return _EMPTY_QUESTIONS_RETRY_HINT
    tool_calls = []
    known: dict[str, list[str]] = {}  # id -> options of the questions placed so far
    for i, q in enumerate(coerced):
        options = _coerce_options(q.get("options"))
        qid = str(q.get("id") or "").strip() or f"q_{i}"
        while qid in known:
            qid = f"{qid}_{i}"
        args = {
            # Both coerced and salvaged items already carry non-empty text; the
            # placeholder is a last-resort guard so a tool_call is never dropped
            # by the frontend for an empty question (it would NOT duplicate the
            # reason header — that is exactly why _SALVAGE_QUESTION_TITLE is used).
            "question": str(q.get("question", "")).strip() or _SALVAGE_QUESTION_TITLE,
            "options": options,
            "multiple": _coerce_bool(q.get("multiple")),
        }
        if (when := _coerce_when(q.get("when"), known)) is not None:
            args["when"] = when
        known[qid] = options
        tool_calls.append({"id": qid, "name": "clarify", "args": args})
    return interrupt({"reason": reason, "params": {"tool_calls": tool_calls}})


def _is_web_citation_tool(tool: object) -> bool:
    """web_search and web_fetch (F085) both return citable web pages."""
    from bisheng.citation.domain.services.citation_prompt_helper import is_web_citation_tool

    return is_web_citation_tool(tool)


# Grounding for knowledge / web results, both profiles (design 决策 15). It used to
# live only in the workbench template an administrator could edit or clear.
_GROUNDING_RULES_HEADER = "# Base da recuperação"
_GROUNDING_RULES_ZH = (
    f"\n\n{_GROUNDING_RULES_HEADER}\n\n"
    "- Só responda com base na recuperação quando o resultado tiver conteúdo claramente relacionado à pergunta e suficiente para sustentar a conclusão. "
    "Se o resultado estiver vazio, não tiver relação com a pergunta ou for insuficiente, diga com clareza que não encontrou base confiável.\n"
    "- Trechos de documento, imagens e números de fonte só podem vir do resultado da recuperação. Se não houver base correspondente, diga que não encontrou; "
    "não escreva «segundo o resultado da busca» nem «o material mostra»."
)


def _with_citation_rules(prompt: str, enabled: bool, handles: bool = False, daily: bool = False) -> str:
    """Append the citation rules when the run actually has a citable tool.

    ``handles=False``: the shared citation.yaml backstop (real U+E200 markers,
    verbatim ids) that daily chat / knowledge space / channel also teach.
    ``handles=True`` (F069 P1, ``scope.enabled``): the short [Sn] contract from
    citation_handles.yaml instead — the write boundary turns the handles back
    into markers, so the downstream contract is unchanged. The gate stays here:
    no KB / web tool → nothing to cite → no rules.
    """
    if not enabled or not prompt:
        return prompt
    if handles and daily:
        # F004: the direct profile answers in the chat, so it gets the daily-chat
        # wording of the same [Sn] contract (F075); both share one section header.
        from bisheng.citation.domain.services.daily_citation_handles import ensure_daily_handle_rules

        ruled = ensure_daily_handle_rules(prompt)
    elif handles:
        from bisheng.citation.domain.services.citation_handle_service import ensure_handle_rules

        ruled = ensure_handle_rules(prompt)
    else:
        from bisheng.citation.domain.services.citation_prompt_helper import ensure_citation_rules

        ruled = ensure_citation_rules(prompt)
    # Idempotent like the rules themselves: the section is added once.
    if _GROUNDING_RULES_HEADER in ruled:
        return ruled
    return ruled + _GROUNDING_RULES_ZH


async def _annotate_web_search_items(output: Any) -> tuple[Any, list]:
    """Annotate a web_search JSON list with citation keys.

    Returns ``(annotated_output, registry_items)``; a non-JSON / non-list payload
    is passed through untouched with an empty item list.
    """
    from bisheng.citation.domain.services.citation_prompt_helper import (
        annotate_web_results_with_citations,
        cache_citation_registry_items,
        collect_web_citation_registry_items,
    )

    if not isinstance(output, str):
        return output, []
    try:
        results = json.loads(output)
    except json.JSONDecodeError:
        return output, []
    envelope = results if isinstance(results, dict) and set(results) == {"response", "web_results"} else None
    results = envelope["web_results"] if envelope else results
    if not isinstance(results, list) or any(not isinstance(item, dict) for item in results):
        return output, []
    annotated = annotate_web_results_with_citations(results)
    items = collect_web_citation_registry_items(annotated)
    # Hand back the snippet-level items, not what the cache returns: the cache
    # groups them per page and those records carry no ``key`` / ``itemId``, so a
    # handle would map to a bare ``websearch_xxx`` that no marker parser accepts.
    await cache_citation_registry_items(items)
    return json.dumps({**envelope, "web_results": annotated} if envelope else annotated, ensure_ascii=False), list(
        items
    )


async def _annotate_web_search_output(output: Any) -> Any:
    annotated, _items = await _annotate_web_search_items(output)
    return annotated


class _LinsightWebCitationWrapper(BaseTool):
    """Register web_search hits and web_fetch pages into the citation runtime cache (F047, F085).

    F069: when a per-run ``scope`` (LinsightCitationScope) is bound, every hit is
    also reported to it so the completion audit can count the sources this run
    has seen — inside the researcher sub-graph too, which reuses this instance.
    """

    name: str
    description: str
    args_schema: Annotated[ArgsSchema | None, SkipValidation()] = PydanticField(default=None)
    tool: BaseTool
    scope: Any = None
    # F085: one source per fetched URL for this run, the researcher included
    fetched_pages: Any = PydanticField(default=None, exclude=True)

    @classmethod
    def wrap(cls, inner: BaseTool, scope: Any = None) -> BaseTool:
        return cls(
            name=inner.name,
            description=inner.description,
            args_schema=inner.args_schema,
            tool=inner,
            scope=scope,
        )

    def _run(self, *args, **kwargs):
        return "not supported in sync mode, please use async version"

    async def _arun(self, config=None, **kwargs):
        # ToolNode's default error handling re-raises anything but an argument
        # validation error, so one search timeout or upstream 5xx would abort the
        # whole run. Hand the failure to the model as the tool result instead; it
        # can retry with another query or finish with what it already has.
        is_fetch = self._is_fetch()
        try:
            output = await self.tool.ainvoke(kwargs, config=config)
        except Exception as e:
            logger.warning(f"{self.tool.name} failed, returning the error to the model: {e!r}")
            return f"Falha ao ler a página: {e}" if is_fetch else f"Falha na busca na web: {e}"
        try:
            if is_fetch:
                annotated, items = await self._annotate_fetched_page(output)
            else:
                annotated, items = await _annotate_web_search_items(output)
            if self.scope is not None and items:
                await self.scope.record_seen(items)
                if getattr(self.scope, "enabled", False):
                    annotated = await _rewrite_web_results_with_handles(self.scope, annotated, items)
            return annotated
        except Exception:
            logger.opt(exception=True).warning(f"{self.tool.name} citation annotate failed; returning bare result")
            return output

    def _is_fetch(self) -> bool:
        from bisheng.citation.domain.services.citation_prompt_helper import is_web_fetch_tool

        return is_web_fetch_tool(self.tool)

    async def _annotate_fetched_page(self, output: Any) -> tuple[Any, list]:
        from bisheng.citation.domain.services.citation_prompt_helper import (
            FetchedPageCitationRegistry,
            annotate_fetched_page_with_citation,
            cache_citation_registry_items,
        )

        if self.fetched_pages is None:
            self.fetched_pages = FetchedPageCitationRegistry()
        annotated, items = annotate_fetched_page_with_citation(output, self.fetched_pages)
        if items:
            await cache_citation_registry_items(items)
        return annotated, list(items)


async def _rewrite_web_results_with_handles(scope: Any, annotated: Any, items: list) -> Any:
    """F069 P1: show the model ``"ref": "S7"`` instead of the registry key.

    Allocation failure (empty mapping) keeps the F047 shape untouched so the
    model still has a citable id.
    """
    from bisheng.citation.domain.services.citation_handle_service import (
        assign_handles,
        rewrite_web_results_with_handles,
    )

    handles = await assign_handles(scope, items)
    return rewrite_web_results_with_handles(annotated, handles, getattr(scope, "entries", None))


def _wrap_linsight_web_citation_tools(tools: Sequence, scope: Any = None) -> list:
    wrapped = []
    for tool_obj in tools:
        # F004: a tool from the unified assembly may already carry the daily-chat
        # citation wrapper (it registers the hits and shows the handles itself).
        # Wrapping it again would annotate an annotated result.
        already_cited = getattr(tool_obj, "citation_collector", None) is not None
        if _is_web_citation_tool(tool_obj) and isinstance(tool_obj, BaseTool) and not already_cited:
            wrapped.append(_LinsightWebCitationWrapper.wrap(tool_obj, scope=scope))
        else:
            wrapped.append(tool_obj)
    return wrapped


def _bind_linsight_citation_scope(tools: Sequence, scope: Any) -> list:
    """Attach the run's citation scope to every retrieval tool (F069).

    Knowledge-base tools get the scope as a field; web_search tools are wrapped
    with it. The researcher sub-agent later receives the SAME instances via
    ``_subagent_tools``, so its retrieval is counted as well.
    """
    if scope is not None:
        for tool_obj in tools:
            if hasattr(tool_obj, "citation_scope"):
                try:
                    tool_obj.citation_scope = scope
                except Exception:
                    logger.opt(exception=True).warning("failed to bind citation scope to tool")
    return _wrap_linsight_web_citation_tools(tools, scope=scope)


def _subagent_tools(tools: Sequence[BaseTool]) -> list[BaseTool]:
    """Filter the main-graph tool list down to the researcher subagent's subset.

    Decision 4 (design #1 §4.3): a BLACKLIST — every tool is allowed for the
    subagent unless it appears in _SUBAGENT_TOOL_DENY (HITL / write side-effects)
    or _KNOWN_HITL_TOOL_NAMES (runtime double safety). ``tools`` here is the
    factory's ``tools`` arg (user-configured MCP/business tools +
    init_linsight_tools' SearchKnowledgeBase); it does NOT contain ask_user, which
    the factory injects separately into the MAIN graph only.

    The returned list MUST be passed as the subagent spec's explicit ``tools`` key
    so deepagents does NOT fall back to inheriting ``[*tools, ask_user]``
    (graph.py:694 in deepagents 0.6.12 — an explicit ``tools`` means the subagent
    gets ONLY those). The subagent still receives ls/read_file/write_file/edit_file
    + write_todos from its own middleware stack (graph.py:643-652), sharing the
    main WorkspaceBackend.
    """
    return [t for t in tools if t.name not in _SUBAGENT_TOOL_DENY and t.name not in _KNOWN_HITL_TOOL_NAMES]


def _researcher_source_middleware(citation_scope) -> list:
    from bisheng.linsight.domain.services.citation_source_middleware import LinsightCitationSourceMiddleware

    return [LinsightCitationSourceMiddleware(citation_scope, is_subagent=True)]


def _build_researcher_subagent(tools: Sequence[BaseTool], citation_handles: bool = False) -> dict:
    """Build the single MVP researcher subagent spec (deepagents ``SubAgent``).

    Design #1 §4.1 (MVP = one researcher) / §4.2 (decision 1: same-name override).

    - ``name="general-purpose"``: providing our own spec with this name SUPPRESSES
      deepagents' auto-injected default general-purpose subagent (graph.py:717 in
      deepagents 0.6.12), so the unsafe default GP — which would inherit
      ``[*tools, ask_user]`` — never gets built. The model decides whether to
      delegate from ``description``, not ``name``, so the honest description below
      is what actually steers it.
    - ``tools=_subagent_tools(tools)``: explicit subset (blacklist). Explicit
      ``tools`` is REQUIRED so the subagent does not inherit ask_user (§4.3).
    - NO ``model`` key: the subagent inherits the parent's per-task tenant model
      (graph.py:633 ``spec.get("model", model)``).
    - NO ``permissions`` / ``interrupt_on`` keys: this is the SAFETY BASIS
      (design §3.1). Without them the subagent stack carries no
      HumanInTheLoopMiddleware and no filesystem interrupts, so the subagent has
      NO interrupt source at all — root cause B (HITL not bubbling out of a
      subgraph) cannot recur because the subagent simply cannot interrupt.
    """
    sub_tools = _subagent_tools(tools)
    kb_tool = _kb_tool_name(sub_tools)
    has_kb = kb_tool is not None
    has_web = any(_is_web_citation_tool(t) for t in sub_tools)
    return {
        "name": "general-purpose",
        "description": (
            "Para subtarefas isoladas de pesquisa ou análise: busca e lê o material em várias rodadas, em contexto independente, "
            "e devolve um resumo estruturado, destilado e com fontes; quando vários materiais forem pesquisados de forma independente, convém entregar um material a cada subagente. "
            "Ele não pode perguntar ao usuário e não redige nem monta o entregável final."
        ),
        "system_prompt": _with_citation_rules(
            _build_researcher_prompt(
                has_kb,
                has_web_search=has_web,
                citation_handles=citation_handles,
                kb_tool_name=kb_tool or _KB_TOOL_NAME,
            ),
            has_kb or has_web,
            handles=citation_handles,
        ),
        "tools": sub_tools,
    }


def _data_analyst_tools(tools: Sequence[BaseTool]) -> list[BaseTool]:
    """ALLOW-list for the data-analyst: the code interpreter only.

    Unlike the researcher's deny-list, retrieval / web / MCP tools would only
    distract a database task. The framework file tools (ls / read_file /
    write_file / edit_file / glob / grep) and write_todos still come from the
    subagent's own middleware stack, as for the researcher.
    """
    return [t for t in tools if getattr(t, "name", None) == CODE_INTERPRETER_TOOL]


def _build_data_analyst_subagent(tools: Sequence[BaseTool]) -> dict | None:
    """F013: the read-only data-analyst subagent spec, or None without an executor.

    Same safety basis as the researcher: explicit ``tools`` (never ask_user), no
    ``model`` / ``permissions`` / ``interrupt_on`` keys, so it has no interrupt
    source. Without bisheng_code_interpreter it cannot reach a database at all,
    so it is not assembled and the main prompt does not mention it.
    """
    sub_tools = _data_analyst_tools(tools)
    if not sub_tools:
        return None
    return {
        "name": _DATA_ANALYST_NAME,
        "description": (
            "Para subtarefas de análise que consultam banco de negócio: lê o SKILL.md indicado pelo chamador para obter a conexão e o critério, "
            "executa SELECT somente leitura, cálculos e gráficos no executor de código, e devolve conclusão, números-chave, SQL executado e caminhos de arquivo. "
            "O chamador deve informar na descrição a pergunta, o caminho da habilidade, o critério e o diretório scratch. "
            "Ele não pode perguntar ao usuário; diante de ambiguidade que só o usuário conhece, devolve NEED_CLARIFICATION; também não produz o entregável final."
        ),
        "system_prompt": _DATA_ANALYST_PROMPT_TEMPLATE_ZH.replace(
            "__CODE_INTERPRETER_RULES__", _CODE_INTERPRETER_RULES_ZH
        ),
        "tools": sub_tools,
    }


# Appended to a 可用技能 row. Not written into SKILL.md.
SKILL_SELECTED_NOTE = "O usuário selecionou esta habilidade"
SKILL_TOOL_UNAVAILABLE_NOTE = "A ferramenta exigida por esta habilidade não está disponível no momento"
# deepagents always binds these on the main graph. A skill that names one of
# them is not missing a tool. ``execute`` is omitted: it is filtered per run.
_FRAMEWORK_TOOL_NAMES = frozenset({"ls", "read_file", "write_file", "edit_file", "glob", "grep", "task"})
_ALWAYS_AVAILABLE_TOOL_NAMES = frozenset({"ask_user", "export_docx", "export_pdf"})


def task_tool_names(tools, *, has_code_interpreter: bool) -> set[str]:
    """Tools this run can actually call, including the framework file tools."""
    names = {getattr(tool, "name", None) for tool in tools or []}
    names.discard(None)
    names.update(_FRAMEWORK_TOOL_NAMES)
    names.update(_ALWAYS_AVAILABLE_TOOL_NAMES)
    if has_code_interpreter:
        names.add(CODE_INTERPRETER_TOOL)
    return names


def _skill_line_notes(skill: dict, selected: set[str], available: set[str]) -> str:
    """Sentences for one 可用技能 row. Empty when the row stays as listed."""
    notes: list[str] = []
    name = skill.get("name")
    if name and name in selected:
        notes.append(SKILL_SELECTED_NOTE)
    allowed = [item for item in (skill.get("allowed_tools") or []) if item]
    if allowed and any(item not in available for item in allowed):
        notes.append(SKILL_TOOL_UNAVAILABLE_NOTE)
    return " ".join(notes)


def annotate_available_skills(text: str, skills: list[dict], selected: set[str], available: set[str]) -> str:
    """Append the selection and missing-tool sentences onto existing skill rows."""
    notes = {skill.get("name"): _skill_line_notes(skill, selected, available) for skill in skills}
    notes = {name: note for name, note in notes.items() if name and note}
    if not notes:
        return text
    lines = []
    for line in text.split("\n"):
        rewritten = line
        for name, note in notes.items():
            marker = f"- **{name}**:"
            if marker in line and note not in line:
                rewritten = f"{line} {note}"
                break
        lines.append(rewritten)
    return "\n".join(lines)


def _state_dict(state) -> dict:
    if isinstance(state, dict):
        return state
    return {}


class SkillSelectionMiddleware(AgentMiddleware):
    """Mark checked skills and unavailable tools on the 可用技能 rows.

    Sits after deepagents' ``SkillsMiddleware``. That middleware already wrote
    the list from ``skills_metadata``; this one only edits those rows. It does
    not read ``SKILL.md`` again, so a checkpoint that already has
    ``skills_metadata`` is left on disk as-is.
    """

    def __init__(
        self,
        selected_names: list[str] | None,
        tool_names: set[str] | list[str] | None,
        session=None,
        skill_row_enabled=None,
    ) -> None:
        super().__init__()
        self.tools = []
        self._selected = set(selected_names or [])
        self._available = set(tool_names or [])
        # Read at call time. Provisioning updates the snapshot after the tools exist.
        self._session = session
        # Test seam. Production loads the row on each code run.
        self._skill_row_enabled = skill_row_enabled

    @property
    def name(self) -> str:
        return "LinsightSkillSelection"

    def _rewrite(self, request):
        skills = _state_dict(getattr(request, "state", None)).get("skills_metadata") or []
        system_message = getattr(request, "system_message", None)
        if not skills or system_message is None:
            return request
        blocks = []
        changed = False
        for block in system_message.content_blocks:
            text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if not isinstance(text, str):
                blocks.append(block)
                continue
            rewritten = annotate_available_skills(text, skills, self._selected, self._available)
            if rewritten == text:
                blocks.append(block)
                continue
            changed = True
            if isinstance(block, dict):
                blocks.append({**block, "text": rewritten})
            else:
                blocks.append({"type": "text", "text": rewritten})
        if not changed:
            return request
        return request.override(system_message=SystemMessage(content_blocks=blocks))

    def _missing_reply(self, request) -> ToolMessage | None:
        call = getattr(request, "tool_call", None) or {}
        name = call.get("name")
        if not name or getattr(request, "tool", None) is not None or name in self._available:
            return None
        skills = _state_dict(getattr(request, "state", None)).get("skills_metadata") or []
        declared = {
            tool_name
            for skill in skills
            for tool_name in (skill.get("allowed_tools") or [])
            if tool_name and tool_name not in self._available
        }
        if name not in declared:
            return None
        # Not status="error": a repeated error result would trip the tool-loop
        # breaker and end the task. The skill stays usable for everything else.
        return ToolMessage(content=SKILL_TOOL_UNAVAILABLE_NOTE, tool_call_id=call.get("id") or "", name=name)

    def _snapshot(self) -> list[dict] | None:
        if self._session is None:
            return None
        return getattr(self._session, "skill_snapshot", None)

    def _enabled_sync(self, skill_id: int) -> bool | None:
        if self._skill_row_enabled is not None:
            return self._skill_row_enabled(skill_id)
        from bisheng.linsight.domain.services.skill_runtime_guard import load_skill_enabled_sync

        return load_skill_enabled_sync(skill_id)

    async def _enabled(self, skill_id: int) -> bool | None:
        if self._skill_row_enabled is not None:
            enabled = self._skill_row_enabled(skill_id)
            if hasattr(enabled, "__await__"):
                return await enabled
            return enabled
        from bisheng.linsight.domain.services.skill_runtime_guard import load_skill_enabled

        return await load_skill_enabled(skill_id)

    def _code_reply(self, request) -> ToolMessage | None:
        call = getattr(request, "tool_call", None) or {}
        if call.get("name") != CODE_INTERPRETER_TOOL or not self._snapshot():
            return None
        from bisheng.linsight.domain.services.skill_runtime_guard import refuse_code

        text = refuse_code((call.get("args") or {}).get("python_code") or "", self._snapshot(), self._enabled_sync)
        if not text:
            return None
        return ToolMessage(content=text, tool_call_id=call.get("id") or "", name=call.get("name"))

    async def _acode_reply(self, request) -> ToolMessage | None:
        call = getattr(request, "tool_call", None) or {}
        if call.get("name") != CODE_INTERPRETER_TOOL or not self._snapshot():
            return None
        from bisheng.linsight.domain.services.skill_runtime_guard import arefuse_code

        text = await arefuse_code((call.get("args") or {}).get("python_code") or "", self._snapshot(), self._enabled)
        if not text:
            return None
        return ToolMessage(content=text, tool_call_id=call.get("id") or "", name=call.get("name"))

    def wrap_model_call(self, request, handler):
        return handler(self._rewrite(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._rewrite(request))

    def wrap_tool_call(self, request, handler):
        reply = self._missing_reply(request)
        if reply is not None:
            return reply
        reply = self._code_reply(request)
        if reply is not None:
            return reply
        return handler(request)

    async def awrap_tool_call(self, request, handler):
        reply = self._missing_reply(request)
        if reply is not None:
            return reply
        reply = await self._acode_reply(request)
        if reply is not None:
            return reply
        return await handler(request)


@dataclass
class MemoryWiring:
    """What long-term memory adds to one run: the two tools and the system-message text."""

    tools: list
    prompt: str | None = None


def build_memory_prompt(resident_text: str = "", related_text: str = "") -> str:
    """Tool guidance, then the resident block, then the task-related block (F132 AC-51, AC-55)."""
    from bisheng.linsight.domain.services.memory_turns import MEMORY_PROMPT_HEADER, MEMORY_TOOLS_GUIDE

    parts = [MEMORY_PROMPT_HEADER, MEMORY_TOOLS_GUIDE]
    parts += [text for text in (resident_text, related_text) if text]
    return "\n\n".join(parts)


def wire_memory(ctx, *, resident_text: str = "", related_text: str = "", on_write=None) -> MemoryWiring:
    """The ONE place that turns an enabled memory context into tools and prompt text (F004 T059).

    ``ctx`` is the ``MemoryContext`` the gate resolved for this run. Deep research
    (``LinsightMemoryRound``) and daily chat on the unified runtime
    (``DailyMemoryTurn.wiring``) both call this; neither builds the tools or the
    text itself. The memory store is not touched: the tools read and write the
    user's memory by tenant and user, whichever profile runs them.
    """
    from bisheng.memory.domain.services.tools import build_memory_tools

    return MemoryWiring(
        tools=build_memory_tools(ctx, on_write=on_write),
        prompt=build_memory_prompt(resident_text, related_text),
    )


async def _resolve_vision_model(session_model):
    """The workbench image-reading model, or None when it is not configured.

    Asked only when the run's own model cannot read images. A failure disables
    image reading for the run and is logged; it never fails the run.
    """
    from bisheng.common.constants.enums.telemetry import ApplicationTypeEnum
    from bisheng.common.image_view.loop import resolve_image_view_llm

    try:
        return await resolve_image_view_llm(
            getattr(session_model, "tenant_id", None),
            user_id=getattr(session_model, "user_id", None),
            app_type=ApplicationTypeEnum.LINSIGHT,
        )
    except Exception:
        logger.opt(exception=True).warning("image-reading model lookup failed; this run reads no knowledge images")
        return None


async def create_linsight_agent(
    session_model,
    tools: Sequence[BaseTool],
    model_id: str | None = None,
    file_dir: str | None = None,
    svid: str | None = None,
    backend=None,
    checkpointer=None,
    skills_present: bool = False,
    turn_budget_sink: dict | None = None,
    citation_scope=None,
    context_window_sink: dict | None = None,
    memory_prompt: str | None = None,
    profile: ProfileName = "planned",
    inbox: AgentMiddleware | None = None,
    memory: MemoryWiring | None = None,
    custom_system_prompt: str | None = None,
    model_facts_sink: dict | None = None,
):
    """Build the deepagents-backed Linsight agent (design §2.1).

    Args:
        session_model: ``LinsightSessionVersion`` (owns tenant_id / user_id).
        tools: LangChain ``BaseTool`` list, passed straight through (§5.1).
        model_id: per-task runtime model id (§2.2.1). When omitted, falls back
            to the tenant's Linsight default model.
        file_dir: local write-through cache dir for the workspace backend.
        svid: session_version_id; defaults to ``session_model.id``.
        backend: workspace backend (Wave1: FakeWorkspaceBackend). When None a
            FakeWorkspaceBackend is constructed (stub default).
        checkpointer: LangGraph checkpointer. When None an InMemorySaver is used
            (Wave1; real run injects PlainRedisCheckpointer, C5).
        turn_budget_sink: mutable dict the MAIN graph's resilience middleware flags
            when the run had to wrap up early on its turn budget, so the caller can
            tell the user. Main graph only — a subagent landing early is internal.
        citation_scope: F069 ``LinsightCitationScope`` of this run; bound to the
            retrieval tools so the completion audit knows which sources were seen.
        context_window_sink: mutable dict filled with the context window this run
            uses (F087), so the caller can log it when the task fails.
        custom_system_prompt: both profiles. The workbench's custom system prompt
            (persona and business requirements, or the built-in default); put
            first in the main graph's system prompt. Subagents do not get it.
        memory_prompt: F132 long-term memory text of this round (tool guidance,
            resident and experience blocks), fixed at round start. Appended only
            when the memory tools are actually bound (prompt <-> tool lockstep).
        profile: F004 (design 决策 1). ``"planned"`` (default) is deep research:
            ``write_todos`` plus the planning prompt, unchanged. ``"direct"`` is
            daily chat: no ``TodoListMiddleware`` on the main graph and a lean
            prompt generated from the bound tools. Everything else — business
            tools, ask_user, skills, memory, subagents, the state schema with its
            ``todos`` channel — is identical, so one checkpoint thread can
            alternate between the two.
        inbox: F004 (design 决策 5). The ``InboxMiddleware`` of this run, built by
            the caller from the run's conversation, dispatch service and event
            sink. Mounted on the MAIN graph only, in both profiles, and never for
            an unattended run. None mounts nothing.
        memory: F004 T059. The run's ``MemoryWiring`` from ``wire_memory``: its
            tools are bound on the main graph and its text is appended to the
            system message. Deep research still passes the tools inside ``tools``
            and the text as ``memory_prompt``; both come from ``wire_memory`` too.
        model_facts_sink: mutable dict filled with ``supports_vision`` of the
            resolved model, so the uploaded-files pointer block words image
            originals the same way the binary guards treat them.

    Returns:
        ``CompiledStateGraph`` to be driven by ``agent.astream(...)``.
    """
    from deepagents import create_deep_agent
    from deepagents.graph import DeepAgentState

    if profile not in _PROFILES:
        raise ValueError(f"unknown agent profile: {profile!r} (expected one of {_PROFILES})")
    planned = profile == "planned"
    svid = svid or session_model.id
    tools = list(tools or [])
    if memory is not None:
        from bisheng.memory.domain.services.redaction import split_reserved_tools

        # ``memory_`` names are reserved while memory is on; the built-in tools win.
        kept, _dropped = split_reserved_tools(tools)
        tools = [*kept, *memory.tools]
        memory_prompt = memory_prompt or memory.prompt
    tools = _bind_linsight_citation_scope(tools, citation_scope)
    # F073: Open API runs are unattended — no ask_user, no clarify step.
    unattended = is_unattended_run(session_model)
    hitl_tools = [] if unattended else [ask_user]
    # F069 P1: the whole prompt side (rules text, deliverable line, tail,
    # researcher handoff) follows the session's citation contract in lockstep.
    citation_handles = bool(citation_scope is not None and getattr(citation_scope, "enabled", False))
    model, supports_vision = await _resolve_model(session_model, model_id)
    if model_facts_sink is not None:
        model_facts_sink["supports_vision"] = bool(supports_vision)
    context_window = context_window_sink if context_window_sink is not None else {}
    await _apply_context_window(model, svid, context_window)

    if backend is None:
        backend = _default_backend(svid, file_dir)
    if checkpointer is None:
        from langgraph.checkpoint.memory import InMemorySaver

        checkpointer = InMemorySaver()

    # The `task` tool (subagent delegation) is now RE-ENABLED (design #1). The
    # earlier _ToolExclusionMiddleware({"task"}) that stripped it has been removed;
    # the over-delegation + HITL-bubbling root causes are now defused by
    # construction, not by removing the tool — see _build_researcher_subagent
    # (subagent has no interrupt source) and the delegation-budget prompt section.
    #
    # LLM resilience (灵思LLM容错): wrap the (bind_tools'd) model handler so a
    # transient model failure retries with backoff and a content-filter / other
    # non-retryable hit fails cleanly here on the MAIN graph (a no-tool-call
    # synthetic message would only end the loop mid-reasoning). The subagent gets
    # its OWN instance (is_subagent=True) that DEGRADES instead — see below.
    linsight_conf = settings.get_linsight_conf()
    # Tool-loop breaker (L3): bound a same-tool consecutive-failure loop (e.g. a
    # weak model that keeps calling write_file with a truncated/missing content
    # arg) — soft nudge then graceful salvage-and-abort, instead of spinning to
    # recursion_limit. One instance per graph, same as the resilience middleware.
    # Binary guards: keep raw upload bytes out of the model conversation. The
    # workspace deliberately carries ORIGINAL xlsx/docx/pdf next to their .md views
    # (for the code interpreter), and deepagents' ``read_file`` would happily turn
    # those into file/audio/video content blocks — a hard 400 on most endpoints, a
    # client-side ValueError for video, and silent mojibake for docx/xlsx.
    has_code_interpreter = any(getattr(t, "name", None) == CODE_INTERPRETER_TOOL for t in tools)
    # Advertise search_knowledge_base in the system prompt IFF it is actually in
    # `tools` (init_linsight_tools injects it only when the user selected a KB /
    # knowledge space). Keeps the prompt and the bound tool list in lockstep so the
    # model is never told to call a tool that isn't there (root cause of the
    # "knowledge_id: Field required" error when no KB is selected). Computed here
    # because the citation tail middleware below needs the same gate.
    has_kb = _kb_tool_name(tools) is not None
    has_web = any(_is_web_citation_tool(t) for t in tools)
    # Built here (not with the rest of the subagent stacks below) because the
    # main graph's subagent-overflow handler draws from its degrade allowance.
    # One instance shared by every subagent (researcher, data-analyst).
    subagent_resilience = build_resilience_middleware(linsight_conf, is_subagent=True)
    middlewares: list = [
        # F087 P1: BiSheng summarization replaces the framework's (design decision
        # 7). FIRST in the list = outermost, so it wraps resilience the way the
        # framework middleware did: resilience retries never re-run compression,
        # and a context overflow it re-raises is compressed and retried here.
        *_summarization(model, backend, context_window),
        build_resilience_middleware(linsight_conf, is_subagent=False, budget_sink=turn_budget_sink),
        # deepagents 0.7 made planning opt-in: without this the graph has neither the
        # ``write_todos`` tool nor the ``todos`` channel the task panel is built from
        # (test_deepagents_07_compat). It only adds a tool and a prompt section, so
        # it sits behind summarization and resilience, which must stay outermost.
        # F004: the ``direct`` profile has no plan, so it gets neither the tool nor
        # the framework's planning prompt. The ``todos`` channel itself comes from
        # ``state_schema=DeepAgentState`` below and stays in both profiles.
        *([TodoListMiddleware()] if planned else []),
        _workspace_file_tools(backend),
        # F087: a `task` call whose subagent stayed over the context window after
        # compression comes back as a tool result instead of failing the task.
        SubagentContextOverflowMiddleware(subagent_resilience, context_window),
        build_tool_loop_breaker_middleware(linsight_conf, is_subagent=False),
        *build_binary_guards(has_code_interpreter, supports_vision=supports_vision),
        # F087 P1: one tool result <= 10% of the usable input (known windows only).
        *_result_budget(backend, context_window),
    ]
    # F004 T041: messages the user sends during the run are injected before the
    # next model call. Main graph only: a second reader in a subagent would take
    # messages the main agent never sees (design §5 pitfall 5). An unattended run
    # has nobody sending messages (AC-23), same gate as ask_user.
    if inbox is not None and not unattended:
        middlewares.append(inbox)
    # F004 T059 (AC-49): pictures in knowledge results. The direct profile exists
    # only on the unified runtime; deep research gets it when the unified runtime
    # is on (the inbox is the sign), so the legacy path is unchanged.
    if has_kb and (not planned or inbox is not None):
        vision_model = None if supports_vision else await _resolve_vision_model(session_model)
        if supports_vision or vision_model is not None:
            from bisheng.linsight.domain.services.kb_image_middleware import KbImageViewMiddleware

            middlewares.append(
                KbImageViewMiddleware(_KB_TOOL_NAMES, main_model_sees_images=supports_vision, vision_model=vision_model)
            )
    # F069 P1: per-turn source table (+ one-shot "add the handles" nudge after a
    # handle-less output/*.md write). awrap_model_call only — never wrap_tool_call
    # (design decision 5). Gated like the rules: citable tool AND handle contract.
    # Planned profile only: the table backs the "add the handles to output/*.md"
    # repair of deep research. A direct answer cites from the tool results it has
    # just read, as the daily chat always did (F075 §8), and a table appended as a
    # user message on every call made the model talk about it to the user.
    if planned and citation_handles and (has_kb or has_web):
        from bisheng.linsight.domain.services.citation_source_middleware import LinsightCitationSourceMiddleware

        middlewares.append(
            LinsightCitationSourceMiddleware(citation_scope, budget_sink=turn_budget_sink, is_subagent=False)
        )

    # F035 Track D — skills (RE-ENABLED 2026-06-24, Fork X). The run's allowed skill
    # bundles were copied into the workspace /skills/ subtree before this call (see
    # task_exec._create_agent → materialize_session_skills); ``skills_present`` says
    # at least one landed. Attach deepagents' SkillsMiddleware for progressive
    # disclosure. It ENUMERATES /skills/ via its OWN FilesystemBackend over the local
    # write-through cache — FilesystemBackend.ls is non-recursive + dir-aware, whereas
    # the MinIO-backed WorkspaceBackend.ls returns only file entries, so the native
    # ``skills=`` param (which would reuse the workspace backend) discovers nothing.
    # SkillsMiddleware registers NO file tools, so this second backend does NOT shadow
    # the workspace read_file/write_file (the 2026-06-16 disable concern does not hold
    # in deepagents 0.6.8; re-verified unchanged in 0.6.12); the model reads the same
    # /skills/<name>/SKILL.md paths back through the WorkspaceBackend. The copy is the whitelist gate — no per-run
    # active_skills config is threaded.
    skills_advertised = bool(skills_present and file_dir)
    if skills_advertised:
        from deepagents.backends.filesystem import FilesystemBackend

        from bisheng.linsight.domain.services.skill_provisioning import WORKSPACE_SKILLS_DIR
        from bisheng.linsight.domain.services.skills_prompt import LinsightSkillsMiddleware

        middlewares.append(
            LinsightSkillsMiddleware(
                backend=FilesystemBackend(root_dir=file_dir, virtual_mode=True),
                sources=[(f"/{WORKSPACE_SKILLS_DIR}/", "Skills")],
            )
        )
        # Session ``skills`` already holds the directory names provisioning kept,
        # including a personal skill that covered a checked tenant skill.
        middlewares.append(
            SkillSelectionMiddleware(
                selected_names=list(getattr(session_model, "skills", None) or []),
                tool_names=task_tool_names(tools, has_code_interpreter=has_code_interpreter),
                session=session_model,
            )
        )

    # F132: long-term memory text, after the skills block and before the two tails.
    if memory_prompt and any(getattr(t, "name", "").startswith("memory_") for t in tools):
        from bisheng.linsight.domain.services.memory_turns import LinsightMemoryMiddleware

        middlewares.append(LinsightMemoryMiddleware(memory_prompt))

    # F069: citation requirement restated right before the language tail, only
    # when a citable retrieval tool is bound (same gate as the rules themselves).
    if not citation_handles:
        citation_tail_text = _LINSIGHT_CITATION_TAIL_ZH
    elif planned:
        citation_tail_text = _LINSIGHT_CITATION_TAIL_HANDLES_ZH
    else:
        citation_tail_text = _DIRECT_CITATION_TAIL_HANDLES_ZH
    if has_kb or has_web:
        middlewares.append(_CitationTailMiddleware(citation_tail_text))
    # Language directive LAST in the stack so it appends AFTER every framework
    # middleware prompt (write_todos / filesystem / task / skills) — the absolute
    # tail of the system message, the strongest position to keep the model
    # reasoning (thinking) in the user's language. See _LanguageTailMiddleware.
    middlewares.append(_LanguageTailMiddleware(_LINSIGHT_LANGUAGE_DIRECTIVE_ZH))

    # No custom history-compression middleware: deepagents already ships a
    # built-in summarization middleware (deepagents.middleware.summarization),
    # so injecting our own duplicated it and tripped langchain's "duplicate
    # middleware instances" assertion. The legacy 2.0 ``tool_buffer`` compression
    # (design §3.8) is therefore retired in favor of the deepagents built-in.
    # ask_user (HITL): a tool that calls langgraph ``interrupt()`` so the agent
    # can park-and-release for user input (F035 §4.6); deepagents ships no
    # built-in ask-human tool, so we inject our own.
    # design #1 §4.1/§4.2: a single MVP researcher subagent, named
    # "general-purpose" to suppress deepagents' auto default GP (graph.py:717).
    # ask_user is appended ONLY to the MAIN graph tools below; the subagent
    # receives _subagent_tools(tools), which never includes ask_user.
    #
    # Deliverable tools (export_docx / export_pdf / check_html): closure-injected with the session
    # WorkspaceBackend, appended to the MAIN graph only. They are NOT in `tools`
    # (so the researcher never inherits them) and are also listed in
    # _SUBAGENT_TOOL_DENY as belt-and-suspenders — deliverable export stays in the
    # main graph. init_linsight_export_tools returns [] for a non-writable backend
    # (e.g. the test FakeWorkspaceBackend), so the tools never surface when unusable.
    from bisheng.citation.domain.services.citation_export_service import build_export_user
    from bisheng.tool.domain.langchain.linsight_export import init_linsight_export_tools

    # F069 P2: the task owner is the exporter for in-run docx/pdf deliverables;
    # the references section is permission-filtered under that identity.
    export_user = await build_export_user(
        getattr(session_model, "user_id", None), getattr(session_model, "tenant_id", None)
    )
    export_tools = init_linsight_export_tools(backend, export_user=export_user)
    # Invalid tool-call repair (after_model). Appended LAST on purpose: after_model
    # hooks run in REVERSE middleware order, so this one sees the model output
    # first and the tool-loop breaker / TodoList hooks then see the repaired call.
    # It appends no system prompt, so the language tail above stays the tail.
    # ``tools`` = the exact list bound below, for the repaired-key sanity check.
    middlewares.append(
        build_invalid_tool_call_repair_middleware(tools=[*tools, *hitl_tools, *export_tools], is_subagent=False)
    )
    # The researcher subagent is a separate subgraph: the main-graph middleware
    # above does NOT wrap its internal model calls, so it carries its OWN
    # resilience instance (is_subagent=True) which DEGRADES a content-filter /
    # exhausted-transient step to a synthetic reply — letting the parent task
    # continue with the remaining steps (Layer B partial-result win).
    researcher = _build_researcher_subagent(tools, citation_handles=citation_handles)
    researcher_tools = researcher.get("tools") or []
    researcher_citable = any(t.name in _KB_TOOL_NAMES or _is_web_citation_tool(t) for t in researcher_tools)
    researcher["middleware"] = _subagent_middleware(
        model=model,
        backend=backend,
        context_window=context_window,
        resilience=subagent_resilience,
        linsight_conf=linsight_conf,
        has_code_interpreter=has_code_interpreter,
        supports_vision=supports_vision,
        tools=researcher.get("tools"),
        # F069 P1: the researcher gets the source table (no nudge — it does not
        # write deliverables) and the citation tail, both gated on a citable tool.
        # The table is planned-only, as on the main graph.
        citation=[
            *(
                _researcher_source_middleware(citation_scope)
                if (planned and citation_handles and researcher_citable)
                else []
            ),
            *([_CitationTailMiddleware(citation_tail_text)] if researcher_citable else []),
        ],
    )
    subagents = [researcher]
    # F013: the data-analyst, IFF a code interpreter is bound. Same stack and the
    # same resilience instance as the researcher (one shared degrade allowance,
    # which the main graph's subagent-overflow handler also draws from); no
    # citation layers — query results carry no source handles.
    data_analyst = _build_data_analyst_subagent(tools)
    if data_analyst is not None:
        data_analyst["middleware"] = _subagent_middleware(
            model=model,
            backend=backend,
            context_window=context_window,
            resilience=subagent_resilience,
            linsight_conf=linsight_conf,
            has_code_interpreter=has_code_interpreter,
            supports_vision=supports_vision,
            tools=data_analyst.get("tools"),
            citation=[],
        )
        subagents.append(data_analyst)

    # Same lockstep for skills: the skill-priority lines are advertised IFF
    # SkillsMiddleware was actually attached above (``skills_advertised``), so the
    # prompt never points at a "可用技能" section that does not exist.
    # F087 P1: drop deepagents' own summarization from the main graph and every
    # subagent; ours is already first in their middleware lists (design decision 7).
    from bisheng.linsight.domain.services.context_budget import bisheng_summarization

    main_tools = [*tools, *hitl_tools, *export_tools]
    # F004: same condition that mounts the inbox middleware above.
    steerable = inbox is not None and not unattended
    if planned:
        main_prompt = _build_linsight_system_prompt(
            has_kb,
            skills_present=skills_advertised,
            # Gates the hard "no export_docx/export_pdf" rule: only meaningful
            # when the skill's script route can actually run in this session.
            has_code_interpreter=has_code_interpreter,
            has_web_search=has_web,
            citation_handles=citation_handles,
            unattended=unattended,
            has_data_analyst=data_analyst is not None,
            steerable=steerable,
        )
    else:
        # Generated from what the main graph binds: the tools passed below, the
        # workspace file tools and ``task`` (both always assembled above).
        main_prompt = _build_direct_system_prompt(
            {str(getattr(t, "name", "")) for t in main_tools} | set(_WORKSPACE_FILE_TOOLS) | {"task"},
            skills_present=skills_advertised,
            unattended=unattended,
            has_data_analyst=data_analyst is not None,
            steerable=steerable,
        )

    with bisheng_summarization(model):
        return create_deep_agent(
            model=model,
            tools=main_tools,
            # Main graph only: subagents keep their own prompt (see base_prompt.py).
            system_prompt=_with_custom_system_prompt(
                with_base_prompt(
                    _with_caller_instructions(
                        _with_citation_rules(
                            main_prompt, has_kb or has_web, handles=citation_handles, daily=not planned
                        ),
                        caller_instructions(session_model),
                    ),
                    profile=profile,
                ),
                custom_system_prompt,
            ),
            middleware=middlewares,
            subagents=subagents,
            # The main graph already defaults to DeepAgentState, but deepagents only
            # forwards an explicit state_schema to subagents. Without it the researcher
            # falls back to create_agent's AgentState, whose messages channel is not a
            # DeltaChannel: it inherits this checkpointer and stores the full message
            # list at every step, so one subagent run writes O(N^2) bytes to Redis
            # (~90 MB measured for a 200-step researcher on 105). With it, subagent
            # checkpoints hold deltas plus a snapshot every 50 updates.
            # F004: the direct profile has no TodoListMiddleware to declare the
            # ``todos`` channel, so its schema declares it (see _direct_state_schema).
            state_schema=DeepAgentState if planned else _direct_state_schema(),
            backend=backend,
            checkpointer=checkpointer,
            store=None,
        )


@functools.cache
def _direct_state_schema() -> type:
    """``DeepAgentState`` plus the ``todos`` channel, for the ``direct`` profile.

    In the planned profile the channel is declared by ``TodoListMiddleware``'s own
    state schema. The direct profile does not attach that middleware, and without
    the channel a checkpoint written by a planned run on the same thread would
    lose its plan the moment a direct run saves the next checkpoint. Declaring the
    same field here (same type and annotation as langchain's ``PlanningState``)
    keeps one channel set across both profiles (design 决策 1 / 决策 7, spike S6).
    Nothing writes to it in a direct run: ``write_todos`` is not bound.
    """
    from deepagents.graph import DeepAgentState

    # The annotation below is resolved against this module's globals (PEP 563),
    # which is why Todo / OmitFromInput / NotRequired are module-level imports.
    class DirectAgentState(DeepAgentState):
        todos: Annotated[NotRequired[list[Todo]], OmitFromInput]

    return DirectAgentState


# The file tools the workspace implements. deepagents 0.7 added ``delete``, which
# ``WorkspaceBackend`` does not override: the inherited ``FilesystemBackend.delete``
# removes paths on the worker's own disk and never touches the object store that
# ``ls`` / ``read_file`` answer from.
_WORKSPACE_FILE_TOOLS = ["ls", "read_file", "write_file", "edit_file", "glob", "grep"]


def _workspace_file_tools(backend):
    """The framework's file middleware limited to ``_WORKSPACE_FILE_TOOLS``.

    ``create_deep_agent`` swaps a middleware passed in ``middleware=`` for the
    framework's own one of the same name, in place — on the main graph and on each
    subagent — so this adds no second set of file tools.
    """
    from deepagents.middleware.filesystem import FilesystemMiddleware

    return FilesystemMiddleware(backend=backend, tools=list(_WORKSPACE_FILE_TOOLS))


def _summarization(model, backend, context_window: dict) -> list:
    """BiSheng's summarization middleware for one graph, or none when the model's
    provider is unknown (the framework's own then stays, see bisheng_summarization)."""
    from deepagents._models import get_model_provider

    from bisheng.linsight.domain.services.context_budget import BishengSummarizationMiddleware

    if not get_model_provider(model):
        return []
    return [BishengSummarizationMiddleware(model, backend, context_window.get("usable_input"))]


def _subagent_middleware(
    *,
    model,
    backend,
    context_window: dict,
    resilience,
    linsight_conf,
    has_code_interpreter: bool,
    supports_vision: bool,
    tools,
    citation: list,
) -> list:
    """One subagent graph's middleware stack (researcher and data-analyst share it).

    A subagent is a separate subgraph: the main-graph middleware does NOT wrap its
    internal model or tool calls, so each layer is repeated on its own graph:

    - summarization (own instance) outermost, as on the main graph;
    - resilience (``is_subagent=True``) DEGRADES a content-filter / exhausted
      transient step to a synthetic reply so the parent task continues;
    - its own tool-loop breaker;
    - binary guards — it owns read_file, and an original read without them would
      fail the whole task; it sees the same code interpreter as the main graph;
    - the per-result budget at the same depth as the main graph's;
    - ``citation`` layers (researcher only), then the language tail (last prompt
      appender, so the subagent also reasons in the user's language);
    - invalid-call repair LAST: after_model hooks run in reverse order.
    """
    return [
        *_summarization(model, backend, context_window),
        resilience,
        # Explicit since deepagents 0.7 (planning is opt-in). Kept on subagents so
        # the upgrade changes no behavior: 0.6 gave every subagent ``write_todos``.
        TodoListMiddleware(),
        _workspace_file_tools(backend),
        build_tool_loop_breaker_middleware(linsight_conf, is_subagent=True),
        *build_binary_guards(has_code_interpreter, supports_vision=supports_vision),
        *_result_budget(backend, context_window),
        *citation,
        _LanguageTailMiddleware(_LINSIGHT_LANGUAGE_DIRECTIVE_ZH),
        build_invalid_tool_call_repair_middleware(tools=tools, is_subagent=True),
    ]


def _result_budget(backend, context_window: dict) -> list:
    from bisheng.linsight.domain.services.context_budget import (
        KnowledgeResultBudgetMiddleware,
        ToolResultBudgetMiddleware,
    )

    usable_input = context_window.get("usable_input")
    if not usable_input:
        # F028: the knowledge result still shows its top chunks inline.
        return [KnowledgeResultBudgetMiddleware(backend)]
    return [ToolResultBudgetMiddleware(backend, usable_input)]


async def _apply_context_window(model: BaseChatModel, svid: str, sink: dict | None) -> None:
    """Tell deepagents how much input this model takes (F087, design decisions 1-2).

    Must run before ``create_deep_agent``: the framework picks fraction-based or
    fixed thresholds when it builds the summarization middleware, from whether
    ``profile["max_input_tokens"]`` exists. An unknown window leaves the profile
    alone so the framework keeps its pre-F087 defaults (spec AC-08). The
    researcher subagent has no model of its own and shares this instance.
    """
    from bisheng.llm.domain.services.context_window import ContextWindowService

    result = await ContextWindowService.resolve(model)
    logger.info(
        "[linsight-context-window] svid={} model_id={} window={} kind={} source={} usable_input={}",
        svid,
        getattr(model, "model_id", None),
        result.window,
        result.kind,
        result.source,
        result.usable_input,
    )
    if sink is not None:
        sink.update(window=result.window, kind=result.kind, usable_input=result.usable_input, source=result.source)
    if result.usable_input is not None:
        model.profile = {"max_input_tokens": result.usable_input}


async def _resolve_model(session_model, model_id: str | None) -> tuple[BaseChatModel, bool]:
    """Keep a frozen task selection, or resolve the default for a new task.

    The current user's catalog and actual Root-provider sharing both remain
    mandatory. Vision uses the same owner capability/local restriction service
    as Chat and DSH, rather than trusting a stored workbench checkbox.
    """
    workbench_conf = await LLMService.get_workbench_llm_candidates(tenant_id=session_model.tenant_id)
    from bisheng.dsh.domain.services.model_catalog import project_workbench_config

    workbench_conf = await project_workbench_config(workbench_conf, session_model.user_id)
    linsight_conf = settings.get_linsight_conf()

    resolved_id = model_id
    if resolved_id is None:
        # F035 (Track E): per-task model omitted -> fall back to the tenant
        # Linsight default model id. task_model has been removed.
        resolved_id = workbench_conf.linsight_default_model_id
        if resolved_id is None:
            raise ValueError(
                "No model resolved: per-task model_id is empty and the tenant "
                "linsight_default_model_id is not configured"
            )

    allowed = {str(entry.id) for entry in workbench_conf.models or []}
    if str(resolved_id) not in allowed:
        raise ValueError("The selected task model is not currently available to this user")

    from bisheng.dsh.domain.services.vision import read_vision

    supports_vision = (await read_vision(int(resolved_id))).vision

    model = await LLMService.get_bisheng_linsight_llm(
        invoke_user_id=session_model.user_id,
        model_id=resolved_id,
        temperature=linsight_conf.default_temperature,
    )
    return model, supports_vision


def _default_backend(svid: str, file_dir: str | None):
    """Wave-1 default backend: in-memory FakeWorkspaceBackend (C2 stub).

    The real ``WorkspaceBackend`` (MinIO truth + write-through cache) is Track
    C's deliverable and is injected at integration; this keeps the factory
    runnable in isolation.
    """
    try:
        from test.linsight.fixtures.fake_workspace_backend import FakeWorkspaceBackend
    except Exception:
        # TODO(F035 C2): the FakeWorkspaceBackend stub lives under test/; in a
        # production path the real WorkspaceBackend must be passed explicitly.
        raise NotImplementedError(
            "No workspace backend supplied and FakeWorkspaceBackend stub is "
            "unavailable. Pass backend=WorkspaceBackend(...) explicitly (C2)."
        )
    return FakeWorkspaceBackend(svid=svid, file_dir=file_dir)
