# ruff: noqa: RUF001 - Chinese prompt text, full-width punctuation is intended
"""Task mode's Chinese base prompt, appended to the main graph's system prompt.

Through deepagents 0.6 ``create_deep_agent`` appended its own English
``BASE_AGENT_PROMPT`` after BiSheng's system prompt, and a middleware here
swapped that text for the Chinese one below. Parts of the English text
contradicted task mode: its "Clarifying Requests" rules competed with step 0 of
the main prompt (and invited questions in unattended runs, where step 0 forbids
them), "your first attempt is rarely correct — iterate" added self-check rounds
to runs already dominated by long thinking, and the monitoring/alerting guidance
did not apply. The one useful rule — stop and analyze a repeated failure instead
of retrying it — was in English and ignored when the model read a wrong path
three times on 2026-10-23 (svid 4c85fb69…).

deepagents 0.7 no longer appends a base prompt at all (``BASE`` is empty unless a
``HarnessProfile`` defines one), so there is nothing left to swap: the factory
appends the Chinese text itself, at the position the English one used to hold.

``HarnessProfile.base_system_prompt`` is NOT used: deepagents applies it to every
graph it builds, replacing declarative subagents' ``system_prompt`` outright,
which would erase the researcher's prompt. ``with_base_prompt`` is applied to the
main graph's prompt only, so the researcher keeps its own.

F004: the factory builds two profiles. ``planned`` (deep research) keeps the text
above unchanged. ``direct`` (daily chat) has no numbered workflow, so its base
prompt drops the closing rule that points at "step 0"; when and how to ask the
user is stated in the direct main prompt itself, next to the ``ask_user`` tool
line, so it disappears together with the tool on unattended runs.
"""

from __future__ import annotations

from typing import Literal

_COMMON_RULES_ZH = (
    "# Requisitos básicos\n\n"
    "- Seja direto: não escreva abertura cerimoniosa nem anuncie “agora vou fazer X”; faça.\n"
    "- Priorize a precisão: se o julgamento do usuário estiver errado, diga isso com clareza, sem bajulação.\n"
    "- Continue até concluir a tarefa; não pare no meio para descrever o que pretende fazer.\n"
    "- Responda em português do Brasil, salvo se o usuário pedir explicitamente outro idioma.\n\n"
    "# Quando houver erro\n\n"
    "- Se a mesma operação falhar em sequência, pare, analise a causa e mude a abordagem; não repita com os mesmos parâmetros.\n"
    "- Se a leitura de um arquivo retornar not found, confirme primeiro se a raiz do caminho está correta e, se preciso, use ls."
)

LINSIGHT_BASE_PROMPT_ZH = _COMMON_RULES_ZH + "\n\n# Perguntas ao usuário\n\n- Se e quando perguntar ao usuário segue o passo 0 acima."

# ``direct`` profile: the same rules without the pointer to the planned workflow.
LINSIGHT_DIRECT_BASE_PROMPT_ZH = _COMMON_RULES_ZH


def with_base_prompt(system_prompt: str, profile: Literal["direct", "planned"] = "planned") -> str:
    """``system_prompt`` followed by the Chinese base prompt of ``profile``."""
    base = LINSIGHT_DIRECT_BASE_PROMPT_ZH if profile == "direct" else LINSIGHT_BASE_PROMPT_ZH
    return f"{system_prompt}\n\n{base}"
