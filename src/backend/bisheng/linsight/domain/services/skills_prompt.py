# ruff: noqa: RUF001 - Chinese prompt text, full-width punctuation is intended
"""Chinese skills section for task mode, replacing deepagents' English template.

deepagents' ``SKILLS_SYSTEM_PROMPT`` told the model where each SKILL.md lives but
not where the paths written INSIDE it are rooted. A SKILL.md lists its supporting
files relatively (``references/rules.md``); the model joined them onto the
workspace root (``/references/rules.md``), got "not found" three times in a row
on 2026-10-23 (svid 4c85fb69…), and redid a 30k-character analysis after each
miss. The template also carried text that does not apply here: a doubled
"Skills Skills" label, the "Deepagents / Agents" source legend, and a
web-research example for a skill that does not exist.

Two framework hooks are overridden. The skill rows keep the ``- **<name>**:``
prefix, which ``annotate_available_skills`` matches to append its notes.
"""

from __future__ import annotations

from deepagents.middleware.skills import SkillMetadata, SkillsMiddleware, _format_skill_annotations

LINSIGHT_SKILLS_HEADING = "Habilidades disponíveis"

LINSIGHT_SKILLS_PROMPT_ZH = (
    "## Habilidades\n\n"
    "Esta tarefa pode usar as habilidades listadas abaixo. {skills_locations}{skills_load_warnings}\n\n"
    f"**{LINSIGHT_SKILLS_HEADING}:**\n\n"
    "{skills_list}\n\n"
    "**Como usar:**\n\n"
    "1. Compare a descrição de cada habilidade com a tarefa e decida se ela se aplica.\n"
    "2. Se houver correspondência, use read_file para ler o SKILL.md com limit=1000 de uma vez e siga os passos.\n"
    "3. Os caminhos relativos no SKILL.md (como references/rules.md e scripts/run.py) têm como raiz o diretório da própria habilidade. "
    "Na leitura, use o caminho completo /skills/<nome-da-habilidade>/references/rules.md; "
    "/references/rules.md na raiz da área de trabalho não existe."
)


class LinsightSkillsMiddleware(SkillsMiddleware):
    """deepagents' ``SkillsMiddleware`` with the Chinese section above."""

    def __init__(self, *, backend, sources) -> None:
        super().__init__(backend=backend, sources=sources, system_prompt=LINSIGHT_SKILLS_PROMPT_ZH)

    @property
    def name(self) -> str:
        # langgraph names graph nodes after the middleware (``SkillsMiddleware.before_agent``).
        # A task parked before this change resumes from a checkpoint holding those names.
        return "SkillsMiddleware"

    def _format_skills_locations(self) -> str:
        roots = ", ".join(f"`{source.rstrip('/')}/<nome-da-habilidade>/`" for source in self.sources)
        return (
            f"Cada habilidade é um diretório em {roots}: o SKILL.md descreve o procedimento "
            "e o mesmo diretório pode conter references/, scripts/, assets/ e outros arquivos de apoio."
        )

    def _format_skills_list(self, skills: list[SkillMetadata]) -> str:
        if not skills:
            return "(não há habilidades disponíveis no momento)"
        lines = []
        for skill in skills:
            row = f"- **{skill['name']}**: {skill['description']}"
            if annotations := _format_skill_annotations(skill):
                row += f" ({annotations})"
            lines.append(row)
            if skill["allowed_tools"]:
                lines.append(f"  -> Ferramentas necessárias: {', '.join(skill['allowed_tools'])}")
            lines.append(f"  -> Instruções completas: `{skill['path']}`")
        return "\n".join(lines)
