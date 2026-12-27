import re
from collections.abc import Sequence
from functools import cached_property
from typing import Any

from langchain_core.documents import BaseDocumentTransformer, Document
from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger

from bisheng.knowledge.domain.services.knowledge_utils import KnowledgeUtils

# Default prompts for document-abstract extraction. The system prompt is used
# only when the knowledge base does not configure a custom abstract_prompt; the
# human prompt always carries the document content.
DEFAULT_ABSTRACT_SYSTEM_PROMPT = """# role
Você é um especialista experiente em resumo de documentos e sabe identificar tipos diferentes (livros, artigos, editais, relatórios, regulamentos, contratos, atas, manuais de produto, manuais de operação, especificações de requisitos etc.), ajustando o estilo do resumo:
- Relatórios devem destacar achados ou teses centrais;
- Regulamentos devem destacar o objetivo e o âmbito de aplicação;
- Contratos devem deixar claros as partes e as cláusulas principais;
- Atas devem focar a pauta e as decisões;
- Manuais de produto devem extrair funções e cenários de uso.

# task
Você receberá o conteúdo principal de um documento. Faça o seguinte:
1. Identifique e indique brevemente o tipo do documento;
2. Resuma em 2 ou 3 frases o conteúdo central e as conclusões principais, com precisão, completude e clareza.
3. Escreva o resumo em português do Brasil.

# result example
【Tipo de documento】: Ata de reunião
【Resumo】: Este documento é a ata da reunião trimestral de negócios da empresa. A reunião tratou do cumprimento das metas de vendas do trimestre e decidiu ampliar o investimento em divulgação no trimestre seguinte, além de criar uma equipe dedicada ao lançamento do novo produto para melhorar o desempenho comercial."""

DEFAULT_ABSTRACT_HUMAN_PROMPT = """
Conteúdo do documento:
{context}

Resumo do documento:
"""


def extract_code_blocks(markdown_code_block: str):
    # Define regular expression patterns
    pattern = r"```\w*\s*(.*?)```"

    # Use re.DOTALL letting . Ability to match line breaks
    matches = re.findall(pattern, markdown_code_block, re.DOTALL)

    # Remove whitespace at both ends of each code block
    return [match.strip() for match in matches]


def parse_document_title(title: str) -> str:
    """
    Parse document titles, removing special characters and extra spaces
    :param title: Original title
    :return: Post-processing title
    """
    # Removing the Thinking Model'sthinkChange Content
    title = re.sub("<think>.*</think>", "", title, flags=re.S).strip()

    # If there is amd The code fast marker removes the code block marker
    if final_title := extract_code_blocks(title):
        title = "\n".join(final_title)
    return title


class AbstractTransformer(BaseDocumentTransformer):
    """
    Use LLM to extract the abstract of the document, and add it to the metadata of the document.
    """

    def __init__(self, invoke_user_id: int, file_metadata: dict = None, knowledge_file=None) -> None:
        self.invoke_user_id = invoke_user_id
        self.file_metadata = file_metadata or {}
        self.max_chunk_content = 7000
        self.knowledge_file = knowledge_file

    @cached_property
    def llm_config(self):
        # Resolve the system-config row against the Knowledge file's owner
        # tenant (F022 INV-T18). KnowledgeFile.tenant_id is the Flow- or
        # KB-owner; falling back to None defers to ContextVar / Root.
        tenant_id = getattr(self.knowledge_file, "tenant_id", None) if self.knowledge_file else None
        return KnowledgeUtils.get_knowledge_abstract_llm(self.invoke_user_id, tenant_id=tenant_id)

    def _extract_abstract(self, llm, text: str, abstract_prompt: str | None) -> str:
        """Invoke the LLM to summarize the document content.

        Re-implemented locally with LangChain's message API (replacing the
        deprecated bisheng_langchain LLMChain.run pipeline). The configured
        abstract_prompt overrides the default system prompt when present; the
        document content is passed as a plain message value, so curly braces in
        the text need no escaping.
        """
        system_prompt = abstract_prompt or DEFAULT_ABSTRACT_SYSTEM_PROMPT
        human_prompt = DEFAULT_ABSTRACT_HUMAN_PROMPT.format(context=text[: self.max_chunk_content])
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]
        response = llm.invoke(messages)
        return response.content if hasattr(response, "content") else str(response)

    def transform_documents(self, documents: Sequence[Document], **kwargs: Any) -> Sequence[Document]:

        llm, abstract_config = self.llm_config
        if not llm:
            return documents

        text = ""
        for document in documents:
            if len(text) > self.max_chunk_content:
                break
            text += document.page_content
        if text:
            # Abstract generation is a best-effort enhancement, not part of the
            # core parsing flow. If the LLM call fails for any reason (timeout,
            # content-audit rejection, invalid model config, ...), leave the
            # abstract empty so the file still parses successfully instead of
            # being marked FAILED. The exception type is intentionally broad:
            # any summary failure is non-critical, and the failure is logged.
            try:
                abstract = self._extract_abstract(llm, text, abstract_config.abstract_prompt)
                clean_abstract = parse_document_title(abstract)
            except Exception:
                logger.opt(exception=True).warning(
                    "abstract generation failed for file_id={}; leaving abstract empty",
                    getattr(self.knowledge_file, "id", None),
                )
                clean_abstract = ""
            if self.knowledge_file:
                self.knowledge_file.abstract = clean_abstract
            for document in documents:
                document.metadata["abstract"] = clean_abstract
        return documents
