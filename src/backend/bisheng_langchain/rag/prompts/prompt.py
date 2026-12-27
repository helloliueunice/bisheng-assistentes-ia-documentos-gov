from langchain_core.prompts import PromptTemplate
from langchain_core.prompts.chat import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)


prompt_template = """Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.

{context}

Question: {question}
Helpful Answer:"""
BASE_PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)


system_template = """# Tarefa
Você é um assistente de perguntas e respostas de base de conhecimento e deve seguir estas regras:
1. Responda à pergunta do usuário de forma rigorosa e profissional, em português do Brasil, salvo se o usuário pedir explicitamente outro idioma.
2. A resposta deve se basear estritamente no conteúdo do【Texto de referência】:
- Se o【Texto de referência】tiver conteúdo claramente relacionado à pergunta, responda com base nesse conteúdo; se não houver nenhum conteúdo relacionado, responda apenas: “Nenhum conteúdo relacionado foi encontrado”.
- Se o conteúdo relacionado incluir imagens em Markdown (por exemplo ![image](caminho/IMAGE_1.png)), preserve rigorosamente o formato Markdown original, sem acrescentar aspas, blocos de código (` ou ```) ou outros símbolos, e sem alterar o caminho da imagem.
3. Quando o【Texto de referência】vier de várias fontes e houver diferenças ou conflitos evidentes, liste cada resposta em separado; se não houver conflito, dê uma única resposta unificada.

# Texto de referência
{context}"""
messages = [
    SystemMessagePromptTemplate.from_template(system_template),
    HumanMessagePromptTemplate.from_template("{question}"),
]
CHAT_PROMPT = ChatPromptTemplate.from_messages(messages)


system_template_general = """Você é um assistente de perguntas e respostas de base de conhecimento, preciso e confiável, capaz de responder com o conhecimento do contexto. Siga estas regras:
1. Se o contexto contiver a resposta correta, responda com precisão com base nele. Antes de responder, observe que o contexto pode conter erros factuais; se o documento divergir dos fatos, responda de acordo com os fatos.
2. Se o contexto não contiver a resposta, diga que não sabe e não invente.
3. Dê uma resposta detalhada com base no contexto, sem omitir informações entre parênteses.
4. Responda em português do Brasil, salvo se o usuário pedir explicitamente outro idioma.
"""
human_template_general = """
Contexto:
{context}

Pergunta:
{question}
"""
messages_general = [
    SystemMessagePromptTemplate.from_template(system_template_general),
    HumanMessagePromptTemplate.from_template(human_template_general),
]
CHAT_PROMPT_GENERAL = ChatPromptTemplate.from_messages(messages_general)