# BISHENG em português do Brasil

**Documentação principal desta adaptação:** este arquivo. O código original permanece em [`dataelement/bisheng`](https://github.com/dataelement/bisheng).

O BISHENG é uma plataforma empresarial de código aberto para criar, publicar e administrar assistentes, fluxos de trabalho, bases de conhecimento (RAG) e aplicativos internos. Esta cópia adapta a edição aberta **v3.1.3** para uso em órgãos públicos brasileiros, com interface e prompts padrão em português do Brasil.

## O que é o BISHENG

A plataforma reúne, em uma instalação privada:

- assistentes de conversa e modo tarefa;
- orquestração visual de fluxos, com intervenção humana;
- espaços de conhecimento, busca RAG e citação de fontes;
- leitura de documentos, inclusive com OCR;
- gestão de modelos, usuários, permissões e auditoria.

A interface web tem dois aplicativos: a plataforma de administração (`/`) e a área de trabalho do usuário (`/workspace`).

## O que foi adaptado para pt-BR

Esta distribuição parte do código-fonte oficial da tag estável `v3.1.3` (a branch `main` do upstream, neste momento, acompanha a linha `3.2.0-alpha2`). A licença `Apache-2.0` e os avisos de autoria da DataElem foram mantidos.

Adaptações desta cópia:

1. Pacote de idioma `pt-BR` na plataforma, na área de trabalho, nos textos compartilhados e nas páginas de fallback do app-proxy.
2. Português do Brasil como idioma padrão da interface. Navegadores `pt`, `pt-BR` e `pt-PT` abrem em `pt-BR`. O seletor continua oferecendo **Português (Brasil)**, **English**, **简体中文** e **日本語**.
3. Prompts padrão de assistentes, RAG, citações, títulos e modo tarefa escritos em português do Brasil, para a resposta não cair no chinês.
4. Exemplos de configuração para embeddings multilíngues e OCR com alfabeto latino, adequados a documentos em português.

Nenhuma funcionalidade da edição aberta foi removida. Não foram adicionadas dependências proprietárias nem segredos.

## Licença, autoria e modelo open-core

- Código original: [dataelement/bisheng](https://github.com/dataelement/bisheng)
- Licença: [Apache License 2.0](./LICENSE)
- Autoria original: DataElem e contribuidores do projeto BISHENG

O BISHENG segue um modelo **open-core**. A edição aberta deste repositório inclui o núcleo da plataforma. Módulos comerciais separados — por exemplo alguns painéis avançados, o gateway Java comercial e recursos exclusivos da edição empresarial — **não** fazem parte desta cópia aberta. A documentação oficial do upstream descreve esses módulos à parte.

Esta adaptação para português do Brasil não altera a licença nem reivindica autoria do código original.

## Como subir localmente com Docker

Requisitos mínimos informados pelo upstream:

- CPU com 8 núcleos ou mais
- 32 GB de RAM ou mais
- Docker e Docker Compose V2
- Bash

A implantação padrão sobe MySQL, Redis, MinIO, OpenFGA, Elasticsearch e Milvus. OnlyOffice é opcional.

```bash
git clone https://github.com/helloliueunice/bisheng-assistentes-ia-documentos-ptbr.git
cd bisheng-assistentes-ia-documentos-ptbr
bash docker/install.sh
```

O instalador cria `docker/.env` a partir de `docker/.env.example`, valida a configuração, baixa as imagens publicadas pelo upstream e inicia os serviços. A instalação usa imagens pré-compiladas; ela não recompila o código desta cópia. Para validar a interface em pt-BR, construa as imagens de frontend a partir deste repositório ou execute os frontends em modo de desenvolvimento.

Acompanhe os serviços:

```bash
cd docker
docker compose ps
docker compose logs -f backend backend_worker
```

Abra `http://IP_DO_SERVIDOR:3001`. O primeiro usuário registrado torna-se administrador. Em seguida, cadastre os modelos.

## Modelos locais e documentos em português

Para RAG em português, prefira embeddings multilíngues, por exemplo:

- `BAAI/bge-m3`
- `intfloat/multilingual-e5-large`

Suba o serviço de embedding com uma ferramenta local (Xinference, TEI, Infinity ou vLLM), cadastre o modelo na plataforma como **Embedding** e selecione-o ao criar o espaço de conhecimento.

Para OCR de documentos em português (alfabeto latino), use um provedor com esse suporte, como `paddle_ocr` ou `minicpm_ocr`. O exemplo está em [`docker/bisheng/config/pt-BR-models.example.yaml`](./docker/bisheng/config/pt-BR-models.example.yaml). Ajuste `knowledges.loader_provider` em `src/backend/bisheng/initdb_config.yaml` ou na configuração efetiva do backend.

Um modelo de linguagem local, servido por endpoint compatível com OpenAI, pode ser cadastrado em **Modelos** sem enviar documentos para um provedor externo.

## Idioma da interface

- Padrão: português do Brasil
- Detecção automática: `pt`, `pt-BR` e `pt-PT` → `pt-BR`
- Seletor: Português (Brasil), English, 简体中文, 日本語

Os prompts padrão pedem resposta em português do Brasil, salvo pedido explícito de outro idioma.

## Créditos

- Plataforma original: DataElem / [dataelement/bisheng](https://github.com/dataelement/bisheng)
- Licença: Apache-2.0
- Esta adaptação: interface, prompts e documentação em português do Brasil para o contexto de gestão pública brasileira

Consulte também o [README em inglês do upstream](./README_EN.md) e o [README original em chinês](./README.md).
