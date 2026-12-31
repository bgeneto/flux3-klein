# FLUX 3 Image Klein Q8_0 — Docker Compose

Deployment local, uma GPU NVIDIA, API de geração/edição no formato OpenAI. A
inferência utiliza sd-server (stable-diffusion.cpp, C++ nativo), sem Python,
PyTorch, Conda, Node.js ou toolchain no runtime. Os pesos não fazem parte das
imagens Docker. O gateway é Go estático em scratch, sem dependências em runtime.

## 1. Requisitos

- Linux amd64, Docker Engine + Compose v2, NVIDIA Container Toolkit, driver
  compatível com CUDA 12.6.3 (ou WSL2 com Docker GPU funcional).
- GPU NVIDIA com 12 GB livres (pico medido: 9,3 GB na geração e 10,4 GB na edição
  a 1024x1024). O serviço usa ~5 GB de RAM; o limite padrão do container é 16 GB.
- curl, openssl, jq (para smoke test), sha256sum e Bash no host.
- Espaço para aproximadamente 11 GB de pesos + imagens Docker.
- Conta HF e token de leitura: o VAE (`ae.safetensors`) está em repositório restrito.
  Aceite a licença do modelo na página HF antes de baixar. A exceção comercial para outputs
  tem condições; não implica permissão irrestrita de SaaS/fine-tuning.

## 2. Instalação

```bash
# Liste as GPUs: o índice ou o UUID vai em GPU_ID, no .env (padrão 0)
nvidia-smi -L

# Revise os termos:
# https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md
# Aceite no HF e preencha o .env ANTES do setup: HF_TOKEN, GPU_ID e, se quiser,
# API_KEY (vazio gera uma) e MODELS_DIR (pesos em outro disco, ex.: /data/flux3-klein).
cp .env.example .env
ACCEPT_MODEL_LICENSE=yes bash scripts/setup.sh

# Só depois do setup:
docker compose config --quiet
docker compose up -d --build
docker compose ps
docker compose logs -f inference
```

Para trocar de placa, defina `GPU_ID=1` (ou o UUID) no .env e rode `docker compose up -d`.
Um valor inexistente impede o container de subir, com o erro `unknown device`.

Para mudar os pesos de lugar depois, mova os arquivos, ajuste `MODELS_DIR` e rode
`docker compose up -d`. A pasta pode ser compartilhada com outros modelos; o container só a lê.

O script grava a chave da API em secrets/api_key (0600): a de `API_KEY` no .env ou, se
vazia, uma aleatória. Veja com `cat secrets/api_key`. Também configura UID/GID
de quem executa o setup. Não execute setup com sudo. O token HF não entra em
nenhum container; depois do download pode ser removido do .env. O download usa o SHA-256 informado pelo Hugging Face
no HEAD e grava SHA256SUMS na pasta dos pesos; arquivos já existentes não são baixados
novamente (se fornecidos manualmente, confira sua origem/hash). Se o servidor
HF não informar o hash, o script falha em vez de aceitar bytes sem validação.
As revisões DIT_REV, TE_REV, VAE_REV podem ser definidas no shell antes do
setup; padrão main. Para reproduzir exatamente use hashes de commit HF;
o manifesto registra os hashes efetivamente baixados.

## 3. Uso

A API escuta em localhost:8368, não expõe a interface administrativa, DGL,
download de modelos nem o servidor de inferência diretamente. Para acesso remoto,
configure seu Caddy/TLS no host, com limites de taxa e timeout compatível.
Nunca encaminhe a porta interna do inference à internet. A chave única é para
clientes confiáveis. Rode um serviço por GPU, não múltiplas instâncias disputando
a mesma GPU.

```bash
export BASE=http://127.0.0.1:8368
export API_KEY=$(cat secrets/api_key)
curl -fsS "$BASE/healthz"
curl -fsS "$BASE/v1/models" -H "Authorization: Bearer $API_KEY"

curl -fsS "$BASE/v1/images/generations" \
  -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"flux3-klein","prompt":"Editorial photograph of a cobalt ceramic cup on a light oak desk, soft natural window light, precise shadows, natural textures, minimal composition","size":"1024x1024","n":1}' \
  | jq -er '.data[0].b64_json' | base64 -d > generated.png

curl -fsS "$BASE/v1/images/edits" \
  -H "Authorization: Bearer $API_KEY" \
  -F 'model=flux3-klein' \
  -F 'image=@generated.png' \
  -F 'prompt=Change only the cup color to orange, preserving all other elements.' \
  -F 'size=1024x1024' \
  | jq -er '.data[0].b64_json' | base64 -d > edited.png
```

### Compatibilidade com a API de imagens da OpenAI

Funciona com os SDKs oficiais (testado com Python e Node), bastando trocar a URL e a chave:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8368/v1", api_key=open("secrets/api_key").read().strip())

img = client.images.generate(model="flux3-klein", prompt="A red fox reading a newspaper", size="1536x1024")
edit = client.images.edit(model="flux3-klein", image=open("foto.jpg", "rb"), prompt="Make it snow")

for ev in client.images.generate(model="flux3-klein", prompt="A castle", stream=True, partial_images=2):
    print(ev.type)  # image_generation.partial_image, ..., image_generation.completed
```

| Recurso | Comportamento |
| --- | --- |
| `GET /v1/models`, `/v1/models/{id}` | Modelo `flux3-klein` (`sd-cpp-local` segue aceito) |
| `POST /v1/images/generations` | JSON |
| `POST /v1/images/edits` | multipart ou JSON (`images[].image_url` só com data URL) |
| `n` | 1 a 10, em sequência na GPU: o tempo cresce com `n`, o pico de VRAM não |
| `size` | `auto` ou LARGURAxALTURA: múltiplos de 16, mínimo 256 por lado, até `MAX_PIXELS`. Sem `size`, a geração usa `DEFAULT_SIZE` e a edição acompanha a primeira imagem |
| `quality` | `low` pula mais passos, `medium`/`auto` segue `STEP_CACHE`, `high` calcula todos |
| `output_format`, `output_compression` | `png`, `jpeg`, `webp`; compressão 0 a 100 em JPEG e WebP |
| `stream`, `partial_images` | SSE com até 3 prévias; cada prévia soma ~0,7 s |
| `mask` | PNG/WebP com alfa, do tamanho da primeira imagem; o transparente é editado |
| `image` | PNG, JPEG ou WebP de até 12 MiB e 16 MP (24 MiB por request), até `MAX_REFS`. Fotos são endireitadas (EXIF) e redimensionadas |
| `usage` | Tokens de imagem = pixels/256; tokens de texto são estimativa |
| Erros | Formato OpenAI (`message`, `type`, `param`, `code`); 429 com `Retry-After` |
| `seed` | Extensão (`extra_body={"seed": 1}`): mesma seed e parâmetros, mesma imagem |

Diferenças que o modelo ou a segurança impõem, sempre com erro 400 claro: sem
`background=transparent`, sem `response_format=url` (a resposta é sempre base64), sem URL
remota ou `file_id` como entrada, sem SVG, animação ou edição encadeada por
`previous_request_id`. `style`, `user`, `safety_identifier`, `moderation` e
`input_fidelity` são aceitos e ignorados: **não há moderação de conteúdo**.

Uma inferência por vez: concorrentes recebem 429, que os SDKs repetem sozinhos. Se o
cliente desconecta ou estoura `JOB_TIMEOUT` (504), o job é cancelado e a GPU, liberada.
Cada resposta traz `X-Request-Id`, também no log. Prompts e chaves não são registrados.

Teste integrado: `bash scripts/smoke-test.sh` gera, edita e faz streaming em 512x512 e
testa auth e bloqueio administrativo. O endpoint /healthz verifica a resposta HTTP
do /v1/models; não é benchmark de GPU. A opção eager-load carrega componentes
antes de abrir o listener.

### Caddy (opcional, já instalado no host)

```caddy
images.example.com {
    request_body {
        max_size 24MB
    }
    reverse_proxy 127.0.0.1:8368 {
        transport http {
            response_header_timeout 360s
        }
        flush_interval -1
    }
}
```

Se o Caddy estiver em Docker, localhost é o próprio container; conecte-o à rede
frontend do Compose ou use um endereço alcançável do host. Não exponha HTTP
sem TLS a clientes remotos. Para uso público multi-tenant, adicione rate limits
por identidade, quotas, rotação de chaves, observabilidade e política de conteúdo.

## 4. Memória, velocidade e qualidade

DiT Q8_0 de DogukanUrker + Qwen3-VL-4B Q8_0 oficial + VAE original. Distilled 16
passos, CFG 1, Euler. Medido em RTX 3090 (limite de 262 W), WSL2, 1024x1024, a quente:

| Operação | Tempo | Pico de VRAM do serviço |
| --- | --- | --- |
| Geração | 6,1 s | 9,3 GB |
| Edição, 1 referência | 14 s | 10,4 GB |
| Edição, 2 referências | 23 s | 10,4 GB |

O que está ativo, e por quê:

- `--linear-type dit=i8`: matmul INT8 no DiT, ~30% mais rápido que o padrão.
- `--params-backend te=cpu`: o text encoder (4 GB) fica na RAM e só sobe à GPU para
  codificar o prompt. Isso abre espaço para decodificar o VAE inteiro.
- **Sem VAE tiling** em `VRAM_MODE=gpu`: os blocos desviam as cores por região (rosto
  avermelhado, céu manchado) e ainda são mais lentos.
- `STEP_CACHE`: `balanced` prevê parte dos passos (~25% mais rápido, diferenças sutis);
  `off` calcula todos (referência de qualidade); `fast` é ~10% mais rápido que
  `balanced`, mas errou detalhes em cenas com muita gente.
- `--disable-image-metadata`: sem isso cada PNG leva o prompt e caminhos internos.

`IDLE_UNLOAD_SECONDS=300` libera os pesos da VRAM e da RAM após esse tempo sem uso;
o próximo request recarrega sozinho. `0` nunca libera. Ocioso, o serviço cai de 6,3 GB
para 0,4 GB de VRAM. A recarga soma ~2,5 s (~5 s com os arquivos fora do cache de
disco). O healthcheck não reinicia o contador.

`MAX_PIXELS=1572864` permite até 1536x1024, com pico de 10,8 GB inclusive na edição com
duas referências (geração 10 s, edição 19 s, duas referências 32 s). Com máscara, duas
referências e prévias juntas o pico chega a 11,3 GB. Acima desse tamanho passa de 12 GB: 2048x1024 usa 12,3 GB e 2048x2048, 18,5 GB. O padrão recomendado é 1024x1024.
Não há limite rígido de VRAM: outros processos na mesma GPU competem por memória e
tempo. Se faltar VRAM (ou em placas de 8 GB), use `VRAM_MODE=auto`, que move pesos para
a RAM e volta a usar VAE tiling, com as ressalvas acima; esse modo não foi medido em 8 GB.

Prompts detalhados são especialmente importantes: o prompt upsampler oficial não foi
incluído para economizar VRAM/disco; use seu LLM local para expandir prompts.

## 5. Imagens Docker pequenas

O alvo slim usa multi-stage: imagem upstream CUDA fixada por digest apenas
como doadora. Copia sd-server + plugins e dependências ELF identificadas por
ldd para Ubuntu 24.04, sem sd-cli, SDK, pesos, pacotes de compilação, PyTorch
ou ferramentas de download. A NCCL (256 MB, só usada com várias GPUs) é trocada por
um stub. Tamanho: 1,5 GB (inferência) e ~7 MB (gateway). O driver NVIDIA vem do host. CUDA/cuBLAS
necessários continuam presentes: removê-los sem trocar de backend quebraria
a inferência. A camada doadora pode ocupar espaço no cache do build, embora
não faça parte da imagem final. Gateway scratch contém apenas o binário Go.

```bash
docker image ls flux3-klein
docker image ls flux3-klein-api
docker system df
```

**Fallback**: se uma biblioteca carregada dinamicamente estiver ausente no
runtime reduzido ou a combinação CUDA/driver não funcionar:
```bash
# Edite .env: RUNTIME_TARGET=upstream
docker compose up -d --build --force-recreate
```
Esse alvo conserva o runtime original (maior, mas sem poda). Se atualizar o
digest de SD_IMAGE, revise o conjunto de flags e repita smoke test.
Vulkan pode ser ainda menor, porém não foi escolhido como padrão porque a
compatibilidade NVIDIA/WSL2 depende de ICD/driver Vulkan do host; o benchmark
Q8_0 citado usou CUDA.

## 6. Operação

```bash
docker compose logs --tail=100 inference
docker compose logs --tail=100 api
docker compose restart inference
docker compose down
```

Para trocar a chave, mude `API_KEY` no .env, rode o setup de novo (os pesos não são
baixados outra vez) e `docker compose restart`: a chave é lida na inicialização.

## 7. Fontes e estado da validação

- https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/flux3.md
- https://github.com/leejet/stable-diffusion.cpp/blob/master/examples/server/api.md
- https://github.com/leejet/stable-diffusion.cpp/blob/master/examples/server/README.md
- https://github.com/leejet/stable-diffusion.cpp/pkgs/container/stable-diffusion.cpp
- https://huggingface.co/DogukanUrker/FLUX.3-Image-Klein-GGUF
- https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF
- https://huggingface.co/black-forest-labs/flux-3-image-klein

Validado em 31/12/2026 com RTX 3090 (WSL2, Docker 26.1): build, geração e edição reais,
carga contínua, desconexão, queda do servidor, falta de VRAM e liberação por ociosidade;
API exercitada com os SDKs oficiais da OpenAI (Python 2.32 e Node). A seleção por `GPU_ID`
foi testada com uma placa física e uma segunda simulada.
Não testado em GPU de 12 GB física, em Linux nativo nem atrás de Caddy/TLS.
