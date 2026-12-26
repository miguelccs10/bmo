# BMO S.E. `v5.2.0`

<img src="https://static.wikia.nocookie.net/adventuretimewithfinnandjake/images/8/81/BMO.png/revision/latest?cb=20200613123757" alt="BMO" width="200">

>### Assistente conversacional por voz 
> O **BMO (Basic Model Orchestrator)** surgiu como projeto acadêmico, inspirado no personagem BMO, de *Hora de Aventura*. A proposta evoluiu para uma plataforma de desenvolvimento e orquestração de agentes inteligentes e sistemas de **Interação Humano-Robô (HRI)**.
>
> ### Sobre Esta Versão do Repositório
> **Showcase Edition:** Esta edição apresenta uma implementação reduzida e demonstrativa do BMO, preservando os principais mecanismos de interação conversacional por voz e inferência local, enquanto simplifica funcionalidades e subsistemas da arquitetura original.

##  Características Técnicas

- **Arquitetura Offline e Autossuficiente:** 
  - processamento integralmente local, sem comunicação com APIs externas ou serviços de inferência em nuvem.

- **Detecção de Ativação por Voz (Wake-Word)** e **Detecção de Atividade Vocal (VAD):**  
  - modelo OpenWakeWord em formato ONNX, com endpointing acústico e transição de aproximadamente `240 ms`.
  - Silero VAD via ONNX Runtime, com processamento em janelas de 32 ms e latência aproximada de `0,13 ms` por bloco.
- **Reconhecimento Automático de Fala (STT)** e **Síntese de Voz (TTS):** 
  - pipeline híbrido baseado em Whisper, com inferência acelerada por NVIDIA CUDA (FP16) ou execução universal em CPU (INT8).
  - Piper TTS com modelo ONNX residente em memória (`pt_BR-faber-medium`), reduzindo custos de inicialização e latência de geração.
- **Inferência de Linguagem Natural (LLM):** 
  - integração com Ollama por interface HTTP local (`/api/chat`), utilizando modelos Qwen 2.5 para interpretação de entradas e geração contextualizada de respostas.
- **Execução Híbrida CPU/GPU:** 
  - compatibilidade com processadores convencionais e aceleração opcional por GPUs NVIDIA, conforme disponibilidade de hardware.

##  Arquitetura do Sistema


| Subsistema | Responsabilidade | Componentes principais |
| :--- | :--- | :--- |
| **Percepção** | Aquisição acústica, detecção de ativação, segmentação e transcrição da fala. | AudioManager, OpenWakeWord, Silero VAD e Whisper. |
| **Cognição** | Gerenciamento da interação, contexto conversacional e geração de respostas. | BMOAgent, memória conversacional e Ollama. |
| **Expressão** | Conversão da resposta textual em áudio e reprodução no dispositivo de saída. | Piper TTS e backend de áudio Ubuntu. |
---
```mermaid
flowchart TB
    subgraph P["Percepção"]
        direction TB
        MIC["Microfone"]
        WM["OpenWakeWord<br/>ONNX · Detecção de ativação"]
        VAD["Silero VAD<br/>ONNX Runtime · 32 ms"]
        STT["Whisper STT<br/>CUDA FP16 / CPU INT8"]

        MIC --> WM
        WM -->|"Ativação · ~240 ms"| VAD
        VAD -->|"Segmentação da fala"| STT
    end

    subgraph C["Cognição"]
        direction TB
        AGENT["BMOAgent<br/>Orquestração conversacional"]
        MEMORY["Memória Conversacional"]
        LLM["Inferência LLM<br/>Qwen 2.5 · Ollama Local"]

        AGENT <--> MEMORY
        AGENT <-->|"HTTP Local · /api/chat"| LLM
    end

    subgraph E["Expressão"]
        direction TB
        TTS["Piper TTS<br/>ONNX · Modelo residente em RAM"]
        WAV["Geração de Áudio"]
        OUT["Saída de Áudio"]

        TTS --> WAV
        WAV --> OUT
    end

    STT -->|"Transcrição reconhecida"| AGENT
    AGENT -->|"Resposta textual"| TTS

    OUT -.->|"Nova interação"| MIC

    classDef perception fill:#2563eb,color:#fff,stroke:#1d4ed8
    classDef cognition fill:#7c3aed,color:#fff,stroke:#6d28d9
    classDef expression fill:#0f766e,color:#fff,stroke:#0d9488

    class MIC,WM,VAD,STT perception
    class AGENT,MEMORY,LLM cognition
    class TTS,WAV,OUT expression
```
---


##  Requisitos de Sistema

| Perfil | S.O. | CPU | Memória | Modelos Padrão Recomendados |
|---|---|---|---|---|
| **Execução CPU (`small`)** | Ubuntu 22.04 / 24.04 LTS | x86_64 com AVX2 (4+ cores) | 8 GB RAM | `faster-whisper small` (INT8) + `qwen2.5:1.5b` |
| **Execução NVIDIA (`medium`)** | Ubuntu 22.04 / 24.04 LTS | x86_64 (4+ cores) | 16 GB RAM + GPU NVIDIA >=8GB VRAM  | `distil-whisper-large-v3-ptbr` (FP16) + `qwen2.5:7b` |

## 🐳 Execução via Docker Compose

A stack Docker sobe dois containers isolados `bmo-showcase` e `bmo-showcase-ollama` 

```bash
#Verificar ou instalar o NVIDIA Container Toolkit oficial:
./scripts/setup-nvidia-docker.sh --check
./scripts/setup-nvidia-docker.sh

#Primeiro build
./scripts/start-bmo.sh --build

#Iniciar aplicação
./scripts/start-bmo.sh

#Verificar uso real de GPU/VRAM nos containers ou encerrar a stack:
./scripts/start-bmo.sh --status
./scripts/start-bmo.sh --down
```

## 🚀 Instalação e Execução Nativa

- ### Instalação automatizada no host

```bash
#Modo interativo (pergunta perfil CPU/CUDA e porte dos modelos):
./scripts/install_ubuntu.sh

#Seleção manual de perfil
./scripts/install_ubuntu.sh --device cpu --weight small     #Perfil CPU:

./scripts/install_ubuntu.sh --device cuda --weight medium   #Perfil NVIDIA GPU (CUDA):
```

- ### Executar o BMO!

```bash
#Modo por Wake-Word ("Ei, BMO"):
.venv/bin/python -m app.BMO

#Modo voz Push-to-Talk:
.venv/bin/python -m app.BMO --ptt

#Modo por texto (adicione --speak para ouvir a voz):
.venv/bin/python -m app.BMO --text
.venv/bin/python -m app.BMO --text --speak
```

## 📄 Licença e Citação Acadêmica

Distribuído sob a licença **MIT** — veja [LICENSE](LICENSE) para os termos completos e atribuições das licenças dos modelos abertos utilizados. Metadados de citação acadêmica estão disponíveis em [CITATION.cff](CITATION.cff).
