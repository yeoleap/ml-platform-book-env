# 12장: RAG 챗봇(DakkaBot)과 Langfuse 추적

책 저자의 [practical-mlops/dakkabot](https://github.com/practical-mlops/dakkabot)(커밋 `8d16c23`)을 Gemini 대신 로컬 Ollama로 돌리고, 셀프 호스팅 Langfuse에 검색과 생성 단계를 모두 기록하도록 고친 것이다. Apple Silicon 맥에서 실행했고 쿠버네티스는 쓰지 않는다.

## 폴더

| 경로 | 내용 |
| --- | --- |
| `dakkabot-changes/` | 저자 저장소에서 고치거나 새로 만든 파일만 모은 것. 바꾼 줄에는 `[ch12]` 주석이 있다 |
| `dakkabot-changes/ch12-dakkabot.patch` | 저자 파일 3개의 변경분 (`git apply`용) |
| `dakkabot-changes/.env.ch12` | Ollama·Langfuse 설정. 키는 로컬 실습용 가짜 값이다 |
| `langfuse/` | Langfuse 공식 Compose 파일에 덧씌우는 설정과 버전 고정 |

저자 저장소 전체와 문서 데이터(`DATA/docs_*.md`)는 이 저장소에 넣지 않았다.

## 실행 순서

```bash
# 모델 (Ollama)
ollama pull llama3.2 && ollama pull nomic-embed-text && ollama pull gemma3:270m

# 저자 코드 + 변경분
git clone https://github.com/practical-mlops/dakkabot.git ch12/dakkabot
git -C ch12/dakkabot checkout 8d16c23
cp ch12/dakkabot-changes/*.py ch12/dakkabot/
cp ch12/dakkabot-changes/.env.ch12 ch12/dakkabot/.env

# Python 3.12 환경
uv venv ch12/.venv --python 3.12
uv pip install --python ch12/.venv langchain==0.3.26 langchain-community==0.3.27 \
  langchain-google-genai==2.1.7 google-genai==1.25.0 faiss-cpu==1.11.0 dotenv==0.9.9 \
  langfuse==3.1.3 chainlit==2.6.2 langchain-ollama==0.3.6 tqdm

# Langfuse (공식 Compose 파일은 내려받아 쓴다)
curl -fsSL -o ch12/langfuse/docker-compose.yml \
  https://raw.githubusercontent.com/langfuse/langfuse/b9529a9336d5854d5970b7b1c91b8d92a41db5dd/docker-compose.yml
(cd ch12/langfuse && docker compose -p ch12-langfuse up -d langfuse-web langfuse-worker)

# 색인, 검색 확인, 채팅 화면
cd ch12/dakkabot
../.venv/bin/python index.py
../.venv/bin/python retrieval_probe.py
../.venv/bin/chainlit run chainlit_app_streaming.py --headless --port 8000
```

Langfuse는 http://localhost:3000 (`admin@datakrypt.local` / `ch12-local-password`), 채팅 화면은 http://localhost:8000 이다.

## 출처와 라이선스

dakkabot 저장소에는 라이선스 파일이 없다. 그래서 `dakkabot-changes/`의 저자 파일 수정본에 대한 권리는 원저작자에게 있고, 학습 기록으로만 공개한다. 원저작자가 요청하면 내린다.
