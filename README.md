# oh-my-quant

원화로 미국 ETF를 매달 적립식으로 살 때의 자산 배분을 연구하는 Python 코드입니다. 세금, 거래비용, 환전비용을 반영한 적립식 백테스트 엔진과 위험 모형, 적응형 배분 정책 실험 코드를 담고 있습니다.

## 들어 있는 것

- `src/omq/engine/`: 원화 납입, 환전, 거래비용, 분배금 원천징수, 한국 양도소득세와 금융소득 과세를 반영하는 적립식 계좌 재생 엔진
- `src/omq/research/`: 고정 비중, 조건부 배분, 적응형 정책, 위험 모형 평가 실험 실행기
- `src/omq/data/`: 가격 패널 구성, 대용치 연결, 데이터 원천 접속 코드
- `scripts/`: 데이터 수집, 실험 실행, 집계와 그래프 생성 스크립트
- `tests/`: 엔진과 실험 코드 시험
- `configs/universe.yaml`: 자산군과 ETF, 상장 전 대용치 정의

## 실행

Python 3.12와 [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
uv sync
uv run pytest
```

대부분의 시험은 합성 자료로 돌아갑니다. `data/raw/`의 WRDS 추출 자료를 읽는 시험 모듈 43개와 시험 2개는 그 자료가 없으면 실패합니다. 자료 없이 나머지만 보려면 `uv run pytest --continue-on-collection-errors`를 씁니다.

`research/risk_lab/preregistered_risk_model_program.md`는 위험 모형 실험의 사전 등록 계획서입니다. 실행기가 이 파일로 실험 지문을 만들기 때문에 결과 없이 계획서만 남겼습니다.

실제 자료로 실험하려면 본인 WRDS 계정이 필요합니다. `scripts/wrds_login.py`로 로그인한 뒤 다음 순서로 실행합니다.

```bash
uv run python scripts/build_panel.py
uv run python scripts/analyze_correlations.py
uv run python scripts/run_dca_baselines.py
```

## 한계

- 실제 가격 자료(CRSP, Compustat)는 유료 라이선스 자료이므로 이 저장소에 없습니다. 그 자료로 계산한 결과 표와 그래프도 넣지 않았습니다. 결과는 각자 라이선스로 자료를 받아 재현해야 합니다.
- 월 납입액, 세율, 비용 같은 값은 코드 기본값이며 실험 가정일 뿐입니다.
- 투자 조언이 아닙니다. 백테스트 결과는 실제 체결 기록이 아니고 미래 수익을 보장하지 않습니다.

## 라이선스

MIT
