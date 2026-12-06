# ReviewScope

한국어 Steam 리뷰를 다섯 항목별로 분석하는 KLUE-BERT 기반 서비스입니다. 게임 개발자는 항목별 칭찬과 불만을 살펴보고 근거 구절과 원문을 확인할 수 있습니다.

## GitHub에서 자료 받기

비공개 저장소입니다. 초대를 수락한 GitHub 계정으로 로그인하세요. Windows에서 Git, Git LFS, Python 3.12를 준비하고 PowerShell에서 아래 명령을 순서대로 실행하세요.

```powershell
git clone https://github.com/cho-young-sung/ReviewScope.git
cd ReviewScope
git lfs install --local
git lfs pull
git lfs fsck
py -3.12 -X utf8 verify_results.py
```

마지막 명령은 추가 패키지 설치 없이 저장된 예측으로 성능을 검산합니다. 검산만 하려면 GitHub의 **Code → Download ZIP**으로 받은 파일을 풀고 `verify_results.py`가 있는 폴더에서 마지막 명령만 실행해도 됩니다. 모델 재평가와 서비스 실행에는 위의 Git LFS 복제 절차를 사용하고 2절에서 실행 환경을 구성하세요.

모델 가중치 파일은 `klue-v3-experiment-e/model/model.safetensors`입니다. 크기는 442,505,216바이트입니다.

학습용 리뷰 두 건에 포함된 이메일 및 연락처 형식 문자열을 이 저장소에서 가렸습니다. 제공 가중치는 원본 데이터로 학습했습니다. 검증셋, 테스트셋과 저장된 예측은 원본과 같습니다.

## 1. 보고서와 발표의 최종 성능 검산

Python 3.12 표준 라이브러리로 실행한다.

    py -3.12 -X utf8 verify_results.py

| 파일 | 리뷰 | 리뷰·항목 쌍 | 용도 |
|---|---:|---:|---|
| train-e.csv | 30,366 | 151,830 | KLUE-BERT-base 학습 |
| valid.csv | 6,618 | 33,090 | 체크포인트 선택 |
| test.csv | 6,854 | 34,270 | 테스트셋 평가 |
| 합계 | 43,838 | 219,190 | 원문당 5개 항목 |

dataset-experiments-v3/의 review-index.csv와 split-manifest.json에 리뷰별 소속과 분할 통계를 기록했다. CSV의 열은 review_id, text, aspect, label이다. Steam 한국어 리뷰를 성능·버그, 플레이, 콘텐츠, 스토리·연출, 운영과 짝지었다. 판정 지침은 annotation_schema_v3.py에 있다.

검산 코드는 results/klue-v3-experiment-e/trainer_state.json에서 검증 최고점(3에포크, 72.49%)을 확인한다. test-evaluation/predictions.csv를 test.csv와 행별로 대조하고 F1을 다시 계산해 metrics.json과 비교한다. 비언급 기준선은 검증셋 21.98%, 테스트셋 21.69%다.

테스트셋 Macro F1은 71.28%이며 긍정 70.62%, 부정 71.73%, 혼합 48.98%, 비언급 93.81%다. 혼합 699건 중 긍정·부정으로 예측한 사례는 289건(41.34%)이고 비언급 38건까지 포함한 오류는 327건이다. 모델 선정에 테스트 결과도 참고했다.

## 2. 모델 실행 환경

모델 실행 환경은 Windows, Python 3.12.16, PyTorch 2.11.0+cu128, Transformers 4.57.6이다. GPU 실행 환경에서는 NVIDIA GeForce RTX 5070을 확인했다. 아래는 모델 평가·학습용 환경을 만드는 예다. 첫 설치와 사전학습 모델 다운로드에는 인터넷 연결이 필요하다.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements.txt
```

CPU에서 평가할 때는 위 PyTorch 설치 줄의 `cu128`을 `cpu`로 바꾼다. 평가 스크립트는 CUDA가 없으면 CPU로 실행한다.

## 3. 제공 모델로 테스트셋 재평가

가중치가 내려받아졌는지 확인한 후 아래 명령을 실행합니다.

    & .\.venv\Scripts\python.exe -X utf8 evaluate_1000.py --output-dir rerun/test

기본 입력은 dataset-experiments-v3/test.csv이다. rerun/test에 metrics.json과 predictions.csv가 생성된다. 검증셋을 직접 평가하려면 다음을 실행한다.

    & .\.venv\Scripts\python.exe -X utf8 evaluate_1000.py --test-file dataset-experiments-v3/valid.csv --output-dir rerun/valid

## 4. 최종 학습 조건으로 재학습

    & .\.venv\Scripts\python.exe -X utf8 train.py --base-model klue/bert-base --schema-v3 --data-dir dataset-experiments-v3 --train-file train-e.csv --run-dir rerun/klue --epochs 3 --learning-rate 2e-5 --batch-size 4 --seed 42
    & .\.venv\Scripts\python.exe -X utf8 evaluate_1000.py --model rerun/klue/model --output-dir rerun/retrained-test

첫 학습에는 사전 학습 모델 다운로드가 필요하다. 실행 환경에 따라 재학습 결과는 달라질 수 있다.

## 5. 서비스 시연

```powershell
& .\.venv\Scripts\python.exe -X utf8 service/app.py
```

브라우저에서 `http://127.0.0.1:8765/`를 연다. 게임 검색 → 리뷰 수 선택(기본 500개) → 분석 → 항목·감정 선택 → 근거 구절·원문 확인 순서로 진행한다. Steam 연결 없이 시연할 때는 리뷰 직접 입력을 사용한다. 별도 PowerShell에서 아래 명령을 실행하면 로컬 서버에 리뷰 하나를 보내 다섯 항목의 분류 결과와 CSV 출력을 점검한다.

```powershell
& .\.venv\Scripts\python.exe -X utf8 service/smoke_model_check.py
```

서비스는 구절별 예측을 합산하며, 항목별 감정 비율의 분모는 해당 항목을 언급한 리뷰 수다. 테스트는 전체 리뷰와 항목을 한 쌍으로 입력하므로 서비스 화면에서 생성한 비율과 모델 평가 지표는 서로 다른 값을 나타낸다.
