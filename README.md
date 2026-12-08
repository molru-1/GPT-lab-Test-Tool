# GPT Lab Test Tool

Krafton Jungle `gpt-lab-v2` 실습 레포(미니 GPT)를 **버튼으로 학습·테스트·생성**해 보는 데스크톱 GUI입니다.
Rust(egui)로 만들었고, 실제 연산은 레포의 PyTorch 코드를 그대로 호출합니다.

> 이 저장소에는 **도구만** 들어 있습니다. 과제 코드(`src/`, `tests/`), 학습 데이터, checkpoint는 포함하지 않습니다.

## 할 수 있는 것

| 기능 | 설명 |
|---|---|
| 레포 선택 | 폴더를 고르면 데이터·결과 폴더, 레포의 `.venv` 파이썬, 사용 가능한 장치를 자동으로 채웁니다. |
| 학습 | 규모(Smoke/Light/Basic) 선택 후 epoch, batch, learning rate, `emb_dim`, 층 수, head 수, context, 어휘 크기, seed 등을 덮어쓸 수 있습니다. 빈칸이면 규모 기본값입니다. |
| 장치 선택 | PyTorch가 인식하는 CUDA / ROCm / Apple MPS / Intel XPU / DirectML / CPU 중 선택합니다. |
| 이어서 학습(파인튜닝) | *이어서 학습* 을 켜고 기반 실행 이름을 적으면 그 실행의 모델·vocab·config를 이어받아 새 데이터로 계속 학습합니다. 결과는 *실행 이름*에 저장되어 기반 결과를 덮어쓰지 않습니다(같은 이름이면 덮어씀). 모델 크기 옵션은 무시되고, optimizer 상태는 새로 시작합니다. |
| vocab 재사용 | 저장된 `vocab.json`을 지정하면 느린 BPE 학습을 건너뜁니다. |
| 데이터 이동·삭제 | 선택한 폴더의 `.txt`만 옮기거나 지웁니다. (레포·상위·홈 폴더는 막습니다.) |
| 테스트 | `pytest tests`를 실행해 결과를 로그에 보여줍니다. |
| 출력 테스트 | 프롬프트, 길이, temperature, top-k로 문장을 생성합니다. |
| 감성 분류 | 학습한 언어 모델을 긍정/부정 분류로 미세 튜닝(`분류 학습`)하고, 리뷰 한 줄을 분류(`분류`)합니다. 데이터 폴더의 `nsmc_sentiment_train.jsonl`, `nsmc_sentiment_val.jsonl`을 쓰거나, *학습/검증 jsonl*로 직접 지정할 수 있습니다(`{"text":..., "label":0|1}` 한 줄씩). 결과는 `clf.pth`입니다. |
| 중지 | 실행 중인 작업을 멈춥니다. |

결과는 `<레포>/runs/<실행 이름>/`(`ckpt.pth`, `vocab.json`, `config.json`)에 저장됩니다. 실행 이름을 바꾸면 이전 결과를 덮어쓰지 않습니다.

## 사용법

1. [Releases](../../releases)에서 파일을 받습니다.
   - macOS(Apple Silicon): `GPT-Lab-macOS-arm64.zip`을 풀어 `GPT Lab.app` 실행
   - Windows: `gpt-lab-gui-windows-x64.exe` 실행
2. **레포 선택**으로 `gpt-lab-v2` 폴더를 고릅니다. (`src/`와 `tests/`가 있어야 합니다.)
3. 레포에 `.venv`가 없으면 **환경 자동 설치**를 누릅니다. 파이썬 3.10+이 필요하며 `requirements.txt`를 설치합니다.
4. 데이터 폴더(`.txt`)를 확인하고 **▶ 학습**을 누릅니다.

터미널에서 `gpt-lab-gui <레포 경로>`로 실행하면 레포가 선택된 채 시작합니다.

### 레포가 기대하는 구조

`src/` 아래에 `bpe.py`, `configs.py`, `dataset.py`, `model.py`, `train.py`, `utils.py`가 있는 레포입니다. 학습 데이터는 UTF-8 `.txt` 파일입니다. 다른 구조의 레포에서는 동작하지 않습니다.

## GPU 설치 안내

- Windows에서 `pip`의 기본 PyTorch는 **CPU 전용**입니다. NVIDIA GPU는 앱의 *torch 설치 옵션*에서 CUDA를 고른 뒤 **환경 자동 설치**를 누르세요. 선택지에 들어 있는 pip 주소(CUDA, ROCm, DirectML)는 작성자가 직접 설치해 확인하지 않았습니다. 실패하면 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)의 명령을 `추가 pip 인자` 칸에 넣으세요.
- 여러 GPU가 있어도 첫 번째 장치만 씁니다.

## 검증 상태

| 항목 | 상태 |
|---|---|
| macOS (Apple Silicon, MPS) | 레포 자동 인식, 학습, 출력 테스트를 직접 실행해 확인 |
| 이어서 학습 | 백엔드를 터미널에서 실행해 확인(기반 loss에서 이어서 내려감, 없는 기반 이름은 오류). GUI 체크박스는 눌러 보지 못했습니다. |
| 감성 분류 | 백엔드를 터미널에서 실행해 분류 학습·분류까지 확인(사용자 지정 jsonl 포함)(Smoke 규모라 정확도는 약 50%). GUI의 분류 버튼은 눌러 보지 못했습니다. |
| Windows `.exe` | 크로스 빌드만 했고 **실행은 확인하지 못했습니다** |
| CUDA / ROCm / XPU / DirectML | 코드는 장치 감지를 지원하지만 **실제 GPU에서는 확인하지 못했습니다** |
| 이동·삭제·pytest·환경 설치·중지 버튼 | 눌러 보지 못했습니다 |
| Intel Mac, Linux | 빌드하지 않았습니다 |

macOS 앱은 서명되지 않았습니다. 다른 Mac에서 열리지 않으면 앱을 우클릭 → 열기로 실행하세요.

## 직접 빌드

필요: Rust, (선택) Windows용 크로스 빌드에 `mingw-w64`.

```bash
./build.sh          # dist/GPT Lab.app, dist/gpt-lab-gui.exe
./build.sh out-dir  # 실행 중인 앱을 덮어쓰지 않으려면 다른 폴더에
```

Windows에서 직접 빌드하려면 `cargo build --release`로 충분합니다.

구성: `src/main.rs`(GUI), `backend/gui_backend.py`(레포의 코드를 호출하는 파이썬 백엔드, 실행 파일에 포함됨).

## 주의

- 학습 데이터 파일, checkpoint, 토큰, 비밀번호는 저장소에 올리지 마세요.
- 데이터 **삭제는 되돌릴 수 없습니다.** 폴더 경로를 확인한 뒤 누르세요.
- 라이선스는 아직 정하지 않았습니다.
