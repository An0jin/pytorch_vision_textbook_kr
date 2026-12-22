# PyTorch 비전 실습 교재 커리큘럼 설계서

이 문서는 **파이썬 기초 문법만 아는 학습자**가 복잡한 수학 수식 없이 **PyTorch 이미지 분류 모델 학습 → `timm` 전이학습 → ONNX 경량 CPU 배포 → Roboflow · YOLO 객체 탐지·세그멘테이션**까지 단계적으로 익히는 **3개 대단원 / 15강 + 선택 과정(Docker)** 교재의 상세 설계서입니다.

---

## 핵심 집필 원칙

1. **수학 ZERO · 직관과 코드 중심**
   - 미분·편미분·경사하강법 수식은 다루지 않습니다.
   - 대신 일상 비유(돋보기 필터, 채점 후 오답 수정, 도장 찍기 등)와 실제 실행 결과·시각화로 원리를 체감하게 합니다.
2. **`nn.Sequential` 전면 금지**
   - 교재의 모든 모델은 반드시 `class MyModel(nn.Module):` 형태로 상속받고, `__init__`에 층을 정의한 뒤 `forward(self, x)`에서 데이터 흐름을 한 줄씩 명시적으로 작성합니다.
   - `print(x.shape)`로 각 단계의 텐서 모양을 직접 확인하며 디버깅하는 습관을 기릅니다.
3. **로컬 CPU 전용 경량 설계**
   - 별도 GPU나 외부 클라우드 환경 없이 일반 노트북 CPU에서 1~2분 내로 실습이 끝나도록 경량 데이터셋과 `timm` 경량 백본(`mobilenetv3_small_100` 등)을 사용합니다.
4. **PPT 없이 노트북만으로 완결되는 수업**
   - 각 노트북은 `학습 목표 → 일상 비유 & 시각 다이어그램 → 바로 실행되는 코드 예제 → 미니 미션(접기 정답 포함) → 다음 시간 예고` 순서로 구성합니다.
5. **Docker(`intel/pytorch`)는 선택 과정(부록)으로 분리**
   - 기본 실습은 로컬 Python 가상환경으로 가볍게 시작하고, 환경 통일이나 Intel CPU 최적화가 필요한 학습자·강의실을 위해 `intel/pytorch` Docker 가이드를 선택 과정으로 제공합니다.

---

## 폴더 및 파일 규칙

- **경로 규칙**: `대단원/번호.단원명/번호.단원명.ipynb`
- **Windows 호환**: 폴더명·파일명에 `?`, `:`, `*`, `<`, `>`, `"`, `|`, `/`, `\` 를 사용하지 않습니다.
- 아래 표의 예정 경로는 각 단원 노트북이 실제 생성될 때 클릭 가능한 상대 링크로 전환됩니다.

---

## 1. 파이썬과 PyTorch 기초 (4강)

> **대단원 목표**: 모델 코드를 읽기 위해 꼭 필요한 **모듈 · OOP · PyTorch 텐서 · 이미지와 NumPy · 데이터 증강(`torchvision`)** 핵심을 군더더기 없이 익힙니다.

| 강 | 단원명 및 예정 경로 | 핵심 학습 내용 | 일상 비유 & 실습 포인트 | 상태 |
| :---: | :--- | :--- | :--- | :---: |
| 1 | [1. OOP&모듈](1.이미지%20기초/1.%20OOP&모듈/1.%20OOP&모듈.ipynb) | `import` 5가지, 표준/외부 라이브러리, `class`, `__init__`, `self`, 상속과 `super()`, 다형성, `isinstance()`, `ABC` | **붕어빵 틀 비유와 `Human` 계층**: `Human(Teacher/Developer/Student)` · `MemberManager` 로 입문자 OOP 완성 | 완료 |
| 2 | [2. 텐서](1.이미지%20기초/2.%20텐서/2.텐서.ipynb) | 리스트 vs `torch.Tensor`, `ones`/`zeros`/`rand`, 채널(RGB)과 다차원(1D~3D), 사칙연산·슬라이싱, `shape`/`ndim`/`dtype` | **PyTorch 전용 숫자 상자와 RGB 셀로판지**: 채널 개념 이해와 기본 텐서 조작 익히기 | 완료 |
| 3 | [3. 이미지와 NumPy](1.이미지%20기초/3.%20이미지와%20NumPy/3.이미지와%20NumPy.ipynb) | Pillow 5분 컷, `np.array` (`(H, W, 3)`), 채널 위치 에러 체험, `Img ⇄ NumPy ⇄ Torch` 3차원 왕복 변환(`arr.transpose` · `from_numpy` · `Image.fromarray`) | **일부러 에러 터뜨리고 왕복 변환 마스터**: ONNX 배포까지 그대로 쓰는 NumPy `transpose` 로 3차원 `(3, H, W)` 왕복 원리 체감 | 완료 |
| 4 | [4. 데이터 증강](1.이미지%20기초/4.%20데이터%20증강/4.데이터%20증강.ipynb) | `torchvision.transforms`, 좌우/상하 반전·회전·색감 변화·크롭 증강, `Compose` 파이프라인, 증강 주의점 | **문제집 변형 풀이**: 사진 1장이 다양하게 바뀌는 모습을 눈으로 직접 비교하고 3강 변환기와 연결 | 완료 |

---

## 2. 이미지 분류 모델 학습과 ONNX 배포 (7강)

> **대단원 목표**: **사전학습 `timm` 모델 예측**으로 감을 잡은 뒤, 직접 모델을 학습하고 **`timm` 전이학습 · `torchmetrics` & `pandas` 성능 분석 · ONNX CPU 추론 배포**까지 하나의 실전 사이클을 완주합니다.

| 강 | 단원명 및 예정 경로 | 핵심 학습 내용 | 일상 비유 & 실습 포인트 | 상태 |
| :---: | :--- | :--- | :--- | :---: |
| 5 | [1.모델 예측하기](2.딥러닝%20활용/1.모델%20예측하기/1.모델%20예측하기.ipynb) | `timm.create_model(..., pretrained=True)`, `np.expand_dims()`, `eval()`, `no_grad()`, `클래스명.txt`, `timm` 핵심 모델 정리 & `list_models()` | **이미 똑똑한 모델 먼저 써보기**: 학습 없이 `강아지.png` → `"골든 리트리버"` 예측 체험 후 전이학습 필요성 확인 | 완료 |
| 6 | [2.데이터 수집과 DataLoader](2.딥러닝%20활용/2.데이터%20수집과%20DataLoader/2.데이터%20수집과%20DataLoader.ipynb) | 이미지 데이터 수집 3가지(내장·Kaggle/Roboflow·직접 수집), `train/valid` 8:2 규칙, `MNIST` · `ImageFolder`, `DataLoader` 배치·`shuffle`, `dataloaders` 딕셔너리 | **데이터 수집부터 배치 공급까지**: 손글씨 60,000장으로 `dataloaders = {'train': ..., 'val': ...}` 실전 패턴 완성 | 완료 |
| 7 | [3.전이학습하기](2.딥러닝%20활용/3.전이학습하기/3.전이학습하기.ipynb) | CPU vs GPU(`DEVICE`), `timm.create_model(..., num_classes=10)`, `CrossEntropyLoss`, `AdamW`, 학습 루프 핵심 5줄, `torch.save(state_dict)` | **이미 잘 보는 눈 빌려 학습하기**: 1~6단계로 쪼개서 손글씨 10종 전이학습 루프와 모델 저장(`.pt`)까지 완주 | 완료 |
| 8 | [4.모델 평가하기](2.딥러닝%20활용/4.모델%20평가하기/4.모델%20평가하기.ipynb) | `train`/`val` 분리, `Loss`·`Accuracy`·`Precision`·`Recall`·`F1Score`·`ConfusionMatrix`, `pandas` `to_csv`, `matplotlib` 혼동행렬 시각화 | **모의고사 성적표**: 사과 vs 토마토(`CC0`, 2.3MB)로 5대 지표·CSV 성적표·혼동행렬까지 한 번에 확인 | 완료 |
| 9 | [5.전이학습한 모델 예측하기](2.딥러닝%20활용/5.전이학습한%20모델%20예측하기/5.전이학습한%20모델%20예측하기.ipynb) | ONNX 포맷 변환(`torch.onnx.export`), `onnxruntime` + NumPy CPU 추론, 수동 정규화(`mean`/`std`)의 불편함 체험 | **직접 학습한 모델 예측하기**: `.pt` 를 `.onnx` 로 변환해 예측해 보고, 왜 정규화를 모델 안에 넣어야 하는지 체감 | 완료 |
| 10 | [6.model.py로 모델 관리하기](2.딥러닝%20활용/6.model.py로%20모델%20관리하기/6.model.py로%20모델%20관리하기.ipynb) | `model.py`(`class Model(nn.Module)` + `forward`), Freeze(`requires_grad_(False)` + `get_classifier()`), `Normalize` 내장 | **5강 불편함 한 방에 해결**: 12줄 `model.py` 로 모델·Freeze·정규화를 묶어 깔끔하게 관리하고 ONNX 배포 준비 | 완료 |
| 11 | [7.xpu (선택 과정)](2.딥러닝%20활용/7.xpu/7.xpu.ipynb) | Docker(`intel/pytorch:latest`), Linux/WSL2 실행, VS Code `Dev Containers`, `torch.xpu.is_available()`, `model.py` XPU 가속 학습 | **대용량 데이터 GPU 가속**: 기존 가상환경을 건드리지 않고 Docker로 Intel GPU(`xpu`)를 켜서 학습 가속 체험 | 완료 |

---

## 3. 딥러닝 심화 — `Sigmoid` (`ultralytics`) & `L2 Normalize`

> **대단원 목표**: 2대단원에서 배운 **`Softmax` (분류)** 를 넘어, **`Sigmoid` 기반 객체 탐지(`ultralytics` YOLO 추론 + 3줄 학습 코드)** 와 **`L2 Normalize` (특징 벡터 유사도 비교)** 의 핵심을 CPU 환경에서 가볍게 익힙니다.

| 강 | 단원명 및 예정 경로 | 핵심 학습 내용 | 일상 비유 & 실습 포인트 | 상태 |
| :---: | :--- | :--- | :--- | :---: |
| 12 | [1.딥러닝 모델이 이미지를 보는 다른 방법](3.딥러닝%20심화/1.딥러닝%20모델이%20이미지를%20보는%20다른%20방법/1.딥러닝%20모델이%20이미지를%20보는%20다른%20방법.ipynb) | `Softmax` vs `Sigmoid` vs `L2 Normalize` 비교, 각 방식별 짝꿍 `Loss`(`CrossEntropyLoss`/`BCEWithLogitsLoss`/`CosineEmbeddingLoss`) & `Optimizer`(`AdamW`/`SGD`) | **같은 사진, 3가지 시선**: 1개 고르기(`Softmax`) · 여러 개 O/X(`Sigmoid`) · 닮은 정도(`L2 Normalize`) 완전 정리 | 완료 |
| 13 | [2.L2 Normalize로 유사도 비교하기](3.딥러닝%20심화/2.L2%20Normalize로%20유사도%20비교하기/2.L2%20Normalize로%20유사도%20비교하기.ipynb) | `F.normalize`, `FeatureModel` (Freeze + `Normalize` + `L2 Normalize`), `CosineEmbeddingLoss` + `AdamW` 전이학습, ONNX 변환 & `onnxruntime` 유사도 예측 | **닮은꼴 전이학습 & ONNX 배포**: 사과(`+1`)는 가깝게, 토마토(`-1`)는 멀게 학습한 뒤 PyTorch 없이 ONNX로 몇 % 닮았는지 예측 | 완료 |
| 14 | [3.Roboflow로 데이터셋 구축하기](3.딥러닝%20심화/3.Roboflow로%20데이터셋%20구축하기/3.Roboflow로%20데이터셋%20구축하기.ipynb) | Roboflow Universe 주소 구조(`워크스페이스/프로젝트`), `.env`(`python-dotenv`) API 키 관리, `roboflow` 다운로드 | **공개 데이터셋 받기**: 직접 라벨링하지 않고 Public Domain 데이터셋을 안전하게 내려받기 | 완료 |
| 15 | [4.YOLO로 객체 탐지 맛보기](3.딥러닝%20심화/4.YOLO로%20객체%20탐지%20맛보기/4.YOLO로%20객체%20탐지%20맛보기.ipynb) | `ultralytics` YOLO CPU 추론, `data.yaml` · `labels/*.txt` 구조, 3줄 학습 코드, **ONNX(`nms=True`) 변환 & `onnxruntime` 예측** | **한 번 보고 다 찾기**: YOLO 추론부터 데이터셋 읽기, ONNX 경량 배포까지 한 번에 체험 | 완료 |
| 16 | [5.여러 모델 조합해서 활용하기](3.딥러닝%20심화/5.여러%20모델%20조합해서%20활용하기/5.여러%20모델%20조합해서%20활용하기.ipynb) | `marquis03/cats-and-dogs`(`Apache 2.0`) `Softmax` 전이학습 → `YOLO` 사람 탐지 → `Pillow` `crop()` → 동물상 판별 | **두 모델 이어 붙이기**: 직접 전이학습한 2클래스 분류 모델로 잘라낸 인물이 강아지상·고양이상 중 어디에 가까운지 판별 | 완료 |

---

## 부록 (선택 과정)

### 1) Intel XPU (`intel/pytorch:latest` Docker 실습 환경)
- **대상**: Intel Arc / 내장 GPU(`xpu`)로 학습 속도를 높이고 싶거나, 패키지 충돌 없이 통일된 Docker 컨테이너 환경을 원하는 학습자
- **내용**: 공식 [`intel/pytorch:latest`](https://hub.docker.com/r/intel/pytorch) Docker 컨테이너(`/dev/dri/renderD128` 장치 마운트)만으로 별도 XPU 설치 없이 Intel GPU 가속 실습 진행 ([7.xpu.ipynb](2.딥러닝%20활용/7.xpu/7.xpu.ipynb) · [README.md](README.md) 참고)

### 2) `Conv2d` 로 나만의 모델 만들기 (가볍게 훑어보기)
- **대상**: `timm` 으로 불러 쓰던 이미지 모델 안쪽이 어떻게 생겼는지 한 번 구경해 보고 싶은 학습자 *(모든 문법을 외울 필요 없는 체험용)*
- **내용**: `nn.Sequential` 로 `Conv2d → BatchNorm2d → ReLU` (초·중·고 진학 비유) + `AdaptiveAvgPool2d((1, 1))` + `Flatten()` 을 조립해 `MNIST` 학습·예측 ([6.Conv2d로 나만의 모델 만들기.ipynb](3.딥러닝%20심화/6.Conv2d로%20나만의%20모델%20만들기/6.Conv2d로%20나만의%20모델%20만들기.ipynb) 참고)

---

## 단원별 노트북 표준 구성 템플릿

앞으로 작성할 모든 `.ipynb` 파일은 아래 흐름을 따릅니다.

1. **제목 & 학습 목표**: 이번 시간에 끝내면 할 수 있게 되는 것 3가지 이내
2. **핵심 개념 (일상 비유 + 다이어그램)**: 수식 대신 직관적 비유와 `mermaid.ink` 시각 그림
3. **실습 코드 (단계별 실행)**: CPU에서 빠르게 돌아가는 코드 + `print(x.shape)` 로 중간 상태 확인
4. **미니 미션**: 학습자가 직접 고쳐볼 작은 과제 + `<details>` 접기 정답
5. **요약 & 다음 시간 예고**: 오늘 배운 핵심 3줄 정리와 다음 단원 연결
