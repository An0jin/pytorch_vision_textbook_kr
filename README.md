# PyTorch 비전 실습 교재 (한국어)

파이썬 기초 문법만 아는 학습자를 위한 **수학 없는 실전 PyTorch 이미지 모델 · `timm` 전이학습 · ONNX 경량 배포 · Roboflow & YOLO** 실습 교재입니다.

- **대상 학습자**: 파이썬 기본 문법(변수, 함수, 반복문)을 아는 입문자 · 학생 · 개발자
- **실습 환경**: 별도 GPU나 클라우드 없이 **일반 노트북 로컬 CPU** 에서 바로 실행되도록 경량 설계
- **핵심 특징**:
  - 어려운 미분·수식 설명 대신 **일상 비유와 눈으로 보는 코드** 중심
  - **`nn.Sequential` 미사용**: 모든 모델을 `class ...(nn.Module)` 과 `forward(self, x)` 로 직접 작성해 데이터 흐름을 투명하게 이해
  - **`timm` 전이학습 → ONNX 변환 → `onnxruntime` CPU 추론** 까지 실무 배포 사이클 완주
  - 마지막 대단원에서 **Roboflow 데이터셋 구축과 YOLO 객체 탐지·세그멘테이션** 으로 시야 확장

---

## 학습 로드맵

![PyTorch 비전 실습 교재 학습 로드맵](https://mermaid.ink/svg/Zmxvd2NoYXJ0IExSCiAgICBQMVsiMS4g7YyM7J207I2s6rO8IFB5VG9yY2gg6riw7LSIPGJyLz4oMX4z6rCVOiBPT1AgwrcgTnVtUHkgwrcgVGVuc29yKSJdIC0tPiBQMlsiMi4g7J2066-47KeAIOu2hOulmCDtlZnsirXqs7wgT05OWCDrsLDtj6w8YnIvPig0fjEy6rCVOiBDTk4gwrcgdGltbSDCtyBPTk5YKSJdCiAgICBQMiAtLT4gUDNbIjMuIOqwneyytCDtg5Dsp4DsmYAg7IS46re466mY7YWM7J207IWYPGJyLz4oMTN-MTbqsJU6IFJvYm9mbG93IMK3IFlPTE8pIl0KICAgIFAyIC0uICLshKDtg50g6rO87KCVKOu2gOuhnSkiIC4tPiBEWyJpbnRlbC9weXRvcmNoIERvY2tlciJdCg==)

자세한 단원별 학습 목표, 비유, 미니 미션 설계는 [CURRICULUM.md](CURRICULUM.md) 에서 확인할 수 있습니다.

---

## 전체 목차 (3개 대단원 / 15강)

### 1. 파이썬과 PyTorch 기초 (4강)

| 강 | 단원명                                                                               | 핵심 키워드                                                                                                 | 상태 |
| :-: | :----------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------- | :--: |
| 1 | [1. OOP&amp;모듈](<1.이미지%20기초/1.%20OOP&모듈/1.%20OOP&모듈.ipynb>)                | `import` 5가지, `class`, `__init__`, `super()`, 다형성, `ABC`                                     | 완료 |
| 2 | [2. 텐서](<1.이미지%20기초/2.%20텐서/2.텐서.ipynb>)                                   | `torch.Tensor`, `ones`/`zeros`/`rand`, 채널(RGB), `shape`/`ndim`/`dtype`                      | 완료 |
| 3 | [3. 이미지와 NumPy](<1.이미지%20기초/3.%20이미지와%20NumPy/3.이미지와%20NumPy.ipynb>) | Pillow, `np.array`, 채널 위치 에러 체험, `Img⇄NumPy⇄Torch` (`arr.transpose` · `Image.fromarray`) | 완료 |
| 4 | [4. 데이터 증강](<1.이미지%20기초/4.%20데이터%20증강/4.데이터%20증강.ipynb>)          | `torchvision.transforms`, 좌우/상하 반전·회전·색감·크롭, `Compose`                                   | 완료 |

### 2. 이미지 분류 모델 학습과 ONNX 배포 (7강)

| 강 | 단원명                                                                                                             | 핵심 키워드                                                                                                                            | 상태 |
| :-: | :----------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------- | :--: |
| 5 | [1.모델 예측하기](<2.딥러닝%20활용/1.모델%20예측하기/1.모델%20예측하기.ipynb>)                                      | `timm.create_model(..., pretrained=True)`, `eval()`, `no_grad()`, `클래스명.txt`, `list_models()`                            | 완료 |
| 6 | [2.데이터 수집과 DataLoader](<2.딥러닝%20활용/2.데이터%20수집과%20DataLoader/2.데이터%20수집과%20DataLoader.ipynb>) | 데이터 수집 3가지, `MNIST` · `ImageFolder`, `DataLoader` 배치·셔플, `dataloaders` 딕셔너리                                   | 완료 |
| 7 | [3.전이학습하기](<2.딥러닝%20활용/3.전이학습하기/3.전이학습하기.ipynb>)                                             | CPU vs GPU(`DEVICE`), `timm` 전이학습, `CrossEntropyLoss`, `AdamW`, 학습 루프 5줄, `torch.save`                              | 완료 |
| 8 | [4.모델 평가하기](<2.딥러닝%20활용/4.모델%20평가하기/4.모델%20평가하기.ipynb>)                                      | `train`/`val` 평가, `torchmetrics`(Accuracy·Precision·Recall·F1Score·ConfusionMatrix), `pandas` `to_csv`, `matplotlib` | 완료 |
| 9 | [5.전이학습한 모델 예측하기](<2.딥러닝%20활용/5.전이학습한%20모델%20예측하기/5.전이학습한%20모델%20예측하기.ipynb>) | ONNX 변환(`torch.onnx.export`), `onnxruntime` CPU 예측, 수동 정규화 불편함 체험                                                     | 완료 |
| 10 | [6.model.py로 모델 관리하기](<2.딥러닝%20활용/6.model.py로%20모델%20관리하기/6.model.py로%20모델%20관리하기.ipynb>) | `model.py` 모듈화, `nn.Module` · `forward`, Freeze(`requires_grad_`), `Normalize` 내장                                      | 완료 |
| 11 | `2.딥러닝 활용/7.ONNX Runtime 배포 완성/7.ONNX Runtime 배포 완성.ipynb`                                               | `model.py` → ONNX 정규화 내장 배포, 수치 일치(`np.allclose`) · 속도 비교, 폴더 분류기                                               | 예정 |

### 3. 객체 탐지와 세그멘테이션 (4강)

| 강 | 단원명                                                                                                               | 핵심 키워드                                          | 상태 |
| :-: | :------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------- | :--: |
| 12 | `3.객체 탐지와 세그멘테이션/12.탐지와 세그멘테이션 이해하기/12.탐지와 세그멘테이션 이해하기.ipynb`                 | 분류 vs 탐지 vs 세그멘테이션, BBox, IoU              | 예정 |
| 13 | `3.객체 탐지와 세그멘테이션/13.Roboflow로 데이터셋 구축하기/13.Roboflow로 데이터셋 구축하기.ipynb`                 | Roboflow 라벨링, 증강, YOLO 포맷(`data.yaml`)      | 예정 |
| 14 | `3.객체 탐지와 세그멘테이션/14.YOLO로 객체 탐지 맛보기/14.YOLO로 객체 탐지 맛보기.ipynb`                           | `LibreYOLO` (MIT) CPU 탐지 체험, Confidence 임계값 | 예정 |
| 15 | `3.객체 탐지와 세그멘테이션/15.세그멘테이션 맛보기와 YOLO ONNX 연결/15.세그멘테이션 맛보기와 YOLO ONNX 연결.ipynb` | 세그멘테이션 맛보기, `LibreYOLO` → ONNX 배포 연결 | 예정 |

---

## 실습 환경 준비 (로컬 CPU 기준)

### 1) 기본 방법: 로컬 Python 가상환경

Python 3.10 이상 환경에서 가상환경을 만든 뒤 필요한 패키지를 설치합니다.

```bash
# 1. 가상환경 생성 및 활성화 (Linux / macOS)
python -m venv .venv
source .venv/bin/activate

# (Windows PowerShell)
# python -m venv .venv
# .venv\Scripts\Activate.ps1

# 2. CPU 전용 PyTorch 및 비전·ONNX 핵심 패키지 설치
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install timm torchmetrics pandas numpy pillow matplotlib onnx onnxscript onnxruntime jupyter ipykernel
```

3대단원(14~15강) `LibreYOLO` (MIT 라이선스) 실습 시에는 아래 패키지를 추가로 설치합니다.

```bash
pip install libreyolo
```

### 2) 선택 과정 (부록): Intel XPU (Intel GPU) & `intel/pytorch` Docker 환경

Intel Arc / 내장 GPU(XPU)로 학습 속도를 높이고 싶거나, 운영체제 차이 없이 통일된 컨테이너 환경을 쓰고 싶다면 아래 선택 과정을 활용할 수 있습니다.

#### A. Intel GPU (`XPU`) 가속 사용하기
```bash
# Intel GPU(XPU) 지원 PyTorch 설치
pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
```

노트북의 장치 설정(`DEVICE`)을 아래처럼 바꾸면 NVIDIA GPU(`cuda`) · Intel GPU(`xpu`) · CPU 순으로 자동 선택됩니다.
```python
import torch

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch, "xpu") and torch.xpu.is_available():
    DEVICE = torch.device("xpu")
else:
    DEVICE = torch.device("cpu")
```

#### B. `intel/pytorch` Docker 컨테이너 사용하기
공식 [`intel/pytorch`](https://hub.docker.com/r/intel/pytorch) 이미지를 선택적으로 사용할 수 있습니다.

```bash
# Intel 최적화 PyTorch 이미지 내려받기 (최신 태그는 Docker Hub 참고)
docker pull intel/pytorch:cpu-2.15.0-ubi9

# 현재 교재 폴더를 컨테이너에 연결하고 Jupyter 실행용 포트(8888) 열기
docker run -it --rm -p 8888:8888 -v "$(pwd):/workspace" -w /workspace intel/pytorch:cpu-2.15.0-ubi9 bash
```

컨테이너 안에서 필요한 추가 패키지(`timm`, `onnx`, `onnxruntime`, `jupyter` 등)를 설치한 뒤 `jupyter lab --ip=0.0.0.0 --allow-root` 로 브라우저에서 노트북을 열어 실습할 수 있습니다.
