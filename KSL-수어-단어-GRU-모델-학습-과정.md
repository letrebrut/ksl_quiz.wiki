# 한국 수어 단어 인식 모델

## 목차
1. [프로젝트 개요](#1-프로젝트-개요)
2. [데이터셋](#2-데이터셋)
3. [전체 파이프라인](#3-전체-파이프라인)
4. [특징 추출](#4-특징-추출)
5. [변환 스크립트](#5-변환-스크립트)
6. [모델 구조](#6-모델-구조)
7. [학습 코드 (Colab)](#7-학습-코드-colab)
8. [카테고리 목록](#8-카테고리-목록)
9. [모델 다운로드](#9-모델-다운로드)
10. [사용 방법](#10-사용-방법)

---

## 1. 프로젝트 개요

AI Hub의 한국 수어 영상 데이터셋을 활용하여 수화 단어를 인식하는 GRU 기반 딥러닝 모델을 학습하였습니다.

- 웹캠으로 실시간 수화 동작을 입력받아 단어를 예측합니다.
- 카테고리별로 모델을 분리하여 학습하였으며, 각 카테고리는 10~25개의 단어로 구성됩니다.
- OpenPose 키포인트 JSON 데이터를 MediaPipe 형식에 맞게 변환하여 학습에 사용하였습니다.

---

## 2. 데이터셋

- **출처**: [AI Hub - 수어 영상](https://aihub.or.kr) (데이터셋 키: 103)
- **사용 데이터**:
  - `2.Validation/라벨링데이터/REAL/WORD/` — Validation REAL17
  - `1.Training/라벨링데이터/REAL/WORD/` — Training REAL07
- **파일 형식**: OpenPose 키포인트 JSON
  - 손(좌/우), 얼굴, 포즈 좌표 포함
  - 각 단어당 5개 각도(D/F/L/R/U)의 촬영본 존재
  - 각도당 약 90~150프레임

---

## 3. 전체 파이프라인

```
AI Hub 데이터 다운로드 (aihubshell)
        ↓
WSL(Ubuntu)에서 압축 해제
        ↓
단어별 폴더 복사 (cp 명령어)
        ↓
변환 스크립트 실행 (convert_xxx_to_npy.py)
  - OpenPose JSON → 152차원 특징 벡터
  - 90프레임 단위로 .npy 파일 저장
        ↓
Google Drive에 npy 폴더 업로드
        ↓
Google Colab에서 GRU 모델 학습
        ↓
모델 파일 저장 (.pth, .pkl)
        ↓
백엔드 서버에서 모델 로드 및 예측
```

---

## 4. 특징 추출

OpenPose JSON에서 다음 정보를 추출하여 **152차원 벡터**로 변환합니다.

| 특징 | 차원 | 설명 |
|------|------|------|
| 왼손 상대좌표 | 63 | 손목 기준 상대 좌표 (21개 × 3) |
| 오른손 상대좌표 | 63 | 손목 기준 상대 좌표 (21개 × 3) |
| 왼손 손가락 각도 | 10 | 각 손가락 관절 각도 (라디안) |
| 오른손 손가락 각도 | 10 | 각 손가락 관절 각도 (라디안) |
| 손-얼굴 관계 | 6 | 왼손/오른손 손목 - 코 간 상대 거리 |
| **합계** | **152** | |

- **프레임 수**: 90프레임 (약 3초)
- 90프레임 미만인 데이터는 학습에서 제외

---

## 5. 변환 스크립트

### 역할
WSL에서 실행하는 Python 스크립트로, OpenPose JSON 파일을 학습 가능한 `.npy` 파일로 변환합니다.

### 주요 함수

```python
def extract_hand_coords(keypoints_2d, n=21):
    # OpenPose 손 키포인트 → (21, 3) 배열
    pts = np.array(keypoints_2d).reshape(-1, 3)[:n, :3]
    return pts

def calculate_relative_hand_coords(hand_kpts):
    # 손목(0번 랜드마크) 기준 상대 좌표로 변환
    return hand_kpts - hand_kpts[0]

def calculate_finger_angles(hand_kpts):
    # 각 손가락 3개 관절의 각도 계산 (총 10개)
    # thumb: [1,2,3,4], index: [5,6,7,8], ...

def calculate_hand_face_relation(lh, rh, face_kpts):
    # 손목과 코(face[27]) 사이의 상대 거리
    nose = face_kpts[27]
    return np.concatenate([lh[0] - nose, rh[0] - nose])
```

### 실행 방법

```bash
# WSL(Ubuntu)에서 실행
cd ~
python3 /mnt/c/Users/letre/Downloads/convert_감정_to_npy.py
```

### 출력 구조

```
감정_npy/
├── 슬프다/
│   ├── 0000.npy  # shape: (90, 152)
│   ├── 0001.npy
│   └── ...
├── 화나다/
│   └── ...
└── ...
```

---

## 6. 모델 구조

```python
class KeypointGRUModelV2(nn.Module):
    def __init__(self, input_dim=152, attn_dim=146, hidden_dim=256, num_classes=N):
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.attn_proj = nn.Sequential(
            nn.Linear(attn_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        rnn_out, _ = self.gru(x)
        # Attention: 손/손가락 특징(146차원)에 집중
        hand_feat = x[:, :, :146]
        attn_weights = torch.softmax(self.attn_proj(hand_feat), dim=1)
        feat = (rnn_out * attn_weights).sum(dim=1)
        return self.classifier(feat)
```

### 설계 의도
- **GRU**: 시계열 수화 동작의 시간적 패턴 학습
- **Attention**: 손/손가락 움직임에 더 집중하도록 유도
- **Dropout(0.3)**: 과적합 방지

---

## 7. 학습 코드 (Colab)

Google Colab에서 GPU를 활용하여 모델을 학습합니다.

### 설정값

```python
DATA_DIR = '/content/drive/MyDrive/감정_npy'   # npy 파일 경로
OUTPUT_DIR = '/content/drive/MyDrive/ksl_models'  # 모델 저장 경로
CATEGORY = '감정'        # 카테고리 이름
FRAME_TARGET = 90        # 시퀀스 길이
BATCH_SIZE = 4
EPOCHS = 20
LR = 1e-4
```

> 다른 카테고리 학습 시 `DATA_DIR`과 `CATEGORY`만 변경하면 됩니다.

### 학습 과정

```python
for epoch in range(EPOCHS):
    for x, y in loader:
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)   # CrossEntropyLoss
        loss.backward()
        optimizer.step()
    print(f'Epoch {epoch+1} | Loss: {loss:.4f} | Acc: {acc:.1f}%')
```

### 저장 파일

```
ksl_models/
├── 감정_model.pth       # 모델 가중치
├── 감정_label_map.pkl   # {단어: 인덱스} 딕셔너리
└── ...
```

---

## 8. 카테고리 목록

### Validation REAL17 기반 (13개 카테고리)

| 카테고리 | 단어 수 | 예시 단어 |
|----------|---------|-----------|
| 가족 | 11 | 남편, 아빠, 엄마, 친구, 할아버지 |
| 시간 | 10 | 월요일, 화요일, 오늘, 내일 |
| 감정 | 9 | 슬프다, 행복, 우울, 걱정 |
| 날씨 | 10 | 비, 바람, 홍수, 눈, 햇빛 |
| 동작 | 12 | 자다, 걷다, 주다, 받다, 오다 |
| 색깔 | 15 | 빨강, 파랑, 초록, 노랑, 분홍 |
| 감정2 | 22 | 실망, 감동, 기대, 희망, 질투 |
| 신체 | 14 | 머리, 코, 손, 귀, 발가락 |
| 장소 | 11 | 병원, 식당, 바다, 강, 호수 |
| 음식 | 11 | 밥, 라면, 커피, 콜라, 딸기 |
| 직업 | 9 | 의사, 간호사, 농부, 화가 |
| 상태 | 9 | 가깝다, 바쁘다, 아프다, 없다 |
| 형용사 | 14 | 깨끗하다, 느리다, 달다, 쉽다 |

### Training REAL07 기반 (25개 카테고리)

| 카테고리 | 단어 수 | 예시 단어 |
|----------|---------|-----------|
| 건강 | 9 | 건강, 감기, 치료, 입원, 붕대 |
| 동사2 | 13 | 알다, 믿다, 잊다, 참다, 속다 |
| 자연 | 8 | 숲, 돌, 흙, 별, 파도 |
| 동사3 | 12 | 때리다, 떨다, 졸리다, 잠자다 |
| 동사4 | 12 | 끊다, 꿇다, 바르다, 벗어나다 |
| 동사5 | 9 | 얕보다, 역겹다, 파헤치다 |
| 형용사2 | 10 | 똑똑하다, 멍청하다, 아름답다 |
| 형용사3 | 10 | 온순하다, 부드럽다, 뜨겁다 |
| 관계 | 13 | 결혼, 갈등, 취업, 이사 |
| 감정3 | 13 | 불안, 징그럽다, 황홀, 낭패 |
| 사람 | 8 | 남자, 여자, 노인, 청년 |
| 일상 | 7 | 세수, 양치, 등산, 낚시 |
| 스포츠 | 8 | 야구, 테니스, 수영, 마라톤 |
| 동물 | 10 | 강아지, 기린, 까마귀, 꿀벌 |
| 학교 | 9 | 교수, 교장, 시험, 복습 |
| 음식2 | 10 | 된장찌개, 두부, 떡국, 짬뽕 |
| 의복 | 10 | 군복, 잠옷, 벨트, 구두 |
| misc | 12 | 가르다, 겹치다, 궁하다, 깎다 |
| misc2 | 9 | 나빠지다, 냄새맡다, 놀랍다 |
| misc3 | 18 | 마음에들다, 맞다, 목마르다 |
| misc4 | 16 | 바래다, 반성하다, 뛰어나다 |
| misc5 | 14 | 사납다, 수북하다, 신경쓰다 |
| misc6 | 20 | 안다, 알려주다, 욕하다 |
| misc7 | 13 | 자비없다, 존경하다, 짓밟다 |
| misc8 | 12 | 차다, 책임지다, 해내다 |

---

## 9. 모델 다운로드

학습된 모델 파일(.pth, .pkl)은 아래 구글 드라이브에서 다운로드할 수 있습니다.

🔗 [모델 다운로드 (Google Drive)](https://drive.google.com/drive/folders/1LKg74gDhv3WYrbaxJzL4lXyT1pMQZ9om?usp=sharing)

---

## 10. 사용 방법

```python
import torch
import pickle
from model_v2 import KeypointGRUModelV2

# 1. 라벨맵 로드
with open('감정_label_map.pkl', 'rb') as f:
    label_map = pickle.load(f)

idx_to_word = {v: k for k, v in label_map.items()}
num_classes = len(label_map)

# 2. 모델 로드
model = KeypointGRUModelV2(input_dim=152, attn_dim=146, num_classes=num_classes)
model.load_state_dict(torch.load('감정_model.pth', map_location='cpu'))
model.eval()

# 3. 예측 (sequence: torch.Tensor shape [1, 90, 152])
with torch.no_grad():
    output = model(sequence)
    predicted = idx_to_word[output.argmax(1).item()]
    print(f'예측 단어: {predicted}')
```
