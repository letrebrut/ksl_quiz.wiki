<html>
<body>
<!--StartFragment--><html><head></head><body><h1>수화 단어 인식 모델 개발 기록</h1>
<h2>목차</h2>
<ol>
<li><a href="https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#1-%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8-%EA%B0%9C%EC%9A%94">프로젝트 개요</a></li>
<li><a href="https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#2-%EB%8D%B0%EC%9D%B4%ED%84%B0%EC%85%8B-%EC%88%98%EC%A7%91">데이터셋 수집</a></li>
<li><a href="https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#3-%EB%8D%B0%EC%9D%B4%ED%84%B0-%EC%A0%84%EC%B2%98%EB%A6%AC-%ED%8C%8C%EC%9D%B4%ED%94%84%EB%9D%BC%EC%9D%B8">데이터 전처리 파이프라인</a></li>
<li><a href="https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#4-%ED%8A%B9%EC%A7%95-%EC%B6%94%EC%B6%9C-%EB%B0%A9%EC%8B%9D">특징 추출 방식</a></li>
<li><a href="https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#5-%EB%AA%A8%EB%8D%B8-%EA%B5%AC%EC%A1%B0">모델 구조</a></li>
<li><a href="https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#6-%ED%95%99%EC%8A%B5-%EA%B3%BC%EC%A0%95">학습 과정</a></li>
<li><a href="https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#7-%EC%B9%B4%ED%85%8C%EA%B3%A0%EB%A6%AC-%EB%AA%A9%EB%A1%9D">카테고리 목록</a></li>
<li><a href="https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#8-%EB%AA%A8%EB%8D%B8-%EB%8B%A4%EC%9A%B4%EB%A1%9C%EB%93%9C-%EB%B0%8F-%EC%82%AC%EC%9A%A9%EB%B2%95">모델 다운로드 및 사용법</a></li>
</ol>
<hr>
<h2>1. 프로젝트 개요</h2>
<p>이 문서는 한국 수어 단어 인식 모델을 학습시키기 위해 진행한 전체 과정을 기록합니다.</p>
<ul>
<li><strong>목적</strong>: 웹캠으로 수화 동작을 촬영하여 단어를 실시간으로 예측</li>
<li><strong>데이터</strong>: AI Hub 한국 수어 영상 데이터셋 (키포인트 JSON)</li>
<li><strong>모델</strong>: GRU 기반 시퀀스 분류 모델 (PyTorch)</li>
<li><strong>환경</strong>: WSL (Ubuntu), Google Colab, Google Drive</li>
</ul>
<hr>
<h2>2. 데이터셋 수집</h2>
<h3>AI Hub 수어 영상 데이터셋</h3>
<ul>
<li><strong>데이터셋 키</strong>: 103</li>
<li><strong>도구</strong>: <code>aihubshell</code> CLI 툴로 다운로드</li>
</ul>
<pre><code class="language-bash">aihubshell -aihubapikey [API키] -mode dl -datasetkey 103 -filekey [파일키]
</code></pre>
<h3>사용한 파일</h3>

파일명 | 파일키 | 설명
-- | -- | --
01_real_word_morpheme.zip | 39601 | 단어-파일명 매핑 정보 (110MB)
07_real_word_keypoint.zip | 39607 | Training REAL07 키포인트 데이터 (10.4GB)
09_real_word_keypoint.zip | Validation | Validation REAL17 키포인트 데이터


<hr>
<h2>8. 모델 다운로드 및 사용법</h2>
<h3>다운로드</h3>
<p>🔗 <a href="https://claude.ai/chat/%EC%97%AC%EA%B8%B0%EC%97%90_%EB%A7%81%ED%81%AC_%EC%9E%85%EB%A0%A5">모델 다운로드 (Google Drive)</a></p>
<h3>파일 구조</h3>
<pre><code>ksl_models/
├── 가족_model.pth
├── 가족_label_map.pkl
├── 감정_model.pth
├── 감정_label_map.pkl
└── ...
</code></pre>
<h3>사용 예시</h3>
<pre><code class="language-python">import torch
import pickle
from model_v2 import KeypointGRUModelV2

# 라벨맵 로드
with open('감정_label_map.pkl', 'rb') as f:
    label_map = pickle.load(f)

idx_to_word = {v: k for k, v in label_map.items()}

# 모델 로드
model = KeypointGRUModelV2(
    input_dim=152,
    attn_dim=146,
    num_classes=len(label_map)
)
model.load_state_dict(torch.load('감정_model.pth', map_location='cpu'))
model.eval()

# 예측 (sequence: torch.Tensor, shape [1, 90, 152])
with torch.no_grad():
    output = model(sequence)
    predicted = idx_to_word[output.argmax(1).item()]
    print(f'예측 단어: {predicted}')
</code></pre></body></html><!--EndFragment-->
</body>
</html># 수화 단어 인식 모델 개발 기록

## 목차
1. [[프로젝트 개요](https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#1-%ED%94%84%EB%A1%9C%EC%A0%9D%ED%8A%B8-%EA%B0%9C%EC%9A%94)](#1-프로젝트-개요)
2. [[데이터셋 수집](https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#2-%EB%8D%B0%EC%9D%B4%ED%84%B0%EC%85%8B-%EC%88%98%EC%A7%91)](#2-데이터셋-수집)
3. [[데이터 전처리 파이프라인](https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#3-%EB%8D%B0%EC%9D%B4%ED%84%B0-%EC%A0%84%EC%B2%98%EB%A6%AC-%ED%8C%8C%EC%9D%B4%ED%94%84%EB%9D%BC%EC%9D%B8)](#3-데이터-전처리-파이프라인)
4. [[특징 추출 방식](https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#4-%ED%8A%B9%EC%A7%95-%EC%B6%94%EC%B6%9C-%EB%B0%A9%EC%8B%9D)](#4-특징-추출-방식)
5. [[모델 구조](https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#5-%EB%AA%A8%EB%8D%B8-%EA%B5%AC%EC%A1%B0)](#5-모델-구조)
6. [[학습 과정](https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#6-%ED%95%99%EC%8A%B5-%EA%B3%BC%EC%A0%95)](#6-학습-과정)
7. [[카테고리 목록](https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#7-%EC%B9%B4%ED%85%8C%EA%B3%A0%EB%A6%AC-%EB%AA%A9%EB%A1%9D)](#7-카테고리-목록)
8. [[모델 다운로드 및 사용법](https://claude.ai/chat/46f0f91f-bc8f-44e1-b89e-7901bfcad016#8-%EB%AA%A8%EB%8D%B8-%EB%8B%A4%EC%9A%B4%EB%A1%9C%EB%93%9C-%EB%B0%8F-%EC%82%AC%EC%9A%A9%EB%B2%95)](#8-모델-다운로드-및-사용법)

---

## 1. 프로젝트 개요

이 문서는 한국 수어 단어 인식 모델을 학습시키기 위해 진행한 전체 과정을 기록합니다.

- **목적**: 웹캠으로 수화 동작을 촬영하여 단어를 실시간으로 예측
- **데이터**: AI Hub 한국 수어 영상 데이터셋 (키포인트 JSON)
- **모델**: GRU 기반 시퀀스 분류 모델 (PyTorch)
- **환경**: WSL (Ubuntu), Google Colab, Google Drive

---

## 2. 데이터셋 수집

### AI Hub 수어 영상 데이터셋
- **데이터셋 키**: 103
- **도구**: `aihubshell` CLI 툴로 다운로드

```bash
aihubshell -aihubapikey [API키] -mode dl -datasetkey 103 -filekey [파일키]
```

### 사용한 파일

| 파일명 | 파일키 | 설명 |
|--------|--------|------|
| 01_real_word_morpheme.zip | 39601 | 단어-파일명 매핑 정보 (110MB) |
| 07_real_word_keypoint.zip | 39607 | Training REAL07 키포인트 데이터 (10.4GB) |
| 09_real_word_keypoint.zip | Validation | Validation REAL17 키포인트 데이터 |

### 파일 구조
다운로드한 키포인트 데이터는 다음과 같은 구조입니다.

```
keypoint/
└── 07/
    ├── NIA_SL_WORD0001_REAL07_D/
    │   ├── NIA_SL_WORD0001_REAL07_D_000000000000_keypoints.json
    │   ├── NIA_SL_WORD0001_REAL07_D_000000000001_keypoints.json
    │   └── ...
    └── NIA_SL_WORD0002_REAL07_F/
        └── ...
```

- 각 폴더는 하나의 수화 영상 시퀀스
- 폴더 안에 프레임별 JSON 파일이 저장됨
- 카메라 방향: D(Down), F(Front), L(Left), R(Right), U(Up)

### 단어-파일명 매핑

morpheme 파일을 파싱하여 단어와 WORD 번호를 매핑하는 스크립트를 작성했습니다.

```python
import json, glob, os

word_map = {}
for f in glob.glob('/home/letre/004.수어영상/.../morpheme/**/*.json', recursive=True):
    with open(f) as fp:
        d = json.load(fp)
    for item in d.get('data', []):
        for attr in item.get('attributes', []):
            word = attr.get('name', '')
            if word and word not in word_map:
                fname = os.path.basename(f).replace('_morpheme.json', '')
                word_map[word] = fname

# 결과: {'가깝다': 'NIA_SL_WORD0948_REAL07_D', ...}
```

이 결과를 `training_words.txt`로 저장하여 단어 검색에 활용했습니다.

```bash
# 특정 단어의 WORD 번호 검색
grep "^가깝다:" ~/training_words.txt
# 출력: 가깝다: NIA_SL_WORD0948_REAL07_D
```

---

## 3. 데이터 전처리 파이프라인

### 전체 흐름

```
AI Hub 다운로드
    ↓
ZIP 압축 해제
    ↓
단어별 폴더 복사 (WSL)
    ↓
JSON → NPY 변환 (convert_*.py)
    ↓
Google Drive 업로드
    ↓
Google Colab 학습
    ↓
모델 저장 (.pth, .pkl)
```

### 단어별 폴더 복사

학습에 사용할 단어의 WORD 번호를 확인하고, 해당 폴더를 별도 디렉토리에 복사합니다.

```bash
mkdir -p ~/감정_data
for word in WORD0009 WORD1236 WORD1169 WORD1251; do
  cp -r ~/004.수어영상/.../keypoint/07/NIA_SL_${word}_REAL07_* ~/감정_data/
done
```

### JSON → NPY 변환 스크립트

각 카테고리마다 변환 스크립트(`convert_*.py`)를 작성하여 JSON 키포인트 데이터를 NPY 형식으로 변환합니다.

**주요 처리 과정:**

1. JSON 파일에서 손/얼굴 키포인트 좌표 추출
2. 90프레임 단위로 시퀀스 구성
3. 특징 벡터 계산 (152차원)
4. NPY 파일로 저장

```python
def process_data(data_dir, output_dir):
    for word_code, word_name in WORD_MAP.items():
        folders = glob.glob(os.path.join(data_dir, f'*{word_code}*'))
        seq_idx = 0
        for folder in folders:
            json_files = sorted(glob.glob(os.path.join(folder, '*.json')))
            
            # 90프레임 미만이면 건너뜀
            if len(json_files) < FRAME_TARGET:
                continue
            
            # 90프레임씩 잘라서 시퀀스 생성
            for start in range(0, len(json_files) - FRAME_TARGET + 1, FRAME_TARGET):
                sequence = []
                for json_file in json_files[start:start+FRAME_TARGET]:
                    feature = extract_feature_from_json(json_file)
                    sequence.append(feature)
                
                if len(sequence) == FRAME_TARGET:
                    np.save(f'{word_dir}/{seq_idx:04d}.npy', np.array(sequence))
                    seq_idx += 1
```

**저장 구조:**
```
감정_npy/
├── 슬프다/
│   ├── 0000.npy  # shape: (90, 152)
│   ├── 0001.npy
│   └── ...
├── 행복/
│   └── ...
└── ...
```

---

## 4. 특징 추출 방식

OpenPose 형식의 JSON 파일에서 다음 특징들을 추출하여 152차원 벡터로 만듭니다.

### JSON 구조

```json
{
  "people": {
    "hand_left_keypoints_2d": [x, y, conf, x, y, conf, ...],  // 21개 × 3
    "hand_right_keypoints_2d": [...],
    "face_keypoints_2d": [...]
  }
}
```

### 특징 벡터 구성 (총 152차원)

| 특징 | 차원 | 설명 |
|------|------|------|
| 왼손 상대좌표 | 63 | 손목(index 0) 기준 21개 랜드마크 상대 좌표 |
| 오른손 상대좌표 | 63 | 손목(index 0) 기준 21개 랜드마크 상대 좌표 |
| 왼손 손가락 각도 | 10 | 각 손가락 3개 관절의 굽힘 각도 |
| 오른손 손가락 각도 | 10 | 각 손가락 3개 관절의 굽힘 각도 |
| 손-얼굴 관계 | 6 | 왼손목-코, 오른손목-코 간 상대 거리 |

### 손가락 각도 계산

```python
def calculate_finger_angles(hand_kpts):
    fingers = {
        'thumb': [1,2,3,4], 'index': [5,6,7,8],
        'middle': [9,10,11,12], 'ring': [13,14,15,16], 'pinky': [17,18,19,20]
    }
    angles = []
    for joints in fingers.values():
        for i in range(len(joints)-2):
            a, b, c = hand_kpts[joints[i]], hand_kpts[joints[i+1]], hand_kpts[joints[i+2]]
            v1, v2 = a - b, c - b
            cos = np.dot(v1, v2) / (np.linalg.norm(v1)*np.linalg.norm(v2)+1e-6)
            angles.append(np.arccos(np.clip(cos, -1.0, 1.0)))
    return np.array(angles)  # 각 손가락당 2개 각도 → 총 10개
```

---

## 5. 모델 구조

### KeypointGRUModelV2

```
입력: (batch, 90, 152)
  ↓
GRU (hidden_dim=256)
  ↓ (batch, 90, 256)
Attention (attn_dim=146)
  ↓ 가중합 → (batch, 256)
FC Layer (256 → 128)
  ↓
ReLU + Dropout(0.3)
  ↓
FC Layer (128 → num_classes)
  ↓
출력: (batch, num_classes)
```

```python
class KeypointGRUModelV2(nn.Module):
    def __init__(self, input_dim=152, attn_dim=146, hidden_dim=256, num_classes=6):
        super().__init__()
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
        hand_feat = x[:, :, :146]  # 손 특징만 어텐션에 사용
        attn_weights = torch.softmax(self.attn_proj(hand_feat), dim=1)
        feat = (rnn_out * attn_weights).sum(dim=1)
        return self.classifier(feat)
```

### 어텐션 메커니즘

손 특징(146차원)만을 사용하여 어텐션 가중치를 계산합니다.  
수화에서 손의 움직임이 가장 중요한 특징이므로, 손 특징에 집중하도록 설계했습니다.

---

## 6. 학습 과정

### Google Colab 학습 코드

Google Drive에 업로드한 NPY 파일을 불러와 Colab에서 학습합니다.

```python
# 설정
DATA_DIR = '/content/drive/MyDrive/감정_npy'
OUTPUT_DIR = '/content/drive/MyDrive/ksl_models'
CATEGORY = '감정'
BATCH_SIZE = 4
EPOCHS = 20
LR = 1e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### 데이터셋 클래스

```python
class SignDataset(Dataset):
    def __init__(self, data_dir, label_map):
        self.samples = []
        self.labels = []
        for word, idx in label_map.items():
            word_dir = os.path.join(data_dir, word)
            for npy_file in os.listdir(word_dir):
                if npy_file.endswith('.npy'):
                    self.samples.append(os.path.join(word_dir, npy_file))
                    self.labels.append(idx)

    def __getitem__(self, idx):
        x = np.load(self.samples[idx])
        return torch.tensor(x, dtype=torch.float32), self.labels[idx]
```

### 학습 루프

```python
for epoch in range(EPOCHS):
    model.train()
    for x, y in loader:
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
```

### 저장

학습 완료 후 모델 가중치와 라벨맵을 Google Drive에 저장합니다.

```python
torch.save(model.state_dict(), f'{OUTPUT_DIR}/{CATEGORY}_model.pth')
with open(f'{OUTPUT_DIR}/{CATEGORY}_label_map.pkl', 'wb') as f:
    pickle.dump(label_map, f)
```

---

## 7. 카테고리 목록

### Validation REAL17 기반 (13개)

| 카테고리 | 단어 수 | 예시 단어 |
|----------|---------|-----------|
| 가족 | 11 | 남편, 아빠, 엄마, 친구, 할아버지 |
| 시간 | 10 | 월요일, 오늘, 내일, 금요일 |
| 감정 | 9 | 슬프다, 행복, 우울, 걱정 |
| 날씨 | 10 | 비, 바람, 홍수, 눈, 햇빛 |
| 동작 | 12 | 자다, 걷다, 주다, 받다, 가다 |
| 색깔 | 15 | 빨강, 파랑, 초록, 노랑 |
| 감정2 | 22 | 실망, 감동, 기대, 희망, 질투 |
| 신체 | 14 | 머리, 코, 손, 발가락, 엉덩이 |
| 장소 | 11 | 병원, 식당, 바다, 강, 호수 |
| 음식 | 11 | 밥, 라면, 커피, 콜라, 딸기 |
| 직업 | 9 | 의사, 간호사, 농부, 가수 |
| 상태 | 9 | 가깝다, 바쁘다, 아프다, 없다 |
| 형용사 | 14 | 깨끗하다, 느리다, 달다, 어렵다 |

### Training REAL07 기반 (25개)

| 카테고리 | 단어 수 | 예시 단어 |
|----------|---------|-----------|
| 건강 | 9 | 건강, 감기, 치료, 입원, 퇴원 |
| 동사2 | 13 | 알다, 믿다, 잊다, 참다, 원하다 |
| 자연 | 8 | 숲, 돌, 흙, 별, 파도 |
| 동사3 | 12 | 때리다, 떨다, 졸리다, 잠자다 |
| 동사4 | 12 | 끊다, 꿇다, 바르다, 삐치다 |
| 동사5 | 9 | 얕보다, 역겹다, 파헤치다 |
| 형용사2 | 10 | 똑똑하다, 멍청하다, 아름답다 |
| 형용사3 | 10 | 온순하다, 부드럽다, 뜨겁다 |
| 관계 | 13 | 결혼, 갈등, 취업, 이사 |
| 감정3 | 13 | 불안, 징그럽다, 황홀, 낭패 |
| 사람 | 8 | 남자, 여자, 노인, 청년 |
| 일상 | 7 | 세수, 양치, 등산, 낚시 |
| 스포츠 | 8 | 야구, 테니스, 수영, 마라톤 |
| 동물 | 10 | 강아지, 기린, 까마귀, 병아리 |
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
| misc8 | 12 | 차다, 책임지다, 해내다, 후지다 |

---

## 8. 모델 다운로드 및 사용법

### 다운로드

🔗 [[모델 다운로드 (Google Drive)](https://claude.ai/chat/%EC%97%AC%EA%B8%B0%EC%97%90_%EB%A7%81%ED%81%AC_%EC%9E%85%EB%A0%A5)](여기에_링크_입력)

### 파일 구조

```
ksl_models/
├── 가족_model.pth
├── 가족_label_map.pkl
├── 감정_model.pth
├── 감정_label_map.pkl
└── ...
```

### 사용 예시

```python
import torch
import pickle
from model_v2 import KeypointGRUModelV2

# 라벨맵 로드
with open('감정_label_map.pkl', 'rb') as f:
    label_map = pickle.load(f)

idx_to_word = {v: k for k, v in label_map.items()}

# 모델 로드
model = KeypointGRUModelV2(
    input_dim=152,
    attn_dim=146,
    num_classes=len(label_map)
)
model.load_state_dict(torch.load('감정_model.pth', map_location='cpu'))
model.eval()

# 예측 (sequence: torch.Tensor, shape [1, 90, 152])
with torch.no_grad():
    output = model(sequence)
    predicted = idx_to_word[output.argmax(1).item()]
    print(f'예측 단어: {predicted}')
```