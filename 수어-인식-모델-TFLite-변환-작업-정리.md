<html>
<body>
<!--StartFragment--><html><head></head><body><h1>수어 인식 모델 TFLite 변환 작업 정리</h1>
<p>PyTorch로 학습시킨 수어 인식 모델(<code>.pth</code>) 36개를 Flutter 앱에서 사용할 수 있도록 <strong>TFLite 형식으로 변환</strong>한 작업 기록</p>
<hr>
<h2>1. 목표</h2>
<p>직접 학습시킨 수어 인식 PyTorch 모델 36개를 Flutter 앱에서 사용 가능한 <strong>TFLite(<code>.tflite</code>) 형식</strong>으로 변환</p>
<ul>
<li>환경: Google Colab</li>
<li>모델 구조: GRU + Attention + Classifier (<code>KeypointGRUModelV2</code>)</li>
<li>입력 shape: <code>[1, 90, 152]</code></li>
</ul>
<hr>
<h2>2. 진행 과정</h2>
<h3>2-1. 드라이브 경로 오류</h3>
<p>작업 시작 시 <code>FileNotFoundError</code> 발생. 원인은 Google Drive 미마운트 또는 경로 불일치</p>
<pre><code class="language-python">from google.colab import drive
drive.mount('/content/drive')
</code></pre>
<p>드라이브 마운트 및 경로 확인으로 해결</p>
<h3>2-2. 변환 시도 ① — onnx-tf (실패)</h3>
<p><code>PyTorch → ONNX → TensorFlow → TFLite</code> 경로로 시도</p>
<ul>
<li><code>onnx-tf</code> 라이브러리가 구버전(1.6.0)으로 설치되어 최신 onnx와 호환되지 않음</li>
<li><code>No module named 'onnxscript'</code> 오류 발생</li>
<li><strong>결론: 라이브러리 노후화로 사용 불가</strong></li>
</ul>
<h3>2-3. 변환 시도 ② — onnx2tf (실패)</h3>
<p><code>onnx-tf</code> 대신 <code>onnx2tf</code>로 전환</p>
<ul>
<li>모델 로드 및 ONNX 변환까지는 성공</li>
<li>TFLite 변환 단계에서 <strong>GRU 연산</strong> 때문에 반복 실패</li>
<li>오류 메시지가 단계마다 변화:
<ul>
<li><code>flatbuffer_direct validation failed: op=GRU ... unsupported_input_shape</code></li>
<li><code>op=GRU ... requires_constant_input</code></li>
</ul>
</li>
<li>변환 옵션을 여러 차례 조정했으나 GRU를 TFLite builtin 연산으로 변환하지 못함</li>
<li><strong>결론: ONNX 경유 방식은 GRU 모델에 부적합</strong></li>
</ul>
<h3>2-4. 패키지 버전 충돌</h3>
<p>변환 과정에서 <code>numpy</code>, <code>protobuf</code> 버전이 라이브러리마다 상이한 요구사항을 가져 충돌이 반복</p>

패키지 | 충돌 상황
-- | --
protobuf | onnx2tf는 4.25.5 요구, tensorflow는 5.x 이상 요구
numpy | 라이브러리 간 1.x / 2.x 요구 불일치


<h3>전처리 코드 (152차원 피처 생성)</h3>
<p>OpenPose JSON에서 152차원 피처를 추출하는 전체 코드 예시. 앱에서 입력 데이터를 만들 때 동일한 로직을 구현해야 함.</p>
<pre><code class="language-python">import json
import numpy as np
import os
import glob

# 처리할 단어 코드 → 한글 라벨 매핑 (예시: misc8 묶음)
WORD_MAP = {
    'WORD2570': '차다',
    'WORD2326': '책임지다',
    'WORD0810': '틀림없다',
    'WORD2303': '파악하다',
    'WORD1877': '평가하다',
    'WORD1923': '하는수없다',
    'WORD1760': '한눈팔다',
    'WORD2362': '해하다',
    'WORD2554': '형편없다',
    'WORD2540': '후지다',
}

FRAME_TARGET = 90  # 한 시퀀스(동작)당 프레임 수


def extract_hand_coords(keypoints_2d, n=21):
    """OpenPose 손 키포인트(평탄화된 배열)를 21개 × (x,y,z) 형태로 변환"""
    # OpenPose는 [x0,y0,conf0, x1,y1,conf1, ...] 형태로 저장됨
    pts = np.array(keypoints_2d).reshape(-1, 3)[:n, :3]
    return pts[:, :3]  # 앞 21개 랜드마크의 (x, y, z) 반환


def calculate_relative_hand_coords(hand_kpts):
    """손목(0번 랜드마크) 기준 상대좌표로 변환 → 위치 불변성 확보"""
    if np.all(hand_kpts == 0):
        return hand_kpts  # 손이 감지 안 됐으면 0 그대로 반환
    return hand_kpts - hand_kpts[0]  # 모든 점에서 손목 좌표를 빼서 상대화


def calculate_finger_angles(hand_kpts):
    """각 손가락의 관절 굽힘 각도 계산 (손가락당 2개씩, 총 10개)"""
    if np.all(hand_kpts == 0):
        return np.zeros(10)  # 손 미감지 시 0 벡터
    angles = []
    # 손가락별 랜드마크 인덱스 (MediaPipe/OpenPose 손 모델 기준)
    fingers = {
        'thumb':  [1, 2, 3, 4],
        'index':  [5, 6, 7, 8],
        'middle': [9, 10, 11, 12],
        'ring':   [13, 14, 15, 16],
        'pinky':  [17, 18, 19, 20],
    }
    for joints in fingers.values():
        # 인접한 세 관절(a-b-c)로 b 지점의 굽힘 각도 계산
        for i in range(len(joints) - 2):
            a, b, c = hand_kpts[joints[i]], hand_kpts[joints[i+1]], hand_kpts[joints[i+2]]
            v1, v2 = a - b, c - b  # b를 꼭짓점으로 하는 두 벡터
            # 두 벡터 사이의 각도(라디안) = arccos(코사인 유사도)
            cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            angles.append(np.arccos(np.clip(cos, -1.0, 1.0)))
    return np.array(angles)  # 손가락 5개 × 각도 2개 = 10개


def calculate_hand_face_relation(lh, rh, face_kpts):
    """양손 손목과 코의 상대 위치 → 동작이 얼굴 어디에서 일어나는지 표현 (6차원)"""
    nose = face_kpts[27] if np.any(face_kpts) else np.zeros(3)  # 코 위치 (OpenPose face 27번)
    lw = lh[0] if np.any(lh) else np.zeros(3)  # 왼손 손목
    rw = rh[0] if np.any(rh) else np.zeros(3)  # 오른손 손목
    # [왼손목-코(3), 오른손목-코(3)] = 6차원
    return np.concatenate([lw - nose, rw - nose])


def extract_feature_from_json(json_path):
    """JSON 1개(=1프레임)에서 152차원 피처 벡터 추출"""
    with open(json_path) as f:
        data = json.load(f)
    people = data.get('people', {})

    # OpenPose 원본 키포인트 (미감지 시 0으로 채움)
    lh_raw = people.get('hand_left_keypoints_2d', [0]*63)
    rh_raw = people.get('hand_right_keypoints_2d', [0]*63)
    face_raw = people.get('face_keypoints_2d', [0]*210)

    lh = extract_hand_coords(lh_raw)   # 왼손 21개 (x,y,z)
    rh = extract_hand_coords(rh_raw)   # 오른손 21개 (x,y,z)
    face = np.array(face_raw).reshape(-1, 3)

    # 각 피처 계산
    rel_lh = calculate_relative_hand_coords(lh).flatten()   # 63 (왼손 상대좌표)
    rel_rh = calculate_relative_hand_coords(rh).flatten()   # 63 (오른손 상대좌표)
    angles_lh = calculate_finger_angles(lh)                 # 10 (왼손 손가락 각도)
    angles_rh = calculate_finger_angles(rh)                 # 10 (오른손 손가락 각도)
    rel_feat = calculate_hand_face_relation(lh, rh, face)   # 6  (손-얼굴 관계)

    # ⚠️ 순서 고정: [왼손좌표 → 오른손좌표 → 왼손각도 → 오른손각도 → 손-얼굴]
    # 이 순서가 1개라도 어긋나면 모델 결과가 완전히 틀어짐
    return np.concatenate([rel_lh, rel_rh, angles_lh, angles_rh, rel_feat])  # 152


def process_data(data_dir, output_dir):
    """단어별 폴더를 순회하며 90프레임 시퀀스를 .npy로 저장"""
    os.makedirs(output_dir, exist_ok=True)
    for word_code, word_name in WORD_MAP.items():
        word_dir = os.path.join(output_dir, word_name)
        os.makedirs(word_dir, exist_ok=True)
        folders = glob.glob(os.path.join(data_dir, f'*{word_code}*'))
        seq_idx = 0
        for folder in folders:
            json_files = sorted(glob.glob(os.path.join(folder, '*.json')))
            # 프레임이 90개 미만이면 시퀀스 구성 불가 → 건너뜀
            if len(json_files) &lt; FRAME_TARGET:
                print(f'{word_name} ({os.path.basename(folder)}): {len(json_files)}프레임 — 건너뜀')
                continue
            # 90프레임 단위로 잘라서 여러 시퀀스 생성
            for start in range(0, len(json_files) - FRAME_TARGET + 1, FRAME_TARGET):
                sequence = []
                for json_file in json_files[start:start+FRAME_TARGET]:
                    try:
                        feature = extract_feature_from_json(json_file)
                        sequence.append(feature)
                    except:
                        break
                # 정확히 90프레임이 모였을 때만 저장 → shape [90, 152]
                if len(sequence) == FRAME_TARGET:
                    npy_path = os.path.join(word_dir, f'{seq_idx:04d}.npy')
                    np.save(npy_path, np.array(sequence))
                    seq_idx += 1
        print(f'{word_name}: {seq_idx}개 시퀀스 저장')


if __name__ == '__main__':
    process_data('/home/letre/misc8_data', '/home/letre/misc8_npy')
    print('완료!')
</code></pre>
<blockquote>
<p><strong>요약:</strong> JSON 1개 → 152차원 피처 1개(<code>extract_feature_from_json</code>), 이를 90프레임 쌓으면 <code>[90, 152]</code>, 모델 입력 시 배치를 추가해 <code>[1, 90, 152]</code>가 된다.</p>
</blockquote>
<hr>
<h2>5. 핵심 교훈</h2>
<ul>
<li><strong>GRU가 포함된 모델은 ONNX 경유 변환(onnx-tf, onnx2tf)이 어렵다.</strong> GRU 연산이 TFLite builtin으로 변환되지 않아 반복 실패함</li>
<li><strong>Google의 <code>litert-torch</code>(구 <code>ai-edge-torch</code>)로 PyTorch에서 TFLite로 직접 변환하는 방식이 가장 안정적</strong>. ONNX 단계를 생략하여 변환 실패와 버전 충돌을 모두 우회</li>
<li>패키지명이 <code>ai-edge-torch</code>에서 <code>litert-torch</code>로 변경되었으므로 import 시 주의 필요</li>
</ul>
<hr>
<h2>6. 앱 연동 시 참고사항</h2>
<ul>
<li>입력은 단순 좌표가 아니라 가공된 152차원 피처이므로, 앱에서도 <strong>동일한 전처리 과정</strong>을 거쳐야 함</li>
<li>학습 데이터는 OpenPose JSON 기준으로 생성됨. 앱에서 MediaPipe로 입력을 만들 경우 랜드마크 번호 체계가 다르므로 대응 관계를 맞춰야 함</li>
<li>GRU 연산이 포함되어 있어 <code>tflite_flutter</code>로 로드할 때 호환성 확인이 필요할 수 있음</li>
</ul></body></html><!--EndFragment-->
</body>
</html>