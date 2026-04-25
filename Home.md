<html>
<body>
<!--StartFragment--><html><head></head><body><h1>KSL Quiz 프로젝트 위키</h1>
<hr>
<h2>1. 프로젝트 소개</h2>
<p>웹캠으로 수화 동작을 인식해서 퀴즈를 진행하는 수어 학습 프로그램입니다.
사용자가 웹캠 앞에서 수화 동작을 3초간 수행하면, AI 모델이 해당 동작을 분석해 정답 여부를 판정합니다.</p>
<hr>
<h2>2. 기술 스택</h2>

분류 | 기술
-- | --
백엔드 | Python, FastAPI, MediaPipe, PyTorch
프론트엔드 | HTML, CSS, JavaScript
AI 모델 | GRU (Gated Recurrent Unit)
가상환경 | venv


<hr>
<h2>3. 시스템 구조</h2>
<pre><code>웹캠 → 90프레임 캡처 (3초)
     → MediaPipe로 손 좌표 추출
     → GRU 모델로 수화 단어 예측
     → 정답/오답 팝업 표시
</code></pre>
<hr>
<h2>5. 데이터셋 및 학습</h2>
<ul>
<li><strong>데이터셋</strong>: AI Hub 수어 영상 데이터셋</li>
<li><strong>학습 환경</strong>: Google Colab</li>
<li><strong>모델</strong>: GRU (Gated Recurrent Unit) 기반 시퀀스 분류 모델</li>
<li><strong>학습 방법</strong>: AI Hub에서 제공하는 손 좌표 키포인트 JSON 데이터를 활용하여 90프레임 시퀀스를 GRU 모델에 학습</li>
<li><strong>추론(퀴즈) 방법</strong>: 웹캠에서 90프레임 캡처 → MediaPipe Holistic으로 실시간 손 좌표 추출 → GRU 모델 예측</li>
</ul>
<hr>
<h2>6. 실행 환경</h2>
<h3>필수 환경</h3>
<ul>
<li><strong>Python 3.11</strong> (3.12 이상은 일부 라이브러리 호환 문제 있음)</li>
<li><strong>mediapipe 0.10.5</strong> (다른 버전은 Holistic 모델 파일 누락 문제 발생)</li>
<li>Windows 10/11 권장</li>
<li>웹캠 필수</li>
</ul>
<h3>가상환경(venv)이란?</h3>
<p>프로젝트마다 독립된 Python 패키지 환경을 만드는 도구입니다.
venv를 사용하면 다른 프로젝트의 패키지와 충돌 없이 이 프로젝트에 필요한 패키지만 따로 관리할 수 있습니다.</p>
<blockquote>
<p>⚠️ 주의: 프로젝트 폴더는 반드시 <strong>영문 경로</strong>에 두세요.
한글 경로(예: <code>C:\Users\사용자\문서</code>)에서는 mediapipe가 정상 동작하지 않습니다.
권장 경로: <code>C:\ksl_quiz</code></p>
</blockquote>
<hr>
<h2>6. 설치 및 실행 방법</h2>
<h3>1) 프로젝트 클론</h3>
<pre><code class="language-bash">git clone https://github.com/letrebrut/ksl_quiz
cd ksl_quiz
</code></pre>
<h3>2) 가상환경 생성 및 활성화</h3>
<pre><code class="language-bash">cd word_quiz\backend
python -m venv venv
venv\Scripts\activate
</code></pre>
<blockquote>
<p><code>(venv)</code> 가 터미널 앞에 붙으면 활성화 성공입니다.</p>
</blockquote>
<h3>3) 패키지 설치</h3>
<pre><code class="language-bash">pip install -r requirements.txt
</code></pre>
<h3>4) 백엔드 서버 실행</h3>
<pre><code class="language-bash">uvicorn main:app --reload --port 8000
</code></pre>
<blockquote>
<p><code>Application startup complete</code> 가 뜨면 성공입니다.</p>
</blockquote>
<h3>5) 프론트엔드 열기</h3>
<p>VSCode에서 <code>index/index.html</code> 파일을 우클릭 → <strong>Open with Live Server</strong> 클릭</p>
<hr>
<h2>7. 트러블슈팅</h2>
<h3>mediapipe 오류 (FileNotFoundError)</h3>
<pre><code>FileNotFoundError: holistic_landmark_cpu.binarypb
</code></pre>
<p>→ mediapipe 버전 문제입니다. 아래 명령으로 재설치하세요.</p>
<pre><code class="language-bash">pip uninstall mediapipe -y
pip install mediapipe==0.10.5
</code></pre>
<h3>한글 경로 오류</h3>
<p>→ 프로젝트 폴더를 <code>C:\ksl_quiz</code> 처럼 영문 경로로 이동하세요.</p>
<h3>venv가 시스템 Python을 바라보는 경우</h3>
<pre><code class="language-bash">python -c "import mediapipe; print(mediapipe.__file__)"
</code></pre>
<p>경로에 <code>venv</code>가 포함되어 있어야 합니다. 없으면 venv를 삭제하고 다시 생성하세요.</p>
<pre><code class="language-bash">rmdir /s /q venv
python -m venv venv
venv\Scripts\activate
</code></pre></body></html><!--EndFragment-->
</body>
</html>