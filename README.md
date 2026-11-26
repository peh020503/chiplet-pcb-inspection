# Chiplet Alignment & Lithography Pattern Inspection System

한성대학교 전자·반도체 종합설계(캡스톤디자인) 6조 프로젝트입니다.

카메라와 XY 스테이지(GRBL)를 이용해 **포토리소그래피 패턴의 품질을 판정**하고, **칩렛(Chiplet)을 정렬**하는 비전 검사 시스템입니다.

## 주요 기능

### 1. 패턴 품질판정 (Rule-based + AI 2단계 검사)
- **1차 Rule-based**: 마스터 이미지(`master_Q1~Q4`)와 촬영 이미지를 정합한 뒤 차분을 비교해 결함 의심 부위를 추출
- **2차 AI 판정**: YOLOv8(Ultralytics) 모델로 결함 분류 및 라벨링
  - 결함 클래스: `line_break`(단선), `bridge`(브릿지), `pinhole`(핀홀), `deformation`(변형)
- 두 결과를 합쳐 최종 양/불 판정 및 결과 리포트(이미지, Excel) 생성

### 2. CD(Critical Dimension) 측정
- 기준 마크 간 거리로 µm/pixel을 보정
- 엣지 서브픽셀 보간, SNR 기반 적응형 임계값, outlier 제거로 선폭 측정 정밀도 향상

### 3. 칩렛 정렬 (Alignment)
- 카메라 렌즈 왜곡 보정(캘리브레이션 `.npz`)
- 템플릿 매칭으로 사분면(Q1~Q4)별 정렬 마크와 범프 패드 검출
- GRBL 기반 XY 스테이지 제어(조그, 좌표 이동, 사분면 이동)로 정렬 오차 측정 및 보정

### 4. PCB 패턴 설계
- KiCad로 검사용 칩렛 테스트 패턴 설계 (`hardware/kicad`)

## 폴더 구조

```
chiplet-pcb-inspection/
├── pcb_inspection_system/     # 메인 프로그램
│   ├── app.py                 # 실행 진입점 (Tkinter GUI)
│   ├── config.py              # 경로, 하드웨어(COM 포트, 카메라) 설정
│   ├── run_app.bat            # Windows 원클릭 실행 (venv 생성 + 설치 + 실행)
│   ├── ui/                    # 홈, 품질판정, 정렬 화면
│   ├── quality/               # 카메라 캡처, 캘리브레이션, 스테이지 제어, 검사 파이프라인
│   ├── engines/               # Rule-based / YOLO 검사 엔진
│   ├── tools/                 # 카메라 ID 찾기, 맵 이미지 촬영 등 보조 스크립트
│   ├── samples/               # 테스트용 샘플 이미지
│   └── external/
│       ├── rule_based/        # 마스터 이미지, ROI, Rule-based 비교 스크립트
│       ├── stage2/            # YOLO 모델(models/best.pt), 추론 코드
│       ├── cd_tool/           # CD 측정 도구
│       ├── alignment/         # 정렬 모듈 (core, 템플릿, 레시피, 캘리브레이션)
│       └── align/             # 정렬 프로그램 V24 (단독 실행용)
├── hardware/kicad/            # KiCad PCB 설계 파일
└── docs/                      # 최종보고서, 최종판넬, 발표자료
```

## 실행 방법

### 요구 사항
- Windows 10/11
- Python 3.10 또는 3.11
- USB 카메라, GRBL 기반 XY 스테이지 (하드웨어 없이도 샘플 이미지로 품질판정은 가능)

### 실행
```bat
cd pcb_inspection_system
run_app.bat
```
`run_app.bat`이 가상환경(`.venv`) 생성, 패키지 설치, 프로그램 실행을 자동으로 처리합니다.

직접 설치하려면:
```bash
cd pcb_inspection_system
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

### 하드웨어 설정
- `settings.json`, `device_config.json`에서 COM 포트와 카메라 번호를 지정합니다.
- 카메라 번호를 모를 때는 `tools/find_camera_id.bat`을 실행합니다.

## 기술 스택
- **Language**: Python
- **Vision**: OpenCV, NumPy
- **AI**: Ultralytics YOLOv8
- **GUI**: Tkinter, Pillow
- **Hardware**: pySerial (GRBL 스테이지 제어), USB 카메라
- **Report**: pandas, openpyxl, matplotlib
- **PCB 설계**: KiCad

## 문서
- [최종보고서](docs/최종보고서.pdf)
- [최종판넬](docs/최종판넬.pdf)
- [발표자료](docs/발표자료.pdf)
