V24 수정 내용

1) 카메라
- 품질판정팀 방식 그대로 사용: cv2.VideoCapture(CAM_ID, cv2.CAP_DSHOW)
- 노출값 START_EXPOSURE=-4 고정

2) 시작 시 레시피 자동 표시 방지
- START_WITH_EMPTY_SESSION=True
- 프로그램을 켰을 때 이전 stage_state.json / alignment_targets_coordinate.json을 자동 로드하지 않습니다.
- 저장된 recipes 폴더는 삭제하지 않습니다.
- 레시피는 Y를 누르고 1q/2q/3q/4q를 입력했을 때만 로드됩니다.

3) 모터 이동 명령 딜레이 감소
- 기존: G91 -> G21 -> G0를 각각 전송
- V24: G91 G21 G0 X... Y... F... 한 줄로 전송
- 수동 W/A/S/D 반응이 더 빠르게 느껴지도록 JOG_COMMAND_WAIT_SEC/READ_SEC를 낮췄습니다.
- 문제가 있으면 코드 상단 FAST_JOG_COMMAND_MODE=False로 바꾸면 예전 방식으로 돌아갑니다.

실행 파일
- run_align_ui_v24_clean_fresh_fastjog_exp4_0525.bat
