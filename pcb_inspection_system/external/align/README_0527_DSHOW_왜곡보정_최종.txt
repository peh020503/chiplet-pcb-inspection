0527 최종본

1. 카메라 열기 방식
- CAM_ID=1 고정
- cv2.CAP_DSHOW 방식만 사용
- MJPG / 1024x768 / 15fps / 노출값 -4 고정
- 검은 프레임 감지 시 자동 재연결

2. 왜곡보정 파일 포함
- calib/1024x768.npz
- calib/1600x1200.npz

3. 왜곡보정 사용 방식
- 시작 LOW 모드: 1024x768.npz 기본 ON
- F 키 FINE 모드: 1600x1200.npz 기본 ON
- K 키: 현재 모드 왜곡보정 ON/OFF 전환

주의
- 왜곡보정 ON/OFF 또는 LOW/FINE 모드가 바뀌면 화면 좌표가 달라질 수 있으므로 해당 모드에서 다시 티칭/레시피 저장하는 것을 권장합니다.
- 실행은 run_align_ui_v24_clean_fresh_fastjog_exp4_0525.bat 를 사용하세요.
