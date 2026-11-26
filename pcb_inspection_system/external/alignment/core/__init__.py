# core/__init__.py
"""
모든 코어 모듈의 함수와 변수를 한 곳으로 모아주는 통합 인터페이스.
상위 모듈은 이 파일만 바라보게 됩니다.
"""

# 1. 전역 상태 변수들
from ._state import *

# 2. 고정 상수 및 설정
from .config import *

# 3. 하드웨어 제어
from .grbl_motion import *
from .camera import *

# 4. 핵심 알고리즘
from .detect import *
from .measure import *
from .align import *

# 5. UI 및 시각화
from .ui_input import *
from .render import *
from .bump_pad import *