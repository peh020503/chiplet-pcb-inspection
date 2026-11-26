# alignment_core.py
"""
V24 모듈화 래퍼 (Wrapper)
core/ 폴더의 모든 기능을 가져와서 UI와 연결합니다.
"""
import sys
import os

# 현재 디렉토리를 경로에 추가하여 core 모듈을 찾을 수 있게 함
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
if BASE_PATH not in sys.path:
    sys.path.append(BASE_PATH)

# core 폴더 하위 모듈들을 가져옴
try:
    from .core import *
except ImportError:
    from core import *