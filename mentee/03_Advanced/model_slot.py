# 기존 채팅 모델의 JSON 문자열 응답 파싱 및 요청 직렬화를 위함
import json

# 예측 날짜의 다음 날(+1일) 정합성 검증을 위함
# - date : 날짜 타입 명세
# - timedelta : 1일 오프셋 계산
from datetime import date, timedelta

# 고정 리터럴 타입(task="power", unit="GWh") 제약을 위함
# - Literal : 허용 값 고정 타입
from typing import Literal

# 실제 추론 엔진 및 전력 요청 스키마 연동을 위함
# - Core : 표·이미지·전력 통합 추론 엔진
# - Power : 28일 시계열 입력 요청 스키마
# - samples : 기본 점검용 샘플 요청 생성 함수
from ai_core import Core, Power, samples

# 미완성 TODO 단계 식별 예외 연동을 위함
# - Need : 미구현 과제 실행 시 안내 예외 발생
from lab import Need

# 예측 응답 스키마 강제 및 비정상 필드·수치 차단을 위함
# - BaseModel : 응답 검증 모델 기반 클래스
# - ConfigDict : 추가 필드 금지(extra="forbid") 설정 객체
# - Field : NaN·Inf 차단 메타데이터 정의
from pydantic import BaseModel, ConfigDict, Field

"""
기존 Agent의 예측 전용 호출 지점에 ChatForecast 또는 Core를 주입하는 어댑터 모듈.
공급자 내부 구현과 무관하게 공통 invoke 인터페이스와 Answer 스키마 검증으로 응답 계약을 유지.
"""


class Answer(BaseModel):
    """전력 예측 공급자의 반환 형식(날짜·유한 수치·단위)을 강제하는 응답 스키마"""

    model_config = ConfigDict(extra="forbid")
    task: Literal["power"]
    model: str
    date: date
    value: float = Field(allow_inf_nan=False)
    unit: Literal["GWh"]


class ChatForecast:
    """기존 채팅 모델 객체를 공통 invoke(req) 인터페이스로 감싸는 어댑터"""

    def __init__(self, chat):
        """외부 주입된 채팅 모델 인스턴스 보관"""
        self.chat = chat

    def invoke(self, req: Power):
        """28일 요청을 JSON 응답 강제 프롬프트로 변환해 채팅 모델 호출 후 파싱 결과 반환"""
        prompt = (
            "Predict the next day from the 28 daily totals. Reply only as JSON with "
            "task=power, model=chat, date=YYYY-MM-DD, value=number, unit=GWh. "
            + req.model_dump_json()
        )
        return json.loads(self.chat.invoke(prompt).content)


def forecast(provider, req: Power):
    """주입된 공급자 구현체로 예측 수행 후 응답 스키마·다음 날짜 정합성 검증"""
    # BEGIN 20261230-A-07-01
    # 공급자 교체 가능성을 유지하기 위해 공통 invoke 결과만 Answer 스키마로 검증
    answer = Answer.model_validate(provider.invoke(req))
    # END 20261230-A-07-01
    # 입력 마지막 날 다음 날이 아닌 잘못된 시점 예측 차단
    if answer.date != req.days[-1].date + timedelta(days=1):
        raise ValueError("다음 날짜를 예측하지 않았습니다.")
    return answer.model_dump(mode="json")


if __name__ == "__main__":
    # 직접 실행 시 선행 과제 완료 여부 검증을 위함
    # - require : 7교시 진입 조건 확인 함수
    from lab import require

    require(7)
    # 외부 API 호출 없이 채팅 모델 응답 계약만 검증하기 위한 목 객체 임포트
    # - SimpleNamespace : content 속성 보유 임시 응답 객체
    # - Mock : 고정 응답 반환 대역 객체
    from types import SimpleNamespace
    from unittest.mock import Mock

    req = samples()[2]
    fake = Mock()
    fake.invoke.return_value = SimpleNamespace(
        content=json.dumps(
            dict(
                task="power",
                model="chat_stub",
                date="2015-01-01",
                value=1200,
                unit="GWh",
            )
        )
    )
    print("계약 점검용 고정 응답", forecast(ChatForecast(fake), req))
    print("실제 모델", forecast(Core(), req))

"""
공급자 추상화(invoke)와 엄격한 출력 계약(Answer·날짜 +1일 검증)을 분리해
Agent 코드 변경 없이 채팅 모델과 로컬 추론 엔진을 안전하게 교체하는 어댑터 설계.
"""
