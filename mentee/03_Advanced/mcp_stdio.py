# JSON-RPC 2.0 요청·응답 직렬화 및 역직렬화를 위함
import json

# 표준 입출력(stdin/stdout) 기반 로컬 MCP 메시지 송수신을 위함
import sys

# 공통 추론 엔진과 작업별 Pydantic 요청 스키마 연동을 위함
# - Core : 표·이미지·전력 통합 추론 엔진
# - Picture : 이미지 분류 요청 스키마
# - Power : 전력 시계열 예측 요청 스키마
# - Table : 표 분류 요청 스키마
from ai_core import Core, Picture, Power, Table

# 미완성 TODO 단계 식별 예외 연동을 위함
# - Need : 미구현 과제 실행 시 안내 예외 발생
from lab import Need

# 도구 인자 검증 실패를 MCP 오류 응답(isError=True)으로 변환하기 위함
# - ValidationError : Pydantic 스키마 검증 예외
from pydantic import ValidationError

"""
로컬 표준 입출력(stdio)만으로 JSON-RPC 2.0 기반 MCP(2025-06-18) 프로토콜을 처리해
표·사진·전력 3종 도구를 AI Core에 연결하는 서버 모듈.
"""

SPECS = {
    "classify_table": (Table, "table", "측정값 한 행을 분류합니다."),
    "classify_photo": (Picture, "image", "동물 사진 한 장을 분류합니다."),
    "forecast_power": (
        Power,
        "power",
        "과거 28일로 다음 날 소비량을 GWh로 예측합니다.",
    ),
}


def catalog():
    """외부 호출자가 task 필드를 직접 넘기지 않도록 정리한 MCP 도구 목록 스키마 생성"""
    tools = []
    for name, (cls, task, desc) in SPECS.items():
        schema = cls.model_json_schema()
        # BEGIN 20261230-A-07-02
        # task는 도구 이름으로 자동 결정되므로 외부 입력 스키마와 필수 항목에서 제거
        schema["properties"].pop("task")
        schema["required"].remove("task")
        # END 20261230-A-07-02
        tools.append(dict(name=name, description=desc, inputSchema=schema))
    return tools


def call(core, params):
    """MCP tools/call 인자를 요청 모델로 검증해 AI Core에 전달하고 텍스트 결과 응답 조립"""
    name = params["name"]
    cls, task, _ = SPECS[name]
    try:
        # BEGIN 20261230-A-07-03
        # 도구명에서 결정된 task와 인자 사전을 결합해 스키마 검증 후 공통 추론기 실행
        req = cls(task=task, **params.get("arguments", {}))
        result = core.invoke(req)
        # END 20261230-A-07-03
        text = json.dumps(result, ensure_ascii=False)
        return {"content": [{"type": "text", "text": text}], "isError": False}
    # 잘못된 입력으로 서버 루프가 중단되지 않도록 내부 스택을 숨기고 오류 응답 반환
    except (ValidationError, ValueError, TypeError):
        return {
            "content": [
                {"type": "text", "text": "입력 이름, 길이, 순서와 단위를 확인하세요."}
            ],
            "isError": True,
        }


def serve():
    """표준 입력 줄 단위 JSON-RPC 루프를 구동해 initialize·tools/list·tools/call 요청 처리"""
    # 서버 구동 전 선행 과제 완료 여부 검증을 위함
    # - require : 7교시 진입 조건 확인 함수
    from lab import require

    require(7)
    core = Core()
    initialized = False
    for line in sys.stdin:
        reply = {"jsonrpc": "2.0", "id": None}
        try:
            msg = json.loads(line)
            method = msg["method"]
            # id가 없는 메시지는 응답 불필요 알림으로 처리
            if "id" not in msg:
                if method == "notifications/initialized":
                    initialized = True
                continue
            reply["id"] = msg["id"]
            if method == "initialize":
                reply["result"] = dict(
                    protocolVersion="2025-06-18",
                    capabilities={"tools": {}},
                    serverInfo={"name": "day08-local", "version": "1.0.0"},
                )
            elif method == "ping":
                reply["result"] = {}
            # 초기화 완료 알림 수신 전 도구 조회·호출 차단
            elif not initialized:
                reply["error"] = {"code": -32600, "message": "Initialize first"}
            elif method == "tools/list":
                reply["result"] = {"tools": catalog()}
            elif method == "tools/call":
                reply["result"] = call(core, msg["params"])
            else:
                reply["error"] = {"code": -32601, "message": "Method not found"}
        except (KeyError, TypeError, ValueError):
            reply["error"] = {"code": -32602, "message": "Check parameters"}
        # 파이프 버퍼링으로 인한 클라이언트 타임아웃 방지를 위한 즉시 flush
        print(json.dumps(reply, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8")
    serve()

"""
네트워크 포트 노출 없이 표준 입출력만으로 초기화 핸드셰이크, 스키마 정리,
예외 안전 호출을 수행해 MCP 도구와 AI Core를 안전하게 연결한 설계.
"""
