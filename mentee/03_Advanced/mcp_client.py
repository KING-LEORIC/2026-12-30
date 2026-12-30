# JSON-RPC 2.0 요청 직렬화 및 도구 텍스트 응답 파싱을 위함
import json

# 백그라운드 리더 스레드와 메인 스레드 간 타임아웃 기반 줄 전달을 위함
import queue

# 로컬 MCP stdio 서버 자식 프로세스 생성 및 종료 관리를 위함
import subprocess

# 현재 실행 중인 Python 인터프리터 경로로 동일 환경 서버 구동을 위함
import sys

# 블로킹 stdout 읽기로 인한 타임아웃 무시 방지를 위함
import threading

# 세션 종료 시 파이프 정리와 자식 프로세스 회수를 보장하기 위함
# - contextmanager : with 블록 기반 생명주기 관리 데코레이터
from contextlib import contextmanager

# 동일 폴더의 mcp_stdio.py 절대 경로 해석을 위함
# - Path : OS 독립적 경로 객체
from pathlib import Path

# 미완성 TODO 단계 식별 예외 연동을 위함
# - Need : 미구현 과제 실행 시 안내 예외 발생
from lab import Need

"""
로컬 mcp_stdio.py 서버를 자식 프로세스로 기동하고
initialize → notifications/initialized → tools/list → tools/call 흐름을 관리하는 클라이언트 모듈.
"""

TOOL = {"table": "classify_table", "image": "classify_photo", "power": "forecast_power"}


class Client:
    """표준 입출력 파이프 위에서 JSON-RPC 요청·응답 상관관계와 타임아웃을 관리하는 MCP 클라이언트"""

    def __init__(self, process):
        """자식 프로세스 stdout을 데몬 스레드로 비동기 큐잉해 블로킹 타임아웃 대응"""
        self.proc = process
        self.lines = queue.Queue()
        self.rid = 0

        def reader():
            """stdout에서 한 줄씩 읽어 큐에 적재하고 EOF 시 None 신호 삽입"""
            for line in process.stdout:
                self.lines.put(line)
            self.lines.put(None)

        threading.Thread(target=reader, daemon=True).start()

    def send(self, method, params, notice=False):
        """JSON-RPC 요청/알림 전송 및 응답 ID 일치·오류 필드 검증"""
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        # 알림(notice)은 응답 대상이 아니므로 요청 ID 미부여
        if not notice:
            self.rid += 1
            msg["id"] = self.rid
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        if notice:
            return
        # 서버 무응답 또는 모델 로드 지연 시 무한 대기 차단
        try:
            line = self.lines.get(timeout=60)
        except queue.Empty:
            raise RuntimeError(
                "MCP 응답 시간 초과. 서버의 표준 오류와 가중치 경로를 확인하세요."
            )
        if not line:
            raise RuntimeError(
                "MCP 서버가 종료되었습니다. 위의 파이썬 오류를 확인하세요."
            )
        response = json.loads(line)
        if response.get("id") != self.rid or "error" in response:
            raise ValueError(response.get("error", "요청 ID 불일치"))
        return response["result"]

    def start(self):
        """프로토콜 버전·기능 협상 후 초기화 완료 알림을 보내고 지원 도구 목록 확보"""
        hello = self.send(
            "initialize",
            dict(
                protocolVersion="2025-06-18",
                capabilities={},
                clientInfo=dict(name="day08", version="1.0"),
            ),
        )
        if (
            hello["protocolVersion"] != "2025-06-18"
            or "tools" not in hello["capabilities"]
        ):
            raise ValueError("지원하는 도구와 버전을 확인하세요.")
        # BEGIN 20261230-A-07-04
        # 후속 tools/list 허용을 위해 ID·응답 대기 없는 초기화 완료 알림 전송
        self.send("notifications/initialized", {}, notice=True)
        # END 20261230-A-07-04
        self.tools = {t["name"]: t for t in self.send("tools/list", {})["tools"]}
        if not set(TOOL.values()).issubset(self.tools):
            raise ValueError("수업용 도구 3개가 필요합니다.")
        print("MCP initialize → initialized → tools/list", list(self.tools))

    def invoke(self, req):
        """요청 작업(task)에 대응하는 MCP 도구를 호출하고 오류 여부 확인 후 JSON 결과 반환"""
        name = TOOL[req.task]
        args = req.model_dump(mode="json", exclude={"task"})
        # BEGIN 20261230-A-07-05
        # 도구명과 task 제외 인자 사전을 묶어 tools/call RPC 전송
        result = self.send("tools/call", {"name": name, "arguments": args})
        # END 20261230-A-07-05
        if result["isError"]:
            raise ValueError(result["content"][0]["text"])
        return json.loads(result["content"][0]["text"])


@contextmanager
def session():
    """로컬 MCP 서버 프로세스 기동·핸드셰이크·정상/강제 종료를 보장하는 컨텍스트 매니저"""
    script = Path(__file__).with_name("mcp_stdio.py")
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    try:
        client = Client(proc)
        client.start()
        yield client
    # 예외 발생 시에도 좀비 프로세스 누적을 막기 위해 파이프 종료 및 대기 후 강제 종료
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()


"""
데몬 스레드 큐 기반 타임아웃, 컨텍스트 매니저 프로세스 회수, 표준화된 핸드셰이크를 결합해
로컬 MCP 서버 세션을 안정적으로 재사용할 수 있도록 구성한 클라이언트 설계.
"""
