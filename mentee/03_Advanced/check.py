# 전체 검증(--full) 실행 옵션 파싱을 위함
import argparse

# 교체 후 예측 날짜(+1일) 정합성 계산을 위함
import datetime as dt

# 예측값 유한성(NaN·Inf 배제) 검증을 위함
import math

# CPU 스레드 수 제한으로 소규모 검증 시 경합 저하 방지를 위함
import torch

# LangChain 도구 호출 경로의 결과 일관성 대조를 위함
# - run : 등록된 Tool 호출 결과 반환 함수
from agent_tools import run

# 직접 추론 엔진과 기본 3종 점검 샘플 생성을 위함
# - Core : 표·이미지·전력 통합 추론 엔진
# - samples : 표·사진·전력 기준 요청 객체 목록 생성 함수
from ai_core import Core, samples

# 기존 보고서 API와 AI Core 엔드포인트가 결합된 FastAPI 앱 임포트를 위함
# - app : 통합 검증 대상 FastAPI 애플리케이션
from existing_app import app

# 별도 서버 기동 없이 앱 내부 HTTP 계약을 검증하기 위함
# - TestClient : FastAPI 인프로세스 HTTP 테스트 클라이언트
from fastapi.testclient import TestClient

# 실습 단계 진행 가드 및 통합 검증 결과 JSON 저장을 위함
# - Need : 미구현 과제 실행 시 안내 예외 발생
# - remaining : 미완성 TODO 목록 조회
# - require : 실행 전 선행 단계 완료 여부 강제
# - save_result : paths.json·verification.json 기록
from lab import Need, remaining, require, save_result

# 로컬 MCP stdio 서버 세션 기반 도구 호출 대조를 위함
# - session : MCP 서버 프로세스 생명주기 관리 컨텍스트 매니저
from mcp_client import session

# 모델 미준비(503)·교체·원복 대상 런타임 상태 참조를 위함
# - runtime : 활성 Core 인스턴스 보관 모듈
from service import runtime

"""
직접 추론·LangChain Tool·MCP stdio·FastAPI 인프로세스 4개 경로의 응답 일관성,
비정상 입력(422) 차단, 모델 미준비(503) 장애 격리, 무중단 모델 교체 및 원복을 검증하는 통합 테스트 모듈.
"""


def check_paths(client, data, expected):
    """정상 200 응답 일치 확인 및 전력·표·이미지 오류 입력 6종의 422 차단 검증"""

    def post(body):
        """통합 예측 엔드포인트 POST 호출 헬퍼"""
        return client.post("/ai-core/predict", json=body)

    for req, exp in zip(data, expected):
        resp = post(req.model_dump(mode="json"))
        assert resp.status_code == 200 and resp.json() == exp
        print("200", resp.json())
    days = data[-1].model_dump(mode="json")["days"]
    # BEGIN 20261230-A-08-01
    # 원본 dict/list 변이 없이 누락(27일)·역순·첫날 중복·음수 소비량 4종 오류 입력 구성
    invalid = [
        days[:-1],
        days[::-1],
        days[:1] + days[:-1],
        days[:-1] + [dict(days[-1], gwh=-1)],
    ]
    # END 20261230-A-08-01
    assert len(invalid) == 4
    # 오류 케이스 생성 과정에서 원본 기준 입력이 훼손되지 않았는지 확인
    assert days == data[-1].model_dump(mode="json")["days"], (
        "잘못된 입력을 만들 때 원본을 보존하세요."
    )
    assert sorted(len(case) for case in invalid) == [27, 28, 28, 28], (
        "누락 사례만 27일입니다."
    )
    assert any(case == list(reversed(days)) for case in invalid), (
        "역순 사례를 확인하세요."
    )
    assert any(
        len(case) == 28 and case[0]["date"] == case[1]["date"] for case in invalid
    ), "첫날 중복 사례를 확인하세요."
    assert any(len(case) == 28 and case[-1]["gwh"] < 0 for case in invalid), (
        "음수 사례를 확인하세요."
    )
    for broken in invalid:
        assert post(dict(task="power", days=broken)).status_code == 422
    assert post(dict(task="table", values={})).status_code == 422
    assert post(dict(task="image", image_b64="!!!!")).status_code == 422
    print("422 × 6")
    return post


def verify_swap(client, data, post, expected):
    """모델 미준비 503 장애 격리, 3종 전력 모델 무중단 교체 및 예외 안전 원복 검증"""
    body = data[-1].model_dump(mode="json")
    original = runtime.core
    old = client.get("/reports/63").json()
    assert old == {"id": 63, "title": "전력 수요 보고서"}
    day = (data[-1].days[-1].date + dt.timedelta(days=1)).isoformat()
    swaps = {}
    try:
        # 모델 미준비 장애 상황에서도 기존 보고서 조회 API는 정상 유지되는지 검증
        runtime.core = None
        assert post(body).status_code == 503
        assert client.get("/ai-core/health").status_code == 503
        assert client.get("/reports/63").json() == old
        print("503 · 기존 조회 정상")
        for kind in ("rnn", "lstm", "transformer"):
            # BEGIN 20261230-A-08-02
            # 엔드포인트와 요청 스키마 변경 없이 런타임 전력 모델만 교체
            runtime.core = Core(kind=kind)
            # END 20261230-A-08-02
            response = post(body)
            assert response.status_code == 200
            reply = response.json()
            # BEGIN 20261230-A-08-03
            # 모델별 예측값 차이는 허용하되 모델명·예측 날짜·단위 계약 준수 여부 검증
            assert (
                reply["model"] == kind
                and reply["date"] == day
                and reply["unit"] == "GWh"
            )
            # END 20261230-A-08-03
            assert (
                reply["task"] == "power"
                and type(reply["value"]) in (float, int)
                and math.isfinite(reply["value"])
            )
            assert reply == runtime.core.invoke(data[-1]), (
                "교체된 모델의 직접 응답과 HTTP 본문이 다릅니다."
            )
            assert client.get("/reports/63").json() == old
            # 전력 모델 교체가 표·이미지 추론 결과에 영향을 주지 않는지 교차 확인
            for other, ref in zip(data[:2], expected[:2]):
                assert post(other.model_dump(mode="json")).json() == ref
            swaps[kind] = reply
            print("교체", reply)
    # 검증 도중 예외가 발생해도 테스트 앱이 손상된 모델 상태로 남지 않도록 원복 보장
    finally:
        # BEGIN 20261230-A-08-04
        runtime.core = original
        # END 20261230-A-08-04
    # BEGIN 20261230-A-08-05
    # 원복 직후 동일 요청 응답이 최초 기준 전력 응답과 완전히 일치하는지 재확인
    assert post(body).json() == expected[-1]
    # END 20261230-A-08-05
    assert client.get("/reports/63").json() == old
    assert runtime.core is original, "처음 보관한 모델 객체로 원복하세요."
    assert client.get("/ai-core/health").status_code == 200
    assert client.get("/reports/63").status_code == 200
    print("원복과 기존 API 확인 완료")
    return swaps


def main(full):
    """호출 경로별 응답 대조 및 full 모드 시 오류·교체·원복 결과 파일 저장"""
    # -O 최적화 실행으로 assert 검사가 무력화되는 상황 차단
    if not __debug__:
        raise SystemExit("assert 검사를 위해 python -O 옵션을 빼세요.")
    require(8 if full else 7)
    torch.set_num_threads(2)
    data = samples()
    core = Core()
    expected = [core.invoke(q) for q in data]
    assert expected[1]["label"] == core.image_reference["label"]
    assert abs(expected[1]["score"] - core.image_reference["score"]) <= 1e-4
    assert len(core.t["columns"]) == 16 and len(core.t["classes"]) == 7
    results = {"direct": expected}
    if full:
        tool = run(core)
        assert tool == expected
        results["langchain"] = tool
        with session() as client:
            via_mcp = [client.invoke(req) for req in data]
            assert via_mcp == expected
            bad = client.send(
                "tools/call", dict(name="forecast_power", arguments={"days": []})
            )
            assert bad["isError"] is True
            results["mcp"] = via_mcp
            print("MCP stdio OK · 빈 날짜 목록 거절")
    with TestClient(app) as client:
        assert client.get("/ai-core/health").status_code == 200
        assert client.get("/ai-core/model-info").json() == core.info()
        responses = [
            client.post("/ai-core/predict", json=req.model_dump(mode="json"))
            for req in data
        ]
        assert all(r.status_code == 200 for r in responses)
        observed = [r.json() for r in responses]
        assert observed == expected
        results["fastapi_in_process"] = observed
        # 8교시 미완성 상태에서도 7교시 호출 경로 점검은 정상 종료되도록 조기 반환
        if not full and any(t["hour"] == 8 for t in remaining()):
            print(
                "7교시 호출 확인 완료. 8교시 과제를 채우면 장애·교체·원복까지 검사합니다."
            )
            save_result("paths", results)
            return
        post = check_paths(client, data, expected)
        swaps = verify_swap(client, data, post, expected)
    save_result(
        "verification",
        dict(paths=results, swaps=swaps, invalid=6, unavailable=503, restored=True),
    )
    print("PASS ·", list(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--full", action="store_true", help="8교시 전체 과제와 장애·교체·원복까지 확인"
    )
    main(p.parse_args().full)

"""
4개 호출 경로의 동일 계약 검증, 6종 오류 입력(422) 차단, 장애 격리(503),
모델 무중단 교체 및 finally 기반 원복 보장을 단일 실행으로 입증하는 통합 검증 설계.
"""
