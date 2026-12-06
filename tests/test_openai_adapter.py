from types import SimpleNamespace
from typing import cast

import pytest

from careeros_ai_gateway.adapters.openai import OpenAIResponsesGateway
from careeros_ai_gateway.application.capability import (
    CAREER_DIRECTION,
    DISCOVERY_ROLES,
    CapabilityInputInvalid,
    CapabilityInvocation,
    ProviderResponseInvalid,
)


class FakeResponses:
    def __init__(
        self,
        output: object,
        status: str = "completed",
        usage: tuple[int, int] = (120, 30),
    ) -> None:
        self.output = output
        self.status = status
        self.usage = usage
        self.calls: list[dict[str, object]] = []

    def parse(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return SimpleNamespace(
            model="synthetic-model-v1",
            status=self.status,
            output_parsed=self.output,
            usage=SimpleNamespace(input_tokens=self.usage[0], output_tokens=self.usage[1]),
        )


def invocation(input_payload: dict[str, object]) -> CapabilityInvocation:
    return CapabilityInvocation(
        capability_version="1.0", input_schema_version="1.0", input=input_payload
    )


def test_career_direction_keeps_only_grounded_and_redacted_suggestions() -> None:
    responses = FakeResponses(
        {
            "suggestions": [
                {"kind": "objective", "excerpt": "I want to work in transport"},
                {"kind": "achievement", "excerpt": "I automated daily reports"},
                {"kind": "achievement", "excerpt": "I managed twenty people"},
                {"kind": "constraint", "excerpt": "[EMAIL]"},
            ],
        }
    )
    gateway = OpenAIResponsesGateway(responses, "synthetic-model")
    result = gateway.invoke(
        CAREER_DIRECTION,
        invocation(
            {
                "text": (
                    "I automated daily reports. I want to work in transport. "
                    "example@example.invalid"
                ),
            }
        ),
        "fixture-direction-00001",
    )
    assert result.output == {
        "suggestions": [
            {"kind": "objective", "excerpt": "I want to work in transport"},
            {"kind": "achievement", "excerpt": "I automated daily reports"},
        ]
    }
    assert result.provenance.prompt_version == "interpret-career-direction-v1"
    assert "example@example.invalid" not in str(responses.calls)
    assert "[EMAIL]" in str(responses.calls)
    assert responses.calls[0]["store"] is False


def test_role_suggestions_exclude_untraceable_titles_and_contact_information() -> None:
    responses = FakeResponses(
        {
            "roles": [
                {"title": "Renewable Energy Analyst", "source": 1},
                {"title": "renewable energy analyst", "source": 0},
                {"title": "Project Lead", "source": 2},
                {"title": "example.com", "source": 0},
                {"title": "contact@example.invalid", "source": 0},
            ]
        }
    )
    gateway = OpenAIResponsesGateway(responses, "synthetic-model")
    result = gateway.invoke(
        DISCOVERY_ROLES,
        invocation(
            {
                "evidence": ["Skill: business analysis example@example.invalid"],
                "preferences": ["Work in renewable energy"],
            }
        ),
        "fixture-discovery-roles-001",
    )
    assert result.output == {"roles": [{"title": "Renewable Energy Analyst", "source": 1}]}
    assert "example@example.invalid" not in str(responses.calls)
    assert responses.calls[0]["store"] is False


def test_validates_redacts_and_revalidates_structured_output() -> None:
    responses = FakeResponses(
        {
            "requirements": [
                {
                    "category": "skill",
                    "description": "Python",
                    "required": True,
                    "evidence": ["Strong Python skills"],
                }
            ]
        }
    )
    gateway = OpenAIResponsesGateway(responses, "synthetic-model")
    result = gateway.invoke(
        "extract-job-requirements",
        invocation(
            {
                "jobText": (
                    "Strong Python skills. Contact person@example.invalid, +1 202 555 0100, "
                    "or https://jobs.example.invalid/role. Salary 120000-150000."
                ),
                "sourceLanguage": "en",
            }
        ),
        "synthetic-request-001",
    )

    call = responses.calls[0]
    messages = cast(list[dict[str, str]], call["input"])
    sent_text = messages[1]["content"]
    assert "person@example.invalid" not in sent_text
    assert "202 555 0100" not in sent_text
    assert "https://" not in sent_text
    assert "120000-150000" in sent_text
    assert all(marker in sent_text for marker in ("[EMAIL]", "[PHONE]", "[URL]"))
    assert call["store"] is False
    assert call["timeout"] == 20
    assert call["extra_headers"] == {"Idempotency-Key": "synthetic-request-001"}
    assert result.provenance.model_version == "synthetic-model-v1"
    assert result.provenance.input_units == 120
    assert result.provenance.output_units == 30
    output = cast(dict[str, object], result.output)
    requirements = cast(list[dict[str, object]], output["requirements"])
    assert requirements[0]["description"] == "Python"


def test_rejects_invalid_capability_input_before_provider_call() -> None:
    responses = FakeResponses({"requirements": []})
    gateway = OpenAIResponsesGateway(responses, "synthetic-model")

    with pytest.raises(CapabilityInputInvalid):
        gateway.invoke(
            "extract-job-requirements",
            invocation({"jobText": "", "sourceLanguage": "invalid"}),
            "synthetic-request-002",
        )

    assert responses.calls == []


@pytest.mark.parametrize(
    "output",
    [None, {"requirements": [{"category": "skill", "description": "Python"}]}],
)
def test_rejects_missing_or_invalid_provider_output(output: object) -> None:
    gateway = OpenAIResponsesGateway(FakeResponses(output), "synthetic-model")

    with pytest.raises(ProviderResponseInvalid):
        gateway.invoke(
            "extract-job-requirements",
            invocation({"jobText": "Python required", "sourceLanguage": "en"}),
            "synthetic-request-003",
        )


def test_rejects_incomplete_provider_response() -> None:
    responses = FakeResponses({"requirements": []}, status="incomplete")
    gateway = OpenAIResponsesGateway(responses, "synthetic-model")

    with pytest.raises(ProviderResponseInvalid):
        gateway.invoke(
            "extract-job-requirements",
            invocation({"jobText": "Python required", "sourceLanguage": "en"}),
            "synthetic-request-004",
        )


def test_rejects_invalid_provider_usage() -> None:
    gateway = OpenAIResponsesGateway(
        FakeResponses({"requirements": []}, usage=(-1, 30)), "synthetic-model"
    )

    with pytest.raises(ProviderResponseInvalid):
        gateway.invoke(
            "extract-job-requirements",
            invocation({"jobText": "Python required", "sourceLanguage": "en"}),
            "synthetic-request-005",
        )
