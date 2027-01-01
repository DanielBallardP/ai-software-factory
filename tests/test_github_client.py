import json
from typing import Any

import httpx
import pytest

from software_factory.config import IntakePolicy
from software_factory.github_client import (
    GITHUB_API_VERSION,
    GitHubClientError,
    IntakeRejectedError,
    RestGitHubClient,
    authorize_issue,
    fetch_authorized_issue,
)
from software_factory.state import IssueInput, PullRequestResult


def _make_issue(**overrides: Any) -> IssueInput:
    defaults: dict[str, Any] = {
        "number": 42,
        "title": "Add hybrid search benchmark",
        "body": "Compare dense vs hybrid retrieval.",
        "author": "DanielBallardP",
        "labels": ["ai-factory"],
        "url": "https://github.com/DanielBallardP/project-assistant/issues/42",
        "trigger_actor": "DanielBallardP",
    }
    defaults.update(overrides)
    return IssueInput(**defaults)


def _make_policy(**overrides: Any) -> IntakePolicy:
    defaults: dict[str, Any] = {
        "trigger_label": "ai-factory",
        "allowed_actors": ["DanielBallardP"],
    }
    defaults.update(overrides)
    return IntakePolicy(**defaults)


# --- Pure authorize_issue tests ---


def test_authorize_issue_accepts_allowed_actor_case_insensitively() -> None:
    issue = _make_issue(trigger_actor="danielballardp")
    authorize_issue(issue, _make_policy())


def test_authorize_issue_allows_external_author_when_maintainer_applied_label() -> None:
    issue = _make_issue(
        author="external-contributor",
        trigger_actor="DanielBallardP",
    )
    authorize_issue(issue, _make_policy())


def test_authorize_issue_rejects_unauthorized_actor_even_if_author_is_allowed() -> None:
    issue = _make_issue(
        author="DanielBallardP",
        trigger_actor="random-attacker",
    )
    with pytest.raises(IntakeRejectedError, match="not authorized"):
        authorize_issue(issue, _make_policy())


def test_authorize_issue_rejects_missing_trigger_label() -> None:
    issue = _make_issue(labels=["bug", "enhancement"])
    with pytest.raises(IntakeRejectedError, match="missing required trigger label"):
        authorize_issue(issue, _make_policy())


# --- RestGitHubClient initialization & HTTP tests ---


def test_rest_client_rejects_blank_token() -> None:
    with pytest.raises(ValueError, match="token"):
        RestGitHubClient(owner="DanielBallardP", repo="project-assistant", token="   ")


def test_fetch_issue_happy_path_uses_latest_label_actor_and_handles_null_body() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        assert request.headers["authorization"] == "Bearer ghp_secret_token"
        assert request.headers["accept"] == "application/vnd.github+json"
        assert request.headers["x-github-api-version"] == GITHUB_API_VERSION

        if request.url.path == "/repos/DanielBallardP/project-assistant/issues/7":
            return httpx.Response(
                200,
                json={
                    "number": 7,
                    "title": "Fix typo",
                    "body": None,
                    "state": "open",
                    "html_url": "https://github.com/DanielBallardP/project-assistant/issues/7",
                    "user": {"login": "external-user"},
                    "labels": [{"name": "bug"}, {"name": "ai-factory"}],
                },
            )
        if (
            request.url.path
            == "/repos/DanielBallardP/project-assistant/issues/7/events"
        ):
            return httpx.Response(
                200,
                json=[
                    {
                        "event": "labeled",
                        "label": {"name": "ai-factory"},
                        "actor": {"login": "untrusted-bot"},
                    },
                    {
                        "event": "labeled",
                        "label": {"name": "bug"},
                        "actor": {"login": "someone-else"},
                    },
                    {
                        "event": "labeled",
                        "label": {"name": "ai-factory"},
                        "actor": {"login": "DanielBallardP"},
                    },
                ],
            )
        raise AssertionError(f"Unexpected request: {request.url}")

    with RestGitHubClient(
        owner="DanielBallardP",
        repo="project-assistant",
        token="ghp_secret_token",
        transport=httpx.MockTransport(handler),
    ) as client:
        issue = client.fetch_issue(7, trigger_label="ai-factory")

    assert len(seen_requests) == 2
    assert issue.number == 7
    assert issue.title == "Fix typo"
    assert issue.body == ""
    assert issue.author == "external-user"
    assert issue.labels == ["bug", "ai-factory"]
    assert issue.trigger_actor == "DanielBallardP"


def test_fetch_issue_rejects_pull_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "number": 12,
                "title": "Some PR",
                "state": "open",
                "pull_request": {"url": "https://api.github.com/repos/o/r/pulls/12"},
                "user": {"login": "DanielBallardP"},
                "labels": [{"name": "ai-factory"}],
            },
        )

    with (
        RestGitHubClient(
            owner="DanielBallardP",
            repo="project-assistant",
            token="tok",
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(IntakeRejectedError, match="pull request"),
    ):
        client.fetch_issue(12, trigger_label="ai-factory")


def test_fetch_issue_rejects_closed_issue() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "number": 5,
                "title": "Old issue",
                "state": "closed",
                "user": {"login": "DanielBallardP"},
                "labels": [{"name": "ai-factory"}],
            },
        )

    with (
        RestGitHubClient(
            owner="DanielBallardP",
            repo="project-assistant",
            token="tok",
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(IntakeRejectedError, match="not open"),
    ):
        client.fetch_issue(5, trigger_label="ai-factory")


def test_fetch_issue_rejects_missing_label_without_fetching_events() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "number": 9,
                "title": "Unlabeled issue",
                "state": "open",
                "user": {"login": "DanielBallardP"},
                "labels": [{"name": "bug"}],
            },
        )

    with (
        RestGitHubClient(
            owner="DanielBallardP",
            repo="project-assistant",
            token="tok",
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(IntakeRejectedError, match="missing required trigger label"),
    ):
        client.fetch_issue(9, trigger_label="ai-factory")

    assert calls == 1


def test_fetch_issue_fails_closed_when_label_event_is_missing() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/issues/10"):
            return httpx.Response(
                200,
                json={
                    "number": 10,
                    "title": "Labeled without event",
                    "state": "open",
                    "html_url": "https://github.com/DanielBallardP/project-assistant/issues/10",
                    "user": {"login": "DanielBallardP"},
                    "labels": [{"name": "ai-factory"}],
                },
            )
        return httpx.Response(200, json=[])

    with (
        RestGitHubClient(
            owner="DanielBallardP",
            repo="project-assistant",
            token="tok",
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(IntakeRejectedError, match="Could not verify who applied"),
    ):
        client.fetch_issue(10, trigger_label="ai-factory")


def test_post_issue_comment_sends_expected_payload() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(201, json={"id": 999})

    with RestGitHubClient(
        owner="DanielBallardP",
        repo="project-assistant",
        token="tok",
        transport=httpx.MockTransport(handler),
    ) as client:
        client.post_issue_comment(42, "Please clarify target endpoint.")

    assert captured == {
        "method": "POST",
        "path": "/repos/DanielBallardP/project-assistant/issues/42/comments",
        "body": {"body": "Please clarify target endpoint."},
    }


def test_create_pull_request_defaults_to_draft_and_parses_result() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            json={
                "number": 15,
                "html_url": "https://github.com/DanielBallardP/project-assistant/pull/15",
                "draft": True,
                "node_id": "PR_kwDO_test123",
            },
        )

    with RestGitHubClient(
        owner="DanielBallardP",
        repo="project-assistant",
        token="tok",
        transport=httpx.MockTransport(handler),
    ) as client:
        pr = client.create_pull_request(
            title="Issue #42: Add benchmark",
            body="Automated draft PR.",
            head="factory/issue-42-benchmark",
            base="main",
        )

    assert captured["method"] == "POST"
    assert captured["path"] == "/repos/DanielBallardP/project-assistant/pulls"
    assert captured["body"]["draft"] is True
    assert pr == PullRequestResult(
        number=15,
        url="https://github.com/DanielBallardP/project-assistant/pull/15",
        branch="factory/issue-42-benchmark",
        draft=True,
        node_id="PR_kwDO_test123",
    )


def test_create_pull_request_updates_existing_open_pr_on_422_and_marks_ready() -> None:
    calls: list[tuple[str, str]] = []
    patch_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path.endswith("/pulls"):
            return httpx.Response(
                422,
                json={"message": "Validation Failed"},
            )
        if request.method == "GET" and request.url.path.endswith("/pulls"):
            assert request.url.params["state"] == "open"
            assert (
                request.url.params["head"] == "DanielBallardP:factory/issue-1-milestone"
            )
            assert request.url.params["base"] == "main"
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 3,
                        "html_url": "https://github.com/DanielBallardP/project-assistant/pull/3",
                        "draft": True,
                        "node_id": "PR_kwDO_existing3",
                    }
                ],
            )
        if request.method == "PATCH" and request.url.path.endswith("/pulls/3"):
            patch_body.update(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "number": 3,
                    "html_url": "https://github.com/DanielBallardP/project-assistant/pull/3",
                    "draft": True,
                    "node_id": "PR_kwDO_existing3",
                },
            )
        if request.method == "POST" and request.url.path == "/graphql":
            gql = json.loads(request.content)
            assert "markPullRequestReadyForReview" in gql["query"]
            assert gql["variables"] == {"pullRequestId": "PR_kwDO_existing3"}
            return httpx.Response(
                200,
                json={
                    "data": {
                        "markPullRequestReadyForReview": {
                            "pullRequest": {"number": 3, "isDraft": False}
                        }
                    }
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with RestGitHubClient(
        owner="DanielBallardP",
        repo="project-assistant",
        token="tok",
        transport=httpx.MockTransport(handler),
    ) as client:
        pr = client.create_pull_request(
            title="[High Risk] Issue #1: Milestone 1",
            body="Updated audit trail.",
            head="factory/issue-1-milestone",
            base="main",
            draft=False,
        )

    assert calls == [
        ("POST", "/repos/DanielBallardP/project-assistant/pulls"),
        ("GET", "/repos/DanielBallardP/project-assistant/pulls"),
        ("PATCH", "/repos/DanielBallardP/project-assistant/pulls/3"),
        ("POST", "/graphql"),
    ]
    assert patch_body == {
        "title": "[High Risk] Issue #1: Milestone 1",
        "body": "Updated audit trail.",
    }
    assert pr == PullRequestResult(
        number=3,
        url="https://github.com/DanielBallardP/project-assistant/pull/3",
        branch="factory/issue-1-milestone",
        draft=False,
        node_id="PR_kwDO_existing3",
    )


def test_create_pull_request_reraises_422_when_no_existing_open_pr_matches() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(422, json={"message": "Validation Failed"})
        if request.method == "GET":
            return httpx.Response(200, json=[])
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with (
        RestGitHubClient(
            owner="DanielBallardP",
            repo="project-assistant",
            token="tok",
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(GitHubClientError, match="HTTP 422"),
    ):
        client.create_pull_request(
            title="Broken base",
            body="Body",
            head="factory/issue-99",
            base="nonexistent",
        )


@pytest.mark.parametrize("status_code", [401, 404, 500])
def test_http_errors_raise_github_client_error_without_leaking_token(
    status_code: int,
) -> None:
    secret_token = "ghp_super_secret_do_not_leak"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"message": "API failure"})

    with (
        RestGitHubClient(
            owner="DanielBallardP",
            repo="project-assistant",
            token=secret_token,
            transport=httpx.MockTransport(handler),
        ) as client,
        pytest.raises(GitHubClientError, match=f"HTTP {status_code}") as exc_info,
    ):
        client.fetch_issue(1, trigger_label="ai-factory")

    assert secret_token not in str(exc_info.value)


# --- fetch_authorized_issue orchestration helper ---


class FakeGitHubClient:
    def __init__(self, issue: IssueInput) -> None:
        self._issue = issue

    def fetch_issue(self, issue_number: int, *, trigger_label: str) -> IssueInput:
        assert issue_number == self._issue.number
        assert trigger_label == "ai-factory"
        return self._issue

    def post_issue_comment(self, issue_number: int, body: str) -> None:
        pass

    def create_pull_request(
        self,
        *,
        title: str,
        body: str,
        head: str,
        base: str,
        draft: bool = True,
    ) -> PullRequestResult:
        return PullRequestResult(
            number=1, url="https://github.com/o/r/pull/1", branch=head, draft=draft
        )

    def add_labels(self, issue_number: int, labels: list[str]) -> None:
        pass

    def remove_label(self, issue_number: int, label: str) -> None:
        pass

    def request_reviewers(self, pr_number: int, reviewers: list[str]) -> None:
        pass

    def get_pull_request(self, pr_number: int) -> Any:
        raise NotImplementedError

    def mark_pr_ready_for_review(self, pr_node_id: str) -> None:
        pass

    def close_pull_request(self, pr_number: int) -> None:
        pass

    def get_authenticated_user(self) -> str:
        return "DanielBallardP"

    def enable_auto_merge(
        self, pr_node_id: str, *, merge_method: str = "SQUASH"
    ) -> None:
        pass


def test_fetch_authorized_issue_end_to_end() -> None:
    policy = _make_policy()
    valid_issue = _make_issue()
    assert (
        fetch_authorized_issue(FakeGitHubClient(valid_issue), 42, policy) == valid_issue
    )

    unauthorized_issue = _make_issue(trigger_actor="intruder")
    with pytest.raises(IntakeRejectedError, match="not authorized"):
        fetch_authorized_issue(FakeGitHubClient(unauthorized_issue), 42, policy)


# --- Stage 5 delivery helpers (labels, reviewers, GraphQL auto-merge) ---


def test_add_labels_and_request_reviewers_send_expected_payloads() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "method": request.method,
                "path": request.url.path,
                "body": json.loads(request.content),
            }
        )
        return httpx.Response(200, json={"ok": True})

    with RestGitHubClient(
        owner="DanielBallardP",
        repo="project-assistant",
        token="tok",
        transport=httpx.MockTransport(handler),
    ) as client:
        client.add_labels(15, ["  needs-human-approval  ", "   "])
        client.request_reviewers(15, ["  DanielBallardP  "])

        with pytest.raises(ValueError, match="issue_number"):
            client.add_labels(0, ["x"])
        with pytest.raises(ValueError, match="labels"):
            client.add_labels(15, ["   "])
        with pytest.raises(ValueError, match="pr_number"):
            client.request_reviewers(0, ["DanielBallardP"])
        with pytest.raises(ValueError, match="reviewers"):
            client.request_reviewers(15, ["  "])

    assert captured == [
        {
            "method": "POST",
            "path": "/repos/DanielBallardP/project-assistant/issues/15/labels",
            "body": {"labels": ["needs-human-approval"]},
        },
        {
            "method": "POST",
            "path": (
                "/repos/DanielBallardP/project-assistant/pulls/15/requested_reviewers"
            ),
            "body": {"reviewers": ["DanielBallardP"]},
        },
    ]


def test_enable_auto_merge_graphql_happy_path_and_errors() -> None:
    captured: dict[str, Any] = {}

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": {
                    "enablePullRequestAutoMerge": {
                        "pullRequest": {
                            "number": 15,
                            "autoMergeRequest": {"enabledAt": "2026-12-29T14:00:00Z"},
                        }
                    }
                }
            },
        )

    with RestGitHubClient(
        owner="DanielBallardP",
        repo="project-assistant",
        token="tok",
        transport=httpx.MockTransport(ok_handler),
    ) as client:
        client.enable_auto_merge("  PR_kwDO_test123  ", merge_method="SQUASH")

        with pytest.raises(ValueError, match="pr_node_id"):
            client.enable_auto_merge("   ")
        with pytest.raises(ValueError, match="merge_method"):
            client.enable_auto_merge("PR_123", merge_method="FAST_FORWARD")  # type: ignore[arg-type]

    assert captured["path"] == "/graphql"
    assert captured["body"]["variables"] == {
        "pullRequestId": "PR_kwDO_test123",
        "mergeMethod": "SQUASH",
    }

    # GraphQL HTTP 200 with errors array must fail closed
    def gql_error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": {"enablePullRequestAutoMerge": None},
                "errors": [{"message": "Pull request auto merge is not allowed"}],
            },
        )

    with (
        RestGitHubClient(
            owner="DanielBallardP",
            repo="project-assistant",
            token="tok",
            transport=httpx.MockTransport(gql_error_handler),
        ) as client,
        pytest.raises(GitHubClientError, match="auto merge is not allowed"),
    ):
        client.enable_auto_merge("PR_123")

    # GraphQL HTTP 200 with missing pullRequest payload must also fail closed
    def empty_data_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": {"enablePullRequestAutoMerge": {}}})

    with (
        RestGitHubClient(
            owner="DanielBallardP",
            repo="project-assistant",
            token="tok",
            transport=httpx.MockTransport(empty_data_handler),
        ) as client,
        pytest.raises(GitHubClientError, match="returned no pullRequest"),
    ):
        client.enable_auto_merge("PR_123")


def test_pr_lifecycle_methods_get_ready_close_remove_label_and_user() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path.endswith("/pulls/99"):
            return httpx.Response(
                200,
                json={
                    "number": 99,
                    "html_url": "https://github.com/DanielBallardP/project-assistant/pull/99",
                    "state": "open",
                    "draft": True,
                    "head": {"sha": "abc123def456"},
                    "node_id": "PR_kwDO_99",
                    "merged": False,
                    "merged_at": None,
                    "merge_commit_sha": None,
                },
            )
        if request.method == "POST" and request.url.path == "/graphql":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "markPullRequestReadyForReview": {
                            "pullRequest": {"number": 99, "isDraft": False}
                        }
                    }
                },
            )
        if request.method == "PATCH" and request.url.path.endswith("/pulls/99"):
            assert json.loads(request.content) == {"state": "closed"}
            return httpx.Response(200, json={"number": 99, "state": "closed"})
        if request.method == "DELETE" and request.url.path.endswith(
            "/issues/99/labels/needs-human-approval"
        ):
            return httpx.Response(204)
        if request.method == "GET" and request.url.path == "/user":
            return httpx.Response(200, json={"login": "DanielBallardP"})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    with RestGitHubClient(
        owner="DanielBallardP",
        repo="project-assistant",
        token="tok",
        transport=httpx.MockTransport(handler),
    ) as client:
        pr = client.get_pull_request(99)
        assert pr.number == 99
        assert pr.state == "open"
        assert pr.draft is True
        assert pr.head_sha == "abc123def456"
        assert pr.node_id == "PR_kwDO_99"

        client.mark_pr_ready_for_review("PR_kwDO_99")
        client.close_pull_request(99)
        client.remove_label(99, "needs-human-approval")
        assert client.get_authenticated_user() == "DanielBallardP"

    assert calls == [
        ("GET", "/repos/DanielBallardP/project-assistant/pulls/99"),
        ("POST", "/graphql"),
        ("PATCH", "/repos/DanielBallardP/project-assistant/pulls/99"),
        (
            "DELETE",
            "/repos/DanielBallardP/project-assistant/issues/99/labels/needs-human-approval",
        ),
        ("GET", "/user"),
    ]


def test_list_branch_commits_parses_sha_and_message() -> None:
    seen_params: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.update(dict(request.url.params))
        return httpx.Response(
            200,
            json=[
                {"sha": "aaa111", "commit": {"message": "Revert PR (#12)"}},
                {"sha": "bbb222", "commit": {"message": "feat: add endpoint"}},
            ],
        )

    with RestGitHubClient(
        owner="DanielBallardP",
        repo="project-assistant",
        token="tok",
        transport=httpx.MockTransport(handler),
    ) as client:
        commits = client.list_branch_commits("main", since="2027-01-01T00:00:00Z")

    assert seen_params["sha"] == "main"
    assert seen_params["since"] == "2027-01-01T00:00:00Z"
    assert commits == [
        {"sha": "aaa111", "message": "Revert PR (#12)"},
        {"sha": "bbb222", "message": "feat: add endpoint"},
    ]


def test_list_branch_commits_paginates_until_short_page() -> None:
    pages_requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        page = request.url.params["page"]
        pages_requested.append(page)
        if page == "1":
            return httpx.Response(
                200,
                json=[
                    {"sha": "s1", "commit": {"message": "c1"}},
                    {"sha": "s2", "commit": {"message": "c2"}},
                ],
            )
        if page == "2":
            return httpx.Response(
                200,
                json=[{"sha": "s3", "commit": {"message": "c3"}}],
            )
        raise AssertionError(f"Unexpected page {page}")

    with RestGitHubClient(
        owner="DanielBallardP",
        repo="project-assistant",
        token="tok",
        transport=httpx.MockTransport(handler),
    ) as client:
        commits = client.list_branch_commits("main", per_page=2, max_pages=5)

    assert pages_requested == ["1", "2"]
    assert [c["sha"] for c in commits] == ["s1", "s2", "s3"]
