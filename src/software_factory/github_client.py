"""Authorized GitHub REST intake and delivery client.

Separates pure fail-closed intake authorization (authorize_issue) from HTTP I/O
(GitHubClient Protocol + RestGitHubClient) so authorization logic is reusable across
CLI runs and webhooks, and all network interactions are testable offline via
httpx.MockTransport.
"""

from typing import Any, Protocol

import httpx

from software_factory.config import IntakePolicy
from software_factory.state import IssueInput, PullRequestResult

GITHUB_API_VERSION = "2022-11-28"
_MAX_EVENT_PAGES = 10


class IntakeRejectedError(Exception):
    """Raised when an issue fails fail-closed intake or authorization checks."""


class GitHubClientError(Exception):
    """Raised on GitHub HTTP, network, or unexpected response payload failures."""


def authorize_issue(issue: IssueInput, policy: IntakePolicy) -> None:
    """Enforce fail-closed intake policy on a fetched GitHub issue.

    Authorization checks `issue.trigger_actor` (the user who applied the trigger
    label), never `issue.author`, so external users cannot trigger the factory on
    a public repository—while maintainers can still authorize external issues by
    applying the label themselves.
    """
    if policy.trigger_label not in issue.labels:
        raise IntakeRejectedError(
            f"Issue #{issue.number} is missing required trigger label "
            f"{policy.trigger_label!r}."
        )

    allowed = {actor.casefold() for actor in policy.allowed_actors}
    if issue.trigger_actor.casefold() not in allowed:
        raise IntakeRejectedError(
            f"Actor {issue.trigger_actor!r} is not authorized to trigger the "
            f"factory for issue #{issue.number}."
        )


class GitHubClient(Protocol):
    def fetch_issue(self, issue_number: int, *, trigger_label: str) -> IssueInput: ...

    def post_issue_comment(self, issue_number: int, body: str) -> None: ...

    def create_pull_request(
        self,
        *,
        title: str,
        body: str,
        head: str,
        base: str,
        draft: bool = True,
    ) -> PullRequestResult: ...


def fetch_authorized_issue(
    client: GitHubClient, issue_number: int, policy: IntakePolicy
) -> IssueInput:
    """Fetch an issue and enforce IntakePolicy before returning it."""
    issue = client.fetch_issue(issue_number, trigger_label=policy.trigger_label)
    authorize_issue(issue, policy)
    return issue


class RestGitHubClient:
    """Synchronous GitHub REST API v3 client using httpx."""

    def __init__(
        self,
        *,
        owner: str,
        repo: str,
        token: str,
        base_url: str = "https://api.github.com",
        timeout_s: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned_owner = owner.strip()
        cleaned_repo = repo.strip()
        cleaned_token = token.strip()
        if not cleaned_owner or not cleaned_repo:
            raise ValueError("owner and repo must be non-empty")
        if not cleaned_token:
            raise ValueError("GitHub token must be non-empty")

        self._owner = cleaned_owner
        self._repo = cleaned_repo
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout_s,
            transport=transport,
            headers={
                "Authorization": f"Bearer {cleaned_token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "RestGitHubClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _repo_path(self, suffix: str) -> str:
        return f"/repos/{self._owner}/{self._repo}/{suffix.lstrip('/')}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> Any:
        try:
            response = self._client.request(method, path, params=params, json=json)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = _extract_error_message(exc.response)
            suffix = f": {detail}" if detail else ""
            raise GitHubClientError(
                f"GitHub API {method} {path} failed with HTTP "
                f"{exc.response.status_code}{suffix}"
            ) from exc
        except httpx.HTTPError as exc:
            raise GitHubClientError(
                f"GitHub API {method} {path} failed: {type(exc).__name__}"
            ) from exc

        try:
            return response.json()
        except ValueError as exc:
            raise GitHubClientError(
                f"GitHub API {method} {path} returned invalid JSON"
            ) from exc

    def _find_label_actor(self, issue_number: int, trigger_label: str) -> str:
        """Return the login of the most recent actor who applied trigger_label."""
        path = self._repo_path(f"issues/{issue_number}/events")
        latest_actor: str | None = None

        for page in range(1, _MAX_EVENT_PAGES + 1):
            events = self._request("GET", path, params={"per_page": 100, "page": page})
            if not isinstance(events, list):
                raise GitHubClientError(
                    f"Unexpected events payload for issue #{issue_number}"
                )

            for event in events:
                if not isinstance(event, dict) or event.get("event") != "labeled":
                    continue
                label = event.get("label")
                actor = event.get("actor")
                if (
                    isinstance(label, dict)
                    and label.get("name") == trigger_label
                    and isinstance(actor, dict)
                    and isinstance(actor.get("login"), str)
                    and actor["login"].strip()
                ):
                    latest_actor = actor["login"].strip()

            if len(events) < 100:
                break

        if latest_actor is None:
            raise IntakeRejectedError(
                f"Could not verify who applied trigger label {trigger_label!r} "
                f"on issue #{issue_number}."
            )
        return latest_actor

    def fetch_issue(self, issue_number: int, *, trigger_label: str) -> IssueInput:
        if issue_number < 1:
            raise ValueError("issue_number must be at least 1")
        cleaned_label = trigger_label.strip()
        if not cleaned_label:
            raise ValueError("trigger_label must be non-empty")

        data = self._request("GET", self._repo_path(f"issues/{issue_number}"))
        if not isinstance(data, dict):
            raise GitHubClientError(
                f"Unexpected issue payload for issue #{issue_number}"
            )

        if "pull_request" in data:
            raise IntakeRejectedError(
                f"Issue #{issue_number} is a pull request, not an issue."
            )

        if data.get("state") != "open":
            raise IntakeRejectedError(
                f"Issue #{issue_number} is not open (state={data.get('state')!r})."
            )

        raw_labels = data.get("labels", [])
        labels = [
            lbl["name"]
            for lbl in raw_labels
            if isinstance(lbl, dict) and isinstance(lbl.get("name"), str)
        ]

        if cleaned_label not in labels:
            raise IntakeRejectedError(
                f"Issue #{issue_number} is missing required trigger label "
                f"{cleaned_label!r}."
            )

        trigger_actor = self._find_label_actor(issue_number, cleaned_label)

        user = data.get("user")
        author = user.get("login") if isinstance(user, dict) else None
        title = data.get("title")
        url = data.get("html_url")
        if (
            not isinstance(author, str)
            or not isinstance(title, str)
            or not isinstance(url, str)
        ):
            raise GitHubClientError(
                f"Issue #{issue_number} payload is missing required fields"
            )

        return IssueInput(
            number=issue_number,
            title=title,
            body=data.get("body") or "",
            author=author,
            labels=labels,
            url=url,
            trigger_actor=trigger_actor,
        )

    def post_issue_comment(self, issue_number: int, body: str) -> None:
        if issue_number < 1:
            raise ValueError("issue_number must be at least 1")
        if not body.strip():
            raise ValueError("comment body must be non-empty")

        self._request(
            "POST",
            self._repo_path(f"issues/{issue_number}/comments"),
            json={"body": body},
        )

    def create_pull_request(
        self,
        *,
        title: str,
        body: str,
        head: str,
        base: str,
        draft: bool = True,
    ) -> PullRequestResult:
        if not title.strip() or not head.strip() or not base.strip():
            raise ValueError("title, head, and base must be non-empty")

        data = self._request(
            "POST",
            self._repo_path("pulls"),
            json={
                "title": title,
                "body": body,
                "head": head,
                "base": base,
                "draft": draft,
            },
        )
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("number"), int)
            or not isinstance(data.get("html_url"), str)
        ):
            raise GitHubClientError("Unexpected pull request response payload")

        return PullRequestResult(
            number=data["number"],
            url=data["html_url"],
            branch=head,
            draft=bool(data.get("draft", draft)),
        )


def _extract_error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return ""
    if isinstance(payload, dict) and isinstance(payload.get("message"), str):
        return payload["message"]
    return ""
