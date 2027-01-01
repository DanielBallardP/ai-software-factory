"""Authorized GitHub REST intake and delivery client.

Separates pure fail-closed intake authorization (authorize_issue) from HTTP I/O
(GitHubClient Protocol + RestGitHubClient) so authorization logic is reusable across
CLI runs and webhooks, and all network interactions are testable offline via
httpx.MockTransport.
"""

from collections.abc import Sequence
from contextlib import suppress
from typing import Any, Literal, Protocol
from urllib.parse import quote

import httpx

from software_factory.config import IntakePolicy
from software_factory.state import IssueInput, PullRequestResult, PullRequestStatus

GITHUB_API_VERSION = "2022-11-28"
_MAX_EVENT_PAGES = 10


MergeMethod = Literal["SQUASH", "MERGE", "REBASE"]
_VALID_MERGE_METHODS = frozenset({"SQUASH", "MERGE", "REBASE"})

_ENABLE_AUTO_MERGE_MUTATION = """
mutation EnableAutoMerge($pullRequestId: ID!, $mergeMethod: PullRequestMergeMethod!) {
  enablePullRequestAutoMerge(
    input: { pullRequestId: $pullRequestId, mergeMethod: $mergeMethod }
  ) {
    pullRequest {
      number
      autoMergeRequest {
        enabledAt
      }
    }
  }
}
""".strip()

_MARK_READY_FOR_REVIEW_MUTATION = """
mutation MarkPullRequestReadyForReview($pullRequestId: ID!) {
  markPullRequestReadyForReview(input: { pullRequestId: $pullRequestId }) {
    pullRequest {
      number
      isDraft
    }
  }
}
""".strip()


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

    def add_labels(self, issue_number: int, labels: Sequence[str]) -> None: ...

    def remove_label(self, issue_number: int, label: str) -> None: ...

    def request_reviewers(self, pr_number: int, reviewers: Sequence[str]) -> None: ...

    def get_pull_request(self, pr_number: int) -> PullRequestStatus: ...

    def mark_pr_ready_for_review(self, pr_node_id: str) -> None: ...

    def close_pull_request(self, pr_number: int) -> None: ...

    def get_authenticated_user(self) -> str: ...

    def enable_auto_merge(
        self,
        pr_node_id: str,
        *,
        merge_method: MergeMethod = "SQUASH",
    ) -> None: ...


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

        if response.status_code == 204 or not response.content:
            return None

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

    @staticmethod
    def _parse_pr_payload(
        data: Any,
        *,
        head: str,
        default_draft: bool,
    ) -> PullRequestResult:
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("number"), int)
            or not isinstance(data.get("html_url"), str)
        ):
            raise GitHubClientError("Unexpected pull request response payload")

        raw_node_id = data.get("node_id")
        node_id = (
            raw_node_id.strip()
            if isinstance(raw_node_id, str) and raw_node_id.strip()
            else None
        )
        return PullRequestResult(
            number=data["number"],
            url=data["html_url"],
            branch=head,
            draft=bool(data.get("draft", default_draft)),
            node_id=node_id,
        )

    def _find_existing_open_pr(
        self,
        *,
        head: str,
        base: str,
    ) -> dict[str, Any] | None:
        head_filter = head if ":" in head else f"{self._owner}:{head}"
        items = self._request(
            "GET",
            self._repo_path("pulls"),
            params={
                "state": "open",
                "head": head_filter,
                "base": base,
                "per_page": 10,
            },
        )
        if not isinstance(items, list):
            return None
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("number"), int):
                return item
        return None

    def mark_pr_ready_for_review(self, pr_node_id: str) -> None:
        """Convert a Draft PR to ready-for-review via GraphQL (fail-closed)."""
        cleaned_id = pr_node_id.strip()
        if not cleaned_id:
            raise ValueError("pr_node_id must be non-empty")

        payload = self._request(
            "POST",
            "/graphql",
            json={
                "query": _MARK_READY_FOR_REVIEW_MUTATION,
                "variables": {"pullRequestId": cleaned_id},
            },
        )
        if not isinstance(payload, dict):
            raise GitHubClientError("Unexpected GraphQL response payload")

        errors = payload.get("errors")
        if isinstance(errors, list) and errors:
            messages = [
                str(err.get("message", err)) if isinstance(err, dict) else str(err)
                for err in errors
            ]
            raise GitHubClientError(
                "GitHub GraphQL markPullRequestReadyForReview failed: "
                + "; ".join(messages)
            )

        data = payload.get("data")
        mutation = (
            data.get("markPullRequestReadyForReview")
            if isinstance(data, dict)
            else None
        )
        pr_data = mutation.get("pullRequest") if isinstance(mutation, dict) else None
        if not isinstance(pr_data, dict) or pr_data.get("isDraft") is not False:
            raise GitHubClientError(
                "GitHub GraphQL markPullRequestReadyForReview did not confirm "
                "isDraft=false"
            )

    def _mark_pr_ready_for_review(self, pr_node_id: str) -> bool:
        """Best-effort GraphQL conversion of a Draft PR to ready-for-review."""
        try:
            self.mark_pr_ready_for_review(pr_node_id)
        except (GitHubClientError, ValueError):
            return False
        return True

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

        try:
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
            return self._parse_pr_payload(data, head=head, default_draft=draft)
        except GitHubClientError as exc:
            if "HTTP 422" not in str(exc):
                raise
            existing = self._find_existing_open_pr(head=head, base=base)
            if existing is None:
                raise

            updated = self._request(
                "PATCH",
                self._repo_path(f"pulls/{existing['number']}"),
                json={"title": title, "body": body},
            )
            result = self._parse_pr_payload(
                updated, head=head, default_draft=bool(existing.get("draft", draft))
            )
            if not draft and result.draft and result.node_id:
                with suppress(GitHubClientError):
                    if self._mark_pr_ready_for_review(result.node_id):
                        result = result.model_copy(update={"draft": False})
            return result

    def add_labels(self, issue_number: int, labels: Sequence[str]) -> None:
        """Apply one or more labels to a GitHub issue or pull request."""
        if issue_number < 1:
            raise ValueError("issue_number must be at least 1")
        cleaned = [label.strip() for label in labels if label.strip()]
        if not cleaned:
            raise ValueError("labels must contain at least one non-empty label")

        self._request(
            "POST",
            self._repo_path(f"issues/{issue_number}/labels"),
            json={"labels": cleaned},
        )

    def remove_label(self, issue_number: int, label: str) -> None:
        """Remove a single label from a GitHub issue or pull request."""
        if issue_number < 1:
            raise ValueError("issue_number must be at least 1")
        cleaned = label.strip()
        if not cleaned:
            raise ValueError("label must be non-empty")

        encoded = quote(cleaned, safe="")
        self._request(
            "DELETE",
            self._repo_path(f"issues/{issue_number}/labels/{encoded}"),
        )

    def get_pull_request(self, pr_number: int) -> PullRequestStatus:
        """Fetch live GitHub pull request state, head SHA, draft, and merge status."""
        if pr_number < 1:
            raise ValueError("pr_number must be at least 1")

        data = self._request("GET", self._repo_path(f"pulls/{pr_number}"))
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("number"), int)
            or not isinstance(data.get("html_url"), str)
            or not isinstance(data.get("state"), str)
        ):
            raise GitHubClientError(
                f"Unexpected pull request payload for PR #{pr_number}"
            )

        head = data.get("head")
        head_sha = (
            head.get("sha", "").strip()
            if isinstance(head, dict) and isinstance(head.get("sha"), str)
            else ""
        )
        raw_node_id = data.get("node_id")
        node_id = (
            raw_node_id.strip()
            if isinstance(raw_node_id, str) and raw_node_id.strip()
            else None
        )
        merged_at = data.get("merged_at")
        merge_commit_sha = data.get("merge_commit_sha")

        return PullRequestStatus(
            number=data["number"],
            url=data["html_url"],
            state=data["state"],
            draft=bool(data.get("draft", False)),
            head_sha=head_sha,
            node_id=node_id,
            merged=bool(data.get("merged", bool(merged_at))),
            merged_at=merged_at if isinstance(merged_at, str) else None,
            merge_commit_sha=(
                merge_commit_sha if isinstance(merge_commit_sha, str) else None
            ),
        )

    def close_pull_request(self, pr_number: int) -> None:
        """Close an open pull request on GitHub."""
        if pr_number < 1:
            raise ValueError("pr_number must be at least 1")
        self._request(
            "PATCH",
            self._repo_path(f"pulls/{pr_number}"),
            json={"state": "closed"},
        )

    def get_authenticated_user(self) -> str:
        """Return the login of the user authenticated by the GitHub token."""
        data = self._request("GET", "/user")
        if not isinstance(data, dict) or not isinstance(data.get("login"), str):
            raise GitHubClientError("Unexpected /user payload from GitHub API")
        login = data["login"].strip()
        if not login:
            raise GitHubClientError("Empty login returned from GitHub /user API")
        return login

    def list_branch_commits(
        self,
        branch: str,
        *,
        since: str | None = None,
        per_page: int = 100,
        max_pages: int = _MAX_EVENT_PAGES,
    ) -> list[dict[str, str]]:
        """List recent commit SHAs and messages on a branch (paginated, bounded)."""
        cleaned_branch = branch.strip()
        if not cleaned_branch:
            raise ValueError("branch must be non-empty")
        page_size = max(1, min(per_page, 100))
        page_limit = max(1, max_pages)

        commits: list[dict[str, str]] = []
        for page in range(1, page_limit + 1):
            params: dict[str, Any] = {
                "sha": cleaned_branch,
                "per_page": page_size,
                "page": page,
            }
            if since and since.strip():
                params["since"] = since.strip()

            items = self._request("GET", self._repo_path("commits"), params=params)
            if not isinstance(items, list):
                raise GitHubClientError("Unexpected commits payload from GitHub API")

            for item in items:
                if not isinstance(item, dict):
                    continue
                sha = item.get("sha")
                commit_obj = item.get("commit")
                message = (
                    commit_obj.get("message") if isinstance(commit_obj, dict) else None
                )
                if isinstance(sha, str) and isinstance(message, str):
                    commits.append({"sha": sha.strip(), "message": message})

            if len(items) < page_size:
                break
        return commits

    def request_reviewers(self, pr_number: int, reviewers: Sequence[str]) -> None:
        """Request GitHub PR review from one or more user logins."""
        if pr_number < 1:
            raise ValueError("pr_number must be at least 1")
        cleaned = [login.strip() for login in reviewers if login.strip()]
        if not cleaned:
            raise ValueError("reviewers must contain at least one non-empty login")

        self._request(
            "POST",
            self._repo_path(f"pulls/{pr_number}/requested_reviewers"),
            json={"reviewers": cleaned},
        )

    def enable_auto_merge(
        self,
        pr_node_id: str,
        *,
        merge_method: MergeMethod = "SQUASH",
    ) -> None:
        """Enable GitHub Auto-Merge on a non-draft PR via GraphQL mutation."""
        cleaned_id = pr_node_id.strip()
        if not cleaned_id:
            raise ValueError("pr_node_id must be non-empty")
        if merge_method not in _VALID_MERGE_METHODS:
            raise ValueError(
                f"Unsupported merge_method {merge_method!r}; "
                "expected 'SQUASH', 'MERGE', or 'REBASE'"
            )

        payload = self._request(
            "POST",
            "/graphql",
            json={
                "query": _ENABLE_AUTO_MERGE_MUTATION,
                "variables": {
                    "pullRequestId": cleaned_id,
                    "mergeMethod": merge_method,
                },
            },
        )
        if not isinstance(payload, dict):
            raise GitHubClientError("Unexpected GraphQL response payload")

        errors = payload.get("errors")
        if isinstance(errors, list) and errors:
            messages = [
                str(err.get("message", err)) if isinstance(err, dict) else str(err)
                for err in errors
            ]
            raise GitHubClientError(
                "GitHub GraphQL enablePullRequestAutoMerge failed: "
                + "; ".join(messages)
            )

        data = payload.get("data")
        mutation = (
            data.get("enablePullRequestAutoMerge") if isinstance(data, dict) else None
        )
        pr_data = mutation.get("pullRequest") if isinstance(mutation, dict) else None
        if not isinstance(pr_data, dict):
            raise GitHubClientError(
                "GitHub GraphQL enablePullRequestAutoMerge returned no pullRequest"
            )


def _extract_error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return ""
    if isinstance(payload, dict) and isinstance(payload.get("message"), str):
        return payload["message"]
    return ""
