"""fal.ai, text to video only. Needs FAL_KEY and a budget: --max-usd is the most that one brief may cost over all its runs.

  "engine": "fal_video", "kind": "video",
  "params": {"model": "fal-ai/wan-25-preview/text-to-video", "input": {"duration": "5", "aspect_ratio": "9:16", "resolution": "720p"}}

Every request is written to fal_ledger.json in the state folder before it is sent, so a run that breaks off never pays for the same shot twice.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Collection
from decimal import Decimal
from pathlib import Path
from typing import Any

from reelforge import __version__
from reelforge.media import is_media, probe, sha256_file, sha256_json
from reelforge.net_guard import NoRedirect as _NoRedirect
from reelforge.net_guard import SafeHTTPHandler, SafeHTTPSHandler
from reelforge.publish.receipts import state_dir

from .base import BackendError, JobSpec, RenderBackend, RenderResult, cache_key
from .cloud_ledger import AtomicJsonLedger, parse_usd

QUEUE, PRICES = "queue.fal.run", "api.fal.ai"  # the only hosts that ever get the key
ESTIMATE = f"https://{PRICES}/v1/models/pricing/estimate?expand=account_pricing"
MODEL = r"(?a)[A-Za-z0-9][\w.-]*(?:/[A-Za-z0-9][\w.-]*)+"
MEDIA = r"(?:[a-z0-9-]+\.)*fal\.media"
SECONDS = r"\d+(\.\d+)?s?"
WAIT_S, POLL_S, MAX_BYTES, MAX_ANSWER = 1800, 5, 512 * 1024**2, 4 * 1024**2
_open = urllib.request.build_opener(SafeHTTPHandler(), SafeHTTPSHandler(), _NoRedirect).open


def usd(text: Any) -> Decimal:
    return parse_usd(text, field="USD", allow_zero=True)


def price_usd(text: Any) -> Decimal:
    """A stated price of zero would let every request past the budget."""
    if not (x := usd(text)):
        raise ValueError("a price has to be more than 0 US dollars")
    return x


def add_options(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("fal.ai, engine fal_video")
    g.add_argument("--max-usd", type=usd, default=Decimal(0), metavar="USD", help="most that this brief may cost over all runs, by estimate; nothing is sent without it")
    g.add_argument("--accept-usd", type=price_usd, metavar="USD", help="more than 0: you accept this price per clip where fal.ai gives no exact one; it is counted in full")
    g.add_argument("--force-resend", action="append", default=[], metavar="SHOT", help="send this shot again although it was sent before, which costs again; also for ComfyUI")


def options(a: argparse.Namespace) -> dict[str, Any]:
    return {"max_usd": a.max_usd, "accept_usd": a.accept_usd, "force_resend": tuple(a.force_resend)}


class Ledger(AtomicJsonLedger):
    """One row per request, for all output folders. Shares atomic file-locking with CloudJobLedger."""

    _damaged_hint = "repair it, because it says what was paid for"

    def __init__(self, folder: Path | None = None):
        super().__init__(Path(folder or state_dir()) / "fal_ledger.json")

    def last(self, key: str, job: str, project: str, request: str) -> dict | None:
        with self.edit() as rows:
            return sent(rows, key, job, project, request)

    def update(self, row: dict, **changes) -> dict:
        with self.edit() as rows:
            mine = next(r for r in rows if r["id"] == row["id"])
            mine |= changes
            return dict(mine)


def sent(rows: list[dict], key: str, job: str, project: str, request: str) -> dict | None:
    """Latest non-rejected request for the same shot or identical payload."""
    return next((r for r in reversed(rows) if r["status"] != "rejected" and (r["key"] == key or (r["job"], r["project"], r["request"]) == (job, project, request))), None)


def spent(rows: list[dict], project: str) -> Decimal:
    """Requests with an unknown end count as paid."""
    return AtomicJsonLedger.sum_usd(rows, project)


class FalVideoBackend(RenderBackend):
    name = "fal_video"
    kinds = frozenset({"video"})

    def __init__(self, out, *, max_usd: Any = 0, accept_usd: Any = None, force_resend: Collection[str] = (), sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self.out, self.max, self.accept = Path(out), usd(max_usd), None if accept_usd is None else price_usd(accept_usd)
        self.force, self.sleep, self.clock, self.ledger = set(force_resend), sleep, clock, Ledger()

    def validate(self, job: JobSpec) -> list[str]:
        out, p = super().validate(job), job.params
        if job.frames:
            out.append("fal_video makes video from text only; leave start and end out")
        if not job.prompt.strip():
            out.append("prompt is empty")
        if bad := set(p) - {"model", "input", "seconds"}:
            out.append(f"unknown params {sorted(bad)}; fields of the model belong into params.input")
        model, given = p.get("model"), p.get("input", {})
        if not isinstance(model, str) or not re.fullmatch(MODEL, model) or "text-to-video" not in model.split("/"):
            out.append('params.model has to be a text-to-video endpoint such as "fal-ai/wan-25-preview/text-to-video"')
        if not isinstance(given, dict):
            return [*out, "params.input has to be an object"]
        if twice := given.keys() & {"prompt", "negative_prompt"}:
            out.append(f"{sorted(twice)} of params.input come from the shot itself")
        if files := [k for k, v in given.items() if k.endswith(("_url", "_urls")) or re.search(r'"(?:https?:|data:)', json.dumps(v), re.I)]:
            out.append(f"params.input names files in {files}; fal_video makes video from text only")
        length, need = str(p.get("seconds", given.get("duration", ""))), job.num_frames / job.fps
        asked = str(given.get("duration", length))
        if re.fullmatch(SECONDS, length) and re.fullmatch(SECONDS, asked) and float(length.rstrip("s")) != float(asked.rstrip("s")):
            out.append(f"params.seconds says {length} and params.input.duration {asked}; leave params.seconds out when the model has a duration")
        if not re.fullmatch(SECONDS, length):
            out.append("give the length of the clip as params.input.duration, or as params.seconds when the model has no such field")
        elif float(length.rstrip("s")) + 1 / job.fps < need:
            out.append(f"the clip lasts {length.rstrip('s')} s and the shot needs {need:.2f} s")
        return out

    def workflow(self, job: JobSpec) -> dict:
        text = {"prompt": job.prompt} | ({"negative_prompt": job.negative_prompt} if job.negative_prompt else {})
        return {"endpoint_id": job.params.get("model"), "input": {**job.params.get("input", {}), **text}}

    def rights(self, job: JobSpec) -> dict[str, str]:
        return {"model": job.params["model"], "commercial_use": "unknown"}

    def _last(self, job: JobSpec) -> dict | None:
        request = self.workflow(job)
        return self.ledger.last(cache_key(self.name, job, request), job.id, job.project, sha256_json(request))

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        old = self._last(job)
        with self.ledger.edit() as rows:
            paid = spent(rows, job.project)
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata={
            "request": self.workflow(job), "spent_usd": str(paid),
            "sent_before": old and {k: old[k] for k in ("status", "request_id", "usd")},
            "note": "The price is asked for right before sending.",
        })

    def _ask(self, method: str, url: str, body: dict | None = None, **headers: str) -> dict:
        u = urllib.parse.urlsplit(url)
        if u.scheme != "https" or u.netloc not in (QUEUE, PRICES):
            raise BackendError("fal.ai: refused to send the key to another host")
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        req = urllib.request.Request(
            url, data,
            {"Authorization": f"Key {self._key()}", "User-Agent": f"reelforge/{__version__}", "Accept": "application/json",
             **({"Content-Type": "application/json"} if data else {}), **headers},
            method=method,
        )
        with _open(req, timeout=60) as r:
            got = json.loads(r.read(MAX_ANSWER))
        if not isinstance(got, dict):
            raise ValueError("the answer is no object")
        return got

    @staticmethod
    def _key() -> str:
        if not (key := os.environ.get("FAL_KEY", "").strip()):
            raise BackendError("fal.ai: set FAL_KEY")
        return key

    def _why(self, e: Exception) -> str:
        text = f"{type(e).__name__}: {e}"
        if isinstance(e, urllib.error.HTTPError):
            try:
                text = f"HTTP {e.code} {e.read(2000).decode('utf-8', 'replace')}"
            except (OSError, http.client.HTTPException):
                text = f"HTTP {e.code}"
        return " ".join(text.replace(self._key(), "***").split())[:400]

    def price(self, request: dict) -> tuple[Decimal, str]:
        quote, why = None, ""
        try:
            got = self._ask("POST", ESTIMATE, {"items": [request]})
            if got.get("cost_total") is not None and got.get("currency") == "USD":
                quote = usd(got["cost_total"])
            if quote is not None and got.get("status") == "complete" and got.get("confidence") == "exact":
                return quote, "estimate"
            item = (got.get("items") or [{}])[0]
            why = f"status {got.get('status')}, confidence {got.get('confidence')}" + (f", {item['error'].get('type')}" if item.get("error") else "")
        except (OSError, http.client.HTTPException, ValueError, AttributeError, TypeError, KeyError) as e:
            why = self._why(e)
        about = f"fal.ai gives no exact price ({why}{f', about {quote} USD' if quote is not None else ''})"
        if self.accept is None:
            raise BackendError(f"{about}; not sent. State what one clip may cost with --accept-usd to go on")
        if quote is not None and quote > self.accept:
            raise BackendError(f"{about}; that is more than --accept-usd {self.accept}; not sent")
        return self.accept, "accepted by you"

    def resume(self, job: JobSpec) -> RenderResult | None:
        old = self._last(job)
        if old is None or job.id in self.force:
            return None
        again = f"To send it again and pay again, use --force-resend {job.id}"
        if old["status"] == "submitting":
            raise BackendError(f"{job.id} was sent to fal.ai or is being sent right now, and no answer is on record{': ' + old['detail'] if old['detail'] else ''}. "
                               f"Look at the requests in your fal.ai dashboard first. {again}")
        if old["status"] == "failed":
            raise BackendError(f"{job.id} failed at fal.ai, request {old['request_id']}: {old['detail']}. {again}")
        return self._collect(job, old)

    def submit(self, job: JobSpec) -> RenderResult:
        self.check(job)
        self._key()
        if done := self.resume(job):
            return done
        if not self.max:
            raise BackendError("fal.ai costs money: give a budget with --max-usd")
        request = self.workflow(job)
        cost, source = self.price(request)
        row = {"id": uuid.uuid4().hex, "key": cache_key(self.name, job, request), "request": sha256_json(request), "job": job.id, "project": job.project,
               "model": request["endpoint_id"], "usd": str(cost), "usd_source": source, "time": int(time.time()), "status": "submitting", "request_id": "", "detail": ""}
        with self.ledger.edit() as rows:
            if job.id not in self.force and sent(rows, *(row[k] for k in ("key", "job", "project", "request"))):
                raise BackendError(f"{job.id} was just sent by another run; not sent again. Run the same command again to fetch its clip")
            if (total := spent(rows, job.project) + cost) > self.max:
                raise BackendError(f"{job.id} costs {cost} USD, which brings {job.project} to {total} USD; --max-usd is {self.max}. Not sent")
            rows.append(row)
        try:
            got = self._ask("POST", f"https://{QUEUE}/{request['endpoint_id']}", request["input"], **{"X-Fal-No-Retry": "1"})
        except (urllib.error.HTTPError, OSError, http.client.HTTPException, ValueError) as e:
            why = self._why(e)
            if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code not in (408, 499):
                self.ledger.update(row, status="rejected", detail=why)
                raise BackendError(f"fal.ai refused {job.id}: {why}") from None
            self.ledger.update(row, detail=why)
            raise BackendError(f"{job.id}: no clear answer from fal.ai ({why}); it may have been accepted and is not sent again") from None
        rid, urls = str(got.get("request_id") or "")[:200], {k: str(got.get(k) or "") for k in ("status_url", "response_url")}
        if not rid or not all(u.startswith(f"https://{QUEUE}/") for u in urls.values()):
            self.ledger.update(row, request_id=rid, detail="the answer has no usable request_id, status_url and response_url")
            raise BackendError(f"{job.id}: fal.ai answered without usable addresses, request {rid or 'without an id'}; it is not sent again")
        return self._collect(job, self.ledger.update(row, status="submitted", request_id=rid, **urls))

    def _collect(self, job: JobSpec, row: dict) -> RenderResult:
        out, rid = self.out / f"{job.id}.mp4", row["request_id"]
        facts = {"request_id": rid, "model": row["model"], "usd": row["usd"], "usd_source": row["usd_source"]}
        if not (row["status"] == "succeeded" and out.is_file() and sha256_file(out) == row.get("clip")):
            later = f"request {rid} is paid for and kept; run the same command again to fetch it"
            end = self.clock() + WAIT_S
            try:
                while (state := self._poll(row["status_url"])).get("status") != "COMPLETED":
                    if self.clock() >= end:
                        raise BackendError(f"{job.id} is not finished after {WAIT_S // 60} minutes; {later}")
                    self.sleep(POLL_S)
                if state.get("error"):
                    why = " ".join(f"{state.get('error_type') or ''} {state['error']}".split())[:400]
                    self.ledger.update(row, status="failed", detail=why)
                    raise BackendError(f"{job.id} failed at fal.ai, request {rid}: {why}")
                video = self._ask("GET", row["response_url"]).get("video")
                url = video.get("url") if isinstance(video, dict) else None
                if not isinstance(url, str):
                    raise BackendError(f"{job.id}: the result has no video; {later}")
                try:
                    self._download(url, out, rid)
                except urllib.error.HTTPError as e:
                    raise BackendError(f"{job.id}: the clip could not be fetched, {self._why(e)}; {later}") from None
            except urllib.error.HTTPError as e:
                why = self._why(e)
                if e.code in (400, 422):
                    self.ledger.update(row, status="failed", detail=why)
                    raise BackendError(f"{job.id} failed at fal.ai, request {rid}: {why}") from None
                raise BackendError(f"{job.id}: {why}; {later}") from None
            except (OSError, http.client.HTTPException, ValueError) as e:
                raise BackendError(f"{job.id}: {self._why(e)}; {later}") from None
            self.ledger.update(row, status="succeeded", clip=sha256_file(out))
        return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=(out,), metadata=facts)

    def _poll(self, url: str) -> dict:
        try:
            return self._ask("GET", url)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
        except (OSError, http.client.HTTPException, ValueError):
            pass
        return {}

    def _download(self, url: str, out: Path, rid: str) -> None:
        u = urllib.parse.urlsplit(url)
        if u.scheme != "https" or not re.fullmatch(MEDIA, u.netloc):
            host = re.sub(r"[^A-Za-z0-9.:-]", "?", u.netloc)[:100]
            raise BackendError(f"the clip of request {rid} lies on a host that is not fal.media: {host}. It was not fetched and the shot is not sent again")
        self.out.mkdir(parents=True, exist_ok=True)
        part, size = out.with_name(f"{out.name}.{os.getpid()}.part"), 0
        try:
            with _open(urllib.request.Request(url, headers={"User-Agent": f"reelforge/{__version__}"}), timeout=60) as r, open(part, "wb") as f:
                want = r.headers.get("Content-Length")
                while data := r.read(1 << 20):
                    if (size := size + len(data)) > MAX_BYTES:
                        raise ValueError(f"the clip is larger than {MAX_BYTES >> 20} MB")
                    f.write(data)
            if want and size != int(want):
                raise ValueError(f"the download stopped at {size} of {want} bytes")
            if not is_media(part):
                raise ValueError("the download is no video")
            try:
                probe(part)
            except (RuntimeError, KeyError, ValueError):
                raise ValueError("the clip cannot be decoded") from None
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)
