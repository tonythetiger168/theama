"""Optional server-only BitStar sandbox adapter. No production identity or payment activation."""
from urllib.parse import urlsplit
import json
from urllib.request import Request, build_opener, HTTPRedirectHandler

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def _post(url, headers, body):
    with build_opener(_NoRedirect()).open(Request(url, data=json.dumps(body).encode(), headers=headers, method="POST"), timeout=15) as res:
        data = res.read(65537)
        if len(data) > 65536:
            raise ValueError("response too large")
        return json.loads(data)

class BitStarSandbox:
    def __init__(self, *, origin, service_key, environment, verified_local_id, transport=_post):
        u = urlsplit(origin)
        if (environment != "sandbox" or u.scheme != "https" or not u.hostname or
            u.username is not None or u.password is not None or u.path not in ("", "/") or
            u.query or u.fragment or len(service_key or "") < 32 or not callable(verified_local_id)):
            raise ValueError("explicit private sandbox and native session verifier required")
        self._origin = origin.rstrip("/")
        self._key = service_key
        self._local = verified_local_id
        self._transport = transport

    def _call(self, path, body):
        return self._transport(self._origin + path, {"Authorization": "Bearer " + self._key,
            "X-BitStar-Product": "theama", "Content-Type": "application/json"}, body)

    def _member(self, request):
        local = self._local(request)
        if not isinstance(local, str) or not local or len(local) > 512:
            raise PermissionError("verified local session required")
        return local

    def link(self, request, identity_token, consent):
        if consent is not True:
            raise PermissionError("explicit link consent required")
        return self._call("/v1/id/link", {"localId": self._member(request), "identityToken": identity_token, "consent": True})

    def resolve(self, identity_token):
        return self._call("/v1/id/resolve", {"identityToken": identity_token})

    def account(self, request):
        return self._call("/v1/id/account", {"localId": self._member(request)})

    def checkout(self, request, sku, request_key):
        return self._call("/v1/pay/checkout", {"localId": self._member(request), "sku": sku, "requestKey": request_key})

    def status(self, request, order_id):
        return self._call("/v1/pay/status", {"localId": self._member(request), "orderId": order_id})

    def entitlements(self, request):
        return self._call("/v1/pay/entitlements", {"localId": self._member(request)})
