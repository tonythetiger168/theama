# SPDX-License-Identifier: Apache-2.0
"""Server-side client, opt-in. Returns ZIP bytes; does not extract untrusted archives."""
import os
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

def reconstruct(image: bytes, *, rights_confirmed=False, base_url=None, token=None):
    if not rights_confirmed or not 0<len(image)<=16*1024*1024: raise ValueError("authorized image required")
    url=(base_url or os.environ.get("BITSTAR_3D_URL","")).rstrip("/")
    key=token or os.environ.get("BITSTAR_3D_TOKEN","")
    u=urlsplit(url)
    if (not key or not u.hostname or u.username or u.password or u.query or u.fragment or
        u.path or not (u.scheme=="https" or (u.scheme=="http" and u.hostname in ("127.0.0.1","localhost")))):
        raise ValueError("configure trusted HTTPS or localhost BitStar service")
    request=Request(url+"/v1/reconstruct",data=image,headers={"Authorization":"Bearer "+key,"X-Input-Rights":"confirmed","Content-Type":"application/octet-stream"},method="POST")
    with build_opener(NoRedirect()).open(request,timeout=180) as r:
        if r.headers.get_content_type()!="application/zip": raise ValueError("unexpected response type")
        result=r.read(64*1024*1024+1)
        if len(result)>64*1024*1024: raise ValueError("response too large")
        return result
