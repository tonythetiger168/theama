import tempfile
import unittest
from theama_app.private_video import PrivateVideo
class PrivateVideoTest(unittest.TestCase):
    def test_restart_idempotency_and_artifact_receipt(self):
        with tempfile.TemporaryDirectory() as root:
            calls=[]
            def fake(prompt,path):
                calls.append(prompt)
                path.write_bytes(b"synthetic-only")
            a=PrivateVideo(root,fake)
            jid,new=a.submit("key","original");self.assertTrue(new)
            self.assertEqual(a.submit("key","original"),(jid,False))
            with self.assertRaises(ValueError):a.submit("key","changed")
            a.run(jid)
            b=PrivateVideo(root,fake);b.run(jid)
            self.assertEqual(calls,["original"])
            self.assertEqual(b.status(jid)["status"],"done")
            self.assertEqual(b.status(jid)["bytes"],14)
    def test_failure_never_returns_done(self):
        with tempfile.TemporaryDirectory() as root:
            def fail(prompt,path):raise RuntimeError()
            a=PrivateVideo(root,fail);jid,_=a.submit("k","x");a.run(jid)
            self.assertEqual(a.status(jid)["status"],"failed")
if __name__=="__main__":unittest.main()

class PrivateRouteTest(unittest.TestCase):
    def test_auth_idempotency_and_artifact_http(self):
        from unittest.mock import patch
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from theama_app.private_video import build_router
        with tempfile.TemporaryDirectory() as root:
            env={"THEAMA_SANDBOX_VIDEO_ENABLED":"true","THEAMA_ENVIRONMENT":"sandbox","THEAMA_GATEWAY_KEY":"x"*40,"THEAMA_LOCAL_WEIGHTS":root,"THEAMA_PRIVATE_OUTPUT_DIR":root}
            def fake(prompt,path):path.write_bytes(b"fixture")
            with patch("theama_app.private_video.local_generator",return_value=fake):
                app=FastAPI();app.include_router(build_router(env))
            c=TestClient(app);payload={"request_key":"req","prompt":"original","seconds":5,"resolution":"720p","audio":False};h={"Authorization":"Bearer "+"x"*40}
            self.assertEqual(c.post("/api/bitstar/video",json=payload).status_code,401)
            self.assertEqual(c.post("/api/bitstar/video",json={**payload,"references":["x"]},headers=h).status_code,422)
            r=c.post("/api/bitstar/video",json=payload,headers=h);self.assertEqual(r.status_code,200);jid=r.json()["job_id"]
            self.assertEqual(c.post("/api/bitstar/video",json={**payload,"prompt":"changed"},headers=h).status_code,409)
            self.assertEqual(c.get("/api/bitstar/video/"+jid,headers=h).json()["status"],"done")
            self.assertEqual(c.get("/api/bitstar/video/"+jid+"/artifact").status_code,401)
            self.assertEqual(c.get("/api/bitstar/video/"+jid+"/artifact",headers=h).content,b"fixture")
