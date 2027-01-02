import unittest
from theama_app.bitstar_sandbox import BitStarSandbox

class SandboxTest(unittest.TestCase):
    def make(self, local="verified", environment="sandbox"):
        self.calls = []
        def transport(url, headers, body):
            self.calls.append((url, headers, body))
            return {"ok": True}
        return BitStarSandbox(origin="https://sandbox.example.test", service_key="x"*40,
            environment=environment, verified_local_id=lambda request: local, transport=transport)

    def test_checkout_is_product_scoped_and_never_uses_request_identity_or_price(self):
        c = self.make()
        c.checkout({"localId": "spoof", "amount": 1}, "fixture", "retry")
        self.assertEqual(self.calls[0][1]["X-BitStar-Product"], "theama")
        self.assertEqual(self.calls[0][2], {"localId":"verified", "sku":"fixture", "requestKey":"retry"})

    def test_refuses_live_unverified_and_no_consent(self):
        with self.assertRaises(ValueError):
            self.make(environment="production")
        c = self.make(local=None)
        with self.assertRaises(PermissionError):
            c.account({"localId":"spoof"})
        with self.assertRaises(PermissionError):
            self.make().link({}, "fixture", False)
        self.assertEqual(self.calls, [])

if __name__ == "__main__":
    unittest.main()
