import unittest, importlib.util
from pathlib import Path
from unittest.mock import patch
P=Path(__file__).with_name("bitstar_3d_client.py")
spec=importlib.util.spec_from_file_location("bitstar_3d_client",P)
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
class TestBitStar3D(unittest.TestCase):
 def test_requires_rights(self):
  with self.assertRaises(ValueError): c.reconstruct(b"x")
 def test_client(self):
  with patch.object(c,"build_opener") as opener:
   res=opener.return_value.open.return_value.__enter__.return_value
   res.headers.get_content_type.return_value="application/zip";res.read.return_value=b"PK"
   self.assertEqual(c.reconstruct(b"x",base_url="http://127.0.0.1:8373",token="test",rights_confirmed=True),b"PK")
   self.assertEqual(opener.return_value.open.call_args.args[0].get_header("Authorization"),"Bearer test")
if __name__=="__main__": unittest.main()
