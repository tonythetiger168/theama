import unittest
from theama.avatar.external_runtime import approved_candidate, wan_s2v_command
class ExternalAvatarTest(unittest.TestCase):
    def test_no_vidu_or_unreviewed(self):
        for model in ("vidu-s3-avatar", "wan22-s2v"):
            with self.assertRaises(ValueError):
                approved_candidate(model, {"vidu-s3-avatar"})
    def test_wan_arguments(self):
        args=wan_s2v_command(python="/venv/bin/python", checkout="/upstream", checkpoint="/weights", image="/input/p.png", audio="/input/a.wav", output="/out/a.mp4", prompt="a;echo fixture", reviewed={"wan22-s2v"})
        self.assertEqual(args[args.index("--prompt")+1], "a;echo fixture")
        self.assertEqual(args[args.index("--save_file")+1], "/out/a.mp4")
if __name__ == "__main__":
    unittest.main()
