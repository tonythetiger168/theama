# SPDX-License-Identifier: Apache-2.0
import argparse
from pathlib import Path
from bitstar_3d_client import reconstruct
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("image");p.add_argument("output");p.add_argument("--confirm-input-rights",action="store_true");a=p.parse_args()
 result=reconstruct(Path(a.image).read_bytes(),rights_confirmed=a.confirm_input_rights)
 with Path(a.output).open("xb") as f: f.write(result)
