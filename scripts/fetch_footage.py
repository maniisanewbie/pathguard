"""Download the demo footage from the City of Bellevue Traffic Video Dataset.

The publisher distributes the files through Google Drive. This script needs
`gdown` (pip install gdown); it fetches one hour-long file, about 700 MB.
"""
import os
import subprocess
import sys

FILE_ID = "1wzl-2eyXYCl7DC9lSjM8gOt_3uNDlMc0"   # Bellevue_150th_Eastgate__2017-09-11_12-08-32.mp4
DEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "bellevue_noon.mp4")


def main() -> None:
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    if os.path.exists(DEST):
        print("already present:", DEST)
        return
    try:
        import gdown  # noqa: F401
    except ImportError:
        sys.exit("pip install gdown, then run this again")
    subprocess.run([sys.executable, "-m", "gdown", FILE_ID, "-O", DEST], check=True)
    print("saved", DEST)


if __name__ == "__main__":
    main()
