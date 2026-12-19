"""Download the YOLOX-S ONNX detector (Apache-2.0, OpenCV Zoo)."""
import os
import urllib.request

URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
       "object_detection_yolox/object_detection_yolox_2022nov.onnx")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "yolox.onnx")


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT) and os.path.getsize(OUT) > 1_000_000:
        print("already present:", OUT)
        return
    print("downloading", URL)
    urllib.request.urlretrieve(URL, OUT)
    print("saved", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
