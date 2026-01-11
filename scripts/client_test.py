import argparse

import requests


def main() -> None:
    """Send a test request to the caption API using multipart upload."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", default="请用中文描述这张图片，只输出中文。")
    args = parser.parse_args()

    with open(args.image, "rb") as f:
        files = {"image": ("image.jpg", f, "image/jpeg")}
        data = {"prompt": args.prompt}
        r = requests.post(args.url, files=files, data=data, timeout=300)
        r.raise_for_status()
        print(r.json())


if __name__ == "__main__":
    main()
