import requests


def main() -> None:
    """Check whether this machine can reach the optional HTTP demo service."""
    try:
        response = requests.get("https://httpbin.org/get", timeout=10)
        response.raise_for_status()
    except requests.RequestException as error:
        raise SystemExit(f"HTTP demo failed: {error}") from None

    print(f"HTTP status: {response.status_code}")
    print(response.text)


if __name__ == "__main__":
    main()
