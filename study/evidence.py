from urllib.parse import quote

from . import acquire as a


def targets(paths):
    for x in a.manifest():
        root = x["path"] + "/verifier/"
        for j, v in a.obj(root + "reward.json").items():
            if v != 0:
                continue
            k = root + j + "/stdout.txt"
            if k not in paths and x["setting"] == "individual":
                k = root + "test-stdout.txt"
            if k in paths and paths[k] <= 128000:
                yield k
            if (
                x["setting"] == "stream"
                and root + j + "/reward.txt" not in paths
                and root + "reward_breakdown.json" in paths
            ):
                yield root + "reward_breakdown.json"


def fetch_evidence():
    a.init()
    paths = a.load_paths()
    keys = sorted(set(targets(paths)), key=lambda k: ("reward_breakdown" not in k, k))
    print("short zero evidence", len(keys), sum(paths[k] for k in keys), flush=True)
    a.many((k, a.base + quote(k), max(paths[k] + 1, 128000), paths[k]) for k in keys)


if __name__ == "__main__":
    fetch_evidence()


def tails():
    a.init()
    paths = a.load_paths()
    for x in a.manifest():
        root = x["path"] + "/verifier/"
        for j, v in a.obj(root + "reward.json").items():
            if v != 0:
                continue
            k = root + j + "/stdout.txt"
            if k not in paths and x["setting"] == "individual":
                k = root + "test-stdout.txt"
            if k not in paths or paths[k] <= 128000:
                continue
            n = paths[k]
            key = "tail8192/" + k
            url = a.base + quote(k)
            if key in a.state:
                continue
            assert a.received < 790_000_000
            with a.requests.get(
                url,
                headers={"Range": f"bytes={n - 8192}-{n - 1}", "Accept-Encoding": "identity"},
                timeout=30,
                stream=True,
            ) as reply:
                if (
                    reply.status_code != 206
                    or reply.headers.get("content-range") != f"bytes {n - 8192}-{n - 1}/{n}"
                ):
                    print("No byte range", reply.status_code, k)
                    continue
                data = reply.raw.read(8193)
                assert len(data) == 8192
                a.raw(key).write_bytes(data)
                a.raw(key).chmod(a.stat.S_IREAD)
                a.logrec(
                    dict(
                        file=key,
                        url=url,
                        bytes=8192,
                        sha256=a.sha(data),
                        status=200,
                        range_status=206,
                        link="",
                    )
                )
