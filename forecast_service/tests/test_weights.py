import pytest

from app.pipeline.weights import resolve_model_path


class Blob:
    def __init__(self, name, data=b"x"): self.name, self.data = name, data
    def download_to_filename(self, path):
        with open(path, "wb") as f: f.write(self.data)


class Client:
    def __init__(self, blobs): self.blobs, self.listed = blobs, 0
    def list_blobs(self, bucket, prefix=None):
        self.listed += 1
        return [b for b in self.blobs if prefix is None or b.name.startswith(prefix)]


def test_non_gcs_ids_are_unchanged(tmp_path):
    assert resolve_model_path("amazon/chronos-3", str(tmp_path)) == "amazon/chronos-3"
    assert resolve_model_path("/models/x", str(tmp_path)) == "/models/x"


def test_gcs_folder_is_downloaded_with_structure(tmp_path):
    c = Client([Blob("chronos-3/v1/config.json"), Blob("chronos-3/v1/sub/w.safetensors"), Blob("other/x")])
    p = resolve_model_path("gs://bkt/chronos-3/v1", str(tmp_path), client=c)
    assert (tmp_path / p.split("\\")[-1].split("/")[-1] / "config.json").exists()
    assert (__import__("pathlib").Path(p) / "sub" / "w.safetensors").exists()
    assert not (__import__("pathlib").Path(p) / "x").exists()


def test_second_call_does_not_download_again(tmp_path):
    c = Client([Blob("m/config.json")])
    resolve_model_path("gs://b/m", str(tmp_path), client=c)
    resolve_model_path("gs://b/m", str(tmp_path), client=c)
    assert c.listed == 1


def test_empty_prefix_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_model_path("gs://b/none", str(tmp_path), client=Client([]))
