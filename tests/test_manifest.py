import hashlib

from replay_bench.manifest import weight_digest


def test_weight_digest_reads_the_hf_blob_name(tmp_path):
    blob = tmp_path / ("a" * 64)
    blob.write_bytes(b"weights")
    link = tmp_path / "model.safetensors"
    link.symlink_to(blob)
    assert weight_digest(link) == "a" * 64


def test_weight_digest_hashes_a_plain_file(tmp_path):
    plain = tmp_path / "model.safetensors"
    plain.write_bytes(b"weights")
    assert weight_digest(plain) == hashlib.sha256(b"weights").hexdigest()
