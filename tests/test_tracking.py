from mlproject.tracking import data_hash, flatten


def test_flatten_nested_dict():
    assert flatten({"model": {"max_depth": 6}}) == {"model.max_depth": 6}


def test_flatten_full_config(cfg):
    flat = flatten(cfg)
    assert flat["seed"] == 42
    assert flat["data.test_size"] == 0.2
    assert flat["model.n_estimators"] == 20
    assert not any(isinstance(v, dict) for v in flat.values())


def test_data_hash_reads_dvc_pointer(tmp_path):
    csv = tmp_path / "credit.csv"
    csv.write_text("a,b\n1,2\n")
    (tmp_path / "credit.csv.dvc").write_text(
        "outs:\n- md5: 3e8c637707b189585990a3487f59c6ea\n  path: credit.csv\n"
    )
    assert data_hash(str(csv)) == "3e8c637707b189585990a3487f59c6ea"
