from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest

from src import train


def test_read_s3_csv(monkeypatch):
    body = BytesIO(b"listing_id,price\n1,100.0\n2,150.5\n")
    s3 = Mock()
    s3.get_object.return_value = {"Body": body}
    client = Mock(return_value=s3)
    monkeypatch.setattr(train.boto3, "client", client)
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/train.csv")
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://s3.example.test")

    data = train.read_s3_csv()

    expected = pd.DataFrame({"listing_id": [1, 2], "price": [100.0, 150.5]})
    pd.testing.assert_frame_equal(data, expected)
    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="prepared/train.csv")
    client.assert_called_once()
    assert client.call_args.args == ("s3",)
    assert client.call_args.kwargs["endpoint_url"] == "https://s3.example.test"
    assert client.call_args.kwargs["config"].s3 == {"addressing_style": "path"}
    assert body.closed
    s3.close.assert_called_once()


def test_read_s3_csv_requires_bucket(monkeypatch):
    client = Mock()
    monkeypatch.setattr(train.boto3, "client", client)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setenv("S3_KEY", "prepared/train.csv")

    with pytest.raises(ValueError, match="S3_BUCKET"):
        train.read_s3_csv()

    client.assert_not_called()
